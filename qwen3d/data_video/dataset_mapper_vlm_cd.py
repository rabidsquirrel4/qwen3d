"""Stream ``DR8803VL/vlm-change-detection-4k`` examples from the Hub into Qwen-3D samples.

One sample is one example (room + its changes) and one question (see
``datasets/vlm_cd.py``). The mapper:

1. reads the example's ``walkthrough_frames`` rows from the Hub or a pinned local
   selected-example cache (RGB, depth, ``c2w`` and per-frame change visibility; the instance
   maps are never downloaded), retrying on network errors. Streaming resolves each shard once
   per process and range-reads it from its signed CDN URL (``_HubShardReader``), only the
   camera path(s) and image columns the example needs;
2. picks ``cfg.VLMCD.FRAMES_PER_STATE`` frames per state (stratified random in training,
   evenly spaced at eval), by default the same camera views in both states;
3. keeps the two states out of each other's voxels when Qwen-3D pools all frames. With
   ``VLMCD.STATE_ENCODING time`` (default) the model feeds each state as its own
   ``<|vision_start|>`` block at the room's true coordinates, the blocks told apart by their
   RoPE time position (the sample carries ``view_states`` and ``state_shift`` for this); with
   ``VLMCD.STATE_VOXEL_KEY`` (ignored when ``VOXEL_POINT_ENCODER.ENABLED``) the model keys
   the voxels on the state (``state_voxel_key``) and the cameras stay put. Otherwise the
   **after** cameras are shifted by ``cfg.VLMCD.AFTER_OFFSET`` metres along +x, so the states
   back-project into two disjoint copies of the room; ``time`` removes the shift after
   pooling, ``offset`` gives the shifted copies to the LLM as one block;
4. optionally upsamples the 256 px frames to ``cfg.VLMCD.IMAGE_SIZE`` (more ViT tokens per
   frame), adjusting the intrinsics;
5. builds the answer from the changes visible in the chosen frames, back-projects depth
   with the dataset intrinsics and runs the Qwen image processor, like
   ``ScannetDatasetMapper`` does for ScanQA.

The output is a ``generate_only`` sample: the model trains with the language-modelling
loss on the answer, and the mask decoder / ghost points are skipped
(``skip_ghost_points``).
"""

import base64
import fcntl
import hashlib
import io
import json
import logging
import os
import random
import time
import zlib
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from .data_utils import get_multiview_xyz, qwen_preprocess_frames
from .datasets.vlm_cd import ACTIONS, PRESENT, answer, dataset_task, load_index, question
from .datasets.vlm_cd import distance_value_offsets, order_changes
from .datasets.vlm_cd_se3 import attach_se3_targets, load_se3_targets

logger = logging.getLogger(__name__)

FRAME_COLUMNS = ["example_id", "frame_index", "height", "width", "rgb_before", "rgb_after",
                 "depth_before", "depth_after", "c2w", "change_visibility"]
# Only in two-path releases (vlm-change-detection after_path "independent"): which camera path
# ("before" / "after") a row belongs to. Both states are rendered along both paths.
OPTIONAL_FRAME_COLUMNS = ["path"]
STATES = ("before", "after")
_WARNED_SINGLE_PATH = False  # PATH_MODE cross on single-path data: warned once per process


def sample_frame_ids(num_frames, k, is_train, rng):
    """Choose ``k`` frame indices out of ``num_frames``.

    Parameters
    ----------
    num_frames : int
        Frames in the walkthrough.
    k : int
        Frames wanted; all frames when ``k <= 0`` or ``k >= num_frames``.
    is_train : bool
        Stratified random (one random frame per equal chunk) when True, evenly spaced
        otherwise.
    rng : random.Random
        Random source for training.

    Returns
    -------
    list of int
        Sorted frame indices.
    """
    if k <= 0 or k >= num_frames:
        return list(range(num_frames))
    if not is_train:
        return np.linspace(0, num_frames - 1, k).round().astype(int).tolist()
    chunks = np.array_split(np.arange(num_frames), k)
    return sorted(int(rng.choice(list(c))) for c in chunks)


def visible_changes(changes, visibility, before_ids, after_ids, min_pixels, move_seen_both=True,
                    visibility_after=None):
    """Changes seen in the chosen frames.

    A change is only visible when both states look at the spot that changed: one state shows
    the object, the other shows the spot without it. A frame's ``pixels_before`` /
    ``pixels_after`` count the object's pixels in the before / after render from that frame's
    camera; every camera path renders both states, so each frame knows both. With at least
    ``min_pixels`` pixels in one frame:

    - removed: seen in a before frame, and its old place in an after frame;
    - added: seen in an after frame, and its new place in a before frame;
    - moved: both of the above, for its old and its new place. With ``move_seen_both=False``
      (``VLMCD.MOVE_SEEN_BOTH``, the rule of runs before 2026-11-30) either one is enough.

    ``visibility`` holds the frames of the path the before state is taken from and
    ``visibility_after`` those of the path the after state is taken from (``None``: the same
    path, resolved path mode same). Seen before = ``pixels_before`` in a chosen before frame;
    seen after = ``pixels_after`` in a chosen after frame; the new place is seen by a before
    frame with ``pixels_after`` (that camera looks where the object will be) and the old place
    by an after frame with ``pixels_before``. In resolved path mode cross the before frames are on
    the before path and the after frames on the after path, so the place checks use the other
    state's render from the same camera on each path.

    On one path with the same frames in both states (``VLMCD.SAME_FRAMES``) the place checks
    always hold, so this reduces to: removed seen before, added seen after, moved seen before
    and after (or either). They matter when the states use different frames or paths.

    Parameters
    ----------
    changes : list of dict
        Index change records (``object``, ``action``, ...).
    visibility : dict of int to list of dict
        ``change_visibility`` per frame index of the before state's path.
    before_ids, after_ids : list of int
        Frames used for each state.
    min_pixels : int
        Pixel threshold at the native resolution.
    move_seen_both : bool
        Keep a moved object only when both its old and its new place are seen.
    visibility_after : dict of int to list of dict, optional
        ``change_visibility`` per frame index of the after state's path.

    Returns
    -------
    list of dict
        Copies of the visible subset of ``changes``, in order, with ``seen_before`` (object
        seen in a before frame) and ``seen_after`` (seen in an after frame) added; a moved
        object's distance is only asked for when both hold, which ``move_seen_both``
        guarantees.
    """
    if visibility_after is None:
        visibility_after = visibility

    def seen(vis, ids, key):
        return {v["object"] for i in ids for v in vis.get(i) or []
                if (v.get(key) or 0) >= min_pixels}

    seen_before = seen(visibility, before_ids, "pixels_before")       # the object, in the before scan
    seen_after = seen(visibility_after, after_ids, "pixels_after")    # the object, in the after scan
    # after frames that look at its old place / before frames that look at its new place
    old_place_after = seen(visibility_after, after_ids, "pixels_before")
    new_place_before = seen(visibility, before_ids, "pixels_after")
    out = []
    for c in changes:
        o = c["object"]
        gone = o in seen_before and o in old_place_after     # old place seen in both states
        appeared = o in seen_after and o in new_place_before  # new place seen in both states
        if ((c["action"] == "remove" and gone)
                or (c["action"] == "add" and appeared)
                or (c["action"] == "move" and ((gone and appeared) if move_seen_both
                                               else (gone or appeared)))):
            out.append({**c, "seen_before": o in seen_before, "seen_after": o in seen_after})
    return out


def sample_view_ids(changes, num_frames, k, rng, change_prob):
    """Choose ``k`` camera views for the after scan in map -> single-view mode.

    Parameters
    ----------
    changes : list of dict
        Index change records with ``visible_before_frames`` / ``visible_after_frames``.
    num_frames : int
    k : int
    rng : random.Random
    change_prob : float
        Probability of drawing from the frames that show some change (an object's old or
        new place), rather than from all frames.

    Returns
    -------
    list of int
        Sorted, distinct frame indices.
    """
    if changes and "visible_before_frames" not in changes[0]:
        raise KeyError("index.json has no visible frame lists; rebuild it with "
                       "`python vlm_cd/prepare_vlm_cd.py` (VLMCD.AFTER_FRAMES needs them)")
    k = min(k, num_frames)
    showing = sorted({f for c in changes
                      for f in (c.get("visible_before_frames") or []) + (c.get("visible_after_frames") or [])
                      if 0 <= f < num_frames})
    pool = showing if showing and rng.random() < change_prob else list(range(num_frames))
    ids = rng.sample(pool, min(k, len(pool)))
    rest = [f for f in range(num_frames) if f not in ids]
    ids += rng.sample(rest, k - len(ids))
    return sorted(ids)


def visible_changes_from_view(changes, visibility, map_ids, view_ids, min_pixels):
    """Changes that a few after-scan views reveal, given a map of the before scan.

    Both scans follow the same camera path, so ``pixels_before`` of a view frame says
    whether the view looks at an object's old place. A change counts when:

    - removed: its old place is in the map and in view (it should be seen, and is not);
    - added: it is in view;
    - moved: it is in the map, and its old or its new place is in view. A move whose new
      place is out of view looks like a removal from this view; it keeps its true label.

    ``seen_before`` (in the map) and ``seen_after`` (new place in view) are added, so a
    moved object's distance is only asked for when both ends were observed.

    Parameters
    ----------
    changes : list of dict
    visibility : dict of int to list of dict
        ``change_visibility`` per frame index; must hold ``map_ids`` and ``view_ids``.
    map_ids : list of int or None
        Frames of the before scan that make the map; None when the map is the whole
        before point cloud (every object that existed before is in it).
    view_ids : list of int
    min_pixels : int

    Returns
    -------
    list of dict
        Copies of the revealed changes, in order.
    """
    def seen(ids, key):
        return {v["object"] for i in ids for v in visibility.get(i) or []
                if (v.get(key) or 0) >= min_pixels}

    if map_ids is None:
        in_map = {c["object"] for c in changes if c["action"] != "add"}
    else:
        in_map = seen(map_ids, "pixels_before")
    old_in_view, new_in_view = seen(view_ids, "pixels_before"), seen(view_ids, "pixels_after")
    out = []
    for c in changes:
        o, a = c["object"], c["action"]
        if ((a == "remove" and o in in_map and o in old_in_view)
                or (a == "add" and o in new_in_view)
                or (a == "move" and o in in_map and (o in old_in_view or o in new_in_view))):
            out.append({**c, "seen_before": o in in_map, "seen_after": o in new_in_view})
    return out


_KEY_OFFSET, _KEY_RANGE = 1 << 20, 1 << 21


def voxel_cell_keys(xyz, voxel_size):
    """Integer key of the voxel cell holding each point, as Qwen-3D voxelizes.

    ``backproject.voxelization`` puts a point in cell ``round(xyz / voxel_size)``; the key
    packs the three cell indices into one int64. ``VoxelPointEncoder.cell_keys`` is the
    torch twin.

    Parameters
    ----------
    xyz : numpy.ndarray
        ``(N, 3)``.
    voxel_size : float

    Returns
    -------
    numpy.ndarray
        int64 ``(N,)``.
    """
    c = np.round(xyz.astype(np.float32) / np.float32(voxel_size)).astype(np.int64) + _KEY_OFFSET
    return (c[:, 0] * _KEY_RANGE + c[:, 1]) * _KEY_RANGE + c[:, 2]


def points_in_cells(xyz, rgb, cells, voxel_size, per_cell, rng):
    """At most ``per_cell`` random points of each occupied voxel cell.

    Parameters
    ----------
    xyz : numpy.ndarray
        float32 ``(N, 3)``.
    rgb : numpy.ndarray
        uint8 ``(N, 3)``.
    cells : numpy.ndarray
        int64 keys of the occupied cells.
    voxel_size : float
    per_cell : int
    rng : numpy.random.Generator

    Returns
    -------
    tuple of numpy.ndarray
        The kept ``xyz`` and ``rgb``.
    """
    lo = (np.round(np.stack([(cells // _KEY_RANGE ** 2), (cells // _KEY_RANGE) % _KEY_RANGE,
                             cells % _KEY_RANGE], 1) - _KEY_OFFSET) - 1) * voxel_size
    hi = lo.max(0) + 2 * voxel_size
    lo = lo.min(0)
    box = np.flatnonzero(((xyz >= lo) & (xyz <= hi)).all(1))  # cheap pre-filter
    keys = voxel_cell_keys(xyz[box], voxel_size)
    hit = np.isin(keys, cells)
    idx, keys = box[hit], keys[hit]
    perm = rng.permutation(len(idx))
    idx, keys = idx[perm], keys[perm]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    rank = np.arange(len(keys)) - np.repeat(starts, np.diff(np.r_[starts, len(keys)]))
    keep = idx[order[rank < per_cell]]
    return xyz[keep], rgb[keep]


def map_voxels(xyz, rgb, voxel_size, max_tokens, per_voxel, rng):
    """Voxelize the map point cloud into tokens for ``VoxelPointEncoder.map_tokens``.

    Parameters
    ----------
    xyz : numpy.ndarray
        float32 ``(N, 3)`` metres.
    rgb : numpy.ndarray
        uint8 ``(N, 3)``.
    voxel_size : float
        Cells are ``round(xyz / voxel_size)``.
    max_tokens : int
        Random subset of the voxels beyond this many.
    per_voxel : int
        Random subset of each voxel's points.
    rng : numpy.random.Generator

    Returns
    -------
    dict
        ``map_voxel_xyz`` float32 ``(M, 3)`` (mean of all the voxel's points),
        ``map_voxel_count`` float32 ``(M,)`` (its points before subsampling),
        ``map_points_xyz`` float32 ``(P, 3)``, ``map_points_rgb`` uint8 ``(P, 3)``,
        ``map_points_voxel`` int64 ``(P,)`` and ``map_voxel_size``.
    """
    keys = voxel_cell_keys(xyz, voxel_size)
    uniq, inv, count = np.unique(keys, return_inverse=True, return_counts=True)
    m = len(uniq)
    centre = np.stack([np.bincount(inv, weights=xyz[:, j], minlength=m) for j in range(3)], 1) / count[:, None]
    keep_vox = np.arange(m)
    if m > max_tokens:
        keep_vox = np.sort(rng.choice(m, max_tokens, replace=False))
    new_id = np.full(m, -1, np.int64)
    new_id[keep_vox] = np.arange(len(keep_vox))
    pts = np.flatnonzero(new_id[inv] >= 0)
    pts = pts[rng.permutation(len(pts))]
    vid = new_id[inv[pts]]
    order = np.argsort(vid, kind="stable")
    pts, vid = pts[order], vid[order]
    starts = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1]])
    rank = np.arange(len(vid)) - np.repeat(starts, np.diff(np.r_[starts, len(vid)]))
    sel = rank < per_voxel
    pts, vid = pts[sel], vid[sel]
    return {
        "map_voxel_xyz": torch.from_numpy(centre[keep_vox].astype(np.float32)),
        "map_voxel_count": torch.from_numpy(count[keep_vox].astype(np.float32)),
        "map_points_xyz": torch.from_numpy(np.ascontiguousarray(xyz[pts], dtype=np.float32)),
        "map_points_rgb": torch.from_numpy(np.ascontiguousarray(rgb[pts], dtype=np.uint8)),
        "map_points_voxel": torch.from_numpy(vid.astype(np.int64)),
        "map_voxel_size": float(voxel_size),
    }


def action_loss_weights(changes, alpha, max_weight):
    """LM loss weight of each action for ``VLMCD.ACTION_LOSS_ALPHA``.

    ``w_a ~ p_a ** -alpha``, normalized so ``sum_a p_a w_a = 1`` (the mean token weight of the
    describe entries stays 1), then clipped to ``max_weight``.

    Parameters
    ----------
    changes : iterable of dict
        Index change records of the training examples (``action`` in ``ACTIONS``).
    alpha : float
    max_weight : float

    Returns
    -------
    weights : dict
        Action -> weight; an action absent from ``changes`` gets 1.
    freqs : dict
        Action -> share ``p_a`` of the changes.
    """
    n = {a: 0 for a in ACTIONS}
    for c in changes:
        n[c["action"]] += 1
    total = sum(n.values())
    if total == 0:
        raise ValueError("VLMCD.ACTION_LOSS_ALPHA needs training examples with changes")
    freqs = {a: n[a] / total for a in ACTIONS}
    raw = {a: freqs[a] ** -alpha for a in ACTIONS if freqs[a] > 0}
    z = sum(freqs[a] * w for a, w in raw.items())
    return {a: min(raw[a] / z, max_weight) if a in raw else 1.0 for a in ACTIONS}, freqs


def describe_entry_spans(text):
    """Character span and action of every entry of a ``json`` ``describe`` answer.

    Each top-level ``{...}`` of the array is decoded on its own (its nested objects, the
    boxes and ``final_pose``, stay inside it); an object that does not decode or has no
    known ``action`` is not an entry.

    Parameters
    ----------
    text : str

    Returns
    -------
    list of (int, int, str)
        ``(start, end, action)``: ``text[start:end]`` is the entry, ``action`` in ``ACTIONS``.
    """
    out, dec = [], json.JSONDecoder()
    i = text.find("{")
    while i >= 0:
        try:
            obj, j = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        action = PRESENT.get(str(obj.get("action", ""))) if isinstance(obj, dict) else None
        if action is not None:
            out.append((i, j, action))
        i = text.find("{", j)
    return out


def answer_token_weights(tokenizer, text, weights):
    """Per-token LM loss weight of an answer, aligned with its tokens.

    A token overlapping a ``json`` ``describe`` entry gets that entry's action weight (the
    first entry it overlaps, for a token such as ``},{`` spanning two); every other token,
    and every token of an answer without entries (``count``, ``text`` format), gets 1.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizerFast
        The Qwen tokenizer the model tokenizes the chat prompt with. The answer follows
        ``<|im_start|>assistant\\n`` and precedes ``<|im_end|>``, both token boundaries, so
        its tokens in the prompt are its tokens alone.
    text : str
        The answer.
    weights : dict
        Action -> weight (``action_loss_weights``).

    Returns
    -------
    list of float
        One weight per token of ``text``.
    """
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    spans = describe_entry_spans(text) if text.lstrip().startswith("[") else []
    out, j = [1.0] * len(offsets), 0
    for t, (s, e) in enumerate(offsets):
        while j < len(spans) and spans[j][1] <= s:
            j += 1
        if j < len(spans) and spans[j][0] < e:
            out[t] = float(weights[spans[j][2]])
    return out


def check_flags(cfg):
    """Reject pathway flag combinations that no run supports.

    The launchers in ``train_utils/`` pin one combination each (``README.md``, "Reproducing and
    validating runs"): RGB-D runs use ``AFTER_FRAMES 0``, ``MAP_SOURCE frames`` and no voxel point
    encoder; ``qwen3d_points_dist`` uses ``AFTER_FRAMES 1``, ``MAP_SOURCE points`` and the encoder.

    Parameters
    ----------
    cfg : detectron2.config.CfgNode

    Raises
    ------
    ValueError
        On an unknown ``MAP_SOURCE`` / ``PATH_MODE`` or an unsupported combination.
    """
    vc = cfg.VLMCD
    single_view = int(vc.AFTER_FRAMES) > 0
    if vc.MAP_SOURCE not in ("frames", "points"):
        raise ValueError(f"unknown VLMCD.MAP_SOURCE {vc.MAP_SOURCE!r}; expected frames or points")
    if vc.MAP_SOURCE == "points" and not (single_view and cfg.VOXEL_POINT_ENCODER.ENABLED):
        raise ValueError("VLMCD.MAP_SOURCE points needs VLMCD.AFTER_FRAMES > 0 and VOXEL_POINT_ENCODER.ENABLED")
    if vc.PATH_MODE not in ("same", "cross", "mixed"):
        raise ValueError(f"unknown VLMCD.PATH_MODE {vc.PATH_MODE!r}; expected same, cross or mixed")
    if vc.PATH_MODE == "mixed":
        if not 0.0 <= float(vc.CROSS_PROB) <= 1.0:
            raise ValueError(f"VLMCD.CROSS_PROB {vc.CROSS_PROB!r} must be in [0, 1]")
        if vc.EVAL_PATH_MODE not in ("same", "cross"):
            raise ValueError(f"unknown VLMCD.EVAL_PATH_MODE {vc.EVAL_PATH_MODE!r}; expected same or cross")
    # PATH_MODE mixed resolves per example to cross (training, CROSS_PROB) or EVAL_PATH_MODE.
    may_cross = vc.PATH_MODE == "cross" or (
        vc.PATH_MODE == "mixed" and (float(vc.CROSS_PROB) > 0.0 or vc.EVAL_PATH_MODE == "cross"))
    if may_cross and single_view:
        raise ValueError(f"VLMCD.PATH_MODE {vc.PATH_MODE} needs VLMCD.AFTER_FRAMES 0 (the map -> view "
                         "visibility assumes one camera path)")
    if vc.INPUT_MODE == "2d" and (single_view or cfg.VOXEL_POINT_ENCODER.ENABLED):
        raise ValueError("VLMCD.INPUT_MODE 2d uses plain RGB frames: set VLMCD.AFTER_FRAMES 0, "
                         "VLMCD.MAP_SOURCE frames and VOXEL_POINT_ENCODER.ENABLED False")
    if single_view and vc.STATE_ENCODING != "time":
        raise ValueError("VLMCD.AFTER_FRAMES > 0 needs VLMCD.STATE_ENCODING time")
    if single_view and (vc.ANSWER_POSE != "none" or vc.ANSWER_BBOX):
        raise ValueError("VLMCD.AFTER_FRAMES > 0 with ANSWER_POSE / ANSWER_BBOX is untested; "
                         "use ANSWER_POSE none and ANSWER_BBOX False (or relax check_flags)")


class _HubHTTPError(OSError):
    """HTTP error from the Hub resolver or the CDN, with the server's retry delay (seconds or None)."""

    def __init__(self, status, retry_after, what):
        super().__init__(f"HTTP {status} from {what}")
        self.status = status
        self.retry_after = retry_after


def _retry_after(headers):
    """Seconds the server asks to wait: ``Retry-After`` (delta or HTTP date), else the reset
    time ``t=`` of the Hub's ``RateLimit`` header; None when neither is given."""
    value = headers.get("Retry-After")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError):
                pass
    for part in (headers.get("RateLimit") or "").split(";"):
        key, _, num = part.strip().partition("=")
        if key == "t" and num.isdigit():
            return float(num)
    return None


# Node-local sharing of resolver results (_SharedHubState): a signed URL counts as expired this
# many seconds before its stated expiry; URLs naming no expiry are assumed to live _URL_LIFE s;
# HTTP 429 without a retry delay blocks every resolve on the node for _BLOCK_DEFAULT s.
_URL_MARGIN = 300
_URL_LIFE = 1800
_BLOCK_DEFAULT = 60


def _url_expiry(url, resolved_at):
    """Unix time a signed CDN URL stops working (``resolved_at + _URL_LIFE`` when it names none)."""
    q = parse_qs(urlsplit(url).query)
    try:
        if "Expires" in q:  # CloudFront canned policy
            return float(q["Expires"][0])
        if "X-Amz-Date" in q and "X-Amz-Expires" in q:  # S3-style presigned
            start = datetime.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            return start.timestamp() + float(q["X-Amz-Expires"][0])
        if "Policy" in q:  # CloudFront custom policy: URL-safe base64 JSON next to the Signature
            policy = json.loads(base64.b64decode(q["Policy"][0].translate(str.maketrans("-_~", "+=/"))))
            return float(policy["Statement"][0]["Condition"]["DateLessThan"]["AWS:EpochTime"])
    except (ValueError, KeyError, IndexError, TypeError):
        pass
    return resolved_at + _URL_LIFE


def _row_group_paths(metadata):
    """Camera path (``before`` / ``after``) of every row group, from the ``path`` statistics.

    None for row groups holding both paths or lacking statistics, and for every row group of a
    shard without a ``path`` column.
    """
    col = next((j for j in range(metadata.num_columns) if metadata.schema.column(j).path == "path"), None)
    out = {}
    for i in range(metadata.num_row_groups):
        st = metadata.row_group(i).column(col).statistics if col is not None else None
        p = None
        if st is not None and st.has_min_max and st.min == st.max:
            p = st.min.decode() if isinstance(st.min, bytes) else st.min
        out[i] = p if p in STATES else None
    return out


class _SharedHubState:
    """Resolver state shared by every process of this user on the node, for one revision.

    ``/tmp/vlmcd_signed_urls_<user>_<revision>.json`` (mode 0600, atomically replaced, guarded
    by ``flock`` on ``<file>.lock``) holds ``{"urls": {hub path: [signed url, size, expiry]},
    "blocked_until": unix time}``, so all dataloader workers of all ranks and runs on a node
    resolve each shard once per URL lifetime, and an HTTP 429 pauses every resolve on the node.
    It never holds the Hub token. Without a usable lock or file (owned by another user, ...)
    the process keeps its state to itself.
    """

    def __init__(self, revision):
        user = "".join(c if c.isalnum() else "_" for c in os.environ.get("USER") or str(os.getuid()))
        rev = "".join(c if c.isalnum() else "_" for c in revision)
        self.path = f"/tmp/vlmcd_signed_urls_{user}_{rev}.json"
        self._private = {"urls": {}, "blocked_until": 0.0}  # fallback when the file is unusable

    @contextmanager
    def locked(self):
        """Hold the node-wide lock; yields the state dict (``save`` it to publish changes)."""
        try:
            fd = os.open(self.path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            yield self._private
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield self._load()
        finally:
            os.close(fd)  # releases the lock

    def _load(self):
        state = None
        try:
            with open(self.path) as f:
                if os.fstat(f.fileno()).st_uid == os.getuid():
                    state = json.load(f)
        except (OSError, ValueError):
            pass
        if not isinstance(state, dict) or not isinstance(state.get("urls"), dict):
            state = {"urls": {}, "blocked_until": 0.0}
        state.setdefault("blocked_until", 0.0)
        return state

    def save(self, state):
        """Write ``state`` (caller holds the lock); entries past their expiry are dropped."""
        now = time.time()
        state["urls"] = {k: v for k, v in state["urls"].items() if v[2] - _URL_MARGIN > now}
        self._private = state
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(state, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


class _CdnFile(io.RawIOBase):
    """Seekable read-only view of one Hub shard; every ``read`` is one range GET.

    ``pq.ParquetFile(..., pre_buffer=True)`` coalesces the column chunks it needs into a few
    large reads, so no block cache sits in between.
    """

    def __init__(self, reader, path):
        super().__init__()
        self._reader, self._path = reader, path
        self._size = reader.url(path)[1]
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def read(self, size=-1):
        end = self._size if size is None or size < 0 else min(self._size, self._pos + size)
        if end <= self._pos:
            return b""
        data = self._reader.read_range(self._path, self._pos, end)
        self._pos = end
        return data

    def readall(self):
        return self.read()

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


class _HubShardReader:
    """Per-process reader of revision-pinned Hub shards through their signed CDN URLs.

    The Hub allows an account 5000 ``/resolve/`` requests per 5 minutes, shared by every run.
    A shard is resolved (one HEAD on ``/resolve/<pinned revision>/<file>``) only when neither
    this process nor the node-local ``_SharedHubState`` holds a URL valid for another
    ``_URL_MARGIN`` s; the resolve runs under the node-wide lock (one resolve per shard per
    node), after a per-process token bucket of ``resolves_per_min`` (one request of burst),
    and never while an HTTP 429 back-off is in force on the node. Its footer is read once per
    process; the footer and column-chunk ranges are then plain range GETs on the signed CDN
    URL, which do not count against the limit. A URL refused with HTTP 403 is replaced once.
    As in ``local_hub.open_remote_shard``, the Hub token only goes to the Hub host itself
    (files it serves directly), never to the CDN.

    Parameters
    ----------
    open_shards : int
        Open ``ParquetFile`` readers kept (LRU). Resolved URLs and footers are kept for every
        shard visited.
    resolves_per_min : float
        Resolver requests per minute for this process (<= 0: no limit).
    """

    def __init__(self, open_shards, resolves_per_min):
        import requests

        self.pid = os.getpid()
        self.open_shards = max(1, int(open_shards))
        self.resolves_per_min = float(resolves_per_min)
        self._session = requests.Session()
        self._token = None
        self._shared = {}             # revision -> _SharedHubState
        self._urls = {}               # hub path -> (signed url, size, headers, expiry)
        self._footers = {}            # hub path -> (FileMetaData, row group -> camera path)
        self._files = OrderedDict()   # hub path -> (_CdnFile, ParquetFile), LRU
        self._bucket = 1.0
        self._refill = time.monotonic()
        self.last_error = None        # _HubHTTPError of the failing request (pyarrow may wrap it)
        self.resolves = self.shared_hits = self.ranges = self.bytes = self.examples = 0
        self._window = (time.monotonic(), 0, 0, 0)

    def __reduce__(self):
        # Spawned dataloader workers get a fresh reader: sessions and open files do not pickle.
        return _HubShardReader, (self.open_shards, self.resolves_per_min)

    def _fail(self, status, headers, what):
        self.last_error = _HubHTTPError(status, _retry_after(headers), what)
        return self.last_error

    def _token_wait(self):
        """Seconds until the resolver token bucket (capacity 1) has a token (0: take it now)."""
        if self.resolves_per_min <= 0:
            return 0.0
        rate = self.resolves_per_min / 60
        now = time.monotonic()
        self._bucket = min(1.0, self._bucket + (now - self._refill) * rate)
        self._refill = now
        return 0.0 if self._bucket >= 1 else (1 - self._bucket) / rate

    @staticmethod
    def _split(path):
        """``(repo, revision, filename)`` of ``datasets/<repo>@<revision>/<file>``."""
        if "@" not in path.split("/data/", 1)[0]:
            raise ValueError(f"vlmcd: {path} is not pinned to a revision")
        repo, suffix = path.removeprefix("datasets/").split("@", 1)
        revision, filename = suffix.split("/", 1)
        return repo, unquote(revision), filename

    def _state(self, revision):
        if revision not in self._shared:
            self._shared[revision] = _SharedHubState(revision)
        return self._shared[revision]

    def block(self, path, seconds):
        """Pause every resolve on the node for ``seconds`` (after HTTP 429)."""
        shared = self._state(self._split(path)[1])
        with shared.locked() as state:
            state["blocked_until"] = max(state["blocked_until"], time.time() + seconds)
            shared.save(state)

    def resolve(self, path, stale=None):
        """Signed URL entry of a shard: the node's shared one, else one resolver request.

        ``stale``: a URL the CDN just refused (HTTP 403); it is not reused.
        """
        import requests
        from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url
        from huggingface_hub.utils import build_hf_headers

        repo, revision, filename = self._split(path)
        url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        shared = self._state(revision)
        while True:
            with shared.locked() as state:
                entry = state["urls"].get(path)
                if entry and entry[0] != stale and entry[2] - _URL_MARGIN > time.time():
                    self.shared_hits += 1
                    break
                wait = max(state["blocked_until"] - time.time(), self._token_wait())
                if wait <= 0:
                    if self._token is None:
                        self._token = get_token() or ""
                    if self.resolves_per_min > 0:
                        self._bucket -= 1
                    self.resolves += 1
                    try:
                        meta = get_hf_file_metadata(url, token=self._token or None)
                    except requests.HTTPError as e:
                        if e.response is None:
                            raise
                        err = self._fail(e.response.status_code, e.response.headers, "the Hub resolver")
                        if err.status == 429:
                            state["blocked_until"] = max(state["blocked_until"],
                                                         time.time() + (err.retry_after or _BLOCK_DEFAULT))
                            shared.save(state)
                        raise err from e
                    if meta.size is None:
                        raise OSError(f"vlmcd: the Hub gave no size for {path}")
                    entry = [meta.location, meta.size, _url_expiry(meta.location, time.time())]
                    state["urls"][path] = entry
                    shared.save(state)
                    break
            # Sleep outside the lock: another process may publish the URL meanwhile.
            time.sleep(min(wait, 30.0))
        location, size, expiry = entry
        headers = (build_hf_headers(token=self._token or None)
                   if urlsplit(location).netloc == urlsplit(url).netloc else {})
        self._urls[path] = (location, size, headers, expiry)
        return self._urls[path]

    def url(self, path):
        """``(signed url, size, headers, expiry)`` of a shard, resolving it when unknown or expiring."""
        entry = self._urls.get(path)
        if entry is None or entry[3] - _URL_MARGIN <= time.time():
            entry = self.resolve(path)
        return entry

    def read_range(self, path, start, end):
        """Bytes ``[start, end)`` of a shard: one range GET on its signed URL."""
        refreshed = False
        while True:
            url, size, headers, _ = self.url(path)
            self.ranges += 1
            with self._session.get(url, stream=True, timeout=(10, 120), headers={
                    **headers, "Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}) as r:
                if r.status_code == 403 and not refreshed:  # the signed URL expired
                    refreshed = True
                    self.resolve(path, stale=url)
                    continue
                if not (r.status_code == 206 or (r.status_code == 200 and start == 0 and end == size)):
                    err = self._fail(r.status_code, r.headers, "the CDN")
                    if err.status == 429:
                        self.block(path, err.retry_after or _BLOCK_DEFAULT)
                    raise err
                data = r.content
            if len(data) != end - start:
                raise OSError(f"vlmcd: short read of {path} ({len(data)} of {end - start} bytes)")
            self.bytes += len(data)
            return data

    def open(self, path):
        """``(ParquetFile, row group -> camera path)`` of a shard; its footer is read once."""
        if path in self._files:
            self._files.move_to_end(path)
            return self._files[path][1], self._footers[path][1]
        if len(self._files) >= self.open_shards:
            _, (old, _) = self._files.popitem(last=False)
            old.close()
        f = _CdnFile(self, path)
        try:
            footer = self._footers.get(path)
            if footer is None:
                pf = pq.ParquetFile(f, pre_buffer=True)
                footer = self._footers[path] = (pf.metadata, _row_group_paths(pf.metadata))
            else:
                pf = pq.ParquetFile(f, metadata=footer[0], pre_buffer=True)
        except Exception:
            f.close()
            raise
        self._files[path] = (f, pf)
        return pf, footer[1]

    def reset(self):
        """Fresh HTTP session after a failed read; resolved URLs and footers stay cached."""
        import requests

        self._session.close()
        self._session = requests.Session()
        self.last_error = None

    def count_example(self):
        """Count one streamed example; every 1000th logs this process's Hub request rate."""
        self.examples += 1
        if self.examples % 1000:
            return
        now = time.monotonic()
        t, resolves, ranges, nbytes = self._window
        minutes = max(now - t, 1e-6) / 60
        # WARNING level: this module's logger has no handler of its own (spawned dataloader
        # workers have none at all), and Python's last-resort handler drops INFO.
        logger.warning(
            f"vlmcd hub reads (pid {self.pid}): {self.examples} examples, {self.resolves} resolver "
            f"requests ({self.shared_hits} URLs taken from the node cache), {self.ranges} CDN range "
            f"requests, {self.bytes / 2**30:.2f} GiB; last 1000 "
            f"examples in {minutes:.1f} min: {(self.resolves - resolves) / minutes:.1f} resolves/min, "
            f"{(self.ranges - ranges) / minutes:.1f} range requests/min, "
            f"{(self.bytes - nbytes) / 2**20 / (minutes * 60):.1f} MiB/s")
        self._window = (now, self.resolves, self.ranges, self.bytes)


class VlmCdDatasetMapper:
    """Map ``vlmcd_<task>_<split>`` dataset dicts to Qwen-3D samples.

    Parameters
    ----------
    cfg : detectron2.config.CfgNode
        Uses ``cfg.VLMCD.*``, ``cfg.QWEN_MODEL``, ``cfg.INPUT.*`` and the multiview xyz
        settings.
    is_train : bool
    dataset_name : str
        ``vlmcd_<task>_<split>``.
    dataset_dicts : list of dict, optional
        The training dataset dicts this mapper serves; required in training with
        ``VLMCD.ACTION_LOSS_ALPHA`` > 0 (the action frequencies are counted over them).
    """

    def __init__(self, cfg, is_train, dataset_name, dataset_dicts=None):
        self.cfg = cfg
        self.is_train = is_train
        self.dataset_name = dataset_name
        self.task = dataset_task(dataset_name)
        self.vc = cfg.VLMCD
        self.index = load_index()
        self.examples = self.index["examples"]
        self._hub_reader = None
        check_flags(cfg)
        # Pathway switches (see check_flags): one view vs the map (qwen3d_points_dist), and a map
        # from the raw before point cloud instead of RGB-D frames.
        self.single_view = int(self.vc.AFTER_FRAMES) > 0
        self.points_map = self.vc.MAP_SOURCE == "points"
        # MODEL.SE3_HEAD: give each index move its exact transform (se3_targets.json sidecar).
        self.se3_head = bool(cfg.MODEL.SE3_HEAD.ENABLED)
        if self.se3_head:
            n = attach_se3_targets(self.index, load_se3_targets(cfg.MODEL.SE3_HEAD.TARGETS_FILE or None))
            logger.info(f"vlmcd: SE(3) head targets for {n} moves")

        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(
            cfg.QWEN_MODEL, min_pixels=cfg.INPUT.MIN_PIXEL, max_pixels=cfg.INPUT.MAX_PIXEL,
        )
        self._qwen_image_processor = processor.image_processor

        # VLMCD.ACTION_LOSS_ALPHA: per-token answer loss weights, training only. The action
        # frequencies come from the training examples this mapper serves (dataset_dicts).
        self._tokenizer = None
        self.action_weights = None
        if is_train and float(self.vc.ACTION_LOSS_ALPHA) > 0:
            if dataset_dicts is None:
                raise ValueError("VLMCD.ACTION_LOSS_ALPHA needs the training dataset dicts")
            self._tokenizer = processor.tokenizer
            self.action_weights, freqs = action_loss_weights(
                (c for d in dataset_dicts for c in self.examples[d["example_id"]]["changes"]),
                float(self.vc.ACTION_LOSS_ALPHA), float(self.vc.ACTION_LOSS_MAX))
            logging.getLogger("detectron2").info(  # this module's own INFO lines have no handler
                f"vlmcd {dataset_name}: ACTION_LOSS_ALPHA={self.vc.ACTION_LOSS_ALPHA} "
                f"ACTION_LOSS_MAX={self.vc.ACTION_LOSS_MAX}: "
                + ", ".join(f"p_{a}={freqs[a]:.4f}" for a in ("move", "remove", "add"))
                + "; " + ", ".join(f"w_{a}={self.action_weights[a]:.3f}" for a in ("move", "remove", "add")))
            if self.task == "describe" and self.vc.ANSWER_FORMAT != "json":
                logger.warning("vlmcd: ACTION_LOSS_ALPHA weights json describe entries only; "
                               f"ANSWER_FORMAT {self.vc.ANSWER_FORMAT} answers keep weight 1")

    # ------------------------------------------------------------------ reading
    def _hub(self):
        """This process's ``_HubShardReader`` (each dataloader worker builds its own)."""
        if self._hub_reader is None or self._hub_reader.pid != os.getpid():
            self._hub_reader = _HubShardReader(self.vc.HUB_OPEN_SHARDS, self.vc.HUB_RESOLVES_PER_MIN)
        return self._hub_reader

    @contextmanager
    def _local_parquet_file(self, loc, example_id, kind):
        """A ``VLMCD.LOCAL_DIR`` payload: the example's selected-example file, else its full shard."""
        key = hashlib.sha256(f"{loc['path']}\n{example_id}".encode()).hexdigest()
        sparse = os.path.join(self.vc.LOCAL_DIR, "examples", f"{kind}-{key}.parquet")
        selected = os.path.isfile(sparse)
        path = (sparse if selected else
                os.path.join(self.vc.LOCAL_DIR, "data", loc["path"].split("/data/", 1)[1]))
        with pq.ParquetFile(path, pre_buffer=True) as pf:
            yield pf, selected

    def _retry_wait(self, e, attempt):
        """Seconds before the next read attempt: exponential back-off with jitter; on HTTP 429
        / 5xx at least the server's ``Retry-After``."""
        err = e if isinstance(e, _HubHTTPError) else getattr(self._hub_reader, "last_error", None)
        base = 2 ** attempt
        if err is not None and (err.status == 429 or err.status >= 500):
            return max(base, err.retry_after or 0) + random.uniform(0, base)
        return base + random.random()

    @staticmethod
    def _read_groups(pf, plan, meta, hub_id):
        """The rows of ``hub_id`` in ``(row groups, image columns)`` parts of one shard.

        Every part reads ``meta`` plus its image columns; the columns of other parts come back
        null in it (``load_frames`` never reads them for those rows).
        """
        schema = pf.schema_arrow
        columns = list(dict.fromkeys(meta + [c for _, image in plan for c in image]))
        parts = []
        for groups, image in plan:
            if not groups:
                continue
            t = pf.read_row_groups(groups, columns=meta + image)
            t = t.filter(t["example_id"].to_numpy(zero_copy_only=False) == hub_id)
            parts.append(pa.table({c: t[c] if c in t.column_names else pa.nulls(t.num_rows, schema.field(c).type)
                                   for c in columns}))
        return pa.concat_tables(parts) if parts else schema.empty_table().select(columns)

    def _stream_frames(self, loc, hub_id, path_mode, states, depth):
        """The frame rows ``read_example_frames`` streams: see its docstring."""
        pf, rg_path = self._hub().open(loc["path"])
        names = pf.schema_arrow.names
        meta = ([c for c in FRAME_COLUMNS if not c.startswith(("rgb_", "depth_"))]
                + [c for c in OPTIONAL_FRAME_COLUMNS if c in names])

        def image(sts):
            return [f"{k}_{s}" for k in (("rgb", "depth") if depth else ("rgb",)) for s in sts]

        groups = {p: sorted(g for g in loc["row_groups"] if rg_path.get(g) == p) for p in (*STATES, None)}
        same = [(sorted(groups["before"] + groups[None]), image(states))]
        if path_mode != "cross" or "path" not in names or not (groups["after"] or groups[None]):
            return self._read_groups(pf, same, meta, hub_id)
        # cross: before-path rows serve the before state, after-path rows the after state;
        # row groups holding both paths (or no statistics) get every image column.
        table = self._read_groups(pf, [(groups["before"], image([s for s in states if s == "before"])),
                                       (groups["after"], image([s for s in states if s == "after"])),
                                       (groups[None], image(states))], meta, hub_id)
        if "after" in table["path"].to_pylist():
            return table
        # A single-path example (the mixed row groups held other examples' after rows):
        # load_frames takes both states from the before path.
        return self._read_groups(pf, same, meta, hub_id)

    def read_example_frames(self, example_id, rec, path_mode, states=STATES, depth=True):
        """Read the frames of one example from the Hub (or ``VLMCD.LOCAL_DIR``).

        Streaming reads only what ``load_frames`` uses: the row groups of the camera path(s) of
        ``path_mode`` (same: the before path; cross: the before path's rows with the before
        state's images and the after path's rows with the after state's images) and the image
        columns of ``states``. Image columns a row does not need come back null; columns no row
        needs are left out. ``VLMCD.LOCAL_DIR`` reads every frame column, as it always did.

        Parameters
        ----------
        example_id : str
        rec : dict
            The example's index record (``frames.path``, ``frames.row_groups``).
        path_mode : str
            ``same`` or ``cross``, from ``resolve_path_mode``.
        states : sequence of str
            States whose frames are decoded (``load_frames``: those with frame ids).
        depth : bool
            Stream the depth columns (False: the 2D input, which never decodes depth).

        Returns
        -------
        pyarrow.Table
            The example's rows of ``FRAME_COLUMNS`` (and ``path`` when the shard has it),
            sorted by ``frame_index``.
        """
        loc = rec["frames"]
        hub_id = rec.get("hub_example_id", example_id)
        last = None
        for attempt in range(self.vc.RETRIES):
            try:
                if self.vc.LOCAL_DIR:
                    with self._local_parquet_file(loc, hub_id, "frames") as (pf, selected):
                        columns = FRAME_COLUMNS + [c for c in OPTIONAL_FRAME_COLUMNS if c in pf.schema_arrow.names]
                        table = (pf.read(columns=columns) if selected else
                                 pf.read_row_groups(loc["row_groups"], columns=columns))
                else:
                    table = self._stream_frames(loc, hub_id, path_mode, states, depth)
                ids = table["example_id"].to_numpy(zero_copy_only=False)
                # Merged indexes (data/vlm_cd_bal) prefix ids that collide across repos;
                # the shard rows keep the repo's own id in ``hub_example_id``.
                table = table.filter(ids == hub_id)
                if table.num_rows == 0:
                    raise KeyError(f"{example_id} not in {loc}")
                if not self.vc.LOCAL_DIR:
                    self._hub().count_example()
                return table.sort_by("frame_index")
            except KeyError:
                raise
            except Exception as e:  # network errors, HTTP 429 / 5xx, truncated reads
                last = e
                if attempt + 1 == self.vc.RETRIES:
                    break
                wait = self._retry_wait(e, attempt)
                logger.warning(f"vlmcd: reading {example_id} failed ({e!r}); retry in {wait:.1f} s")
                if self._hub_reader is not None:
                    self._hub_reader.reset()
                time.sleep(wait)
        raise RuntimeError(f"vlmcd: could not read frames of {example_id}") from last

    def load_frames(self, example_id, rec, before_ids, after_ids, path_mode):
        """Decode the chosen frames, from the eval cache when possible.

        Parameters
        ----------
        example_id : str
        rec : dict
            Index record.
        before_ids, after_ids : list of int
        path_mode : str
            ``same`` or ``cross``, from ``resolve_path_mode``.

        Returns
        -------
        dict
            ``rgb_<state>`` uint8 ``(V, H, W, 3)``, ``depth_<state>`` uint16 ``(V, H, W)``
            in mm, ``c2w_<state>`` float32 ``(V, 4, 4)``, ``visibility`` (frame index
            to ``change_visibility`` on the before state's path), ``visibility_after`` (the
            same on the after state's path), and ``cross_path`` (bool array: the after state
            comes from the after camera path: ``path_mode`` cross on two-path data).
        """
        cache = None
        if self.vc.CACHE_DIR and not self.is_train:
            key = hashlib.md5(
                f"{rec['frames']['path']}|{rec.get('hub_example_id', example_id)}|"
                f"{before_ids}|{after_ids}|{path_mode}".encode()).hexdigest()[:10]
            cache = os.path.join(self.vc.CACHE_DIR, f"{example_id}_{key}.npz")
            if os.path.exists(cache):
                with np.load(cache, allow_pickle=True) as z:
                    out = {k: z[k] for k in z.files if not k.startswith("visibility")}
                    out["visibility"] = z["visibility"].item()
                    out["visibility_after"] = z["visibility_after"].item()
                return out

        # Depth is decoded for the 3D input and kept in the eval cache; the 2D input never uses it.
        depth = self.vc.INPUT_MODE != "2d" or cache is not None
        table = self.read_example_frames(example_id, rec, path_mode,
                                         [s for s, ids in zip(STATES, (before_ids, after_ids)) if ids], depth)
        fidx = table["frame_index"].to_pylist()
        # Two-path releases tag each row with its camera path; older ones have one path.
        paths = table["path"].to_pylist() if "path" in table.column_names else ["before"] * len(fidx)
        cross = path_mode == "cross" and "after" in paths
        if path_mode == "cross" and not cross:
            global _WARNED_SINGLE_PATH
            if not _WARNED_SINGLE_PATH:
                logger.warning(f"vlmcd: PATH_MODE cross, but {example_id} has one camera path; "
                               "single-path examples use the before path")
                _WARNED_SINGLE_PATH = True
        path_of = {"before": "before", "after": "after" if cross else "before"}
        row = {(p, f): r for r, (p, f) in enumerate(zip(paths, fidx))}
        h, w = table["height"][0].as_py(), table["width"][0].as_py()
        c2w = np.asarray(table["c2w"].to_pylist(), dtype=np.float32).reshape(-1, 4, 4)
        vis_col = table["change_visibility"].to_pylist()
        out = {"visibility": {f: vis_col[row["before", f]] for f in set(before_ids) | set(after_ids)},
               "cross_path": np.array(cross)}
        out["visibility_after"] = ({f: vis_col[row["after", f]] for f in set(before_ids) | set(after_ids)}
                                   if cross else out["visibility"])
        for state, ids in (("before", before_ids), ("after", after_ids)):
            rows = [row[path_of[state], i] for i in ids]
            if not rows:  # VLMCD.MAP_SOURCE points: no before frames
                out[f"rgb_{state}"] = np.zeros((0, h, w, 3), np.uint8)
                out[f"depth_{state}"] = np.zeros((0, h, w), np.uint16)
                out[f"c2w_{state}"] = np.zeros((0, 4, 4), np.float32)
                continue
            rgb_col = table[f"rgb_{state}"]
            out[f"rgb_{state}"] = np.stack([
                np.frombuffer(rgb_col[r].as_py(), np.uint8).reshape(h, w, 3) for r in rows])
            if f"depth_{state}" in table.column_names:  # streamed without depth for the 2D input
                depth_col = table[f"depth_{state}"]
                out[f"depth_{state}"] = np.stack([
                    np.frombuffer(depth_col[r].as_py(), np.uint16).reshape(h, w) for r in rows])
            out[f"c2w_{state}"] = c2w[rows]
        if cache:
            os.makedirs(self.vc.CACHE_DIR, exist_ok=True)
            tmp = cache + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, **{k: v for k, v in out.items() if not k.startswith("visibility")},
                     visibility=np.array(out["visibility"], dtype=object),
                     visibility_after=np.array(out["visibility_after"], dtype=object))
            os.replace(tmp, cache)
        return out

    def read_map_points(self, example_id, rec):
        """The dataset's point cloud of the before scan (the map), with colours.

        Parameters
        ----------
        example_id : str
        rec : dict
            Index record with ``points`` (``path``, ``row_group``).

        Returns
        -------
        tuple of numpy.ndarray
            float32 ``(N, 3)`` metres and uint8 ``(N, 3)``.
        """
        loc = rec.get("points")
        if loc is None:
            raise KeyError("index.json has no point cloud locations; rebuild it with "
                           "`python vlm_cd/prepare_vlm_cd.py` (VOXEL_POINT_ENCODER needs them)")
        cols = ["example_id", "pc_origin", "pc_scale", "static_xyz_q", "moved_before_xyz_q",
                "static_rgb", "moved_before_rgb"]
        hub_id = rec.get("hub_example_id", example_id)
        last = None
        for attempt in range(self.vc.RETRIES):
            try:
                if self.vc.LOCAL_DIR:
                    with self._local_parquet_file(loc, hub_id, "points") as (pf, selected):
                        t = (pf.read(columns=cols) if selected else
                             pf.read_row_group(loc["row_group"], columns=cols))
                else:
                    pf, _ = self._hub().open(loc["path"])
                    t = pf.read_row_group(loc["row_group"], columns=cols)
                break
            except Exception as e:
                last = e
                if attempt + 1 == self.vc.RETRIES:
                    continue
                wait = self._retry_wait(e, attempt)
                logger.warning(f"vlmcd: reading points of {example_id} failed ({e!r}); retry in {wait:.1f} s")
                if self._hub_reader is not None:
                    self._hub_reader.reset()
                time.sleep(wait)
        else:
            raise RuntimeError(f"vlmcd: could not read points of {example_id}") from last
        if t["example_id"][0].as_py() != rec.get("hub_example_id", example_id):
            raise KeyError(f"{example_id} is not in {loc}")
        origin = np.asarray(t["pc_origin"][0].as_py(), np.float32)
        scale = np.float32(t["pc_scale"][0].as_py())

        def flat(c, dtype):
            return t[c].combine_chunks().flatten().flatten().to_numpy(zero_copy_only=False).astype(dtype).reshape(-1, 3)

        xyz = np.vstack([flat("static_xyz_q", np.float32), flat("moved_before_xyz_q", np.float32)]) / scale + origin
        rgb = np.vstack([flat("static_rgb", np.uint8), flat("moved_before_rgb", np.uint8)])
        return xyz, rgb

    def voxel_points(self, map_points, multi_scale_xyz, original_xyz, depths, images, n_before, rng):
        """Raw points for ``VoxelPointEncoder``, in the coordinates Qwen-3D voxelizes.

        The before voxels get the dataset's before point cloud; the after voxels get the
        full-resolution back-projection of the after frames' depth, so both carry geometry
        finer than the image features. Only points in occupied voxel cells are kept, at most
        ``POINTS_PER_VOXEL`` per cell. The after points keep the ``AFTER_OFFSET`` shift of
        the after cameras, so they fall in the after scan's voxels.

        Parameters
        ----------
        map_points : callable
            Returns the map cloud ``(xyz, rgb)`` (``read_map_points``); called only when
            there are before views.
        multi_scale_xyz : list of torch.Tensor
            From ``get_multiview_xyz``; index 1 is the grid that Qwen-3D voxelizes.
        original_xyz : torch.Tensor
            ``(V, H, W, 3)`` full-resolution back-projection (after views shifted).
        depths : list of torch.Tensor
            ``(H, W)`` metres; 0 where invalid.
        images : list of torch.Tensor
            uint8 ``(3, H, W)``.
        n_before : int
            Views of the before scan (they come first).
        rng : numpy.random.Generator

        Returns
        -------
        dict
            ``voxel_points_xyz`` float32 ``(P, 3)`` and ``voxel_points_rgb`` uint8 ``(P, 3)``.
        """
        vs = float(self.cfg.INPUT.VOXEL_SIZE[::-1][1])
        k = int(self.cfg.VOXEL_POINT_ENCODER.POINTS_PER_VOXEL)
        grid = multi_scale_xyz[1].reshape(len(images), -1, 3).numpy()
        out_xyz, out_rgb = [], []
        # Before: the map cloud, in the before voxels' cells.
        if n_before:
            cells = np.unique(voxel_cell_keys(grid[:n_before].reshape(-1, 3), vs))
            xyz, rgb = points_in_cells(*map_points(), cells, vs, k, rng)
            out_xyz.append(xyz)
            out_rgb.append(rgb)
        # After: the after views' own depth, at full resolution.
        if len(images) > n_before:
            cells = np.unique(voxel_cell_keys(grid[n_before:].reshape(-1, 3), vs))
            full = original_xyz[n_before:].reshape(-1, 3).numpy()
            valid = torch.stack(depths[n_before:]).reshape(-1).numpy() > 0
            col = torch.stack(images[n_before:]).permute(0, 2, 3, 1).reshape(-1, 3).numpy()
            assert full.shape[0] == valid.shape[0] == col.shape[0], (full.shape, valid.shape, col.shape)
            xyz, rgb = points_in_cells(full[valid], col[valid], cells, vs, k, rng)
            out_xyz.append(xyz)
            out_rgb.append(rgb)
        return {"voxel_points_xyz": torch.from_numpy(np.ascontiguousarray(np.vstack(out_xyz), dtype=np.float32)),
                "voxel_points_rgb": torch.from_numpy(np.ascontiguousarray(np.vstack(out_rgb), dtype=np.uint8))}

    # ---------------------------------------------------------------- geometry
    def intrinsics(self, rec, scale):
        """4x4 intrinsics in Qwen-3D's convention, at the (possibly upsampled) size.

        The dataset uses pixel centres at ``u + 0.5``; ``backproject.unproject`` uses
        ``u``, so ``cx`` and ``cy`` move half a pixel.

        Parameters
        ----------
        rec : dict
            Index record with ``intrinsics`` (``fx``, ``fy``, ``cx``, ``cy``).
        scale : float
            Output size over native size.

        Returns
        -------
        numpy.ndarray
            float32 ``(4, 4)``.
        """
        k = rec["intrinsics"]
        out = np.eye(4, dtype=np.float32)
        out[0, 0] = k["fx"] * scale
        out[1, 1] = k["fy"] * scale
        out[0, 2] = k["cx"] * scale - 0.5
        out[1, 2] = k["cy"] * scale - 0.5
        return out

    def resize(self, rgb, depth, size):
        """Resize one frame: bilinear colour, nearest depth.

        Parameters
        ----------
        rgb : numpy.ndarray
            uint8 ``(H, W, 3)``.
        depth : numpy.ndarray
            float32 ``(H, W)`` in metres.
        size : int
            Output side in pixels (frames are square).

        Returns
        -------
        tuple of numpy.ndarray
        """
        if rgb.shape[0] == size and rgb.shape[1] == size:
            return rgb, depth
        rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR))
        depth = np.asarray(Image.fromarray(depth).resize((size, size), Image.NEAREST))
        return rgb, depth

    # -------------------------------------------------------------------- call
    # ------------------------------------------------------------------ pathways
    def select_frame_ids(self, rec, example_id, rng):
        """Before / after frame ids for one example, by pathway.

        ``AFTER_FRAMES 0`` and ``MAP_SOURCE frames`` (every RGB-D run: rgbd_dist, orient,
        finalpose) draw ``FRAMES_PER_STATE`` frames per state from ``rng`` exactly as before the
        point-cloud merge. ``AFTER_FRAMES > 0`` (points_dist) draws that many after views,
        seeded by the example id in evaluation; ``MAP_SOURCE points`` uses no before frames.

        Parameters
        ----------
        rec : dict
            The example's index record.
        example_id : str
        rng : random.Random

        Returns
        -------
        tuple of list of int
            ``(before_ids, after_ids)``.
        """
        n = rec["num_frames"]
        k = int(self.vc.FRAMES_PER_STATE)
        before_ids = [] if self.points_map else sample_frame_ids(n, k, self.is_train, rng)
        if self.single_view:
            # Evaluation: a fixed view per example (seeded by its id), varying across examples.
            view_rng = rng if self.is_train else random.Random(zlib.crc32(example_id.encode()))
            after_ids = sample_view_ids(rec["changes"], n, int(self.vc.AFTER_FRAMES), view_rng,
                                        float(self.vc.VIEW_CHANGE_PROB))
        elif self.vc.SAME_FRAMES:
            after_ids = before_ids
        else:
            after_ids = sample_frame_ids(n, k, self.is_train, rng)
        return before_ids, after_ids

    def resolve_path_mode(self, rng):
        """The camera-path mode of one example: ``same`` or ``cross``.

        ``VLMCD.PATH_MODE`` same / cross apply as they are. ``mixed`` draws cross with
        probability ``VLMCD.CROSS_PROB`` per training example (from the example's ``rng``) and is
        ``VLMCD.EVAL_PATH_MODE`` in evaluation. ``load_frames`` falls back to the before path on
        single-path examples either way.

        Parameters
        ----------
        rng : random.Random

        Returns
        -------
        str
        """
        mode = self.vc.PATH_MODE
        if mode != "mixed":
            return mode
        if not self.is_train:
            return self.vc.EVAL_PATH_MODE
        return "cross" if rng.random() < float(self.vc.CROSS_PROB) else "same"

    def select_changes(self, changes, visibility, before_ids, after_ids, visibility_after=None):
        """The changes the target lists, by pathway.

        Parameters
        ----------
        changes : list of dict
            The example's change records.
        visibility : dict
            ``load_frames``'s per-frame visibility on the before state's path.
        before_ids, after_ids : list of int
            From ``select_frame_ids``.
        visibility_after : dict, optional
            The same on the after state's path (resolved path mode cross); ``None``: one path.

        Returns
        -------
        list of dict
            ``visible_changes_from_view`` with ``AFTER_FRAMES > 0``; otherwise
            ``visible_changes`` with ``ONLY_VISIBLE_CHANGES``, else all changes.
        """
        if self.single_view:
            return visible_changes_from_view(changes, visibility,
                                             None if self.points_map else before_ids, after_ids,
                                             self.vc.MIN_VISIBLE_PIXELS)
        if self.vc.ONLY_VISIBLE_CHANGES:
            return visible_changes(changes, visibility, before_ids, after_ids,
                                   self.vc.MIN_VISIBLE_PIXELS, self.vc.MOVE_SEEN_BOTH,
                                   visibility_after=visibility_after)
        return changes

    def __call__(self, dataset_dict):
        """Build one sample.

        Parameters
        ----------
        dataset_dict : dict
            ``{"example_id", "task", "split", "image_id"}``.

        Returns
        -------
        dict or None
            The Qwen-3D sample. ``None`` in training when the frames could not be read,
            so detectron2's ``MapDataset`` retries with another example.
        """
        example_id = dataset_dict["example_id"]
        rec = self.examples[example_id]
        rng = random.Random() if self.is_train else random.Random(0)
        single_view, points_map = self.single_view, self.points_map
        before_ids, after_ids = self.select_frame_ids(rec, example_id, rng)
        path_mode = self.resolve_path_mode(rng)

        try:
            fr = self.load_frames(example_id, rec, before_ids, after_ids, path_mode)
        except Exception:
            if self.is_train:
                logger.exception(f"vlmcd: skipping {example_id}")
                return None
            raise

        # select_changes already applies ONLY_VISIBLE_CHANGES (or the map -> view filter);
        # cross_path is the example's resolved mode after the single-path fallback.
        cross = bool(fr["cross_path"])
        changes = self.select_changes(rec["changes"], fr["visibility"], before_ids, after_ids,
                                      fr["visibility_after"] if cross else None)
        mode_2d = self.vc.INPUT_MODE == "2d"

        prompt = question(self.task, self.vc.STATE_ENCODING, self.vc.ANSWER_FORMAT,
                          input_mode=self.vc.INPUT_MODE, n_frames=len(before_ids),
                          same_views=before_ids == after_ids and not cross,
                          order=self.vc.ANSWER_ORDER, volume=self.vc.ANSWER_VOLUME,
                          order_in_prompt=self.vc.ORDER_IN_PROMPT,
                          pose=self.vc.ANSWER_POSE, bbox=self.vc.ANSWER_BBOX,
                          single_view=single_view)
        target = answer(self.task, changes, self.vc.ANSWER_ORDER, self.vc.ANSWER_FORMAT,
                        self.vc.ANSWER_VOLUME, self.vc.ANSWER_POSE, self.vc.ANSWER_BBOX)

        native = fr["rgb_before"].shape[1]
        size = int(self.vc.IMAGE_SIZE) if self.vc.IMAGE_SIZE > 0 else native
        if mode_2d:
            return self.sample_2d(dataset_dict, fr, before_ids, after_ids, changes, prompt, target, size)
        K = torch.from_numpy(self.intrinsics(rec, size / native))
        # VLMCD.STATE_VOXEL_KEY: the model keys the voxels on the scan, so no shift is needed.
        state_voxel_key = (self.vc.STATE_ENCODING == "time" and bool(self.vc.STATE_VOXEL_KEY)
                           and not self.cfg.VOXEL_POINT_ENCODER.ENABLED)
        after_offset = 0.0 if state_voxel_key else float(self.vc.AFTER_OFFSET)
        shift = np.eye(4, dtype=np.float32)
        shift[0, 3] = after_offset

        images, depths, poses, intrinsics = [], [], [], []
        for state in STATES:
            for v in range(len(fr[f"rgb_{state}"])):
                depth = fr[f"depth_{state}"][v].astype(np.float32) / 1000.0
                if self.cfg.IGNORE_DEPTH_MAX != -1:
                    depth[depth > self.cfg.IGNORE_DEPTH_MAX] = 0.0
                rgb, depth = self.resize(fr[f"rgb_{state}"][v], depth, size)
                pose = fr[f"c2w_{state}"][v]
                if state == "after" and not state_voxel_key:
                    pose = shift @ pose
                images.append(torch.as_tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1))))
                depths.append(torch.as_tensor(np.ascontiguousarray(depth)))
                poses.append(torch.from_numpy(np.ascontiguousarray(pose)).float())
                intrinsics.append(K.clone())

        num_views = len(images)
        h, w = images[0].shape[-2:]
        multi_scale_xyz, _, original_xyz, new_h, new_w = get_multiview_xyz(
            shape=(num_views, h, w),
            size_divisibility=self.cfg.INPUT.SIZE_DIVISIBILITY,
            depths=depths,
            poses=poses,
            intrinsics=intrinsics,
            is_train=self.is_train,
            augment_3d=self.cfg.INPUT.AUGMENT_3D,
            interpolation_method=self.cfg.MODEL.INTERPOLATION_METHOD,
            mask_valid=self.cfg.MASK_VALID,
            mean_center=self.cfg.MEAN_CENTER,
            do_rot_scale=self.cfg.DO_ROT_SCALE,
            scannet_pc=None,
            align_matrix=None,
            vil3d=self.cfg.VIL3D,
            scales=self.cfg.MULTIVIEW_XYZ_SCALES,
            min_pixel=self.cfg.INPUT.MIN_PIXEL,
            max_pixel=self.cfg.INPUT.MAX_PIXEL,
        )
        pv_list, grid_list = qwen_preprocess_frames(self._qwen_image_processor, images)

        point_info = {}
        if self.cfg.VOXEL_POINT_ENCODER.ENABLED:
            np_rng = np.random.default_rng(None if self.is_train else zlib.crc32(example_id.encode()))
            cloud = []

            def map_points():
                if not cloud:
                    cloud.extend(self.read_map_points(example_id, rec))
                return cloud

            try:
                point_info = self.voxel_points(map_points, multi_scale_xyz, original_xyz, depths,
                                               images, len(before_ids), np_rng)
                if points_map:
                    point_info.update(map_voxels(*map_points(), float(self.vc.MAP_VOXEL_SIZE),
                                                 int(self.vc.MAP_MAX_TOKENS),
                                                 int(self.vc.MAP_POINTS_PER_VOXEL), np_rng))
            except Exception:
                if self.is_train:
                    logger.exception(f"vlmcd: skipping {example_id} (points)")
                    return None
                raise

        # STATE_ENCODING time: tell the model which views belong to which scan and how far
        # each scan was shifted (zero with STATE_VOXEL_KEY, which keys the voxels on the scan
        # instead), so it can pool them apart, undo the shift and give each scan its own
        # <|vision_start|> block (Qwen3D.load_3d_data, Qwen3D.group_voxels_by_state).
        state_info = {}
        if self.vc.STATE_ENCODING == "time":
            state_info = {
                "view_states": [i for i, s in enumerate(STATES) for _ in fr[f"rgb_{s}"]],
                "state_shift": [[0.0, 0.0, 0.0], [after_offset, 0.0, 0.0]],
            }
            if state_voxel_key:
                state_info["state_voxel_key"] = True

        return {
            **self.common_fields(example_id, before_ids, after_ids, changes, prompt, target, num_views),
            "images": images,
            "depths": depths,
            "poses": poses,
            "intrinsics": intrinsics,
            "multi_scale_xyz": multi_scale_xyz,
            "original_xyz": original_xyz,
            "new_h": new_h,
            "new_w": new_w,
            "height": h,
            "width": w,
            "new_image_shape": (h, w),
            "qwen_pixel_values": pv_list,
            "qwen_grid_thw": grid_list,
            "decoder_3d": True,
            **state_info,
            **point_info,
        }

    def common_fields(self, example_id, before_ids, after_ids, changes, prompt, target, num_views):
        """Sample fields shared by the 3D and 2D inputs: ids, question / answer, flags.

        Returns
        -------
        dict
        """
        counts = {a: sum(c["action"] == a for c in changes) for a in ACTIONS}
        lang = {
            "text_caption": prompt,
            "answers": [target],
            "target_id": None,
            "anchor_ids": [],
            "target_name": None,
            "anchors_names": [],
            "do_generate": True,
            "example_id": example_id,
            "task": self.task,
            "visible_changes": [[c["action"], c["category"]] for c in changes],
            "counts": counts,
            **self.se3_fields(changes, target),
        }
        if self.action_weights is not None:
            # One weight per answer token, parallel to "answers" (VLMCD.ACTION_LOSS_ALPHA, training only).
            lang["answer_token_weights"] = [answer_token_weights(self._tokenizer, target, self.action_weights)]
        return {
            "dataset_name": self.dataset_name,
            "image_id": example_id,
            "file_name": example_id,
            "file_names": [f"{example_id}/{s}/{i}" for s in STATES
                           for i in (before_ids if s == "before" else after_ids)],
            "frame_ids": {"before": before_ids, "after": after_ids},
            "qwen_fcs": None,
            "qwen_feature_paths": None,
            # actual_decoder_3d picks the answer from sr3d_data in training, for both inputs.
            "actual_decoder_3d": True,
            "skip_ghost_points": True,
            "full_scene_dataset": True,
            "generate_only": True,
            "do_generate": True,
            "sr3d_data": [lang],
            "num_classes": 1,
            "all_classes": {0: "object"},
            "valid_class_ids": np.arange(1),
            # collate_fn (camera-drop augmentation) settings: off.
            "do_camera_drop": False,
            "camera_drop_prob": 0.0,
            "camera_drop_min_frames_keep": 1,
            "always_keep_first_frame": True,
            "max_frames": num_views,
            "use_ghost": False,
            "pseudo_2d_aug": False,
        }

    def se3_fields(self, changes, target):
        """Targets of the SE(3) head (``MODEL.SE3_HEAD``), aligned to the answer's entries.

        Every ``describe`` entry whose ``distance_m`` value can be located in ``target``
        (``distance_value_offsets``) and whose change has an exact transform (``se3``) gets one
        row; count prompts and other entries get none.

        Returns
        -------
        dict
            Empty when the head is off or the task is not ``describe``; otherwise
            ``se3_targets`` float32 ``(M, 9)`` (translation xyz in metres, rotation 6D),
            ``se3_char_offsets`` (M character offsets in ``target`` of each distance value's
            first character) and ``se3_entries`` (M entry indices into
            ``parse_describe_entries(target)``).
        """
        if not self.se3_head or self.task != "describe":
            return {}
        ordered = order_changes(changes, self.vc.ANSWER_ORDER)  # the order answer() lists them in
        rows, offsets, entries = [], [], []
        for loc in distance_value_offsets(target):
            se3 = ordered[loc["entry"]].get("se3") if loc["entry"] < len(ordered) else None
            if se3 is not None:
                rows.append(se3)
                offsets.append(loc["value_start"])
                entries.append(loc["entry"])
        return {"se3_targets": torch.tensor(rows, dtype=torch.float32).reshape(-1, 9),
                "se3_char_offsets": offsets, "se3_entries": entries}

    def sample_2d(self, dataset_dict, fr, before_ids, after_ids, changes, prompt, target, size):
        """The 2D-baseline sample (``VLMCD.INPUT_MODE 2d``): the frames as plain images.

        The same RGB frames as the 3D sample, through the same Qwen image processor, but no
        depth, poses or back-projection: the model gives each frame its own
        ``<|vision_start|><|image_pad|><|vision_end|>`` block, preceded by its label from
        ``image_labels`` (before 1..n, then after 1..n), with the standard Qwen2.5-VL M-RoPE.

        Returns
        -------
        dict
        """
        images = []
        for state in STATES:
            for v in range(len(fr[f"rgb_{state}"])):
                rgb = fr[f"rgb_{state}"][v]
                if size != rgb.shape[1]:
                    rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BICUBIC))
                images.append(torch.as_tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1))))
        pv_list, grid_list = qwen_preprocess_frames(self._qwen_image_processor, images)
        h, w = images[0].shape[-2:]
        merge = 2  # Qwen2.5-VL spatial merge: one token per 2x2 patches
        labels = [f"{s} {i + 1}: " for s in STATES
                  for i in range(len(before_ids if s == "before" else after_ids))]
        return {
            **self.common_fields(dataset_dict["example_id"], before_ids, after_ids, changes,
                                 prompt, target, len(images)),
            "images": images,
            "new_h": int(grid_list[0][1]) // merge,
            "new_w": int(grid_list[0][2]) // merge,
            "height": h,
            "width": w,
            "new_image_shape": (h, w),
            "qwen_pixel_values": pv_list,
            "qwen_grid_thw": grid_list,
            "decoder_3d": False,
            "image_labels": labels,
        }
