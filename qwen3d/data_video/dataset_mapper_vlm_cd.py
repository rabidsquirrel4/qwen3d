"""Stream ``DR8803VL/vlm-change-detection-4k`` examples from the Hub into Qwen-3D samples.

One sample is one example (room + its changes) and one question (see
``datasets/vlm_cd.py``). The mapper:

1. reads the example's two ``walkthrough_frames`` row groups from the Hub (RGB, depth,
   ``c2w`` and per-frame change visibility for both states; the instance maps are never
   downloaded), retrying on network errors;
2. picks ``cfg.VLMCD.FRAMES_PER_STATE`` frames per state (stratified random in training,
   evenly spaced at eval), by default the same camera views in both states;
3. shifts the **after** cameras by ``cfg.VLMCD.AFTER_OFFSET`` metres along +x, so the two
   states back-project into two disjoint copies of the room and never share a voxel when
   Qwen-3D pools all frames. With ``VLMCD.STATE_ENCODING time`` (default) the model then
   removes the shift and feeds each state as its own ``<|vision_start|>`` block at the
   room's true coordinates, the blocks told apart by their RoPE time position (the sample
   carries ``view_states`` and ``state_shift`` for this). With ``offset`` the shifted
   copies go to the LLM as one block;
4. optionally upsamples the 256 px frames to ``cfg.VLMCD.IMAGE_SIZE`` (more ViT tokens per
   frame), adjusting the intrinsics;
5. builds the answer from the changes visible in the chosen frames, back-projects depth
   with the dataset intrinsics and runs the Qwen image processor, like
   ``ScannetDatasetMapper`` does for ScanQA.

The output is a ``generate_only`` sample: the model trains with the language-modelling
loss on the answer, and the mask decoder / ghost points are skipped
(``skip_ghost_points``).
"""

import hashlib
import logging
import os
import random
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .data_utils import get_multiview_xyz, qwen_preprocess_frames
from .datasets.vlm_cd import ACTIONS, answer, dataset_task, load_index, question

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
    path, ``VLMCD.PATH_MODE same``). Seen before = ``pixels_before`` in a chosen before frame;
    seen after = ``pixels_after`` in a chosen after frame; the new place is seen by a before
    frame with ``pixels_after`` (that camera looks where the object will be) and the old place
    by an after frame with ``pixels_before``. In ``PATH_MODE cross`` the before frames are on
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
    if vc.PATH_MODE not in ("same", "cross"):
        raise ValueError(f"unknown VLMCD.PATH_MODE {vc.PATH_MODE!r}; expected same or cross")
    if vc.PATH_MODE == "cross" and single_view:
        raise ValueError("VLMCD.PATH_MODE cross needs VLMCD.AFTER_FRAMES 0 (the map -> view "
                         "visibility assumes one camera path)")
    if vc.INPUT_MODE == "2d" and (single_view or cfg.VOXEL_POINT_ENCODER.ENABLED):
        raise ValueError("VLMCD.INPUT_MODE 2d uses plain RGB frames: set VLMCD.AFTER_FRAMES 0, "
                         "VLMCD.MAP_SOURCE frames and VOXEL_POINT_ENCODER.ENABLED False")
    if single_view and vc.STATE_ENCODING != "time":
        raise ValueError("VLMCD.AFTER_FRAMES > 0 needs VLMCD.STATE_ENCODING time")
    if single_view and (vc.ANSWER_POSE != "none" or vc.ANSWER_BBOX):
        raise ValueError("VLMCD.AFTER_FRAMES > 0 with ANSWER_POSE / ANSWER_BBOX is untested; "
                         "use ANSWER_POSE none and ANSWER_BBOX False (or relax check_flags)")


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
    """

    def __init__(self, cfg, is_train, dataset_name):
        self.cfg = cfg
        self.is_train = is_train
        self.dataset_name = dataset_name
        self.task = dataset_task(dataset_name)
        self.vc = cfg.VLMCD
        self.index = load_index()
        self.examples = self.index["examples"]
        self._fs = None
        self._fs_pid = None
        check_flags(cfg)
        # Pathway switches (see check_flags): one view vs the map (qwen3d_points_dist), and a map
        # from the raw before point cloud instead of RGB-D frames.
        self.single_view = int(self.vc.AFTER_FRAMES) > 0
        self.points_map = self.vc.MAP_SOURCE == "points"

        from transformers import AutoProcessor
        self._qwen_image_processor = AutoProcessor.from_pretrained(
            cfg.QWEN_MODEL, min_pixels=cfg.INPUT.MIN_PIXEL, max_pixels=cfg.INPUT.MAX_PIXEL,
        ).image_processor

    # ------------------------------------------------------------------ reading
    def fs(self):
        """One ``HfFileSystem`` per process (dataloader workers must not share one).

        Returns
        -------
        huggingface_hub.HfFileSystem
        """
        if self._fs is None or self._fs_pid != os.getpid():
            from huggingface_hub import HfFileSystem
            self._fs = HfFileSystem()
            self._fs_pid = os.getpid()
        return self._fs

    def read_example_frames(self, example_id, rec):
        """Read all frames of one example from the Hub (or ``VLMCD.LOCAL_DIR``).

        Parameters
        ----------
        example_id : str
        rec : dict
            The example's index record (``frames.path``, ``frames.row_groups``).

        Returns
        -------
        pyarrow.Table
            The example's rows of ``FRAME_COLUMNS`` (and ``path`` when the shard has it),
            sorted by ``frame_index``.
        """
        loc = rec["frames"]
        last = None
        for attempt in range(self.vc.RETRIES):
            try:
                if self.vc.LOCAL_DIR:
                    # A local copy made with `hf download ... --local-dir LOCAL_DIR`.
                    path = os.path.join(self.vc.LOCAL_DIR, "data", loc["path"].split("/data/", 1)[1])
                    f = open(path, "rb")
                else:
                    f = self.fs().open(loc["path"], block_size=8 * 2**20)
                with f:
                    pf = pq.ParquetFile(f)
                    columns = FRAME_COLUMNS + [c for c in OPTIONAL_FRAME_COLUMNS if c in pf.schema_arrow.names]
                    table = pf.read_row_groups(loc["row_groups"], columns=columns)
                ids = table["example_id"].to_numpy(zero_copy_only=False)
                # Merged indexes (data/vlm_cd_bal) prefix ids that collide across repos;
                # the shard rows keep the repo's own id in ``hub_example_id``.
                table = table.filter(ids == rec.get("hub_example_id", example_id))
                if table.num_rows == 0:
                    raise KeyError(f"{example_id} not in {loc}")
                return table.sort_by("frame_index")
            except KeyError:
                raise
            except Exception as e:  # network errors, truncated reads
                last = e
                wait = 2 ** attempt + random.random()
                logger.warning(f"vlmcd: reading {example_id} failed ({e!r}); retry in {wait:.1f} s")
                self._fs = None
                time.sleep(wait)
        raise RuntimeError(f"vlmcd: could not read frames of {example_id}") from last

    def load_frames(self, example_id, rec, before_ids, after_ids):
        """Decode the chosen frames, from the eval cache when possible.

        Parameters
        ----------
        example_id : str
        rec : dict
            Index record.
        before_ids, after_ids : list of int

        Returns
        -------
        dict
            ``rgb_<state>`` uint8 ``(V, H, W, 3)``, ``depth_<state>`` uint16 ``(V, H, W)``
            in mm, ``c2w_<state>`` float32 ``(V, 4, 4)``, ``visibility`` (frame index
            to ``change_visibility`` on the before state's path), ``visibility_after`` (the
            same on the after state's path), and ``cross_path`` (bool array: the after state
            comes from the after camera path, ``VLMCD.PATH_MODE cross`` on two-path data).
        """
        cache = None
        if self.vc.CACHE_DIR and not self.is_train:
            key = hashlib.md5(f"{before_ids}|{after_ids}|{self.vc.PATH_MODE}".encode()).hexdigest()[:10]
            cache = os.path.join(self.vc.CACHE_DIR, f"{example_id}_{key}.npz")
            if os.path.exists(cache):
                with np.load(cache, allow_pickle=True) as z:
                    out = {k: z[k] for k in z.files if not k.startswith("visibility")}
                    out["visibility"] = z["visibility"].item()
                    out["visibility_after"] = z["visibility_after"].item()
                return out

        table = self.read_example_frames(example_id, rec)
        fidx = table["frame_index"].to_pylist()
        # Two-path releases tag each row with its camera path; older ones have one path.
        paths = table["path"].to_pylist() if "path" in table.column_names else ["before"] * len(fidx)
        cross = self.vc.PATH_MODE == "cross" and "after" in paths
        if self.vc.PATH_MODE == "cross" and not cross:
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
            rgb_col, depth_col = table[f"rgb_{state}"], table[f"depth_{state}"]
            out[f"rgb_{state}"] = np.stack([
                np.frombuffer(rgb_col[r].as_py(), np.uint8).reshape(h, w, 3) for r in rows])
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
        last = None
        for attempt in range(self.vc.RETRIES):
            try:
                if self.vc.LOCAL_DIR:
                    path = os.path.join(self.vc.LOCAL_DIR, "data", loc["path"].split("/data/", 1)[1])
                    f = open(path, "rb")
                else:
                    f = self.fs().open(loc["path"], block_size=8 * 2**20)
                with f:
                    t = pq.ParquetFile(f).read_row_group(loc["row_group"], columns=cols)
                break
            except Exception as e:
                last = e
                wait = 2 ** attempt + random.random()
                logger.warning(f"vlmcd: reading points of {example_id} failed ({e!r}); retry in {wait:.1f} s")
                self._fs = None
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
            The same on the after state's path (``PATH_MODE cross``); ``None``: one path.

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

        try:
            fr = self.load_frames(example_id, rec, before_ids, after_ids)
        except Exception:
            if self.is_train:
                logger.exception(f"vlmcd: skipping {example_id}")
                return None
            raise

        # select_changes already applies ONLY_VISIBLE_CHANGES (or the map -> view filter)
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
        shift = np.eye(4, dtype=np.float32)
        shift[0, 3] = self.vc.AFTER_OFFSET

        images, depths, poses, intrinsics = [], [], [], []
        for state in STATES:
            for v in range(len(fr[f"rgb_{state}"])):
                depth = fr[f"depth_{state}"][v].astype(np.float32) / 1000.0
                if self.cfg.IGNORE_DEPTH_MAX != -1:
                    depth[depth > self.cfg.IGNORE_DEPTH_MAX] = 0.0
                rgb, depth = self.resize(fr[f"rgb_{state}"][v], depth, size)
                pose = fr[f"c2w_{state}"][v]
                if state == "after":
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
        # each scan was shifted, so it can pool them apart, undo the shift and give each
        # scan its own <|vision_start|> block (Qwen3D.group_voxels_by_state).
        state_info = {}
        if self.vc.STATE_ENCODING == "time":
            state_info = {
                "view_states": [i for i, s in enumerate(STATES) for _ in fr[f"rgb_{s}"]],
                "state_shift": [[0.0, 0.0, 0.0], [float(self.vc.AFTER_OFFSET), 0.0, 0.0]],
            }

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
        }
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
