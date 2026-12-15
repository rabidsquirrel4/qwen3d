"""Exact SE(3) targets of moved objects, for the auxiliary regression head (``MODEL.SE3_HEAD``).

``index.json`` (``prepare_vlm_cd.py``) keeps each move's translation rounded to the millimetre
(``delta_xyz_m``) and only the angle and yaw of its rotation (``rotation_deg``,
``delta_yaw_deg``), not the rotation itself. The head regresses the dataset's exact relative
transform, so this module reads it once from the pinned ``examples`` shards into a sidecar
``se3_targets.json`` next to the index:

``{"repo", "revision", "examples": {hub_example_id: [null | [object, [tx, ty, tz], [r6 x 6]], ...]}}``

one entry per element of the dataset's ``changes`` list, in the same order as the index's
``changes`` (``prepare_vlm_cd.py`` keeps that order). Moves carry ``transform.translation_xyz``
(world-frame ``p1 - p0``, metres) and ``transform.rotation_6d`` (the first two columns of
``R1 R0^T``, as ``[r00, r10, r20, r01, r11, r21]``); other changes are ``null``. Keys are the
dataset's own example ids (``hub_example_id`` in merged indexes), so one file serves every index
built from the same dataset revision.

Build it (reads only the small transform columns; needs pyarrow >= 26 for the dataset's null
fixed-size lists, e.g. the parent repo's ``.venv-prepare``; the dataset is gated, see the
launchers for the token pattern)::

    .venv-prepare/bin/python qwen3d/qwen3d/data_video/datasets/vlm_cd_se3.py --data-dir data/vlm_cd_10k_train

The build also checks the transforms against the dataset's scalar fields and the index:
``|t|`` against ``displacement_meters`` / the index's ``displacement_m``, and the angle of the
decoded rotation against ``rotation_degrees`` / ``rotation_deg``.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SE3_FILE = "se3_targets.json"
SE3_COLUMNS = [
    "example_id",
    "changes.list.element.object",
    "changes.list.element.action",
    "changes.list.element.displacement_meters",
    "changes.list.element.rotation_degrees",
    "changes.list.element.transform.translation_xyz",
    "changes.list.element.transform.rotation_6d",
]

_SE3_CACHE = {}


def rot6d_to_matrix(r6):
    """Rotation matrix (rows) of a 6D rotation ``[r00, r10, r20, r01, r11, r21]``.

    Gram-Schmidt on the two columns, the dataset's decoder (``src/rotations.py``).

    Parameters
    ----------
    r6 : sequence of float

    Returns
    -------
    list of list of float
        ``3 x 3``, ``R[i][j]``.
    """
    a = [float(x) for x in r6[:3]]
    b = [float(x) for x in r6[3:6]]
    na = math.sqrt(sum(x * x for x in a))
    a = [x / na for x in a]
    d = sum(x * y for x, y in zip(a, b))
    b = [y - d * x for x, y in zip(a, b)]
    nb = math.sqrt(sum(x * x for x in b))
    b = [x / nb for x in b]
    c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    return [[a[i], b[i], c[i]] for i in range(3)]


def rotation_angle_deg(R):
    """Total rotation angle of a rotation matrix, degrees in ``[0, 180]``."""
    cos = (R[0][0] + R[1][1] + R[2][2] - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def se3_path(root=None):
    """Default sidecar path: ``se3_targets.json`` in ``$VLMCD_DATA_DIR``."""
    try:
        from .vlm_cd import data_dir
    except ImportError:  # run as a script
        from vlm_cd import data_dir
    return os.path.join(root or data_dir(), SE3_FILE)


def load_se3_targets(path=None):
    """Load (and memoise) the sidecar.

    Parameters
    ----------
    path : str, optional
        Defaults to ``se3_path()``.

    Returns
    -------
    dict
        ``{"repo", "revision", "examples"}``, see the module docstring.
    """
    path = path or se3_path()
    if path not in _SE3_CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found; build it with `python qwen3d/qwen3d/data_video/datasets/vlm_cd_se3.py` "
                f"(MODEL.SE3_HEAD needs the exact move transforms), or set MODEL.SE3_HEAD.TARGETS_FILE")
        with open(path) as f:
            _SE3_CACHE[path] = json.load(f)
    return _SE3_CACHE[path]


def attach_se3_targets(index, targets):
    """Add ``se3`` (``[tx, ty, tz, r6 x 6]``) to every index move that has an exact transform.

    Parameters
    ----------
    index : dict
        ``load_index()`` output; its change records are updated in place.
    targets : dict
        ``load_se3_targets()`` output.

    Returns
    -------
    int
        Moves given a target.

    Raises
    ------
    ValueError
        The sidecar was built from another dataset revision, or its changes do not line up
        with the index's (different object at the same position).
    """
    if targets.get("revision") != index.get("revision") or targets.get("repo") != index.get("repo"):
        raise ValueError(f"{SE3_FILE} is for {targets.get('repo')}@{targets.get('revision')}, the index "
                         f"for {index.get('repo')}@{index.get('revision')}; rebuild it")
    n = 0
    examples = targets["examples"]
    for eid, rec in index["examples"].items():
        per = examples.get(rec.get("hub_example_id", eid))
        if per is None:
            continue
        if len(per) != len(rec["changes"]):
            raise ValueError(f"{eid}: {len(per)} changes in {SE3_FILE}, {len(rec['changes'])} in the index")
        for c, t in zip(rec["changes"], per):
            if t is None or c["action"] != "move":
                continue
            if t[0] != c["object"]:
                raise ValueError(f"{eid}: {SE3_FILE} has {t[0]} where the index has {c['object']}")
            c["se3"] = [float(x) for x in t[1]] + [float(x) for x in t[2]]
            n += 1
    return n


def _open_signed(path):
    """Open a pinned ``datasets/<repo>@<rev>/<file>`` path with ONE Hub resolve, then read ranges
    from the signed CDN URL (CDN reads don't count toward the Hub's resolver rate limit). The Hub
    token is only sent to the Hub host, never to the CDN."""
    from urllib.parse import urlsplit

    import fsspec
    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    repo, suffix = path.removeprefix("datasets/").split("@", 1)
    revision, filename = suffix.split("/", 1)
    url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
    token = get_token()
    for attempt in range(8):
        try:
            meta = get_hf_file_metadata(url, token=token)
            break
        except Exception as e:  # 429 / 5xx: back off (2 s .. 300 s)
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status not in (429, 500, 502, 503, 504) or attempt == 7:
                raise
            time.sleep(min(300.0, 2.0 * 2 ** attempt) * (1 + 0.25 * random.random()))
    headers = build_hf_headers(token=token) if urlsplit(meta.location).netloc == urlsplit(url).netloc else {}
    return fsspec.filesystem("http", headers=headers).open(
        meta.location, "rb", size=meta.size, block_size=4 * 2**20, cache_type="blockcache")


def _read_shard(path, wanted):
    """``{example_id: [null | [object, t, r6]]}`` and check rows of one ``examples`` shard."""
    import pyarrow.parquet as pq

    out, checks = {}, []
    with _open_signed(path) as f:
        rows = pq.ParquetFile(f, pre_buffer=True).read(columns=SE3_COLUMNS).to_pylist()
    for r in rows:
        if r["example_id"] not in wanted:
            continue
        per = []
        for c in r["changes"] or []:
            tr = c.get("transform") or {}
            t, r6 = tr.get("translation_xyz"), tr.get("rotation_6d")
            if c["action"] != "move" or t is None or r6 is None:
                per.append(None)
                continue
            per.append([c["object"], [float(x) for x in t], [float(x) for x in r6]])
            checks.append((r["example_id"], c["object"], math.sqrt(sum(float(x) ** 2 for x in t)),
                           rotation_angle_deg(rot6d_to_matrix(r6)),
                           c.get("displacement_meters"), c.get("rotation_degrees")))
        out[r["example_id"]] = per
    return out, checks


def _stats(errs):
    """``n / max / p99 / median`` of absolute errors, as text."""
    if not errs:
        return "n=0"
    e = sorted(errs)
    return (f"n={len(e)} max={e[-1]:.4g} p99={e[min(len(e) - 1, int(0.99 * len(e)))]:.4g} "
            f"median={e[len(e) // 2]:.4g}")


def main(argv=None):
    """Build ``se3_targets.json`` for an index and report the consistency checks."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", default=os.environ.get("VLMCD_DATA_DIR"),
                   help="directory of index.json (default: $VLMCD_DATA_DIR)")
    p.add_argument("--out", default=None, help="output file (default: <data-dir>/se3_targets.json)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-shards", type=int, default=None, help="only the first N shards (quick checks)")
    args = p.parse_args(argv)
    if not args.data_dir:
        p.error("pass --data-dir or set VLMCD_DATA_DIR")

    root = args.data_dir
    with open(os.path.join(root, "index.json")) as f:
        index = json.load(f)
    by_shard = {}
    for eid, rec in index["examples"].items():
        by_shard.setdefault(rec["points"]["path"], set()).add(rec.get("hub_example_id", eid))
    shards = sorted(by_shard)[:args.limit_shards]
    print(f"{index['repo']}@{index['revision']}: reading the transforms of {len(shards)} examples shards",
          file=sys.stderr)

    examples, checks = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (out, chk) in enumerate(pool.map(lambda s: _read_shard(s, by_shard[s]), shards)):
            examples.update(out)
            checks += chk
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(shards)} shards", file=sys.stderr)

    # Consistency: the transform against the dataset's scalars and the index's rounded copies.
    idx = {}
    for eid, rec in index["examples"].items():
        for c in rec["changes"]:
            idx[rec.get("hub_example_id", eid), c["object"]] = c
    d_ds, r_ds, d_ix, r_ix, worst = [], [], [], [], []
    for eid, obj, tn, ang, disp, rdeg in checks:
        if disp is not None:
            d_ds.append(abs(tn - float(disp)))
        if rdeg is not None:
            r_ds.append(abs(ang - float(rdeg)))
            worst.append((abs(ang - float(rdeg)), eid, obj, ang, float(rdeg)))
        c = idx.get((eid, obj))
        if c is not None:
            if c.get("displacement_m") is not None:
                d_ix.append(abs(tn - c["displacement_m"]))
            if c.get("rotation_deg") is not None:
                r_ix.append(abs(ang - c["rotation_deg"]))
    print(f"moves with a transform: {len(checks)} in {len(examples)} examples", file=sys.stderr)
    print(f"| |t| - displacement_meters | (m):   {_stats(d_ds)}", file=sys.stderr)
    print(f"| |t| - index displacement_m | (m):  {_stats(d_ix)}", file=sys.stderr)
    print(f"| angle(R) - rotation_degrees | (deg): {_stats(r_ds)}", file=sys.stderr)
    print(f"| angle(R) - index rotation_deg | (deg): {_stats(r_ix)}", file=sys.stderr)
    for e, eid, obj, ang, rdeg in sorted(worst, reverse=True)[:5]:
        print(f"  largest angle gap: {eid} {obj} angle(R)={ang:.3f} rotation_degrees={rdeg:.3f}", file=sys.stderr)

    out = args.out or os.path.join(root, SE3_FILE)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({"repo": index["repo"], "revision": index["revision"], "examples": examples}, f,
                  separators=(",", ":"))
    os.replace(tmp, out)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
