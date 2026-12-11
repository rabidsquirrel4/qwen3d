"""Metrics for the change-detection QA datasets ``vlmcd_<task>_<split>``.

``VQAEvaluator`` calls ``vlmcd_metrics`` after each evaluation; ``vlm_cd/score_vlm_cd.py`` in
the parent repo calls it on saved ``*_predictions.json`` files without a GPU. The module
needs only numpy, scipy and ``datasets/vlm_cd.py``, so it can also be loaded by file path
(the ``qwen3d`` package itself takes minutes to import on a network file system).

Metric groups (``describe``):

- **changes**: precision / recall / F1 of ``(action, class)`` pairs, and per-action F1.
- **distances** (``move_dist_*``): for moved objects whose true distance is given (seen in
  both scans), paired with predicted moves of the same class. ``move_dist_precision`` /
  ``recall`` / ``f1_<t>m`` score only moves that come with a distance: a hit is a pair whose
  distance error is within t; precision is over predicted moves that give a distance, recall
  over true moves that have one (the "F1 @ t m" of the qwen3d_rgbd_dist model card).
- **orientation** (``move_rot_*``, ``VLMCD.ANSWER_POSE`` orient / finalpose): absolute error in
  degrees of ``rotation_deg`` over moved objects, paired like distances, and the same
  precision / recall / F1 at ``ROT_F1_THRESHOLDS`` degrees.
- **final pose** (``move_pose_*``, ``finalpose``): for moves with a true ``final_pose``, the
  error of its translation (metres, Euclidean) and yaw (degrees, wrapped to 180).
- **boxes** (``bbox_*``, ``VLMCD.ANSWER_BBOX``): per state, true boxes of the same action and class
  paired with predicted ones by centre distance; centre error in metres and 3D IoU.
- **box centres** (``center_*``, ``VLMCD.ANSWER_CENTER``): each entry's ``bbox_center`` (before the
  change for moved and removed objects, after it for added ones), paired with predicted ones of
  the same action and class by distance; error in metres, and precision / recall / F1 at
  ``DIST_THRESHOLDS`` metres as for distances.
- **volumes** (``volume_*``): for every true entry with a ``volume_m3`` (``VLMCD.ANSWER_VOLUME``),
  paired with predicted entries of the same action and class. Volumes span five orders of
  magnitude, so errors are in log10 units or as ratios.
- **order** (``order_*``, ``VLMCD.ANSWER_ORDER size`` only): whether the prediction lists
  moved, then added, then removed objects, each largest first.
- **format** (``json_*``): whether predictions are complete JSON.

``count``: per-action accuracy and absolute / signed errors of the counts. See
``vlmcd_metrics`` for the definition of each key.
"""

import math
from collections import Counter, defaultdict

import numpy as np

try:
    from .datasets import vlm_cd
except ImportError:  # loaded by file path, with datasets/ on sys.path (score_vlm_cd.py)
    import vlm_cd

DIST_THRESHOLDS = (
    0.1,
    0.25,
    0.5,
)  # metres: move_dist_acc_<t>m and move_dist_precision/recall/f1_<t>m
ROT_THRESHOLDS = (10, 30, 90)  # degrees: move_rot_acc_<t>deg
ROT_F1_THRESHOLDS = (10, 20, 30)  # degrees: move_rot_precision/recall/f1_<t>deg
VOLUME_RATIOS = (1.25, 2.0, 4.0)  # max(pred / true, true / pred)
VOLUME_FLOOR = 1e-7  # m^3; keeps logs finite for a 0 prediction


def match_values(pred, gt, key, actions=None, log=False):
    """Pair predicted and true values of ``key`` within each ``(action, class)``.

    Inside a group, predicted entries that give the value and true entries that have it
    are paired one to one, minimising the total absolute error
    (``scipy.optimize.linear_sum_assignment``; with one object per class, the usual case,
    this is simply the pair).

    Parameters
    ----------
    pred, gt : list of dict
        ``vlm_cd.parse_describe_entries`` output.
    key : str
        ``distance_m`` or ``volume_m3``.
    actions : tuple of str, optional
        Only these actions (default: all).
    log : bool
        Pair by error in log10 units (volumes).

    Returns
    -------
    tuple
        ``(pairs, n_gt, n_missing)``: ``(pred, true)`` value pairs; true entries with the
        value; and of those, ones that a predicted entry of the group could have matched
        but which gave no value.
    """
    from scipy.optimize import linear_sum_assignment

    def f(v):
        return math.log10(max(v, VOLUME_FLOOR)) if log else v

    pairs, n_gt, n_missing = [], 0, 0
    groups = {
        (e["action"], e["category"])
        for e in gt
        if e[key] is not None and (actions is None or e["action"] in actions)
    }
    for grp in groups:
        # g: ground truth distances within group
        g = [
            e[key]
            for e in gt
            if (e["action"], e["category"]) == grp and e[key] is not None
        ]
        p_all = [e[key] for e in pred if (e["action"], e["category"]) == grp]
        p = [v for v in p_all if v is not None]
        n_gt += len(g)
        if p:
            cost = np.abs(
                np.array([f(v) for v in p])[:, None]
                - np.array([f(v) for v in g])[None, :]
            )
            rows, cols = linear_sum_assignment(cost)
            pairs += [(p[r], g[c]) for r, c in zip(rows, cols)]
        n_missing += max(0, min(len(g), len(p_all)) - len(p))
    return pairs, n_gt, n_missing


def gt_positions(pred, gt):
    """For each predicted entry, the index of the true entry it stands for (or None).

    The k-th prediction of an ``(action, class)`` stands for the k-th true entry of that
    group (true entries are already in the target order).
    """
    index = defaultdict(list)
    for j, e in enumerate(gt):
        index[(e["action"], e["category"])].append(j)
    seen, out = Counter(), []
    for e in pred:
        k = (e["action"], e["category"])
        out.append(index[k][seen[k]] if seen[k] < len(index[k]) else None)
        seen[k] += 1
    return out


def order_stats(pred, gt):
    """Size-order checks of one ``describe`` prediction.

    Returns
    -------
    dict
        ``grouped`` (bool: actions appear moved, added, removed), ``concordant`` /
        ``pairs`` (same-action pairs of matched entries, listed in the true relative
        order / all; pairs of equal true volume are skipped), and ``self_ok`` (bool, or
        None when not checkable: within each action, the predicted volumes never increase).
    """
    rank = [vlm_cd.ACTIONS.index(e["action"]) for e in pred]
    grouped = all(a <= b for a, b in zip(rank, rank[1:]))
    pos = gt_positions(pred, gt)
    concordant = pairs = 0
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            if (
                pos[i] is None
                or pos[j] is None
                or pred[i]["action"] != pred[j]["action"]
            ):
                continue
            vi, vj = gt[pos[i]]["volume_m3"], gt[pos[j]]["volume_m3"]
            if vi is not None and vi == vj:
                continue  # a tie: either order is right
            pairs += 1
            concordant += pos[i] < pos[j]
    self_ok, checked = True, False
    for a, b in zip(pred, pred[1:]):
        if (
            a["action"] == b["action"]
            and a["volume_m3"] is not None
            and b["volume_m3"] is not None
        ):
            checked = True
            self_ok &= a["volume_m3"] >= b["volume_m3"]
    return {
        "grouped": grouped,
        "concordant": concordant,
        "pairs": pairs,
        "self_ok": self_ok if checked else None,
    }


def _truncated(text):
    """A JSON array the generation limit cut off (starts like one, does not parse)."""
    t = text.strip()
    return t.startswith("[") and not vlm_cd.is_json_answer(t)


def threshold_prf(errors, n_pred, n_gt, thresholds, prefix, unit):
    """Precision / recall / F1 of paired values whose error is within each threshold.

    Only entries that carry the value are scored: a hit is a pair (``match_values``) with an
    absolute error within the threshold, precision is hits over the predicted entries that
    give the value, recall hits over the true entries that have it. A prediction of the
    wrong class, or one left unpaired, counts against precision; a true value never paired
    within the threshold counts against recall.

    Parameters
    ----------
    errors : list of float
        Absolute errors of the pairs.
    n_pred, n_gt : int
        Predicted / true entries that give the value.
    thresholds : tuple of float
    prefix, unit : str
        Key ``<prefix>_f1_<t><unit>``, e.g. ``move_dist_f1_0.1m``.

    Returns
    -------
    dict
        ``<prefix>_precision_<t><unit>``, ``..._recall_...``, ``..._f1_...`` per threshold, and
        ``<prefix>_pred`` / ``<prefix>_gt``; empty when neither side has a value.
    """
    if not n_pred and not n_gt:
        return {}
    out = {f"{prefix}_pred": float(n_pred), f"{prefix}_gt": float(n_gt)}
    for t in thresholds:
        hits = sum(e <= t for e in errors)
        out[f"{prefix}_precision_{t}{unit}"] = hits / n_pred if n_pred else 0.0
        out[f"{prefix}_recall_{t}{unit}"] = hits / n_gt if n_gt else 0.0
        out[f"{prefix}_f1_{t}{unit}"] = 2 * hits / (n_pred + n_gt)
    return out


def distance_metrics(pairs, n_gt, n_missing, n_pred=0):
    """``move_dist_*`` keys from ``match_values(..., "distance_m", ("move",))``.

    ``n_pred``: predicted moves that give a distance (any class), the precision denominator
    of ``threshold_prf``.
    """
    out = threshold_prf(
        [abs(p - g) for p, g in pairs], n_pred, n_gt, DIST_THRESHOLDS, "move_dist", "m"
    )
    if not n_gt:
        return out
    err = np.array([p - g for p, g in pairs]) if pairs else np.array([np.nan])
    ae = np.abs(err)
    out.update(
        {
            "move_dist_mae_m": float(np.mean(ae)),
            "move_dist_medae_m": float(np.median(ae)),
            "move_dist_rmse_m": float(np.sqrt(np.mean(err**2))),
            "move_dist_bias_m": float(np.mean(err)),
            "move_dist_abs_rel": (
                float(np.mean([abs(p - g) / g for p, g in pairs if g > 0]))
                if any(g > 0 for _, g in pairs)
                else float("nan")
            ),
        }
    )
    for t in DIST_THRESHOLDS:
        out[f"move_dist_acc_{t}m"] = float(np.mean(ae <= t)) if pairs else 0.0
    # (move_dist_recall_<t>m from threshold_prf: pairs within t over all true moves with a distance)
    out["move_dist_pairs"] = float(len(pairs))
    out["move_dist_missing"] = float(n_missing)
    return out


def rotation_metrics(pairs, n_gt, n_missing, n_pred=0):
    """``move_rot_*`` keys from ``match_values(..., "rotation_deg", ("move",))``.

    ``n_pred``: predicted moves that give a ``rotation_deg`` (any class).
    """
    out = threshold_prf(
        [abs(p - g) for p, g in pairs],
        n_pred,
        n_gt,
        ROT_F1_THRESHOLDS,
        "move_rot",
        "deg",
    )
    if not n_gt:
        return out
    ae = np.abs([p - g for p, g in pairs]) if pairs else np.array([np.nan])
    out.update(
        {
            "move_rot_mae_deg": float(np.mean(ae)),
            "move_rot_medae_deg": float(np.median(ae)),
        }
    )
    for t in ROT_THRESHOLDS:
        out[f"move_rot_acc_{t}deg"] = float(np.mean(ae <= t)) if pairs else 0.0
    out["move_rot_pairs"] = float(len(pairs))
    out["move_rot_missing"] = float(n_missing)
    return out


def pose_metrics(pr, gr):
    """``move_pose_*`` keys: ``final_pose`` error of predicted vs true moves of one class.

    Within each class, the predicted and true moves that carry a pose are paired one to one
    by smallest translation error.
    """
    from scipy.optimize import linear_sum_assignment

    errs, n_gt, n_missing = [], 0, 0
    for cls in {e["category"] for e in gr if e["action"] == "move" and e["pose"]}:
        g = [
            e["pose"]
            for e in gr
            if e["action"] == "move" and e["category"] == cls and e["pose"]
        ]
        p_all = [e for e in pr if e["action"] == "move" and e["category"] == cls]
        p = [e["pose"] for e in p_all if e["pose"]]
        n_gt += len(g)
        if p:
            cost = np.array(
                [[np.linalg.norm(np.subtract(a[:3], b[:3])) for b in g] for a in p]
            )
            for r, c in zip(*linear_sum_assignment(cost)):
                dyaw = abs((p[r][3] - g[c][3] + 180.0) % 360.0 - 180.0)
                errs.append((cost[r, c], dyaw))
        n_missing += max(0, min(len(g), len(p_all)) - len(p))
    return errs, n_gt, n_missing


def pose_summary(errs, n_gt, n_missing):
    """Summary keys of ``pose_metrics``."""
    if not n_gt:
        return {}
    t = np.array([e[0] for e in errs]) if errs else np.array([np.nan])
    y = np.array([e[1] for e in errs]) if errs else np.array([np.nan])
    out = {
        "move_pose_trans_mae_m": float(np.mean(t)),
        "move_pose_trans_medae_m": float(np.median(t)),
        "move_pose_yaw_mae_deg": float(np.mean(y)),
        "move_pose_yaw_medae_deg": float(np.median(y)),
    }
    for d in DIST_THRESHOLDS:
        out[f"move_pose_trans_acc_{d}m"] = float(np.mean(t <= d)) if errs else 0.0
    out["move_pose_pairs"] = float(len(errs))
    out["move_pose_missing"] = float(n_missing)
    return out


def bbox_iou(a, b):
    """3D IoU of two ``(cx, cy, cz, dx, dy, dz)`` axis-aligned boxes."""
    a, b = np.array(a, float), np.array(b, float)
    lo = np.maximum(a[:3] - a[3:] / 2, b[:3] - b[3:] / 2)
    hi = np.minimum(a[:3] + a[3:] / 2, b[:3] + b[3:] / 2)
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    union = (
        float(np.prod(np.clip(a[3:], 0, None)) + np.prod(np.clip(b[3:], 0, None)))
        - inter
    )
    return inter / union if union > 0 else 0.0


def bbox_pairs(pr, gr):
    """``(centre errors, IoUs, n_gt, n_missing)`` of predicted vs true boxes, both states."""
    from scipy.optimize import linear_sum_assignment

    errs, ious, n_gt, n_missing = [], [], 0, 0
    for state in ("bbox_before", "bbox_after"):
        for grp in {(e["action"], e["category"]) for e in gr if e[state]}:
            g = [
                e[state] for e in gr if (e["action"], e["category"]) == grp and e[state]
            ]
            p_all = [e for e in pr if (e["action"], e["category"]) == grp]
            p = [e[state] for e in p_all if e[state]]
            n_gt += len(g)
            if p:
                cost = np.array(
                    [[np.linalg.norm(np.subtract(a[:3], b[:3])) for b in g] for a in p]
                )
                for r, c in zip(*linear_sum_assignment(cost)):
                    errs.append(cost[r, c])
                    ious.append(bbox_iou(p[r], g[c]))
            n_missing += max(0, min(len(g), len(p_all)) - len(p))
    return errs, ious, n_gt, n_missing


def bbox_summary(errs, ious, n_gt, n_missing):
    """``bbox_*`` keys from the accumulated ``bbox_pairs``."""
    if not n_gt:
        return {}
    e = np.array(errs) if errs else np.array([np.nan])
    i = np.array(ious) if ious else np.array([0.0])
    return {
        "bbox_center_mae_m": float(np.mean(e)),
        "bbox_center_medae_m": float(np.median(e)),
        "bbox_iou_mean": float(np.mean(i)),
        "bbox_iou_acc_0.25": float(np.mean(i >= 0.25)),
        "bbox_iou_acc_0.5": float(np.mean(i >= 0.5)),
        "bbox_pairs": float(len(errs)),
        "bbox_missing": float(n_missing),
    }


def center_pairs(pr, gr):
    """Pair predicted and true ``bbox_center`` points within each ``(action, class)``.

    Each entry has one centre (``vlm_cd.CENTER_STATE`` picks its state from the action), so,
    unlike ``bbox_pairs``, there is no per-state loop. Inside a group, predicted entries that
    give a centre and true entries that have one are paired one to one, minimising the total
    distance (``scipy.optimize.linear_sum_assignment``).

    Parameters
    ----------
    pr, gr : list of dict
        ``vlm_cd.parse_describe_entries`` output.

    Returns
    -------
    tuple
        ``(errors, n_pred, n_gt, n_missing)``: ``(action, distance)`` per pair, in metres;
        predicted entries that give a centre (any class); true entries that have one; and of
        those, ones a predicted entry of the group could have matched but which gave no centre.
    """
    from scipy.optimize import linear_sum_assignment

    errs, n_missing = [], 0
    n_pred = sum(e.get("center") is not None for e in pr)
    n_gt = sum(e.get("center") is not None for e in gr)
    for grp in {(e["action"], e["category"]) for e in gr if e.get("center")}:
        g = [e["center"] for e in gr if (e["action"], e["category"]) == grp and e.get("center")]
        p_all = [e for e in pr if (e["action"], e["category"]) == grp]
        p = [e["center"] for e in p_all if e.get("center")]
        if p:
            cost = np.array([[np.linalg.norm(np.subtract(a, b)) for b in g] for a in p])
            for r, c in zip(*linear_sum_assignment(cost)):
                errs.append((grp[0], float(cost[r, c])))
        n_missing += max(0, min(len(g), len(p_all)) - len(p))
    return errs, n_pred, n_gt, n_missing


def center_summary(errs, n_pred, n_gt, n_missing):
    """``center_*`` keys from the accumulated ``center_pairs``."""
    out = threshold_prf([e for _, e in errs], n_pred, n_gt, DIST_THRESHOLDS, "center", "m")
    if not n_gt:
        return out
    e = np.array([x for _, x in errs]) if errs else np.array([np.nan])
    out.update({"center_mae_m": float(np.mean(e)), "center_medae_m": float(np.median(e))})
    for t in DIST_THRESHOLDS:
        out[f"center_acc_{t}m"] = float(np.mean(e <= t)) if errs else 0.0
    for a in vlm_cd.ACTIONS:  # moved / removed: the before centre; added: the after centre
        ea = [x for act, x in errs if act == a]
        if ea:
            out[f"center_{a}_mae_m"] = float(np.mean(ea))
    out["center_pairs"] = float(len(errs))
    out["center_missing"] = float(n_missing)
    return out


def volume_metrics(pairs, n_gt, n_missing):
    """``volume_*`` keys from ``match_values(..., "volume_m3", log=True)``."""
    if not n_gt:
        return {}
    if not pairs:
        return {
            "volume_pairs": 0.0,
            "volume_missing": float(n_missing),
            "volume_recall_x2": 0.0,
        }
    p = np.maximum(np.array([x for x, _ in pairs]), VOLUME_FLOOR)
    g = np.maximum(np.array([y for _, y in pairs]), VOLUME_FLOOR)
    le = np.log10(p) - np.log10(g)
    ratio = np.maximum(p / g, g / p)
    out = {
        "volume_mae_log10": float(np.mean(np.abs(le))),
        "volume_medae_log10": float(np.median(np.abs(le))),
        "volume_rmse_log10": float(np.sqrt(np.mean(le**2))),
        "volume_bias_log10": float(np.mean(le)),
        "volume_abs_rel": float(np.mean(np.abs(p - g) / g)),
        "volume_med_abs_rel": float(np.median(np.abs(p - g) / g)),
    }
    for r in VOLUME_RATIOS:
        out[f"volume_acc_x{r:g}"] = float(np.mean(ratio <= r))
    out["volume_recall_x2"] = float(np.sum(ratio <= 2.0)) / n_gt
    if len(pairs) >= 3:
        from scipy.stats import spearmanr

        rho = spearmanr(p, g).correlation
        out["volume_spearman"] = float(rho) if rho == rho else float("nan")
    out["volume_pairs"] = float(len(pairs))
    out["volume_missing"] = float(n_missing)
    return out


def describe_metrics(res, order="size"):
    """Metrics of ``describe`` predictions; see ``vlmcd_metrics``."""
    out = {}
    tp = fp = fn = 0
    per = {a: [0, 0, 0] for a in vlm_cd.ACTIONS}
    dist, vol, rot = ([], 0, 0), ([], 0, 0), ([], 0, 0)
    n_pred_dist = n_pred_rot = (
        0  # predicted moves that give a distance / a rotation_deg
    )
    pose_errs, pose_gt, pose_missing = [], 0, 0
    box_e, box_i, box_gt, box_missing = [], [], 0, 0
    ctr_e, ctr_pred, ctr_gt, ctr_missing = [], 0, 0, 0
    n_json = n_trunc = 0
    json_task = False
    n_grouped = n_ordered_preds = n_conc = n_pairs = n_exact = n_exact_preds = (
        n_self
    ) = n_self_preds = 0
    for pred, answers in res:
        pr, gr = vlm_cd.parse_describe_entries(pred), vlm_cd.parse_describe_entries(
            answers[0]
        )
        p = Counter((e["action"], e["category"]) for e in pr)
        g = Counter((e["action"], e["category"]) for e in gr)
        for key in set(p) | set(g):
            t = min(p[key], g[key])
            tp, fp, fn = tp + t, fp + p[key] - t, fn + g[key] - t
            per[key[0]][0] += t
            per[key[0]][1] += p[key] - t
            per[key[0]][2] += g[key] - t
        d = match_values(pr, gr, "distance_m", actions=("move",))
        v = match_values(pr, gr, "volume_m3", log=True)
        dist = (dist[0] + d[0], dist[1] + d[1], dist[2] + d[2])
        vol = (vol[0] + v[0], vol[1] + v[1], vol[2] + v[2])
        r = match_values(pr, gr, "rotation_deg", actions=("move",))
        rot = (rot[0] + r[0], rot[1] + r[1], rot[2] + r[2])
        n_pred_dist += sum(
            e["action"] == "move" and e["distance_m"] is not None for e in pr
        )
        n_pred_rot += sum(
            e["action"] == "move" and e["rotation_deg"] is not None for e in pr
        )
        pe, pg, pm = pose_metrics(pr, gr)
        pose_errs, pose_gt, pose_missing = (
            pose_errs + pe,
            pose_gt + pg,
            pose_missing + pm,
        )
        be, bi, bg, bm = bbox_pairs(pr, gr)
        box_e, box_i, box_gt, box_missing = (
            box_e + be,
            box_i + bi,
            box_gt + bg,
            box_missing + bm,
        )
        ce, cp, cg, cm = center_pairs(pr, gr)
        ctr_e, ctr_pred, ctr_gt, ctr_missing = ctr_e + ce, ctr_pred + cp, ctr_gt + cg, ctr_missing + cm
        if vlm_cd.is_json_answer(answers[0]):
            json_task = True
            n_json += vlm_cd.is_json_answer(pred)
            n_trunc += _truncated(pred)
        if order == "size" and pr:
            s = order_stats(pr, gr)
            n_ordered_preds += 1
            n_grouped += s["grouped"]
            n_conc += s["concordant"]
            n_pairs += s["pairs"]
            if s["pairs"]:
                n_exact_preds += 1
                n_exact += s["concordant"] == s["pairs"]
            if s["self_ok"] is not None:
                n_self_preds += 1
                n_self += s["self_ok"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out.update(
        change_precision=prec,
        change_recall=rec,
        change_f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    )
    for a, (t, f_p, f_n) in per.items():
        out[f"{a}_f1"] = 2 * t / (2 * t + f_p + f_n) if t + f_p + f_n else 0.0
    out.update(distance_metrics(*dist, n_pred=n_pred_dist))
    out.update(rotation_metrics(*rot, n_pred=n_pred_rot))
    out.update(pose_summary(pose_errs, pose_gt, pose_missing))
    out.update(bbox_summary(box_e, box_i, box_gt, box_missing))
    out.update(center_summary(ctr_e, ctr_pred, ctr_gt, ctr_missing))
    out.update(volume_metrics(*vol))
    if n_ordered_preds:
        out["order_grouped"] = n_grouped / n_ordered_preds
        if n_pairs:
            out["order_pair_acc"] = n_conc / n_pairs
            out["order_exact"] = n_exact / n_exact_preds
            out["order_pairs"] = float(n_pairs)
        if n_self_preds:
            out["order_follows_pred_volume"] = n_self / n_self_preds
    if json_task:
        out["json_valid"] = n_json / max(len(res), 1)
        out["json_truncated"] = n_trunc / max(len(res), 1)
    return out


def count_metrics(res):
    """Metrics of ``count`` predictions; see ``vlmcd_metrics``."""
    acts = vlm_cd.ACTIONS
    correct = {a: 0 for a in acts}
    abs_err = {a: 0.0 for a in acts}
    all_correct = parsed = n_json = 0
    json_task = False
    tot_err = []
    for pred, answers in res:
        p, g = vlm_cd.parse_count(pred), vlm_cd.parse_count(answers[0])
        ok = [p[a] == g[a] for a in acts]
        for a, o in zip(acts, ok):
            correct[a] += o
            abs_err[a] += abs((p[a] or 0) - (g[a] or 0))
        all_correct += all(ok)
        parsed += all(p[a] is not None for a in acts)
        tot_err.append(sum(p[a] or 0 for a in acts) - sum(g[a] or 0 for a in acts))
        if vlm_cd.is_json_answer(answers[0]):
            json_task = True
            n_json += vlm_cd.is_json_answer(pred)
    n = max(len(res), 1)
    out = {f"{a}_count_acc": correct[a] / n for a in acts}
    out.update({f"{a}_count_mae": abs_err[a] / n for a in acts})
    tot = np.array(tot_err, dtype=float) if tot_err else np.zeros(1)
    out.update(
        count_all_acc=all_correct / n,
        total_count_mae=float(np.mean(np.abs(tot))),
        total_count_bias=float(np.mean(tot)),
        count_parsed=parsed / n,
    )
    if json_task:
        out["json_valid"] = n_json / n
    return out


def vlmcd_metrics(dataset_name, res, order="size"):
    """Task metrics for ``vlmcd_<task>_<split>`` predictions.

    Parameters
    ----------
    dataset_name : str
    res : list of tuple
        ``(prediction, [answer])`` pairs, lower-cased.
    order : str
        ``VLMCD.ANSWER_ORDER`` the targets were built with; the ``order_*`` metrics are
        only computed for ``size``.

    Returns
    -------
    dict
        ``describe``:

        - ``change_precision`` / ``change_recall`` / ``change_f1``: micro scores over
          ``(action, class)`` pairs; ``move_f1`` / ``add_f1`` / ``remove_f1`` per action.
        - ``move_dist_*``, over moved objects whose true distance is given, each paired with
          a predicted move of the class (``match_values``): ``mae_m``, ``medae_m``,
          ``rmse_m``, ``bias_m`` (mean predicted minus true: > 0 overestimates),
          ``abs_rel`` (mean |error| / true), ``acc_<t>m`` (share of pairs within t m),
          ``pairs`` and ``missing`` (paired moves predicted without a distance).
        - ``move_dist_precision_<t>m`` / ``recall_<t>m`` / ``f1_<t>m`` (t in
          ``DIST_THRESHOLDS``): only moves that come with a distance are scored; a hit is a
          pair with an error <= t, precision is over the ``move_dist_pred`` predicted moves
          that give a distance, recall over the ``move_dist_gt`` true moves that have one
          (``threshold_prf``).
        - ``move_rot_*`` (``VLMCD.ANSWER_POSE`` orient / finalpose): ``mae_deg``, ``medae_deg``,
          ``acc_<t>deg`` (``ROT_THRESHOLDS``), and ``precision`` / ``recall`` / ``f1_<t>deg``
          (``ROT_F1_THRESHOLDS``) over moves that come with a ``rotation_deg``, as for distances.
        - ``bbox_*`` (``VLMCD.ANSWER_BBOX``), per state over true boxes paired by centre
          distance (``bbox_pairs``): ``center_mae_m`` / ``center_medae_m`` (centre error),
          ``iou_mean``, ``iou_acc_0.25`` / ``0.5``, ``pairs``, ``missing``.
        - ``center_*`` (``VLMCD.ANSWER_CENTER``), over true entries with a ``bbox_center``, paired
          with predicted entries of the same action and class (``center_pairs``): ``mae_m``,
          ``medae_m``, ``acc_<t>m``, ``<action>_mae_m`` (move / remove: before centre; add:
          after centre), ``precision`` / ``recall`` / ``f1_<t>m`` (``DIST_THRESHOLDS``; hit =
          pair within t m, over the ``center_pred`` predicted / ``center_gt`` true entries that
          give a centre), ``pairs``, ``missing``.
        - ``volume_*``, over true entries with a volume, paired with predicted entries of
          the same action and class: ``mae_log10`` / ``medae_log10`` / ``rmse_log10``
          (error in orders of magnitude), ``bias_log10`` (> 0 overestimates),
          ``abs_rel`` / ``med_abs_rel`` (|error| / true), ``acc_x<r>`` (share of pairs
          within a factor r), ``recall_x2`` (share of all true volumes found within a
          factor 2), ``spearman`` (rank correlation of predicted and true volumes over
          all pairs, >= 3 pairs), ``pairs``, ``missing``.
        - ``order_*`` (``order`` ``size``): ``grouped`` (share of predictions listing
          moved, then added, then removed), ``pair_acc`` (share of same-action pairs of
          matched entries in the true order, i.e. largest first; true ties skipped),
          ``exact`` (share of predictions with such pairs that order all of them right),
          ``pairs``, and ``follows_pred_volume`` (share of predictions whose own
          ``volume_m3`` values never increase within an action).
        - ``json_valid`` (share of predictions that parse as a whole) and
          ``json_truncated`` (share that start a JSON array but do not parse, usually the
          generation limit), for JSON targets.

        ``count``: ``<action>_count_acc`` and ``<action>_count_mae``, ``count_all_acc``
        (all three right), ``total_count_mae`` and ``total_count_bias`` (predicted minus
        true total), ``count_parsed`` (share with all three counts readable), and
        ``json_valid`` for JSON targets.
    """
    task = vlm_cd.dataset_task(dataset_name)
    if task == "describe":
        out = describe_metrics(res, order)
    elif task == "count":
        out = count_metrics(res)
    else:
        out = {}
    print(", ".join(f"{k}: {v:.4f}" for k, v in out.items()))
    return out
