"""Scheduled task mix for VLM-CD training (``cfg.VLMCD.TASK_SCHEDULE``).

By default the train datasets (e.g. ``vlmcd_describe_train`` and ``vlmcd_count_train``) are
concatenated and shuffled uniformly, so each task's share of the samples is its share of the
pool (50/50 for describe + count). With a task schedule, every training sample first draws a
task with the probabilities the schedule gives at the current iteration, then the next example
of that task (each task cycles through its own random permutations, so its examples are seen
evenly).

The schedule is piecewise linear: ``ITERS`` are knot iterations, ``SHARES`` the share of each
task in ``TASKS`` at each knot (normalised to sum to 1); before the first knot and after the
last one the share stays constant. For example, count 40% -> 5% over 40k iterations::

    VLMCD.TASK_SCHEDULE.TASKS    ("count", "describe")
    VLMCD.TASK_SCHEDULE.ITERS    (0, 40000)
    VLMCD.TASK_SCHEDULE.SHARES   ((0.4, 0.6), (0.05, 0.95))

The sampler maps its position in the global sample stream to an iteration (``SOLVER.IMS_PER_BATCH``
samples per iteration) and, after a resume, is told the start iteration by
``Trainer.resume_or_load`` (``set_start_iter``) before the dataloader workers start.
"""

import itertools
import logging
from typing import Optional, Sequence

import numpy as np
from torch.utils.data.sampler import Sampler

from detectron2.utils import comm

logger = logging.getLogger(__name__)


def schedule_enabled(cfg):
    """True when ``cfg.VLMCD.TASK_SCHEDULE.ITERS`` is set."""
    vc = cfg.get("VLMCD")
    ts = vc.get("TASK_SCHEDULE") if vc is not None else None
    return ts is not None and len(tuple(ts.ITERS)) > 0


def parse_schedule(tasks, iters, shares):
    """Validate a schedule and return it as arrays.

    Parameters
    ----------
    tasks : sequence of str
        Task names, e.g. ``("count", "describe")``.
    iters : sequence of int
        Knot iterations, strictly increasing.
    shares : sequence of sequence of float
        One row per knot, one non-negative weight per task.

    Returns
    -------
    tuple
        ``(tasks, iters, shares)``: list of str, int array ``[K]``, float array ``[K, T]`` with
        rows summing to 1.
    """
    tasks = list(tasks)
    iters = np.asarray(list(iters), dtype=np.int64)
    shares = np.asarray([list(s) for s in shares], dtype=np.float64)
    if len(tasks) == 0 or len(set(tasks)) != len(tasks):
        raise ValueError(f"TASK_SCHEDULE.TASKS must be distinct task names, got {tasks}")
    if iters.ndim != 1 or len(iters) == 0:
        raise ValueError(f"TASK_SCHEDULE.ITERS must be a non-empty list of iterations, got {iters}")
    if np.any(np.diff(iters) <= 0):
        raise ValueError(f"TASK_SCHEDULE.ITERS must be strictly increasing, got {iters.tolist()}")
    if shares.shape != (len(iters), len(tasks)):
        raise ValueError(
            f"TASK_SCHEDULE.SHARES must have one row per ITERS knot ({len(iters)}) and one value "
            f"per task in TASKS ({len(tasks)}), got shape {shares.shape}")
    if np.any(shares < 0) or np.any(shares.sum(1) <= 0):
        raise ValueError(f"TASK_SCHEDULE.SHARES rows must be non-negative with a positive sum, got {shares.tolist()}")
    return tasks, iters, shares / shares.sum(1, keepdims=True)


def task_shares_at(iteration, iters, shares):
    """Each task's share at ``iteration`` (linear between knots, constant outside them).

    Parameters
    ----------
    iteration : int
    iters, shares : np.ndarray
        From :func:`parse_schedule`.

    Returns
    -------
    np.ndarray
        ``[T]`` probabilities summing to 1.
    """
    p = np.array([np.interp(iteration, iters, shares[:, t]) for t in range(shares.shape[1])])
    return p / p.sum()


def schedule_from_cfg(cfg):
    """``parse_schedule`` applied to ``cfg.VLMCD.TASK_SCHEDULE``."""
    ts = cfg.VLMCD.TASK_SCHEDULE
    return parse_schedule(ts.TASKS, ts.ITERS, ts.SHARES)


class TaskScheduleSampler(Sampler):
    """Infinite index stream whose task mix follows a schedule over training iterations.

    Like detectron2's ``TrainingSampler``, every rank (and every dataloader worker, through
    ``ToIterableDataset``) generates the same global stream from a shared seed and keeps its own
    slice of it, so the global sample ``s`` belongs to iteration ``start_iter + s // samples_per_iter``.
    """

    def __init__(
        self,
        task_indices: Sequence[np.ndarray],
        iters: np.ndarray,
        shares: np.ndarray,
        samples_per_iter: int,
        start_iter: int = 0,
        seed: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        task_indices : sequence of np.ndarray
            Dataset indices of each task, in the schedule's task order.
        iters, shares : np.ndarray
            From :func:`parse_schedule`.
        samples_per_iter : int
            Samples per training iteration over all ranks (``SOLVER.IMS_PER_BATCH``).
        start_iter : int
            Iteration of the first sample (set after a resume with :meth:`set_start_iter`).
        seed : int, optional
            Shared shuffle seed; a random seed shared among ranks when None.
        """
        if len(task_indices) != shares.shape[1]:
            raise ValueError("one index array per scheduled task is needed")
        for i, idx in enumerate(task_indices):
            if len(idx) == 0:
                raise ValueError(f"scheduled task {i} has no training examples")
        self._task_indices = [np.asarray(idx, dtype=np.int64) for idx in task_indices]
        self._iters = iters
        self._shares = shares
        self._samples_per_iter = int(samples_per_iter)
        self._start_iter = int(start_iter)
        if seed is None:
            seed = comm.shared_random_seed()
        self._seed = int(seed)
        self._rank = comm.get_rank()
        self._world_size = comm.get_world_size()

    def set_start_iter(self, start_iter: int):
        """Iteration the stream starts at (call before the dataloader iterator is created)."""
        self._start_iter = int(start_iter)

    def __iter__(self):
        yield from itertools.islice(self._infinite_indices(), self._rank, None, self._world_size)

    def _task_stream(self, t, rng):
        idx = self._task_indices[t]
        while True:
            yield from idx[rng.permutation(len(idx))].tolist()

    def _infinite_indices(self):
        task_rng = np.random.default_rng(self._seed)
        streams = [self._task_stream(t, np.random.default_rng([self._seed, t + 1]))
                   for t in range(len(self._task_indices))]
        s = 0
        while True:
            # The share is constant within an iteration: compute it once per iteration.
            p = task_shares_at(self._start_iter + s // self._samples_per_iter, self._iters, self._shares)
            for _ in range(self._samples_per_iter):
                t = task_rng.choice(len(p), p=p)
                yield next(streams[t])
                s += 1


def build_task_schedule_sampler(cfg, dataset_names, concat_dataset):
    """The scheduled sampler for the train ``ConcatDataset`` built from ``dataset_names``.

    Parameters
    ----------
    cfg : CfgNode
    dataset_names : sequence of str
        The train datasets in ``concat_dataset`` order (``vlmcd_<task>_<split>``).
    concat_dataset : torch.utils.data.ConcatDataset
        One sub-dataset per name.

    Returns
    -------
    TaskScheduleSampler
    """
    from qwen3d.data_video.datasets.vlm_cd import dataset_task

    tasks, iters, shares = schedule_from_cfg(cfg)
    if len(dataset_names) != len(concat_dataset.datasets):
        raise ValueError(f"{len(dataset_names)} train dataset names for {len(concat_dataset.datasets)} datasets")
    bounds = [0] + list(concat_dataset.cumulative_sizes)
    per_task = {t: [] for t in tasks}
    for i, name in enumerate(dataset_names):
        if not name.startswith("vlmcd_"):
            raise ValueError(f"VLMCD.TASK_SCHEDULE only supports vlmcd_* train datasets, got {name}")
        task = dataset_task(name)
        if task not in per_task:
            raise ValueError(f"train dataset {name} has task {task!r}, not in TASK_SCHEDULE.TASKS {tasks}")
        per_task[task].append(np.arange(bounds[i], bounds[i + 1]))
    missing = [t for t, v in per_task.items() if not v]
    if missing:
        raise ValueError(f"TASK_SCHEDULE.TASKS {missing} have no train dataset in DATASETS.TRAIN {list(dataset_names)}")
    task_indices = [np.concatenate(per_task[t]) for t in tasks]

    seed = None if cfg.SEED is None or cfg.SEED < 0 else cfg.SEED
    sampler = TaskScheduleSampler(task_indices, iters, shares,
                                  samples_per_iter=cfg.SOLVER.IMS_PER_BATCH, seed=seed)
    knots = ", ".join(f"iter {int(it)}: " + "/".join(f"{t} {s:.0%}" for t, s in zip(tasks, row))
                      for it, row in zip(iters, shares))
    logger.info(f"VLMCD task schedule ({', '.join(f'{t}: {len(x)} examples' for t, x in zip(tasks, task_indices))}): {knots}")
    return sampler
