"""How the work of a trace is shared among OpenMP threads and MPI ranks.

The trajectories of a beam differ in length, in the extraction from a plasma by orders of
magnitude, and their velocities come from a Sobol sequence, in which every ``2^k``-th
sample falls in the same part of velocity space. Dealt out round robin, the threads and
the ranks would each get a biased sample of the beam and wait for the slowest.
`deal_shuffled` breaks that pattern, and `deal_by_cost` uses the steps of an earlier trace
of the same beam: the Vlasov iteration traces it again and again in nearly the same field.
Both are deterministic, so a run repeats to the last bit on the same threads and ranks.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cunumpy as xp
import numpy as np
from maybempi import MPI
from threadpoolctl import ThreadpoolController

from beamtracer.kernels.sum_slabs import kernel as sum_slabs

__all__ = [
    "add_slabs",
    "deal_by_cost",
    "deal_shuffled",
    "map_chunks",
    "num_threads",
    "one_blas_thread",
    "share_of",
    "trace_order",
    "usable_cores",
]

#: Cells per task of `map_chunks`: small enough for the arrays to stay in the cache, large
#: enough for NumPy to spend its time outside the interpreter lock.
CHUNK = 2048


def share_of(n: int, rank: int, size: int) -> slice:
    """The share of ``rank`` of ``n`` items among ``size`` ranks: contiguous, in rank order."""
    return slice(rank * n // size, (rank + 1) * n // size)


def deal_shuffled(n: int, workers: int) -> np.ndarray:
    """The order that deals ``n`` items to ``workers``, every round in a new random order.

    Worker ``w`` takes the entries ``order[w::workers]``: one item of every ``workers``
    consecutive ones, whatever pattern their costs follow. The seed is fixed, so every
    call and every rank gets the same order.

    Examples:
        >>> order = deal_shuffled(7, 3)
        >>> sorted(order[:3].tolist()), sorted(order[3:6].tolist()), order[6:].tolist()
        ([0, 1, 2], [3, 4, 5], [6])
    """
    k = np.arange(n, dtype=np.int64)
    if workers < 2:
        return k
    whole = n - n % workers
    rounds = k[:whole].reshape(-1, workers)
    k[:whole] = np.random.default_rng(0).permuted(rounds, axis=1).ravel()
    return k


def deal_by_cost(cost: np.ndarray, workers: int) -> np.ndarray:
    """The order that deals items of known ``cost`` evenly to ``workers``.

    Worker ``w`` takes the entries ``order[w::workers]``: the items by decreasing cost,
    dealt in serpentine rounds (``0, 1, 2``, then ``2, 1, 0``), so the workers' totals
    differ by less than the largest cost.

    Examples:
        >>> deal_by_cost(np.array([1, 9, 5, 7, 2, 4]), 2).tolist()
        [1, 3, 5, 2, 4, 0]
    """
    order = np.argsort(-np.asarray(cost), kind="stable").astype(np.int64)
    if workers < 2:
        return order
    whole = order.size - order.size % workers
    rounds = order[:whole].reshape(-1, workers)
    rounds[1::2] = rounds[1::2, ::-1].copy()
    return order


def trace_order(
    active: np.ndarray, steps: np.ndarray, last_steps: np.ndarray | None, threads: int
) -> np.ndarray:
    """The trajectories ``active`` in the order that shares their steps among ``threads``.

    Thread ``t`` traces every ``threads``-th one from ``t``. ``last_steps`` are the steps
    every trajectory took in an earlier trace of the same beam (``None``: not known) and
    ``steps`` those it has already taken in this one.
    """
    if last_steps is None:
        return active[deal_shuffled(active.size, threads)]
    return active[deal_by_cost(last_steps[active] - steps[active], threads)]


def add_slabs(slabs: Any) -> Any:
    """The sum of the threads' grids ``slabs`` ``(threads, nodes)``, on their device."""
    if slabs.shape[0] == 1:
        return slabs[0]
    # of the slabs' own kind: a trace on the CPU has host arrays whatever the backend is
    total = xp.get_array_module(slabs).empty_like(slabs[0])
    sum_slabs(slabs, slabs.shape[0], total)
    return total


def usable_cores() -> int:
    """The cores this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        return os.cpu_count() or 1


def num_threads(comm: Any = None) -> int:
    """The OpenMP threads of this process: ``OMP_NUM_THREADS``, else its share of the cores.

    With a communicator ``comm`` of several ranks (collective) every core is divided among
    the ranks of its node that may run on it, so ranks that are not bound to cores of their
    own do not each start a thread on every core.
    """
    value = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    given = int(value) if value.isdigit() else 0
    if comm is None or comm.Get_size() < 2:
        return given if given > 0 else usable_cores()
    # every rank takes part, whatever its own environment says
    node = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        cores = list(range(os.cpu_count() or 1))
    ranks_on = np.bincount(np.concatenate(node.allgather(cores)).astype(np.int64))
    node.Free()
    if given > 0:
        return given
    return max(1, int(np.sum(1.0 / ranks_on[cores]) + 1e-9))


@functools.cache
def _thread_pools() -> ThreadpoolController:
    """The thread pools of the loaded libraries (finding them takes milliseconds)."""
    return ThreadpoolController()


def one_blas_thread() -> Any:
    """A context that runs BLAS on one thread.

    For the Krylov loops of the field solve: their dot products and norms gain nothing
    from threads, and OpenBLAS's threads go on spinning on the cores that the OpenMP
    threads of the multigrid cycle need, which made a 3D solve slower on 4 cores than on 1.
    """
    return _thread_pools().limit(limits=1, user_api="blas")


def map_chunks(
    function: Callable[..., np.ndarray], arrays: Sequence[np.ndarray], threads: int
) -> np.ndarray:
    """``function(*arrays)`` in chunks of the first axis, on ``threads`` Python threads.

    ``function`` acts on every item alone and spends its time in NumPy, which releases the
    interpreter lock; the parts are joined in order, so the result is that of one call.
    """
    n = len(arrays[0])
    if n <= CHUNK:
        return function(*arrays)
    chunks = [tuple(a[k : k + CHUNK] for a in arrays) for k in range(0, n, CHUNK)]
    # the active backend is process-wide: set here, the electrodes' own switches to NumPy
    # inside the threads change nothing and cannot restore another one under each other
    with (
        xp.use_backend("numpy"),
        ThreadPoolExecutor(max(1, min(threads, len(chunks)))) as pool,
    ):
        return np.concatenate(list(pool.map(lambda c: function(*c), chunks)), axis=0)
