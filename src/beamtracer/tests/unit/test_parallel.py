"""How a trace's work is shared: the deals of the trajectories, the chunks, the threads."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from beamtracer import BeamOptics
from beamtracer.solver import parallel
from beamtracer.solver.mesh import FaceCondition, IonOpticsMesh
from beamtracer.solver.parallel import (
    CHUNK,
    add_slabs,
    deal_by_cost,
    deal_shuffled,
    map_chunks,
    num_threads,
    trace_order,
    usable_cores,
)
from beamtracer.solver.poisson import IonOpticsPoisson
from beamtracer.solver.tracer import _gaussian_samples
from beamtracer.tests.unit.test_beam_optics import _extraction


def _efficiency(cost: np.ndarray, order: np.ndarray, workers: int) -> float:
    loads = [cost[order[w::workers]].sum() for w in range(workers)]
    return float(np.mean(loads) / np.max(loads))


@pytest.mark.parametrize("workers", [1, 2, 3, 8])
@pytest.mark.parametrize("n", [0, 1, 7, 100])
def test_every_item_is_dealt_once(n, workers) -> None:
    cost = np.random.default_rng(0).integers(0, 50, n)
    for order in (deal_shuffled(n, workers), deal_by_cost(cost, workers)):
        np.testing.assert_array_equal(np.sort(order), np.arange(n))


def test_the_shuffled_deal_gives_every_worker_one_of_each_round() -> None:
    n, workers = 26, 4
    order = deal_shuffled(n, workers)
    np.testing.assert_array_equal(order, deal_shuffled(n, workers))
    whole = order[:24].reshape(-1, workers)
    np.testing.assert_array_equal(np.sort(whole, axis=1), np.arange(24).reshape(-1, 4))
    np.testing.assert_array_equal(order[24:], [24, 25])
    assert np.unique(whole - np.arange(24).reshape(-1, 4), axis=0).shape[0] > 1


@pytest.mark.parametrize("workers", [2, 7, 16])
def test_the_deal_by_cost_differs_by_less_than_the_largest(workers) -> None:
    cost = np.random.default_rng(1).lognormal(3.0, 1.5, 1000)
    order = deal_by_cost(cost, workers)
    loads = [cost[order[w::workers]].sum() for w in range(workers)]
    assert max(loads) - min(loads) < cost.max()


def test_a_sobol_beam_is_shared_evenly() -> None:
    """In turn every 16th trajectory has nearly the same velocity; the deals mix them."""
    velocity = _gaussian_samples(16384, "sobol")
    for component in range(3):
        steps = np.rint(100.0 * np.exp(0.5 * velocity[:, component])).astype(np.int64)
        for workers in (4, 16):
            if component == 0:
                assert _efficiency(steps, np.arange(steps.size), workers) < 0.8
            shuffled = _efficiency(steps, deal_shuffled(steps.size, workers), workers)
            assert shuffled > 0.95
            assert _efficiency(steps, deal_by_cost(steps, workers), workers) > 0.99


def test_a_trace_leaves_its_steps_for_the_next() -> None:
    model = BeamOptics(_extraction(1.0).replace(iterations=2)).run()
    beam, _ = model._beam(False)
    steps = model.tracer.last_steps
    assert steps is not None and steps.size == len(beam)
    assert steps.max() == model.state.trace.steps
    # another beam: the steps of the last one do not apply
    fewer = model.tracer.trace(beam.subset(np.arange(10)))
    assert fewer.status.size == 10
    np.testing.assert_array_equal(model.tracer.last_steps, steps[:10])


def test_the_order_of_resumed_trajectories_counts_the_steps_left() -> None:
    last = np.array([10, 100, 50, 60])
    steps = np.array([0, 95, 0, 0])
    order = trace_order(np.array([0, 1, 2, 3]), steps, last, 1)
    np.testing.assert_array_equal(order, [3, 2, 0, 1])
    np.testing.assert_array_equal(trace_order(np.array([5, 7]), steps, None, 1), [5, 7])


def test_the_beam_is_seeded_once_and_read_only() -> None:
    model = BeamOptics(_extraction(1.0))
    beam, j_over_v = model._beam(True)
    again, same = model._beam(True)
    assert again is beam and same == j_over_v
    with pytest.raises(ValueError, match="read-only"):
        beam.position[0, 0] = 1.0


@pytest.mark.parametrize("n", [0, 5, CHUNK, 3 * CHUNK + 1])
def test_chunks_join_in_order(n) -> None:
    a = np.arange(n, dtype=float)
    result = map_chunks(lambda x, y: np.stack([x, x * y], axis=1), (a, a + 1.0), 4)
    np.testing.assert_array_equal(result, np.stack([a, a * (a + 1.0)], axis=1))


def test_chunks_keep_the_active_backend() -> None:
    """The electrodes switch to NumPy inside every thread; the caller's backend stays."""

    def inside(x: np.ndarray) -> np.ndarray:
        with xp.use_backend("numpy"):
            assert xp.get_backend() == "numpy"
            return np.asarray(x) > 0.5

    before = xp.get_backend()
    for _ in range(5):
        map_chunks(inside, (np.random.default_rng(0).random(20 * CHUNK),), 8)
        assert xp.get_backend() == before


def test_the_threads_are_the_variable_or_the_cores(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")
    assert num_threads() == 3
    for value in ("", "0", "many"):
        monkeypatch.setenv("OMP_NUM_THREADS", value)
        assert num_threads() == usable_cores()


def test_unbound_ranks_of_a_node_divide_its_cores(monkeypatch) -> None:
    class Node:
        """Three ranks: two on cores 0-3, one on cores 2-7."""

        def __init__(self, cores):
            self.cores = cores

        def Get_size(self):
            return 3

        def Split_type(self, _):
            return self

        def allgather(self, cores):
            assert cores == self.cores
            return [[0, 1, 2, 3], [0, 1, 2, 3], [2, 3, 4, 5, 6, 7]]

        def Free(self):
            pass

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    for cores, threads in (([0, 1, 2, 3], 1), ([2, 3, 4, 5, 6, 7], 4)):
        monkeypatch.setattr(
            parallel.os, "sched_getaffinity", lambda _, c=cores: set(c), raising=False
        )
        assert num_threads(Node(cores)) == threads


def _blas_threads() -> list[int]:
    return [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]


def test_the_field_solve_runs_blas_on_one_thread(monkeypatch) -> None:
    """Spinning BLAS threads would take the cores of the multigrid cycle's threads."""
    zero = FaceCondition("dirichlet", 0.0)
    mesh = IonOpticsMesh((9, 9), (0.0, 0.0), 0.1, faces={"x_min": zero, "x_max": zero})
    poisson = IonOpticsPoisson(mesh)
    seen = []
    solve = poisson._solve

    def spy(*args):
        seen.append(_blas_threads())
        return solve(*args)

    monkeypatch.setattr(poisson, "_solve", spy)
    with threadpool_limits(2, user_api="blas"):
        before = _blas_threads()
        poisson.solve(np.ones(mesh.shape))
        assert _blas_threads() == before
    assert seen == [[1] * len(before)]


def test_the_slabs_of_the_host_are_added_there() -> None:
    """A trace on the CPU has host arrays also when CuPy is the active backend."""
    slabs = np.random.default_rng(0).random((3, 5000))
    total = add_slabs(slabs)
    assert isinstance(total, np.ndarray)
    np.testing.assert_allclose(total, slabs.sum(axis=0), rtol=1e-14)
    assert add_slabs(slabs[:1]).base is slabs
