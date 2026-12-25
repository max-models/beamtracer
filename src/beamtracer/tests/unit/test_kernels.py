"""The ``staggered_field_2d``, ``deposit_trajectories_2d`` and ``sum_slabs`` kernels.

Their Pyccel (or Python), NumPy and CUDA versions against each other; the CUDA version runs
on the CPU through cunumpy's emulator (skipped without a C++ compiler).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

from beamtracer.kernels import catalog
from beamtracer.kernels.catalog import KERNEL_NAMES, KERNELS

NAMES = ("staggered_field_2d", "deposit_trajectories_2d", "sum_slabs")


def _cases(name, rng):
    """Arguments of kernel ``name`` and the indices of its output arrays."""
    n = 257
    if name == "staggered_field_2d":
        nx, ny = 9, 7
        fx, fy = rng.normal(size=(nx + 1, ny)), rng.normal(size=(nx, ny + 1))
        # inside, on and beyond the mesh (extrapolated)
        px = rng.uniform(-0.3, 0.3 + 8 * 0.1, n)
        py = rng.uniform(-0.3, 0.3 + 6 * 0.1, n)
        return [px, py, fx, fy, 0.0, 0.0, 0.1, np.zeros(n), np.zeros(n)], (7, 8)
    if name == "sum_slabs":
        # more nodes than one block of the Pyccel version, and not a whole number of them
        return [rng.normal(size=(5, 5000)), 3, np.full(5000, np.nan)], (2,)
    nx, ny = 9, 7
    px = rng.uniform(-0.2, 1.0, n)
    py = rng.uniform(-0.1, 0.8, n)
    q = rng.normal(size=n)
    return [px, py, q, 0.0, 0.0, 0.1, 0, np.zeros((nx, ny))], (7,)


def _run(implementation, args):
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    implementation(*args)
    return args


def test_the_catalog_has_every_kernel():
    # the trace kernels are tested in test_compiled_tracer and test_tracer3d
    assert set(KERNEL_NAMES) == {
        *NAMES,
        "trace_trajectories_2d",
        "trace_trajectories_3d",
    }
    assert all(KERNELS[name] is not None for name in KERNEL_NAMES)


def test_every_kernel_has_a_cuda_version():
    folder = Path(catalog.__file__).parent
    on_disk = {path.parent.name for path in folder.glob("*/*_pyccel.py")}
    assert on_disk == set(KERNEL_NAMES)
    assert [name for name in KERNEL_NAMES if not KERNELS[name].has_cuda] == []


@pytest.mark.parametrize("threads", [1, 2, 7])
def test_the_sum_of_the_slabs_does_not_depend_on_the_threads(threads):
    slabs = np.random.default_rng(1).normal(size=(4, 6001))
    expected, total = np.zeros(6001), np.zeros(6001)
    KERNELS["sum_slabs"](slabs, 1, expected)
    KERNELS["sum_slabs"](slabs, threads, total)
    np.testing.assert_array_equal(total, expected)
    np.testing.assert_allclose(total, slabs.sum(axis=0), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cylindrical", [0, 1])
def test_host_versions_agree(name, cylindrical):
    args, outputs = _cases(name, np.random.default_rng(4))
    if name == "deposit_trajectories_2d":
        args[6] = cylindrical
    elif cylindrical:
        pytest.skip("only the deposit has a cylindrical variant")
    host = KERNELS[name].host_kernel.kernel
    expected = _run(host.python, args)
    for implementation in (host.get("numpy"), KERNELS[name]):
        result = _run(implementation, args)
        for i in outputs:
            np.testing.assert_allclose(result[i], expected[i], rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.parametrize("name", NAMES)
def test_cuda_version_agrees(name):
    args, outputs = _cases(name, np.random.default_rng(5))
    expected = _run(KERNELS[name].host_kernel.kernel.python, args)
    result = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    emulate_cuda_kernel(KERNELS[name].cuda_kernel, *result, n_threads=args[0].shape[-1])
    for i in outputs:
        np.testing.assert_allclose(result[i], expected[i], rtol=1e-13, atol=1e-13)


def test_deposit_conserves_charge():
    args, _ = _cases("deposit_trajectories_2d", np.random.default_rng(6))
    result = _run(KERNELS["deposit_trajectories_2d"], args)
    assert result[7].sum() == pytest.approx(args[2].sum(), abs=1e-12)
