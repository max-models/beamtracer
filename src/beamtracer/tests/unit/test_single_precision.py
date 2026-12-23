"""The float32 trace of the GPU tracer against the host tracer in double precision.

The whole GPU path (the CuPy code and the CUDA kernels) runs on the CPU, on cunumpy's fake
CuPy with emulated launches, in a child process per case; with a CUDA GPU the same checks
also run on it.
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy.kernel_testing import emulation_compiler, run_in_fake_cupy_subprocess

from beamtracer import BeamOptics, BeamOpticsConfig
from beamtracer.solver.device import TraceUnits, gpu_available, trace_precision
from beamtracer.tests.unit.test_beam_optics_3d import _quadrupole
from beamtracer.tests.unit.test_compiled_tracer import _cylindrical, _planar

CASES = {
    "planar": lambda: _planar(save_trajectories=7),
    "planar boris": lambda: _planar(integrator="boris"),
    "cylindrical": lambda: _cylindrical(),
    "cylindrical boris": lambda: _cylindrical(integrator="boris"),
    "quadrupole": lambda: _quadrupole(quarter=True),
}


def check(name: str, precision: str | None = None) -> None:
    """Run a case on the host and on the GPU path, and compare the two."""
    config: BeamOpticsConfig = CASES[name]()
    host = BeamOptics(config).run()
    gpu = BeamOptics(
        config.replace(tracer_device="gpu", tracer_precision=precision)
    ).run()
    a, b = host.state.trace, gpu.state.trace
    # float32 keeps the beam to about 1e-5 of its size, float64 to rounding
    rtol = 1e-10 if precision == "float64" else 1e-4
    np.testing.assert_array_equal(a.status, b.status)
    np.testing.assert_array_equal(a.electrode, b.electrode)
    assert a.steps == b.steps
    for x, y in (
        (host.state.charge_density, gpu.state.charge_density),
        (host.potential, gpu.potential),
    ):
        np.testing.assert_allclose(y, x, rtol=0, atol=rtol * np.abs(x).max())
    assert len(a.planes) > 0
    for p, q in zip(a.planes, b.planes, strict=True):
        assert p.current.size > 0
        np.testing.assert_array_equal(p.current, q.current)
        np.testing.assert_array_equal(p.direction, q.direction)
        for x, y in ((p.point, q.point), (p.velocity, q.velocity)):
            np.testing.assert_allclose(y, x, rtol=0, atol=rtol * np.abs(x).max())
    assert len(a.trajectories) == len(b.trajectories)
    for x, y in zip(a.trajectories, b.trajectories, strict=True):
        np.testing.assert_allclose(y, x, rtol=0, atol=rtol * np.abs(x).max())


def emulate(name: str, precision: str | None) -> None:
    """Check a case with the GPU path emulated (in a process with the fake CuPy)."""
    from cunumpy.kernel_testing import emulated_launches

    from beamtracer.solver import tracer, tracer3d

    tracer.gpu_available = tracer3d.gpu_available = lambda: True  # type: ignore[assignment]
    # a float promoted to double would undo the speed of the float32 trace
    with emulated_launches(options=("-Werror=double-promotion",)):
        check(name, precision)


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.parametrize("precision", ["float64", None])
@pytest.mark.parametrize("name", CASES)
def test_the_emulated_gpu_path_agrees_with_the_host_tracer(name, precision) -> None:
    run_in_fake_cupy_subprocess(
        "from beamtracer.tests.unit.test_single_precision import emulate; "
        f"emulate({name!r}, {precision!r})",
        env={"CUNUMPY_BACKEND": "numpy"},
    )


@pytest.mark.skipif(not gpu_available(), reason="CuPy and a CUDA GPU are needed")
@pytest.mark.parametrize("name", CASES)
def test_a_single_precision_gpu_trace_agrees_with_the_host_tracer(name) -> None:
    check(name)


def test_the_units_keep_electrons_in_strong_fields_in_range() -> None:
    """The square of an electron's acceleration in 1e9 V/m overflows a float32 in SI."""
    ratio, field, h = np.array([-1.7588e11]), 1e9, 1e-4
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(ratio[0] * field) ** 2)
    units = TraceUnits.cells(h, (0.0, 0.0, 0.0), ratio, np.array([1e-9]))
    assert abs(ratio[0]) * units.ratio * field == pytest.approx(h * field)
    x = np.array([[0.1], [0.2], [-0.3]])
    np.testing.assert_allclose(units.points(units.positions(x)), x, rtol=1e-14)


def test_float32_needs_the_gpu() -> None:
    with pytest.raises(ValueError, match="float32"):
        trace_precision("cpu", "float32")
    with pytest.raises(ValueError, match="precision must be one of"):
        trace_precision("gpu", "float16")
    with pytest.raises(ValueError, match="needs tracer_device='gpu'"):
        _planar(tracer_precision="float32")
    with pytest.raises(ValueError, match="tracer_precision must be"):
        _planar(tracer_device="gpu", tracer_precision="half")
