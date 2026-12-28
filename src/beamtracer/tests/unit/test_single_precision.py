"""The float32 trace of the GPU tracer against the host tracer in double precision.

The whole GPU path (the CuPy code and the CUDA kernels) runs on the CPU, on cunumpy's fake
CuPy with emulated launches, in a child process per case; with a CUDA GPU the same checks
also run on it.
"""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest
from cunumpy.kernel_testing import emulation_compiler, run_in_fake_cupy_subprocess

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    ObjectParams,
    RefinementParams,
    ShapeParams,
    Solenoid,
)
from beamtracer.solver.device import (
    BeamStart,
    KeptStart,
    TraceUnits,
    gpu_available,
    start_electrodes,
    trace_precision,
)
from beamtracer.tests.unit.test_beam_optics_3d import _diode, _quadrupole
from beamtracer.tests.unit.test_compiled_tracer import _cylindrical, _planar
from beamtracer.tests.unit.test_graded_mesh import _graded_planar
from beamtracer.tests.unit.test_mirror_faces import _strip
from beamtracer.tests.unit.test_refinement import BOXES, _refined
from beamtracer.tests.unit.test_symmetry_plane import _lens


def _light(config: BeamOpticsConfig) -> BeamOpticsConfig:
    """The beam with the electron's mass: at 3 to 14 keV its gamma is 1.006 to 1.03."""
    return config.replace(beams=[replace(b, mass=5.4858e-4) for b in config.beams])


def _solids(aperture: bool = False) -> BeamOpticsConfig:
    """Oblique, overlapping and joined electrodes, which the kernel can test itself.

    With ``aperture`` one more that it cannot: the trace pauses at every surface.
    """

    def electrode(kind: str, **geometry) -> ObjectParams:
        return ObjectParams(kind, "dirichlet", -500.0, **geometry)

    objects = {
        "cone": electrode("cone", start=(0.02, 0.0035, 0.0), end=(0.035, 0.005, 0.002), start_radius=0.0005, end_radius=0.004),
        "ball": electrode("sphere", midpoint=(0.035, 0.004, 0.0), radius=0.0036),
        "ring": electrode("tube", start=(0.05, 0.0, 0.0), end=(0.056, 0.0005, 0.0), inner_radius=0.0016, outer_radius=0.006),
        "cross": ObjectParams.union(
            [
                ShapeParams("cylinder", start=(0.07, -0.0013, -0.02), end=(0.07, -0.0008, 0.02), radius=0.0006),
                ShapeParams("cuboid", midpoint=(0.0702, 0.0, 0.0013), side_lengths=(0.003, 0.03, 0.0007)),
            ],
            -500.0,
        ),
    }  # fmt: skip
    if aperture:
        objects["plate"] = electrode(
            "aperture3d", axis="x", center_coords=(0.0, 0.0),
            vertices=((0.08, 0.0009), (0.083, 0.0012)),
            lower_bound=(0.08, -0.01, -0.01), upper_bound=(0.083, 0.01, 0.01),
        )  # fmt: skip
    return _quadrupole(quarter=False).replace(objects=objects)


CASES = {
    "planar": lambda: _planar(save_trajectories=7),
    "planar boris": lambda: _planar(integrator="boris"),
    "cylindrical": lambda: _cylindrical(),
    "cylindrical boris": lambda: _cylindrical(integrator="boris"),
    "relativistic": lambda: _light(_planar(relativistic=True)),
    "refined planar": lambda: _refined(_planar(), BOXES["planar"]),
    "refined cylindrical": lambda: _refined(_cylindrical(), BOXES["cylindrical"]),
    "graded": lambda: _graded_planar(),
    "symmetry plane": lambda: _lens(full=False),
    "mirror faces": lambda: _strip(iterations=2, diagnostic_planes=[4e-3]),
    "quadrupole": lambda: _quadrupole(quarter=True),
    "refined diode": lambda: _diode(three=True).replace(
        iterations=2,
        refinement=[RefinementParams(1, (3e-3, 0.0, 0.0), (7e-3, 2e-3, 1e-3))],
    ),
    "magnetic quadrupole": lambda: _quadrupole(quarter=False).replace(
        solenoids=[Solenoid(centre=0.05, length=0.03, radius=0.02, peak=0.4)]
    ),
    "solids": lambda: _solids(),
    "solids and an aperture": lambda: _solids(aperture=True),
    "self field": lambda: _quadrupole(quarter=True).replace(self_magnetic_field=True),
}


class _Counted:
    """A kernel that counts its launches."""

    def __init__(self, kernel) -> None:
        self.kernel, self.launches = kernel, 0

    def __call__(self, *args) -> None:
        self.launches += 1
        self.kernel(*args)

    def __getattr__(self, name):
        return getattr(self.kernel, name)


def _check_launches(model: BeamOptics, one: bool) -> None:
    """A trace whose kernel can test the electrodes is one launch, others are more."""
    from beamtracer.solver import tracer3d

    kernel = tracer3d.trace_trajectories_3d
    counted = tracer3d.trace_trajectories_3d = _Counted(kernel)
    try:
        model.tracer.trace(model._particles(update=False)[0])
    finally:
        tracer3d.trace_trajectories_3d = kernel
    assert counted.launches == 1 if one else counted.launches > 1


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
    if "solids" in name:
        assert set(np.unique(a.electrode)) == set(range(-1, len(config.objects)))
        _check_launches(gpu, one="aperture" not in name)
    np.testing.assert_array_equal(a.status, b.status)
    np.testing.assert_array_equal(a.electrode, b.electrode)
    assert a.steps == b.steps
    rho, other = host.state.charge_density, gpu.state.charge_density
    np.testing.assert_allclose(other, rho, rtol=0, atol=rtol * np.abs(rho).max())
    assert other.sum() == pytest.approx(rho.sum(), rel=rtol)
    np.testing.assert_allclose(
        gpu.potential, host.potential, rtol=0, atol=rtol * np.abs(host.potential).max()
    )
    if a.current_density is not None:
        scale = np.abs(a.current_density).max()
        np.testing.assert_allclose(
            b.current_density, a.current_density, rtol=0, atol=rtol * scale
        )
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


#: The cases that a pull request into devel runs, in 2D and 3D.
FAST_CASES = ("planar", "solids")


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.parametrize(
    ("name", "precision"),
    [
        pytest.param(name, None, marks=() if name in FAST_CASES else pytest.mark.slow)
        for name in CASES
    ]
    + [
        pytest.param(name, "float64", marks=pytest.mark.slow)
        for name in ("planar", "cylindrical", "self field", "solids")
    ],
)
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


def test_a_start_off_the_mesh_is_left_to_the_exact_test() -> None:
    """Beside a cell inside an electrode a point off the mesh is not in the electrode."""
    cells = np.array([[0, -1], [-1, -1]])
    subcells = np.full(16, 5)
    index = (np.array([0.5, -0.5, 1.5]), np.array([0.5, 0.5, 0.5]))
    found, cut = start_electrodes(index, cells, subcells, 4)
    np.testing.assert_array_equal(found, [5, -1, -1])
    np.testing.assert_array_equal(cut, [1])


def test_a_kept_beam_is_ordered_by_the_steps_of_its_last_trace() -> None:
    beam = BeamOptics(_planar())._particles(update=False)[0]
    start = BeamStart(**dict.fromkeys(f.name for f in fields(BeamStart)))
    start = replace(start, active=np.array([0, 2, 3, 4]))
    kept = KeptStart()
    kept.order(np.arange(5))  # nothing kept yet
    kept.get(beam, (), lambda: start)
    kept.order(np.array([7, 99, 1, 9, 3]))
    np.testing.assert_array_equal(kept.get(beam, (), None).active, [3, 0, 4, 2])
    kept.order(np.arange(5))
    np.testing.assert_array_equal(kept.get(beam, (), None).active, [4, 3, 2, 0])


def test_a_beam_is_moved_to_the_device_once_and_not_changed_in_place() -> None:
    beam = BeamOptics(_planar())._particles(update=False)[0]
    made = []

    def make():
        made.append(None)
        return object()

    kept = KeptStart()
    start = kept.get(beam, (True,), make)
    assert kept.get(beam, (True,), make) is start
    with pytest.raises(ValueError, match="read-only"):
        beam.current[0] = 1.0
    assert kept.get(beam, (False,), make) is not start  # other settings
    beam.current = 2.0 * beam.current
    kept.get(beam, (False,), make)
    assert len(made) == 3
