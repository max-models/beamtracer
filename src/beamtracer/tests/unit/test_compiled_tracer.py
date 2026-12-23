"""The compiled tracer (the ``trace_trajectories_2d`` kernel) against the NumPy one.

Both take the same Runge--Kutta steps, so they agree to rounding: the same statuses, the
same crossings in the same order and the same charge densities. The kernel's own versions
(Pyccel, uncompiled Python, CUDA on the CPU emulator) agree with each other.
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    BeamSpecies,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
)
from beamtracer.kernels.trace_trajectories_2d import kernel
from beamtracer.sections import ObjectParams
from beamtracer.solver import (
    AxisymmetricMagneticField,
    BeamParticles,
    BeamTracer,
    FaceCondition,
    IonOpticsMesh,
    StaggeredElectricField,
)
from beamtracer.solver.tracer import share_of
from beamtracer.tests.unit.test_beam_optics import _extraction

pytestmark = pytest.mark.skipif(
    not BeamTracer.compiled_available(), reason="Pyccel is not available"
)


def _planar(**settings) -> BeamOpticsConfig:
    """IBSimu's vlasov2d: protons from a slit through three electrodes, coarse."""
    neumann = FieldBoundaryCondition.neumann(0.0)
    return BeamOpticsConfig(
        grid=GridParams(num_gridpoints=(121, 51), upper_bound=(0.12, 0.05)),
        objects={
            "plasma": ObjectParams(
                type="rectangle",
                midpoint=(0.01, 0.034),
                side_lengths=(0.02, 0.032),
                bc_type="dirichlet",
                bc_value=-3000.0,
            ),
            "puller": ObjectParams(
                type="rectangle",
                midpoint=(0.035, 0.035),
                side_lengths=(0.01, 0.03),
                bc_type="dirichlet",
                bc_value=-14000.0,
            ),
            "ground": ObjectParams(
                type="polygon",
                vertices=(
                    (0.06, 0.04),
                    (0.08, 0.03),
                    (0.12, 0.03),
                    (0.12, 0.05),
                    (0.06, 0.05),
                ),
                bc_type="dirichlet",
                bc_value=-1000.0,
            ),
        },  # fmt: skip
        bcs_field=FieldBCs(
            x_lower=FieldBoundaryCondition.dirichlet(-3000.0),
            x_upper=FieldBoundaryCondition.dirichlet(-1000.0),
            y_lower=neumann,
            y_upper=neumann,
        ),
        beams=[
            BeamSpecies(
                "H+",
                50.0,
                (0.0, 0.0),
                (0.0, 0.012),
                mass=1.0,
                energy=3000.0,
                transverse_temperature=0.0,
                num_particles=300,
            )
        ],  # fmt: skip
        iterations=3,
        tolerance=0.0,
        diagnostic_planes=[0.05, 0.115],
        **settings,
    )


def _run(config: BeamOpticsConfig, compiled: bool) -> BeamOptics:
    model = BeamOptics(config)
    model.tracer.compiled = compiled
    return model.run()


def _assert_same(a: BeamOptics, b: BeamOptics) -> None:
    ta, tb = a.state.trace, b.state.trace
    np.testing.assert_array_equal(ta.status, tb.status)
    np.testing.assert_array_equal(ta.electrode, tb.electrode)
    assert ta.steps == tb.steps
    scale = np.abs(a.state.charge_density).max()
    np.testing.assert_allclose(
        a.state.charge_density, b.state.charge_density, rtol=0, atol=1e-10 * scale
    )
    np.testing.assert_allclose(a.potential, b.potential, rtol=0, atol=1e-8)
    for pa, pb in zip(ta.planes, tb.planes, strict=True):
        np.testing.assert_allclose(pa.point, pb.point, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(pa.velocity, pb.velocity, rtol=1e-10, atol=1e-6)
        np.testing.assert_array_equal(pa.current, pb.current)
        np.testing.assert_array_equal(pa.species, pb.species)
        np.testing.assert_array_equal(pa.direction, pb.direction)


def test_planar_extraction_agrees_with_the_numpy_tracer() -> None:
    compiled, numpy = _run(_planar(), True), _run(_planar(), False)
    _assert_same(compiled, numpy)
    stats = compiled.stats
    assert stats["electrode"] > 0 and stats["transmitted"] > 0


def _cylindrical(**settings) -> BeamOpticsConfig:
    return _extraction(1.0).replace(iterations=4, **settings)


@pytest.mark.parametrize("config", [_planar, _cylindrical])
def test_boris_agrees_with_the_numpy_tracer(config) -> None:
    compiled = _run(config(integrator="boris"), True)
    _assert_same(compiled, _run(config(integrator="boris"), False))


@pytest.mark.parametrize("config", [_planar, _cylindrical])
def test_boris_is_close_to_rk4(config) -> None:
    """Second order against fourth, at the same step: the beam differs by little."""
    boris = _run(config(integrator="boris"), True)
    rk4 = _run(config(), True)
    plane = boris.config.diagnostic_planes[-1]
    a, b = boris.beam_moments(plane), rk4.beam_moments(plane)
    assert a.current == pytest.approx(b.current, rel=0.02)
    assert a.rms_size == pytest.approx(b.rms_size, rel=0.02)
    assert a.emittance == pytest.approx(b.emittance, rel=0.1)
    scale = np.abs(rk4.potential).max()
    assert np.abs(boris.potential - rk4.potential).max() < 1e-3 * scale


def test_cylindrical_extraction_agrees_with_the_numpy_tracer() -> None:
    _assert_same(_run(_cylindrical(), True), _run(_cylindrical(), False))


@pytest.mark.parametrize("small", [False, True])
def test_kept_trajectories_agree_with_the_numpy_tracer(small) -> None:
    """The compiled tracer records the kept trajectories, growing its buffers if needed."""
    model = BeamOptics(_planar(save_trajectories=7))
    if small:
        model.tracer._capacity = (1, 8)
    compiled = model.run()
    numpy = _run(_planar(save_trajectories=7), False)
    _assert_same(compiled, numpy)
    assert len(compiled.trajectories) == len(numpy.trajectories) > 0
    for a, b in zip(compiled.trajectories, numpy.trajectories, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)
    if small:
        assert model.tracer._capacity[1] > 8


def _well(threads: int, monkeypatch) -> tuple:
    """Protons oscillating in a harmonic well across the plane at its centre."""
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    mesh = IonOpticsMesh(
        shape=(41, 11), origin=(0.0, 0.0), h=1e-3, geometry="planar",
        faces={"x_min": FaceCondition("dirichlet", 0.0)},
    )  # fmt: skip
    xn, _ = mesh.nodes()
    potential = 2e5 * (xn - 0.02) ** 2
    tracer = BeamTracer(
        mesh, StaggeredElectricField(mesh, potential), planes=[0.02], max_steps=3000
    )
    rng = np.random.default_rng(1)
    n = 50
    position = np.stack(
        [rng.uniform(0.012, 0.028, n), rng.uniform(0.001, 0.009, n), np.zeros(n)]
    )
    particles = BeamParticles(
        position, np.zeros((3, n)), np.full(n, 1.602e-19), np.full(n, 1.67e-27),
        np.full(n, 1e-3), np.zeros(n, dtype=np.int32),
    )  # fmt: skip
    return tracer, particles


def test_a_full_plane_buffer_is_retraced_larger(monkeypatch) -> None:
    tracer, particles = _well(2, monkeypatch)
    compiled = tracer.trace(particles)
    assert tracer._capacity[0] > 4  # grown, and kept for the next trace
    assert (compiled.status == 4).all()  # oscillating until max_steps
    hits = compiled.planes[0]
    assert hits.current.size > 10 * len(particles)  # many crossings per trajectory
    # a buffer large from the start gives the same trace, bit for bit
    roomy, _ = _well(2, monkeypatch)
    roomy._capacity = (10 * tracer._capacity[0], tracer._capacity[1])
    again = roomy.trace(particles)
    np.testing.assert_array_equal(again.planes[0].point, hits.point)
    np.testing.assert_array_equal(again.planes[0].direction, hits.direction)
    np.testing.assert_array_equal(again.charge_density, compiled.charge_density)
    # the NumPy tracer: 3000 steps of oscillation amplify rounding differences, so only
    # the totals compare
    tracer.compiled = False
    numpy = tracer.trace(particles)
    assert hits.current.size == pytest.approx(numpy.planes[0].current.size, rel=0.01)
    np.testing.assert_allclose(
        compiled.charge_density.sum(), numpy.charge_density.sum(), rtol=0.01
    )


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_threads_agree(threads, monkeypatch) -> None:
    tracer, particles = _well(1, monkeypatch)
    expected = tracer.trace(particles)
    tracer, particles = _well(threads, monkeypatch)
    result = tracer.trace(particles)
    np.testing.assert_allclose(
        result.charge_density, expected.charge_density, rtol=1e-12, atol=1e-6
    )
    np.testing.assert_array_equal(result.planes[0].point, expected.planes[0].point)


def test_compiled_needs_the_solved_field_alone() -> None:
    mesh = IonOpticsMesh(shape=(11, 6), origin=(0.0, 0.0), h=1e-3)
    field = StaggeredElectricField(mesh, np.zeros(mesh.shape))
    magnet = AxisymmetricMagneticField(0.0, 1e-3, np.full(11, 0.1))
    tracer = BeamTracer(mesh, field, magnet, compiled=True)
    particles = BeamParticles(
        np.zeros((3, 1)), np.array([[1e5], [0.0], [0.0]]), np.ones(1), np.ones(1),
        np.ones(1), np.zeros(1, dtype=np.int32),
    )  # fmt: skip
    with pytest.raises(ValueError, match="magnetic"):
        tracer.trace(particles)
    tracer.compiled = None  # falls back to NumPy
    assert tracer.trace(particles).status[0] == 0


#: ``1 / c^2`` of the relativistic kernel cases: a scaled ``c`` of 500 km/s, so that the
#: trajectories (at 300 km/s) have ``gamma`` of about 1.2.
INV_C2 = 1.0 / 5e5**2


def _kernel_case(
    cylindrical: int,
    integrator: int = 0,
    refined: bool = False,
    graded: bool = False,
    relativistic: bool = False,
    mirror: int = 0,
) -> list:
    """Random fields on the mesh (and, ``refined``, a box of half the spacing).

    With ``graded`` the mesh's x axis has nodes crowded at its start (cells from a third
    of ``h`` up), and the patches are given in its uniform coordinate. With
    ``relativistic`` the kernel moves the states as proper velocities (``INV_C2``).
    """
    rng = np.random.default_rng(7)
    n, nx, ny, h = 40, 30, 12, 1e-3
    # (nx, ny, origin_x, origin_y, h) of every patch, finest first, the mesh last
    shapes = [(nx, ny, 0.0, 0.0, h)]
    if refined:
        shapes.insert(0, (25, 13, 8e-3, 0.0, h / 2))
    fxs, fys, patch_int, patch_real = [], [], [], []
    fx_offset = fy_offset = node_offset = 0
    for pnx, pny, ox, oy, ph in shapes:
        fxs.append((rng.normal(size=(pnx + 1, pny)) * 1e4 + 3e5).ravel())
        fys.append((rng.normal(size=(pnx, pny + 1)) * 1e4).ravel())
        patch_int.append((pnx, pny, fx_offset, fy_offset, pnx * pny, node_offset))
        patch_real.append(
            (ox, oy, ph, ox, oy, ox + (pnx - 1) * ph, oy + (pny - 1) * ph)
        )
        fx_offset += fxs[-1].size
        fy_offset += fys[-1].size
        node_offset += pnx * pny
    s = np.linspace(0.0, 1.0, nx)
    x_nodes = (nx - 1) * h * (s + 2.0 * s**2) / 3.0 if graded else np.zeros(2)
    x = np.stack([rng.uniform(0, 3e-3, n), rng.uniform(0, 8e-3, n), np.zeros(n)])
    v = np.stack(
        [
            np.full(n, 3e5),
            rng.normal(size=n) * 1e4,
            rng.normal(size=n) * 1e4 * (cylindrical == 1),
        ]
    )
    if cylindrical == 2:  # near the symmetry plane and heading for it
        x[1] *= 0.25
        v[1] = -3.0 * np.abs(v[1])
    cells = np.full((nx - 1, ny - 1), -1, dtype=np.int64)
    cells[20, :] = np.arange(ny - 1)  # a column of cells near an electrode
    slot = np.full(n, -1, dtype=np.int64)
    slot[::3] = np.arange(len(slot[::3]))  # every third records its path, 30 points
    subcells = rng.choice(np.array([-2, -1, 0], dtype=np.int64), size=(ny - 1) * 64)
    return [
        np.arange(n, dtype=np.int64), x, v, np.full(n, 9.6e7), np.ones(n),
        np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64),
        np.full(n, -1, dtype=np.int64), np.concatenate(fxs), np.concatenate(fys),
        np.array(patch_int, dtype=np.int64), np.array(patch_real), 0.0, 0.0, h,
        (nx - 1) * h, (ny - 1) * h, cylindrical, integrator, 0.5, 400, cells, subcells, 8,
        np.array([5e-3, 15e-3]), np.zeros((n, 2, 3, 8)), np.zeros((n, 2), dtype=np.int64),
        slot, np.zeros((slot.max() + 1, 30, 2)), np.zeros(slot.max() + 1, dtype=np.int64),
        2, np.zeros((2, node_offset)),
        int(graded), x_nodes, INV_C2 if relativistic else 0.0, mirror,
    ]  # fmt: skip


def _call(function, args) -> list:
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    function(*args)
    return args


OUTPUTS = (1, 2, 5, 6, 7, 25, 26, 28, 29)
GRADED = (False, True)
CHARGE = 31


@pytest.mark.parametrize("mirror", [0, 7])
@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("graded", GRADED)
@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("integrator", [0, 1])
@pytest.mark.parametrize("cylindrical", [0, 1, 2])
def test_kernel_versions_agree(
    cylindrical, integrator, refined, graded, relativistic, mirror
) -> None:
    args = _kernel_case(cylindrical, integrator, refined, graded, relativistic, mirror)
    expected = _call(kernel.host_kernel.kernel.python, args)
    result = _call(kernel, args)
    assert set(np.unique(expected[6])) >= {-2, 0}  # stopped at surfaces and transmitted
    assert expected[29].max() > 30  # some paths outgrow their buffer
    if cylindrical == 2 and not mirror:  # leaving a planar mesh at y_min, go on here
        planar = _call(kernel.host_kernel.kernel.python, [*args[:17], 0, *args[18:]])
        assert (planar[6] == 2).sum() > (expected[6] == 2).sum()
    if mirror:  # mirrored at x_min and the y faces: none ends backward or on the wall
        assert not np.isin(expected[6], (1, 2)).any()
    for i in OUTPUTS:
        np.testing.assert_allclose(result[i], expected[i], rtol=1e-12, atol=1e-12)
    # summed over thread slabs whose split differs between versions: rounding only
    np.testing.assert_allclose(
        result[CHARGE].sum(0), expected[CHARGE].sum(0), rtol=1e-10
    )


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.parametrize("mirror", [0, 7])
@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("graded", GRADED)
@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("integrator", [0, 1])
@pytest.mark.parametrize("cylindrical", [0, 1, 2])
def test_cuda_version_agrees(
    cylindrical, integrator, refined, graded, relativistic, mirror
) -> None:
    args = _kernel_case(cylindrical, integrator, refined, graded, relativistic, mirror)
    expected = _call(kernel.host_kernel.kernel.python, args)
    result = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    result[CHARGE] = np.zeros_like(result[CHARGE][:1])  # the GPU deposits into one slab
    instance = kernel.cuda_kernel.instantiate(Real=np.float64)
    emulate_cuda_kernel(instance, *result, n_threads=args[0].shape[-1])
    for i in OUTPUTS:
        np.testing.assert_allclose(result[i], expected[i], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        result[CHARGE][0], expected[CHARGE].sum(0), rtol=1e-10, atol=1e-18
    )


def test_boris_in_a_solenoid_keeps_the_speed_and_follows_rk4() -> None:
    """The rotation of Boris's step keeps |v| in a magnetic field (NumPy tracer)."""
    mesh = IonOpticsMesh(shape=(201, 21), origin=(0.0, 0.0), h=1e-3)
    zero = StaggeredElectricField(mesh, np.zeros(mesh.shape))
    bz = 0.3 * np.exp(-((((np.arange(201) * 1e-3) - 0.1) / 0.03) ** 2))
    magnet = AxisymmetricMagneticField(0.0, 1e-3, bz)
    n = 20
    position = np.stack([np.zeros(n), np.linspace(1e-3, 8e-3, n), np.zeros(n)])
    velocity = np.stack([np.full(n, 1e6), np.zeros(n), np.zeros(n)])
    particles = BeamParticles(
        position, velocity, np.full(n, 1.602e-19), np.full(n, 1.67e-27),
        np.full(n, 1e-3), np.zeros(n, dtype=np.int32),
    )  # fmt: skip
    ends = {}
    for integrator in ("rk4", "boris"):
        tracer = BeamTracer(
            mesh, zero, magnet, integrator=integrator, planes=[0.19], step_fraction=0.25
        )
        hits = tracer.trace(particles).planes[0]
        ends[integrator] = hits
    speed = np.linalg.norm(ends["boris"].velocity, axis=0)
    np.testing.assert_allclose(speed, 1e6, rtol=1e-12)
    np.testing.assert_allclose(
        ends["boris"].point[1], ends["rk4"].point[1], rtol=0, atol=2e-5
    )
    assert np.abs(ends["boris"].point[1] - position[1]).max() > 1e-4  # it focuses


def test_the_shares_of_the_ranks_cover_every_item_once() -> None:
    for n in (0, 1, 7, 100):
        for size in (1, 3, 8):
            covered = np.concatenate(
                [np.arange(n)[share_of(n, rank, size)] for rank in range(size)]
            )
            np.testing.assert_array_equal(covered, np.arange(n))


@pytest.mark.parametrize("size", [2, 3])
def test_ranks_share_the_electrode_lookup(size) -> None:
    """Every rank samples its share; gathered, the lookup is the serial one."""
    model = BeamOptics(_planar())
    serial = model.tracer._electrode_lookup()
    ci, cj = np.nonzero(model.tracer._electrode_cells)
    parts = [model.tracer._subcells(ci[s], cj[s]) for s in
             (share_of(ci.size, rank, size) for rank in range(size))]  # fmt: skip
    for rank in range(size):
        tracer = BeamOptics(_planar()).tracer
        tracer.ranks = (rank, size)
        tracer.allgather = lambda part, rank=rank: [
            part if r == rank else parts[r] for r in range(size)
        ]
        cells, subcells = tracer._electrode_lookup()
        np.testing.assert_array_equal(cells, serial[0])
        np.testing.assert_array_equal(subcells, serial[1])
