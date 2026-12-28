"""Tests for BeamOptics on a 3D grid."""

from __future__ import annotations

import numpy as np
import plasma_data
import pytest

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    BeamSpecies,
    ExtractionPlasma,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
    ParticleBeam,
    Solenoid,
)
from beamtracer.config import BeamSpecies3D
from beamtracer.solver.mesh import FaceCondition
from beamtracer.solver.tracer3d import beam_on_surface

NEUMANN = FieldBoundaryCondition.neumann(0.0)


def _plate(midpoint, sides, potential, three=True) -> ObjectParams:
    if three:
        return ObjectParams(
            type="cuboid", midpoint=midpoint, side_lengths=sides,
            bc_type="dirichlet", bc_value=potential,
        )  # fmt: skip
    return ObjectParams(
        type="rectangle", midpoint=midpoint, side_lengths=sides,
        bc_type="dirichlet", bc_value=potential,
    )  # fmt: skip


def _diode(three: bool, **settings) -> BeamOpticsConfig:
    """A planar extraction gap with a slit puller: 2D, or extruded along z in 3D."""
    h, depth = 0.25e-3, 1.0e-3
    nx, ny, nz = 41, 17, 5
    dirichlet = FieldBoundaryCondition.dirichlet
    faces = [dirichlet(0.0), dirichlet(-3000.0), NEUMANN, NEUMANN]
    objects = {
        "puller": _plate(
            (5.03e-3, 3.06e-3, 0.0) if three else (5.03e-3, 3.06e-3),
            (1.0e-3, 2.0e-3, 4 * depth) if three else (1.0e-3, 2.0e-3),
            -3000.0,
            three,
        )
    }
    if three:
        grid = GridParams(
            ndim=3, num_gridpoints=(nx, ny, nz),
            lower_bound=(0.0, 0.0, 0.0), upper_bound=(10e-3, 4e-3, depth),
        )  # fmt: skip
        beam = BeamSpecies3D(
            "H+", 30.0, (0.0, 0.75e-3, 0.5 * depth), (1.5e-3, depth),
            energy=5.0, transverse_temperature=0.0, num_particles=480,
        )  # fmt: skip
        faces += [NEUMANN, NEUMANN]
    else:
        grid = GridParams(
            num_gridpoints=(nx, ny), lower_bound=(0.0, 0.0), upper_bound=(10e-3, 4e-3)
        )
        beam = BeamSpecies(
            "H+", 30.0, (0.0, 0.0), (0.0, 1.5e-3),
            energy=5.0, transverse_temperature=0.0, num_particles=24,
        )  # fmt: skip
    assert np.isclose(grid.deltas[0], h)
    settings.setdefault("iterations", 4)
    return BeamOpticsConfig(
        grid=grid,
        objects=objects,
        bcs_field=FieldBCs(*faces),
        beams=[beam],
        tolerance=0.0,
        diagnostic_planes=[9.8e-3],
        **settings,
    )


def test_an_extruded_planar_model_runs_as_in_2d() -> None:
    flat = BeamOptics(_diode(three=False)).run()
    deep = BeamOptics(_diode(three=True)).run()
    a, b = flat.beam_moments(9.8e-3), deep.beam_moments(9.8e-3)
    depth = 1.0e-3  # the 2D current is per unit depth
    assert b.current == pytest.approx(a.current * depth, rel=1e-2)
    assert b.rms_size == pytest.approx(a.rms_size, rel=2e-2)
    assert b.rms_angle == pytest.approx(a.rms_angle, rel=2e-2)
    assert b.mean_energy == pytest.approx(a.mean_energy, rel=1e-4)
    # the extruded beam stays nearly flat: a small spread along z from the z faces' cut
    # cells (patchwork's two-point flux there)
    assert deep.beam_moments(9.8e-3, axis="z").rms_angle < 2e-2 * a.rms_angle
    flat_potential = flat.potential
    deep_potential = deep.potential
    assert deep_potential.shape == (41, 17, 5)
    assert np.max(np.abs(deep_potential[:, :, 2] - flat_potential)) < 5e-3 * 3000.0
    data = deep.dataset()
    assert plasma_data.validate(data) == []
    assert data.potential.dims == ("x", "y", "z")
    assert data.attrs["frame"] == "cartesian"


def _quadrupole(quarter: bool) -> BeamOpticsConfig:
    """An electrostatic quadrupole, whole or its quarter with two symmetry planes."""
    objects = {}
    for name, axis, sign, potential in (
        ("y_plus", 1, 1, 2000.0), ("y_minus", 1, -1, 2000.0),
        ("z_plus", 2, 1, -2000.0), ("z_minus", 2, -1, -2000.0),
    ):  # fmt: skip
        if quarter and sign < 0:
            continue
        centre, sides = [0.0503, 0.0, 0.0], [0.02, 0.03, 0.03]
        centre[axis] = sign * 0.0116  # faces between nodes
        sides[axis] = 0.007
        objects[name] = _plate(tuple(centre), tuple(sides), potential)
    low = 0.0 if quarter else -0.01
    n = 11 if quarter else 21
    beam = BeamSpecies3D(
        "H+", 10.0,
        (0.0, 0.001, 0.001) if quarter else (0.0, 0.0, 0.0),
        (0.002, 0.002) if quarter else (0.004, 0.004),
        energy=10_000.0, transverse_temperature=0.0,
        num_particles=100 if quarter else 400,
    )  # fmt: skip
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(101, n, n),
            lower_bound=(0.0, low, low),
            upper_bound=(0.1, 0.01, 0.01),
        ),  # fmt: skip
        objects=objects,
        bcs_field=FieldBCs(*([NEUMANN] * 6)),
        beams=[beam],
        iterations=2,
        tolerance=0.0,
        diagnostic_planes=[0.095],
        symmetry_planes=["y_min", "z_min"] if quarter else [],
    )


@pytest.mark.slow
def test_a_quadrupole_focuses_in_one_plane_and_its_quarter_traces_the_whole() -> None:
    whole = BeamOptics(_quadrupole(quarter=False)).run()
    quarter = BeamOptics(_quadrupole(quarter=True)).run()
    y, z = whole.beam_moments(0.095), whole.beam_moments(0.095, axis="z")
    assert y.rms_size < z.rms_size  # focusing in y, defocusing in z
    for axis in ("y", "z"):
        a = whole.beam_moments(0.095, axis=axis)
        b = quarter.beam_moments(0.095, axis=axis)
        assert b.current == pytest.approx(a.current / 4, rel=1e-9)
    # The plates cross the other symmetry plane, and patchwork takes the cut edge's
    # two-point flux at nodes on a face (Shortley-Weller rows inside): next to the
    # plates the quarter's potential differs locally from the whole's (by up to 1% of
    # the span), its beam by 1e-3. The quarter's trajectories continue across the
    # planes: compare |y| and |z|.
    hits_whole, hits_quarter = whole.plane(0.095), quarter.plane(0.095)
    for a in (1, 2):
        rms = [
            np.sqrt(np.average(h.point[a] ** 2, weights=h.current))
            for h in (hits_whole, hits_quarter)
        ]
        assert rms[1] == pytest.approx(rms[0], rel=1e-3)
    difference = quarter.potential - whole.potential[:, 10:, 10:]
    assert np.sqrt(np.mean(difference**2)) < 1e-3 * 4000.0
    assert np.max(np.abs(difference)) < 1e-2 * 4000.0


def test_a_solenoid_on_the_x_axis_focuses_as_in_the_cylindrical_model() -> None:
    solenoid = Solenoid(centre=0.05, length=0.03, radius=0.02, peak=0.4)
    common = {
        "solenoids": [solenoid], "iterations": 1, "tolerance": 0.0,
        "diagnostic_planes": [0.095],
    }  # fmt: skip
    cylindrical = BeamOpticsConfig(
        grid=GridParams(
            num_gridpoints=(101, 11), lower_bound=(0.0, 0.0), upper_bound=(0.1, 0.01),
            coordinates="cylindrical",
        ),  # fmt: skip
        bcs_field=FieldBCs(NEUMANN, NEUMANN, NEUMANN, FieldBoundaryCondition.dirichlet(0.0)),
        beams=[BeamSpecies("H+", 1e-3, (0.0, 0.0), (0.0, 3e-3), energy=5000.0,
                           transverse_temperature=0.0, num_particles=200)],
        **common,
    )  # fmt: skip
    deep = BeamOpticsConfig(
        grid=GridParams(
            ndim=3, num_gridpoints=(101, 21, 21),
            lower_bound=(0.0, -0.01, -0.01), upper_bound=(0.1, 0.01, 0.01),
        ),  # fmt: skip
        bcs_field=FieldBCs(NEUMANN, NEUMANN, *([FieldBoundaryCondition.dirichlet(0.0)] * 4)),
        beams=[BeamSpecies3D("H+", 1e-3, (0.0, 0.0, 0.0), (3e-3,), shape="disc",
                             energy=5000.0, transverse_temperature=0.0, num_particles=600)],
        **common,
    )  # fmt: skip
    a = BeamOptics(cylindrical).run().beam_moments(0.095)
    b3 = BeamOptics(deep).run()
    b = b3.beam_moments(0.095)
    assert b.rms_size == pytest.approx(a.rms_size, rel=3e-2)
    assert b.rms_angle == pytest.approx(a.rms_angle, rel=3e-2)
    # the solenoid rotates the beam: the trajectories gain an azimuthal velocity
    hits = b3.plane(0.095)
    r = np.hypot(hits.point[1], hits.point[2])
    vt = (hits.point[1] * hits.velocity[2] - hits.point[2] * hits.velocity[1]) / r
    assert np.median(np.abs(vt)) > 1e3


def test_a_3d_extraction_with_a_plasma_converges() -> None:
    plasma = ExtractionPlasma(
        electron_temperature=5.0, plasma_potential=5.0, initial_plasma_x=0.5e-3
    )
    model = BeamOptics(_diode(three=True, plasma=plasma, iterations=6)).run()
    history = model.convergence_history
    assert history[-1]["max_potential_change"] < history[1]["max_potential_change"]
    assert history[-1]["newton_iterations"] >= 1
    assert model.stats["transmitted"] > 0


def test_beams_on_surfaces_share_the_area() -> None:
    particles, j_over_v = beam_on_surface(
        400, 20.0, 1.0, 1.0, 100.0, 0.0, 0.0, (0.0, 1e-3, 2e-3), (4e-3, 1e-3)
    )
    assert len(particles) == 400
    assert particles.current.sum() == pytest.approx(20.0 * 4e-6)
    y, z = particles.position[1], particles.position[2]
    assert np.all(np.abs(y - 1e-3) < 2e-3) and np.all(np.abs(z - 2e-3) < 0.5e-3)
    assert j_over_v == pytest.approx(
        20.0 / np.sqrt(2 * 100 * 1.602176634e-19 / 1.66053906892e-27)
    )
    disc, _ = beam_on_surface(
        1000, 1.0, 1.0, 1.0, 10.0, 0.0, 0.0, (0, 0, 0), (2e-3,), "disc"
    )
    r = np.hypot(disc.position[1], disc.position[2])
    assert r.max() < 2e-3
    # equal areas: the share inside half the radius is a quarter
    assert np.mean(r < 1e-3) == pytest.approx(0.25, abs=2e-3)
    with pytest.raises(ValueError, match="shape"):
        beam_on_surface(10, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, (0, 0, 0), (1e-3,), "hexagon")


def test_the_configuration_checks_the_dimension() -> None:
    config = _diode(three=True)
    with pytest.raises(ValueError, match="line beams"):
        config.replace(beams=[_diode(three=False).beams[0]])
    with pytest.raises(ValueError, match="3D grid"):
        _diode(three=False).replace(beams=[config.beams[0]])
    with pytest.raises(ValueError, match="2D shape"):
        config.replace(objects=_diode(three=False).objects)
    with pytest.raises(ValueError, match="z faces"):
        config.replace(bcs_field=_diode(three=False).bcs_field)
    with pytest.raises(ValueError, match=r"needs \(x, y, z\) corners"):
        config.replace(
            refinement=[{"level": 1, "lower": (0.0, 0.0), "upper": (1e-3, 1e-3)}]
        )
    with pytest.raises(ValueError, match=r"has \(x, y\) corners"):
        _diode(three=False).replace(
            refinement=[{"level": 1, "lower": (0, 0, 0), "upper": (1e-3, 1e-3, 1e-3)}]
        )
    with pytest.raises(ValueError, match="symmetry plane is"):
        config.replace(symmetry_planes=["x_min"])
    with pytest.raises(ValueError, match="for a 3D grid"):
        _diode(three=False).replace(symmetry_planes=["y_min"])
    with pytest.raises(ValueError, match="cartesian"):
        GridParams(ndim=3, coordinates="cylindrical")
    round_trip = BeamOpticsConfig.from_dict(
        config.replace(symmetry_planes=["z_min"]).to_dict()
    )
    assert round_trip.symmetry_planes == ["z_min"]
    assert isinstance(round_trip.beams[0], BeamSpecies3D)
    assert round_trip.grid.ndim == 3
    with pytest.raises(NotImplementedError, match="3D"):
        BeamOptics(config).run().surface_fields()


def test_a_3d_particle_beam_with_electrons_and_a_field_map_in_a_periodic_cell() -> None:
    """H- and electrons handed over as a ParticleBeam through periodic y, z walls.

    A one-aperture periodic cell: the extraction plate at +300 V, a B_z map bending
    the electrons sideways onto it while the H- passes; the periodic potential repeats
    its first node at the upper y and z faces and the trace records every trajectory's
    current and species (so the electron current on the electrode is tallied).
    """
    from plasma_data import FieldMap
    from scipy import constants

    radius, h, n = 3.0e-3, 0.5e-3, 12
    cells = 20
    length = cells * h
    nx = round(length / h) + 1
    plate = ObjectParams(
        type="aperture3d",
        axis="x",
        center_coords=(0.0, 0.0),
        vertices=((3e-3, 0.9e-3), (3.5e-3, 0.9e-3)),
        lower_bound=(3e-3, -radius, -radius),
        upper_bound=(3.5e-3, radius, radius),
        bc_type="dirichlet",
        bc_value=300.0,
    )
    field_map = FieldMap.from_arrays(
        {"x": np.linspace(0.0, length, 9)},
        {"b_field_z": np.full(9, 0.02)},
        frame="cartesian",
        source="uniform B_z",
    )
    periodic = FieldBoundaryCondition.periodic()
    config = BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(nx, n + 1, n + 1),
            lower_bound=(0.0, -radius, -radius),
            upper_bound=(length, radius, radius),
        ),
        objects={"eg": plate},
        bcs_field=FieldBCs(
            FieldBoundaryCondition.dirichlet(0.0),
            FieldBoundaryCondition.dirichlet(1000.0),
            periodic,
            periodic,
            periodic,
            periodic,
        ),
        beams=[
            ParticleBeam(
                "H-",
                [[0.5e-3, 0.0, 0.0]],
                [[2.0e5, 0.0, 0.0]],
                [1e-6],
                charge=-1.0,
                mass=1.00849,
            ),
            ParticleBeam(
                "e",
                [[0.5e-3, 0.0, 0.0]],
                [[2.0e5, 0.0, 0.0]],
                [1e-6],
                charge=-1.0,
                mass=constants.m_e / constants.atomic_mass,
            ),
        ],
        field_map=field_map,
        iterations=2,
        tolerance=0.0,
        diagnostic_planes=[7.5e-3],
    )
    model = BeamOptics(config).run()
    assert model.stats["electrode"] == 1  # the electrons are turned onto the plate
    assert model.stats["wall"] == 0  # the periodic y, z faces do not absorb
    assert model.stats["transmitted"] == 1
    # the first node repeats at the upper periodic faces
    np.testing.assert_allclose(model.potential[:, 0, :], model.potential[:, -1, :])
    np.testing.assert_allclose(model.potential[:, :, 0], model.potential[:, :, -1])
    # the trace carries the current and species, and the electron is on the plate
    trace = model.state.trace
    assert trace.current is not None and trace.species is not None
    electron = trace.species == 1
    assert np.all(trace.status[electron] == 3)
    assert trace.electrode[electron][0] == 0
    hits = model.plane(7.5e-3)
    assert np.all(hits.species == 0)
    assert hits.current[0] == pytest.approx(1e-6)
    # the deflection map is what turns the electron onto the plate
    without_field = BeamOptics(config.replace(field_map=None)).run()
    assert without_field.stats["electrode"] == 0
    assert without_field.stats["transmitted"] == 2
    # a heavier electron is not deflected onto the plate either
    heavier = config.replace(
        beams=[
            config.beams[0],
            ParticleBeam(
                "e",
                [[0.5e-3, 0.0, 0.0]],
                [[2.0e5, 0.0, 0.0]],
                [1e-6],
                charge=-1.0,
                mass=1.00849,
            ),
        ]
    )
    assert BeamOptics(heavier).run().stats["electrode"] == 0


def test_periodic_walls_need_a_3d_grid_and_supported_axes() -> None:
    periodic = FieldBoundaryCondition.periodic()
    neumann = FieldBoundaryCondition.neumann(0.0)
    zero = FieldBoundaryCondition.dirichlet(0.0)
    with pytest.raises(ValueError, match="periodic walls need a 3D grid"):
        BeamOpticsConfig(
            grid=GridParams(
                ndim=2,
                num_gridpoints=(11, 9),
                lower_bound=(0.0, 0.0),
                upper_bound=(5e-3, 4e-3),
            ),
            bcs_field=FieldBCs(zero, zero, neumann, neumann),
            iterations=1,
        ).replace(bcs_field=FieldBCs(zero, zero, periodic, periodic))
    with pytest.raises(ValueError, match="x axis of BeamOptics cannot be periodic"):
        _diode(three=True).replace(
            bcs_field=FieldBCs(periodic, periodic, neumann, neumann, neumann, neumann)
        )
    config = _diode(three=True).replace(
        bcs_field=FieldBCs(
            zero,
            FieldBoundaryCondition.dirichlet(-3000.0),
            periodic,
            periodic,
            periodic,
            periodic,
        )
    )
    assert config.bcs_field.periodic_axes[1:] == (True, True)
    assert config.to_dict()["bcs_field"]["y"] == {"type": "periodic"}
    assert BeamOpticsConfig.from_dict(config.to_dict()).bcs_field.periodic_axes == (
        False,
        True,
        True,
    )
    with pytest.raises(ValueError, match="periodic walls do not support refined"):
        config.replace(
            refinement=[
                {"level": 1, "lower": (0.0, 0.0, 0.0), "upper": (1e-3, 1e-3, 1e-3)}
            ]
        )


def _periodic_mesh(nx=21, ny=13, nz=13):
    """A 3D mesh with periodic y and z (the last node of each repeats the first)."""
    from beamtracer.solver.mesh3d import IonOpticsMesh3D

    h = 0.1
    length_x = (nx - 1) * h
    period_y = (ny - 1) * h
    period_z = (nz - 1) * h
    return (
        IonOpticsMesh3D(
            (nx, ny, nz),
            (0.0, -0.5 * period_y, -0.5 * period_z),
            h,
            faces={
                "x_min": FaceCondition("dirichlet", 0.0),
                "x_max": FaceCondition("dirichlet", 0.0),
            },
            periodic=(False, True, True),
        ),
        length_x,
        period_y,
        period_z,
    )


def test_the_periodic_seam_charge_density_is_combined_and_periodic() -> None:
    from scipy import constants

    from beamtracer.solver.fields3d import StaggeredElectricField3D
    from beamtracer.solver.tracer import BeamParticles
    from beamtracer.solver.tracer3d import BeamTracer3D

    mesh, _, _, _ = _periodic_mesh(nx=6, ny=5, nz=5)
    field = StaggeredElectricField3D(mesh, np.zeros(mesh.shape))
    tracer = BeamTracer3D(mesh, field, step_fraction=0.5)
    current = 1.0e-3
    # place the particle at the upper y seam and the lower z seam so the deposit
    # lands on the duplicated seam nodes
    particles = BeamParticles(
        np.array([[0.2e-3], [0.195], [-0.195]]),
        np.array([[1.0e5], [0.0], [0.0]]),
        np.array([-constants.e]),
        np.array([constants.m_p]),
        np.array([current]),
        np.array([0], dtype=np.int32),
    )
    trace = tracer.trace(particles)
    rho = trace.charge_density
    # the deposit actually touches both seams
    assert np.max(np.abs(rho[:, 0, :])) > 0.0
    assert np.max(np.abs(rho[:, :, 0])) > 0.0
    # the duplicate seam nodes repeat the first node
    np.testing.assert_allclose(rho[:, 0, :], rho[:, -1, :], rtol=0, atol=1e-30)
    np.testing.assert_allclose(rho[:, :, 0], rho[:, :, -1], rtol=0, atol=1e-30)
    # the unique nodes carry all the deposited charge (one step at constant speed)
    dt = 0.5 * mesh.h / 1.0e5
    steps = int(trace.steps)
    volume = mesh.h**3
    volumes = np.full(rho.shape, volume)
    volumes[0] *= 0.5
    volumes[-1] *= 0.5
    unique = rho[: mesh.shape[0], : mesh.shape[1] - 1, : mesh.shape[2] - 1]
    node_volumes = volumes[: mesh.shape[0], : mesh.shape[1] - 1, : mesh.shape[2] - 1]
    deposited = float(np.sum(unique * node_volumes))
    # the trajectory steps until x reaches the upper face; each step deposits dq dt
    expected = -current * steps * dt
    assert abs(deposited) == pytest.approx(abs(expected), rel=1e-9)


def test_a_periodic_poisson_solve_has_no_seam_double_count() -> None:
    from scipy import constants

    from beamtracer.solver.poisson import IonOpticsPoisson

    # a manufactured periodic solution on a 3D mesh: phi = sin(pi x/Lx) cos(2 pi y/Ly)
    mesh, length_x, period_y, _ = _periodic_mesh(nx=21, ny=17, nz=5)
    x, y, _ = mesh.nodes()
    kx, ky = np.pi / length_x, 2.0 * np.pi / period_y
    exact = np.sin(kx * x) * np.cos(ky * y)
    rho = constants.epsilon_0 * (kx**2 + ky**2) * exact
    phi = IonOpticsPoisson(mesh).solve(rho)
    error = float(np.max(np.abs(phi - exact)))
    assert error < 0.02
    # symmetric in the periodic coordinates and repeating at their seams
    np.testing.assert_allclose(phi[:, 0, :], phi[:, -1, :], atol=1e-12)
    np.testing.assert_allclose(phi[:, :, 0], phi[:, :, -1], atol=1e-12)


def test_the_periodic_field_wraps_coordinates_beyond_the_cell() -> None:
    from beamtracer.solver.fields3d import StaggeredElectricField3D

    mesh, length_x, period_y, period_z = _periodic_mesh()
    x, y, z = mesh.nodes()
    exact = np.sin(np.pi * x / length_x) * np.cos(2.0 * np.pi * y / period_y)
    field = StaggeredElectricField3D(mesh, exact)
    points_y = np.array([0.1e-3, 0.3e-3, -0.2e-3])
    points_z = np.array([0.0, 0.1e-3, -0.1e-3])
    inside = field(np.full(3, 0.5 * length_x), points_y, points_z)
    outside = field(
        np.full(3, 0.5 * length_x),
        points_y + period_y,
        points_z - period_z,
    )
    for a, b in zip(inside, outside, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    # and matches the analytic gradient at an interior point
    px = np.array([0.25 * length_x])
    py = np.array([period_y / 6.0])
    pz = np.array([0.0])
    ex, ey, _ = field(px, py, pz)
    assert ex[0] == pytest.approx(
        -np.pi
        / length_x
        * np.cos(np.pi * px[0] / length_x)
        * np.cos(2 * np.pi * py[0] / period_y),
        rel=5e-2,
    )
    assert ey[0] == pytest.approx(
        np.sin(np.pi * px[0] / length_x)
        * 2
        * np.pi
        / period_y
        * np.sin(2 * np.pi * py[0] / period_y),
        rel=5e-2,
    )
