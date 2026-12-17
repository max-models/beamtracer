"""Tests for the ions born in the plasma (`VolumeSource`) and the mirror faces."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import constants

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    ExtractionPlasma,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
    VolumeSource,
)
from beamtracer.config import TONKS_LANGMUIR_FLUX
from beamtracer.model import volume_births
from beamtracer.solver.fields import StaggeredElectricField
from beamtracer.solver.mesh import IonOpticsMesh
from beamtracer.solver.tracer import BeamParticles, BeamTracer, mirror_back

NEUMANN = FieldBoundaryCondition.neumann(0.0)


def _strip(**settings) -> BeamOpticsConfig:
    """A planar strip of plasma 2 mm long, its wall at x = 2.5 mm at -50 V."""
    h = 0.1e-3
    source = VolumeSource(
        "H+", 40.0, (0.0, 0.0), (2.5e-3, 4 * h), temperature=0.2, num_particles=(50, 4)
    )
    params = {
        "grid": GridParams(
            ndim=2,
            num_gridpoints=(26, 5),
            lower_bound=(0.0, 0.0),
            upper_bound=(2.5e-3, 4 * h),
        ),
        "bcs_field": FieldBCs(
            x_lower=NEUMANN,
            x_upper=FieldBoundaryCondition.dirichlet(-50.0),
            y_lower=NEUMANN,
            y_upper=NEUMANN,
        ),
        "beams": [source],
        "plasma": ExtractionPlasma(2.0, 0.0, 2e-3),
        "mirror_faces": ["x_min", "y_min", "y_max"],
        "diagnostic_planes": [2.45e-3],
        "max_steps": 3000,
        "iterations": 10,
        "mixing": "anderson",
        "relaxation": 0.3,
    }
    return BeamOpticsConfig(**(params | settings))


def test_volume_source_checks_its_values() -> None:
    with pytest.raises(ValueError, match="pairs"):
        VolumeSource("H+", 1.0, (0.0,), (1.0, 1.0))
    with pytest.raises(ValueError, match="exceed"):
        VolumeSource("H+", 1.0, (0.0, 1.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="at least 1"):
        VolumeSource("H+", 1.0, (0.0, 0.0), (1.0, 1.0), num_particles=(0, 3))
    with pytest.raises(ValueError, match="positive"):
        VolumeSource("H+", 1.0, (0.0, 0.0), (1.0, 1.0), energy=0.0)
    with pytest.raises(ValueError, match="temperature"):
        VolumeSource("H+", 1.0, (0.0, 0.0), (1.0, 1.0), temperature=-1.0)
    with pytest.raises(ValueError, match="profile"):
        VolumeSource("H+", 1.0, (0.0, 0.0), (1.0, 1.0), profile="ions")
    source = VolumeSource("H+", "10 A/m2", ("0 mm", "0 mm"), ("1 mm", "2 mm"))
    assert source.upper == pytest.approx((1e-3, 2e-3))


def test_volume_source_round_trips_and_needs_a_positive_plasma() -> None:
    config = _strip()
    again = BeamOpticsConfig.from_dict(config.to_dict())
    assert again.beams == config.beams
    assert config.to_dict()["beams"][0]["type"] == "volume"
    assert again.mirror_faces == ["x_min", "y_min", "y_max"]
    with pytest.raises(ValueError, match="ExtractionPlasma"):
        _strip(plasma=None)
    with pytest.raises(ValueError, match="2D grid"):
        BeamOpticsConfig(
            grid=GridParams(ndim=3, num_gridpoints=(5, 5, 5)),
            mirror_faces=["x_min"],
        )


def test_a_mirror_face_needs_a_zero_derivative() -> None:
    config = _strip(
        bcs_field=FieldBCs(
            x_lower=FieldBoundaryCondition.dirichlet(0.0),
            x_upper=FieldBoundaryCondition.dirichlet(-50.0),
            y_lower=NEUMANN,
            y_upper=NEUMANN,
        )
    )
    with pytest.raises(ValueError, match="mirror face x_min"):
        BeamOptics(config)


@pytest.mark.parametrize("geometry", ["planar", "cylindrical"])
def test_births_carry_the_current_and_follow_the_electrons(geometry: str) -> None:
    plate = ObjectParams(
        type="rectangle",
        bc_type="dirichlet",
        bc_value=0.0,
        midpoint=(1.75e-3, 1e-3),
        side_lengths=(0.5e-3, 2e-3),
    )
    grid = GridParams(
        ndim=2,
        num_gridpoints=(21, 11),
        lower_bound=(0.0, 0.0),
        upper_bound=(2e-3, 1e-3),
        coordinates="cartesian" if geometry == "planar" else "cylindrical",
    )
    mesh = BeamOptics(
        _strip(objects={"plate": plate}, grid=grid, mirror_faces=["x_min"])
    ).mesh
    source = VolumeSource("H+", 10.0, (0.0, 0.0), (2e-3, 1e-3), num_particles=(20, 10))
    plasma = ExtractionPlasma(2.0, 0.0, 1e-3)
    x, _ = mesh.nodes()
    potential = -2.0 * x / 1e-3  # T_e ln 1/e per mm
    particles, density = volume_births(source, mesh, potential, plasma, 3)
    area = 1e-3 if geometry == "planar" else np.pi * 1e-6
    assert particles.current.sum() == pytest.approx(10.0 * area)
    assert np.all(particles.position[0] < 1.5e-3)  # none in the plate
    assert np.all(particles.species == 3)
    m = 1.007276 * constants.atomic_mass
    c_s = np.sqrt(constants.e * 2.0 / m)
    assert density == pytest.approx(10.0 / (TONKS_LANGMUIR_FLUX * c_s))
    # one T_e of potential drop per mm: e times fewer births a mm on
    first = particles.position[0] < 0.1e-3
    later = np.abs(particles.position[0] - 1.05e-3) < 0.01e-3
    ratio = particles.current[first].sum() / particles.current[later].sum()
    assert ratio == pytest.approx(np.exp(1.0), rel=0.02)
    uniform, _ = volume_births(source, mesh, None, plasma, 0)
    assert uniform.current.sum() == pytest.approx(10.0 * area)
    # a uniform profile ignores the potential: the same births as with none
    flat = VolumeSource(
        "H+", 10.0, (0.0, 0.0), (2e-3, 1e-3), num_particles=(20, 10), profile="uniform"
    )
    fixed, _ = volume_births(flat, mesh, potential, plasma, 0)
    assert fixed.current == pytest.approx(uniform.current)
    with pytest.raises(ValueError, match="inside the electrodes"):
        volume_births(
            VolumeSource("H+", 1.0, (1.6e-3, 0.0), (1.9e-3, 1e-3)),
            mesh,
            None,
            plasma,
            0,
        )


def test_mirror_back_reflects_states() -> None:
    mesh = IonOpticsMesh(shape=(11, 11), origin=(0.0, 0.0), h=0.1, geometry="planar")
    x = np.array([[-0.1, 0.5, 0.5, 0.5], [0.5, -0.2, 1.3, 0.5], [0.0, 0.0, 0.0, 0.0]])
    v = np.array([[-1.0, 1.0, 1.0, 1.0], [0.5, -2.0, 3.0, 0.5], [0.0, 0.0, 0.0, 0.0]])
    back = mirror_back(mesh, ("x_min", "y_min", "y_max"), x, v)
    assert back.tolist() == [True, True, True, False]
    assert x[:2].T == pytest.approx(
        np.array([[0.1, 0.5], [0.5, 0.2], [0.5, 0.7], [0.5, 0.5]])
    )
    assert v[:2].T == pytest.approx(
        np.array([[1.0, 0.5], [1.0, 2.0], [1.0, -3.0], [1.0, 0.5]])
    )

    ring = IonOpticsMesh(
        shape=(11, 11), origin=(0.0, 0.0), h=0.1, geometry="cylindrical"
    )
    x = np.array([[0.5], [0.6], [0.8]])  # radius 1.0 + 0.0, at the face
    x[1:] *= 1.2  # radius 1.2
    v = np.array([[0.0], [0.6], [0.8]])  # radially outwards
    back = mirror_back(ring, ("y_max",), x, v)
    assert back.tolist() == [True]
    assert np.hypot(x[1, 0], x[2, 0]) == pytest.approx(0.8)
    assert v[1:, 0] == pytest.approx([-0.6, -0.8])
    with pytest.raises(ValueError, match="mirror_faces"):
        BeamTracer(ring, None, mirror_faces=("y_min",))


@pytest.mark.parametrize("geometry", ["planar", "cylindrical"])
def test_compiled_and_numpy_mirrors_agree(geometry: str) -> None:
    mesh = IonOpticsMesh(shape=(41, 21), origin=(0.0, 0.0), h=1e-4, geometry=geometry)
    x, y = mesh.nodes()
    # pushes along +x, with a ripple across that steers the ions onto the faces
    potential = -200.0 * (x / 4e-3) ** 2 + 30.0 * np.cos(np.pi * y / 2e-3)
    electric = StaggeredElectricField(mesh, potential)
    rng = np.random.default_rng(1)
    n = 200
    position = np.stack(
        [rng.uniform(0, 4e-3, n), rng.uniform(0.1e-3, 1.9e-3, n), np.zeros(n)]
    )
    velocity = rng.normal(0.0, 2e4, (3, n))
    if geometry == "planar":
        velocity[2] = 0.0
    particles = BeamParticles(
        position,
        velocity,
        np.full(n, constants.e),
        np.full(n, constants.m_p),
        np.full(n, 1e-6),
        np.zeros(n, dtype=np.int32),
    )
    faces = ("x_min", "y_max") + (("y_min",) if geometry == "planar" else ())
    results = []
    for compiled in (True, False):
        tracer = BeamTracer(
            mesh, electric, compiled=compiled, mirror_faces=faces, planes=[3.9e-3]
        )
        results.append(tracer.trace(particles))
    for result in results:
        assert np.all(result.status == 0)  # every ion leaves through x_max
    plain = BeamTracer(mesh, electric, compiled=True).trace(particles)
    assert (
        np.isin(plain.status, (1, 2)).sum() > n // 4
    )  # without the mirrors many leave
    compiled_charge, numpy_charge = (np.asarray(r.charge_density) for r in results)
    assert compiled_charge == pytest.approx(numpy_charge, rel=1e-9, abs=1e-12)
    assert results[0].planes[0].current.sum() == pytest.approx(
        results[1].planes[0].current.sum()
    )


def test_a_mirrored_plasma_delivers_its_ions_to_the_wall() -> None:
    model = BeamOptics(_strip()).run()
    source = model.config.beams[0]
    born = source.current_density * 0.4e-3
    out = model.state.trace.planes[0]
    assert out.current[out.direction > 0].sum() == pytest.approx(born, rel=0.1)
    potential = model.potential[:, 2]
    # the plasma sits above the wall, whose sheath takes the drop to -50 V
    assert potential[:15].min() > potential[-3]
