"""Tests for the mirror faces: symmetry planes of the trajectories."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import constants

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    BeamSpecies,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
)
from beamtracer.solver.fields import StaggeredElectricField
from beamtracer.solver.mesh import IonOpticsMesh
from beamtracer.solver.tracer import BeamParticles, BeamTracer, mirror_back

NEUMANN = FieldBoundaryCondition.neumann(0.0)


def _strip(**settings) -> BeamOpticsConfig:
    """A planar strip 0.5 mm wide: warm ions from x = 0 accelerated to x = 5 mm."""
    params = {
        "grid": GridParams(
            ndim=2,
            num_gridpoints=(51, 6),
            lower_bound=(0.0, 0.0),
            upper_bound=(5e-3, 0.5e-3),
        ),
        "bcs_field": FieldBCs(
            x_lower=FieldBoundaryCondition.dirichlet(0.0),
            x_upper=FieldBoundaryCondition.dirichlet(-20.0),
            y_lower=NEUMANN,
            y_upper=NEUMANN,
        ),
        "beams": [
            BeamSpecies(
                "H+",
                1e-3,
                (0.0, 0.0),
                (0.0, 0.5e-3),
                energy=1.0,
                transverse_temperature=2.0,
                num_particles=50,
            )
        ],
        "mirror_faces": ["y_min", "y_max"],
        "iterations": 1,
    }
    return BeamOpticsConfig(**(params | settings))


def test_mirror_faces_round_trip_and_need_2d() -> None:
    config = _strip()
    assert BeamOpticsConfig.from_dict(config.to_dict()).mirror_faces == [
        "y_min",
        "y_max",
    ]
    with pytest.raises(ValueError, match="2D grid"):
        BeamOpticsConfig(
            grid=GridParams(ndim=3, num_gridpoints=(5, 5, 5)),
            mirror_faces=["x_min"],
        )


def test_a_mirror_face_needs_a_zero_derivative() -> None:
    with pytest.raises(ValueError, match="mirror face x_min"):
        BeamOptics(_strip(mirror_faces=["x_min"]))


def test_mirrored_strip_transmits_every_ion() -> None:
    """Warm ions leave a narrow strip through its sides, unless the sides mirror them."""
    mirrored = BeamOptics(_strip()).run().stats
    assert mirrored["transmitted"] == mirrored["launched"]
    plain = BeamOptics(_strip(mirror_faces=[])).run().stats
    assert plain["wall"] > 0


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
    assert (plain.status == 2).sum() > n // 10  # some of them through the y faces
    compiled_charge, numpy_charge = (np.asarray(r.charge_density) for r in results)
    assert compiled_charge == pytest.approx(numpy_charge, rel=1e-9, abs=1e-12)
    assert results[0].planes[0].current.sum() == pytest.approx(
        results[1].planes[0].current.sum()
    )
