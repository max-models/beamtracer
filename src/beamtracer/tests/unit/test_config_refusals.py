"""Settings that the configuration refuses, each with a message that names it."""

from __future__ import annotations

import numpy as np
import pytest

from beamtracer import (
    BeamOpticsConfig,
    BeamSpecies,
    FieldBCs,
    FieldBoundaryCondition,
    FieldMapParams,
    GridParams,
    ParticleBeam,
    SpaceChargeCompensation,
)
from beamtracer.config import BeamSpecies3D

GRID = GridParams(ndim=2, num_gridpoints=(11, 11))
GRID_3D = GridParams(
    ndim=3, num_gridpoints=(5, 5, 5), lower_bound=(0.0,) * 3, upper_bound=(1.0,) * 3
)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"start": (0.0, 0.0, 0.0)}, "start and end"),
        ({"end": (0.0,)}, "start and end"),
        ({"num_particles": 0}, "num_particles"),
        ({"mass": 0.0}, "mass"),
        ({"energy": 0.0}, "energy"),
    ],
)
def test_a_line_beam_is_checked(changes, match) -> None:
    settings = {"name": "H+", "current_density": 1.0, "start": (0, 0), "end": (0, 1)}
    BeamSpecies(**settings)
    with pytest.raises(ValueError, match=match):
        BeamSpecies(**{**settings, **changes})


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"centre": (0.0, 0.0)}, "centre"),
        ({"shape": "ring"}, "'rectangle' or 'disc'"),
        ({"size": (1.0,)}, "for a rectangle"),
        ({"shape": "disc"}, "for a disc"),
        ({"size": (1.0, 0.0)}, "size must be positive"),
        ({"num_particles": 0}, "num_particles"),
        ({"mass": 0.0}, "mass"),
        ({"energy": 0.0}, "energy"),
    ],
)
def test_a_surface_beam_is_checked(changes, match) -> None:
    settings = {
        "name": "H+",
        "current_density": 1.0,
        "centre": (0.0, 0.0, 0.0),
        "size": (1.0, 2.0),
    }
    assert BeamSpecies3D(**settings).area == 2.0
    with pytest.raises(ValueError, match=match):
        BeamSpecies3D(**{**settings, **changes})


def test_given_trajectories_need_one_row_each() -> None:
    with pytest.raises(ValueError, match="one row per trajectory"):
        ParticleBeam("H+", np.zeros((2, 3)), np.ones((2, 3)), [1.0])


@pytest.mark.parametrize("fraction", [-0.1, 1.1])
def test_a_compensation_is_a_fraction(fraction) -> None:
    with pytest.raises(ValueError, match="fraction must be in"):
        SpaceChargeCompensation(0.0, 1.0, fraction)


def test_a_field_map_is_read_from_its_file_entry() -> None:
    params = FieldMapParams.from_dict({"file": "map.nc", "outside": "zero"})
    assert (params.file, params.outside) == ("map.nc", "zero")
    assert FieldMapParams.from_dict({"file": "map.nc"}).outside == "clip"
    for wrong in ({}, {"outside": "zero"}, {"file": "map.nc", "scale": 2.0}):
        with pytest.raises(ValueError, match="needs a file"):
            FieldMapParams.from_dict(wrong)
    with pytest.raises(TypeError, match="plasma_data.FieldMap"):
        FieldMapParams(field_map=np.zeros(3))


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"grid": GRID_3D, "bcs_field": FieldBCs.grounded(2)}, "needs the z faces"),
        ({"grid": GRID, "bcs_field": FieldBCs.grounded(3)}, "a 2D one none"),
        ({"iterations": 0}, "iterations"),
        ({"relaxation": 0.0}, "relaxation"),
        ({"relaxation": 1.1}, "relaxation"),
        ({"field_backend": "cholesky"}, "field_backend"),
        ({"integrator": "euler"}, "integrator"),
        ({"beams": [{"type": "ring", "name": "H+"}]}, "beam type"),
    ],
)
def test_settings_are_checked(settings, match) -> None:
    with pytest.raises(ValueError, match=match):
        BeamOpticsConfig(**{"grid": GRID, **settings})


def _periodic(*axes: str) -> FieldBCs:
    """The walls of a 3D grid, periodic along ``axes`` and mirrored along the others."""
    neumann = FieldBoundaryCondition.neumann(0.0)
    periodic = FieldBoundaryCondition.periodic()
    faces = [periodic if axis in axes else neumann for axis in "xyz" for _ in range(2)]
    return FieldBCs(*faces)


@pytest.mark.parametrize(
    ("axes", "settings", "match"),
    [
        ("x", {}, "the x axis"),
        ("y", {"symmetry_planes": ["y_min"]}, "symmetry plane y_min"),
        ("z", {"symmetry_planes": ["z_min"]}, "symmetry plane z_min"),
        ("y", {"adaptive_refinement": {}}, "refined boxes"),
        ("y", {"tracer_device": "gpu"}, "GPU tracer"),
    ],
)
def test_periodic_walls_that_are_refused(axes, settings, match) -> None:
    with pytest.raises(ValueError, match=match):
        BeamOpticsConfig(grid=GRID_3D, bcs_field=_periodic(*axes), **settings)


def test_a_symmetry_plane_beside_a_periodic_axis_is_allowed() -> None:
    config = BeamOpticsConfig(
        grid=GRID_3D, bcs_field=_periodic("y"), symmetry_planes=["z_min"]
    )
    assert config.bcs_field.periodic_axes == (False, True, False)


def test_a_configuration_file_is_checked() -> None:
    params = BeamOpticsConfig(grid=GRID).to_dict()
    # sections of other models, which the beam tracer does not use
    BeamOpticsConfig.from_dict({**params, "random": {"seed": 1}, "solver": {}})
    with pytest.raises(ValueError, match="configures 'BeamOptics', not 'PIC'"):
        BeamOpticsConfig.from_dict({**params, "type": "PIC"})
    with pytest.raises(KeyError, match="unknown BeamOptics settings.*'colour'"):
        BeamOpticsConfig.from_dict({**params, "colour": "red"})
