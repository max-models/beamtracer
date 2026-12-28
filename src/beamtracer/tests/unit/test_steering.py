"""Steering of a beamlet: uniform fields in a box, and the response by central differences."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import constants

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
    UniformField,
)
from beamtracer.config import BeamSpecies3D
from beamtracer.steering import plane_centroid, steering_response

NEUMANN = FieldBoundaryCondition.neumann(0.0)
DIRICHLET = FieldBoundaryCondition.dirichlet
ENERGY = 1000.0  # eV
MASS = 1.007276 * constants.atomic_mass
SPEED = np.sqrt(2.0 * ENERGY * constants.e / MASS)
BOX = (2e-3, 6e-3)  # x of the uniform fields
EXIT = 9.5e-3


def _beam(current_density: float = 1e-6, radius: float = 0.3e-3) -> BeamSpecies3D:
    return BeamSpecies3D(
        "H+", current_density, (0.0, 0.0, 0.0), (radius,), shape="disc",
        energy=ENERGY, transverse_temperature=0.0, num_particles=60,
    )  # fmt: skip


def channel(values: dict[str, float], **settings) -> BeamOpticsConfig:
    """A field-free channel with a uniform transverse field over ``BOX``."""
    electric = (0.0, values.get("E_y", 0.0), 0.0)
    magnetic = (0.0, values.get("B_y", 0.0), 0.0)
    fields = list(settings.pop("uniform_fields", []))
    if any(electric) or any(magnetic):
        fields.append(
            UniformField(
                (BOX[0], -2e-3, -2e-3), (BOX[1], 2e-3, 2e-3), electric, magnetic
            )
        )
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(41, 17, 17),
            lower_bound=(0.0, -2e-3, -2e-3),
            upper_bound=(10e-3, 2e-3, 2e-3),
        ),  # fmt: skip
        bcs_field=FieldBCs(DIRICHLET(0.0), DIRICHLET(0.0), *[NEUMANN] * 4),
        beams=[_beam()],
        uniform_fields=fields,
        iterations=1,
        tolerance=0.0,
        diagnostic_planes=[EXIT],
        **settings,
    )


def test_a_box_of_field_integrates_exactly():
    box = UniformField((1.1e-3, -1, -1), (3.7e-3, 1, 1), magnetic=(0.0, 0.2, 0.0))
    h = 0.25e-3
    x = np.arange(-4, 30) * h
    share = box.share((x, np.zeros_like(x), np.zeros_like(x)), h)
    assert np.sum(share) * h == pytest.approx(2.6e-3, rel=1e-12)
    assert share.max() == 1.0 and share.min() == 0.0
    assert UniformField(
        ("1 mm", 0, 0), ("2 mm", 1, 1), electric=("1 kV/m", 0, 0)
    ).electric[0] == pytest.approx(1000.0)


def test_uniform_fields_deflect_by_their_integral():
    """E_y turns y' by q E L / (m v^2), B_y turns z' by q B L / (m v)."""
    length = BOX[1] - BOX[0]
    base = BeamOptics(channel({}))
    base.run()
    c0, s0, _ = plane_centroid(base.plane(EXIT))
    assert np.allclose(c0[[1, 3]], 0.0, atol=1e-12)  # sampled off the axis by microns
    pushed = BeamOptics(channel({"E_y": 2e3, "B_y": 4e-3}))
    pushed.run()
    c1, s1, _ = plane_centroid(pushed.plane(EXIT))
    angle_e = constants.e * 2e3 * length / (MASS * SPEED**2)
    angle_b = constants.e * 4e-3 * length / (MASS * SPEED)
    shift = c1 - c0
    assert shift[1] == pytest.approx(angle_e, rel=2e-3)
    assert shift[3] == pytest.approx(angle_b, rel=2e-3)
    # a constant force over the box: the beam looks as if turned at its middle
    middle = EXIT - 0.5 * (BOX[0] + BOX[1])
    assert shift[0] == pytest.approx(angle_e * middle, rel=5e-3)
    assert shift[2] == pytest.approx(angle_b * middle, rel=5e-3)
    # the shape is kept
    assert np.allclose(s1, s0, rtol=2e-3, atol=1e-9)


def test_steering_response_is_linear_and_adds_up():
    response = steering_response(
        channel, {"E_y": 1e3, "B_y": 2e-3}, plane=EXIT, species="H+"
    )
    length = BOX[1] - BOX[0]
    assert response.coefficient("y_slope", "E_y") == pytest.approx(
        constants.e * length / (MASS * SPEED**2), rel=2e-3
    )
    assert response.coefficient("z_slope", "B_y") == pytest.approx(
        constants.e * length / (MASS * SPEED), rel=2e-3
    )
    assert abs(response.coefficient("z_slope", "E_y")) < 1e-12
    assert abs(response.coefficient("y_slope", "B_y")) < 1e-12
    # second order: tiny against the first over the step
    ratio = np.abs(response.second * response.steps) / np.max(np.abs(response.first))
    assert ratio.max() < 1e-2
    assert response.shape_change.max() < 1e-2
    # the kick of both at once is the sum, and agrees with a run with both
    values = {"E_y": 3e3, "B_y": -5e-3}
    both = BeamOptics(channel(values))
    both.run()
    measured, _, _ = plane_centroid(both.plane(EXIT))
    assert np.allclose(
        response.centroid + response.kick(values), measured, rtol=1e-2, atol=1e-8
    )
    data = response.to_dataset()
    assert data["first"].sel(component="z_slope", perturbation="B_y") == pytest.approx(
        response.coefficient("z_slope", "B_y")
    )
    with pytest.raises(KeyError, match="no response"):
        response.kick({"E_z": 1.0})


def aperture_lens(values: dict[str, float]) -> BeamOpticsConfig:
    """A beam accelerated onto a grid with a round aperture, field free behind it.

    The aperture is displaced in y by ``values["offset"]``.
    """
    offset = values.get("offset", 0.0)
    plate = ObjectParams(
        type="tube",
        start=(4.0e-3, offset, 0.0),
        end=(4.5e-3, offset, 0.0),
        inner_radius=1.0e-3,
        outer_radius=6e-3,
        bc_type="dirichlet",
        bc_value=-2000.0,
    )
    return BeamOpticsConfig(
        grid=GridParams(
            ndim=3,
            num_gridpoints=(49, 25, 25),
            lower_bound=(0.0, -3e-3, -3e-3),
            upper_bound=(12e-3, 3e-3, 3e-3),
        ),  # fmt: skip
        objects={"grid": plate},
        bcs_field=FieldBCs(DIRICHLET(0.0), DIRICHLET(-2000.0), *[NEUMANN] * 4),
        beams=[_beam(radius=0.2e-3)],
        iterations=1,
        tolerance=0.0,
        diagnostic_planes=[11.5e-3],
    )


@pytest.mark.slow
def test_a_displaced_aperture_steers_as_a_thin_lens():
    """Davisson and Calbick: an aperture between the fields E1 (before) and E2 (after) is a
    lens of focal length f = 4 U / (E2 - E1); a beam d off its axis turns by -d / f.

    Here the field drops from E1 to nothing: a diverging lens, so moving the aperture by
    +d (the beam d below its axis) turns the beam by d (E2 - E1) / (4 U) < 0. The step is
    most of a cell: smaller offsets move the electrode's classification in steps of a
    sub-cell, which scatters the coefficient by about 10 %.
    """
    response = steering_response(
        aperture_lens, {"offset": 0.2e-3}, plane=11.5e-3, species="H+"
    )
    upstream = 2000.0 / 4.0e-3  # V/m before the grid, none behind it
    potential = ENERGY + 2000.0  # the beam's energy at the grid, in V
    expected = (0.0 - upstream) / (4.0 * potential)
    coefficient = response.coefficient("y_slope", "offset")
    assert coefficient == pytest.approx(expected, rel=0.05)
    assert abs(response.coefficient("z_slope", "offset")) < 0.02 * abs(expected)
    ratio = np.abs(response.second * response.steps) / abs(coefficient)
    assert ratio[1, 0] < 0.01


def test_uniform_fields_in_the_configuration():
    config = channel({"E_y": 1e3, "B_y": 2e-3})
    again = BeamOpticsConfig.from_dict(config.to_dict())
    assert again.uniform_fields == config.uniform_fields
    box = {
        "lower": ("2 mm", "-2 mm", "-2 mm"),
        "upper": ("6 mm", "2 mm", "2 mm"),
        "magnetic": (0.0, "20 G", 0.0),
    }
    read = channel({}, uniform_fields=[box]).uniform_fields[0]
    assert read.magnetic == pytest.approx((0.0, 2e-3, 0.0))
    with pytest.raises(ValueError, match="lower < upper"):
        UniformField((1.0, 0.0, 0.0), (0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="components"):
        UniformField((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), electric=(1.0, 2.0))
    with pytest.raises(ValueError, match="symmetry plane 'y_min'"):
        channel({"E_y": 1.0}, symmetry_planes=["y_min"])
    with pytest.raises(ValueError, match="symmetry plane 'z_min'"):
        channel({"B_y": 1.0}, symmetry_planes=["z_min"])
    # E_x and B_y keep the y_min mirror
    channel({"B_y": 1.0}, symmetry_planes=["y_min"])
    planar = channel({}).to_dict()
    planar["grid"] = {"num_gridpoints": (41, 17), "upper_bound": (10e-3, 4e-3)}
    planar["beams"] = []
    planar["bcs_field"] = None
    planar["uniform_fields"] = [box]
    with pytest.raises(ValueError, match="needs a 3D grid"):
        BeamOpticsConfig.from_dict(planar)


@pytest.mark.slow
def test_uniform_fields_on_refined_boxes():
    """A refined box over the uniform field's box: the same deflection."""
    from beamtracer import RefinementParams

    refined = [RefinementParams(1, (1e-3, -1e-3, -1e-3), (7e-3, 1e-3, 1e-3))]
    kicks = []
    for refinement in ([], refined):
        base = BeamOptics(channel({}, refinement=refinement))
        base.run()
        pushed = BeamOptics(channel({"E_y": 2e3, "B_y": 4e-3}, refinement=refinement))
        pushed.run()
        kicks.append(
            plane_centroid(pushed.plane(EXIT))[0] - plane_centroid(base.plane(EXIT))[0]
        )
    assert np.allclose(kicks[1], kicks[0], rtol=2e-3)


def test_an_empty_plane_is_an_error():
    from beamtracer.solver.tracer import PlaneHits

    with pytest.raises(ValueError, match="no beam crosses the plane x = 0.1"):
        plane_centroid(PlaneHits(0.1))
    with pytest.raises(ValueError, match="at least one"):
        steering_response(channel, {}, plane=EXIT)
    with pytest.raises(ValueError, match="positive"):
        steering_response(channel, {"E_y": 0.0}, plane=EXIT)
