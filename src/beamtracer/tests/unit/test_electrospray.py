"""The vacuum field of an emitter tip facing a plane, against the exact solution."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from simgeometry import EmitterTip2D

from beamtracer import BeamOptics, ObjectParams, ShapeParams, SymbolicSpaceFunction
from beamtracer.electrospray import HyperboloidField, tip_facing_plane

RADIUS, GAP, VOLTAGE = 5e-6, 100e-6, 1000.0


def test_the_exact_field():
    field = HyperboloidField(RADIUS, GAP, VOLTAGE)
    tip = EmitterTip2D.facing_plane(0, 0.0, 0.0, 1e-4, RADIUS, GAP)
    assert field.half_angle == pytest.approx(tip.half_angle)
    assert field.potential(GAP, 0.0) == pytest.approx(VOLTAGE)
    assert field.potential(2 * GAP, 0.0) == pytest.approx(VOLTAGE)  # inside the tip
    assert field.potential(0.0, 3e-5) == pytest.approx(0.0)
    assert field.axis_field(GAP) == pytest.approx(field.apex_field)
    # the potential is constant on the tip's surface
    u = np.linspace(0.0, 50e-6, 5)
    a = RADIUS / np.tan(np.radians(field.half_angle)) ** 2
    radius = np.tan(np.radians(field.half_angle)) * np.sqrt(u**2 + 2 * a * u)
    np.testing.assert_allclose(field.potential(GAP + u, radius), VOLTAGE, rtol=1e-9)
    # the apex field from the potential on the axis
    h = 1e-9
    slope = (field.potential(GAP, 0.0) - field.potential(GAP - h, 0.0)) / h
    assert slope == pytest.approx(field.apex_field, rel=1e-3)
    # a sharp tip far from the plane: 2 V / (R ln(4 d / R))
    far = HyperboloidField(1e-6, 1.0, VOLTAGE)
    assert far.apex_field == pytest.approx(
        2 * VOLTAGE / (1e-6 * np.log(4.0 / 1e-6)), rel=1e-5
    )
    with pytest.raises(ValueError):
        HyperboloidField(0.0, GAP, VOLTAGE)


def test_the_expression_is_the_potential():
    field = HyperboloidField(RADIUS, GAP, -VOLTAGE)
    plane = 3 * GAP
    x = np.array([0.0, 1.5 * GAP, 2 * GAP, 2.5 * GAP, plane])
    y = np.array([1e-5, 2e-5, 0.0, 5e-5, 1e-5])
    values = SymbolicSpaceFunction(field.expression(plane), "V").evaluate(x, y)
    np.testing.assert_allclose(values, field.potential(plane - x, y), atol=1e-9)


def test_the_emitter_tip_shape():
    shape = ShapeParams(
        "emitter_tip",
        axis=0,
        position=0.0,
        base=0.0,
        apex="100 um",
        apex_radius="5 um",
        half_angle="0.5 rad",
    )
    assert shape.half_angle == pytest.approx(np.degrees(0.5))
    assert shape.to_dict()["half_angle"].endswith(" deg")
    assert ShapeParams.from_dict(shape.to_dict()) == shape
    bc = {"type": "dirichlet", "potential": VOLTAGE}
    electrode = ObjectParams.from_dict({**shape.to_dict(), "bc": bc})
    assert electrode.to_dict()["half_angle"] == shape.to_dict()["half_angle"]
    tip = electrode.build()
    assert isinstance(tip, EmitterTip2D)
    inside = xp.to_numpy(tip.contains_points(xp.asarray([[50e-6, 50e-6], [0.0, 1e-4]])))
    np.testing.assert_array_equal(inside, [True, False])


def test_the_solved_field_of_a_tip_facing_a_plane():
    field = HyperboloidField(RADIUS, GAP, VOLTAGE)
    model = BeamOptics(tip_facing_plane(RADIUS, GAP, VOLTAGE, levels=4)).run()
    assert model.stats["launched"] == 0
    layout = model.state.layout
    exact = field.potential(2 * GAP - layout.x, layout.y)
    assert np.max(np.abs(model.state.composite_potential - exact)) < 0.01 * VOLTAGE
    assert model.surface_fields()["tip"] == pytest.approx(field.apex_field, rel=0.01)
    # without the boxes the apex is under-resolved: its field is far too low
    coarse = BeamOptics(tip_facing_plane(RADIUS, GAP, VOLTAGE, levels=0)).run()
    assert coarse.surface_fields()["tip"] < 0.7 * field.apex_field
    # the field on the axis in front of the apex
    s = np.array([0.2, 0.5, 0.8]) * GAP
    e_x = model.electric_field_at(2 * GAP - s, np.zeros(3))[0]
    np.testing.assert_allclose(e_x, field.axis_field(s), rtol=0.03)
