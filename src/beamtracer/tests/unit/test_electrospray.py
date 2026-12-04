"""The vacuum field of an emitter tip facing a plane, against the exact solution."""

from __future__ import annotations

import dataclasses

import cunumpy as xp
import numpy as np
import pytest
from scipy.constants import atomic_mass, e
from simgeometry import EmitterTip2D

from beamtracer import BeamOptics, ObjectParams, ShapeParams, SymbolicSpaceFunction
from beamtracer.electrospray import (
    EmittedSpecies,
    HyperboloidField,
    apex_emission,
    tip_facing_plane,
)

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
    assert model.surface_fields()["tip"] == pytest.approx(field.apex_field, rel=0.02)
    # without the boxes the apex is under-resolved: its field is far too low
    coarse = BeamOptics(tip_facing_plane(RADIUS, GAP, VOLTAGE, levels=0)).run()
    assert coarse.surface_fields()["tip"] < 0.7 * field.apex_field
    # the field on the axis in front of the apex
    s = np.array([0.2, 0.5, 0.8]) * GAP
    e_x = model.electric_field_at(2 * GAP - s, np.zeros(3))[0]
    np.testing.assert_allclose(e_x, field.axis_field(s), rtol=0.03)


SPECIES = [
    EmittedSpecies("EMI+", 0.5, 111.17),
    EmittedSpecies("(EMI-BF4)EMI+", 0.4, "309.15 u"),
    EmittedSpecies("(EMI-BF4)2EMI+", 0.1, 507.13),
]


def test_emitted_species_checks():
    assert SPECIES[1].mass == pytest.approx(309.15)
    with pytest.raises(ValueError):
        EmittedSpecies("x", 1.5, 100.0)
    with pytest.raises(ValueError):
        EmittedSpecies("x", 0.5, 100.0, charge=0.0)


def test_apex_emission_starts_on_the_cap():
    config = tip_facing_plane(RADIUS, GAP, VOLTAGE)
    tip = config.objects["tip"]
    tan_theta = np.tan(np.radians(tip.half_angle))
    a = RADIUS / tan_theta**2
    beams = apex_emission(tip, 3e-7, SPECIES, cap_angle=60.0, energy=2.0)
    assert [beam.name for beam in beams] == [s.name for s in SPECIES]
    for beam, species in zip(beams, SPECIES, strict=True):
        position, velocity = np.array(beam.position), np.array(beam.velocity)
        speed = np.linalg.norm(velocity, axis=1)
        normal = velocity / speed[:, None]
        # an offset of 1% of the apex radius from the tip's surface, along its normal
        surface = position - 0.01 * RADIUS * normal
        u = GAP - surface[:, 0]
        np.testing.assert_allclose(
            surface[:, 1], tan_theta * np.sqrt(u**2 + 2 * a * u), atol=1e-15
        )
        slope = tan_theta * (u + a) / np.sqrt(u**2 + 2 * a * u)
        np.testing.assert_allclose(normal[:, 1] / normal[:, 0], 1.0 / slope)
        polar = np.degrees(np.arctan2(normal[:, 1], normal[:, 0]))
        assert polar.max() < 60.0 and polar.min() > 0.0
        assert not np.any(tip.build().contains_points(xp.asarray(position[:, :2].T)))
        # the rings have equal areas: the outer ones are narrower in angle
        assert np.all(np.diff(np.diff(polar)) < 0.0)
        energy = 0.5 * species.mass * atomic_mass * speed**2 / e
        np.testing.assert_allclose(energy, 2.0)
        assert sum(beam.current) == pytest.approx(3e-7 * species.fraction)
    # a tip pointing toward -x
    flipped = ObjectParams(
        "emitter_tip", "dirichlet", -VOLTAGE, axis=0, position=0.0, base=GAP,
        apex=0.0, apex_radius=RADIUS, half_angle=20.0,
    )  # fmt: skip
    (beam,) = apex_emission(flipped, 1e-7, [EmittedSpecies("BF4-", 1.0, 86.8, -1.0)])
    assert np.all(np.array(beam.velocity)[:, 0] < 0.0)
    assert np.all(np.array(beam.position)[:, 0] < 0.01 * RADIUS)


def test_apex_emission_checks():
    tip = tip_facing_plane(RADIUS, GAP, VOLTAGE).objects["tip"]
    plate = ObjectParams("circle", "dirichlet", 0.0, midpoint=(0.0, 0.0), radius=1e-3)
    with pytest.raises(ValueError, match="emitter_tip"):
        apex_emission(plate, 1e-7, SPECIES)
    with pytest.raises(ValueError, match="axis"):
        apex_emission(dataclasses.replace(tip, position=1e-5), 1e-7, SPECIES)
    with pytest.raises(ValueError, match="sum to 1"):
        apex_emission(tip, 1e-7, SPECIES[:2])
    with pytest.raises(ValueError, match="cap_angle"):
        apex_emission(tip, 1e-7, SPECIES, cap_angle=0.0)
    with pytest.raises(ValueError, match="cap_angle"):
        apex_emission(tip, 1e-7, SPECIES, cap_angle=90.0 - tip.half_angle)
    with pytest.raises(ValueError, match="positive"):
        apex_emission(tip, 0.0, SPECIES)


def test_the_emitted_beam_gains_the_potential_drop():
    config = tip_facing_plane(RADIUS, GAP, VOLTAGE)
    beams = apex_emission(config.objects["tip"], 3e-7, SPECIES, energy=1.0)
    plane = 2 * GAP - 0.5e-6
    model = BeamOptics(
        config.replace(beams=beams, diagnostic_planes=[plane], tolerance=1e-3)
    ).run()
    assert model.stats["transmitted"] == model.stats["launched"] == 3 * 50
    assert model.stats["converged"]
    hits = model.plane(plane)
    field = HyperboloidField(RADIUS, GAP, VOLTAGE)
    start = np.array(beams[0].position)
    drop = field.potential(2 * GAP - start[:, 0], start[:, 1]) - field.potential(
        0.5e-6, 0.0
    )
    for number, species in enumerate(SPECIES):
        mine = hits.species == number
        assert hits.current[mine].sum() == pytest.approx(3e-7 * species.fraction)
        speed2 = np.sum(hits.velocity[:, mine] ** 2, axis=0)
        energy = 0.5 * species.mass * atomic_mass * speed2 / e
        # to 0.1% of the voltage: the solved potential at the start and 300 nA of space charge
        assert np.mean(energy) == pytest.approx(1.0 + drop.mean(), abs=1.0)
        # each start interpolated in a cell a third of a micron wide: 0.2% of the voltage
        np.testing.assert_allclose(energy, 1.0 + drop.mean(), atol=2.0)
