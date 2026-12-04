"""Synthetic diagnostics of an emitter's beam: analyser, time of flight, Faraday cup."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import atomic_mass, e

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ParticleBeam,
)
from beamtracer.electrospray import (
    EmittedSpecies,
    apex_emission,
    emitter_and_extractor,
    emitter_performance,
    faraday_cup,
    retarding_potential,
    time_of_flight,
)

LENGTH, SPEED, MASS = 1e-3, 3e4, 111.17
PLANE = LENGTH - 1e-6


def _model(angle: float = 0.0, current: float = 1e-9) -> BeamOptics:
    """One ion species drifting at an ``angle`` to the axis through a field-free cylinder."""
    grounded = FieldBoundaryCondition.dirichlet(0.0)
    velocity = SPEED * np.array([np.cos(angle), np.sin(angle), 0.0])
    beam = ParticleBeam(
        "EMI+", position=[(0.0, 1e-6, 0.0)], velocity=[velocity], current=[current],
        mass=MASS,
    )  # fmt: skip
    config = BeamOpticsConfig(
        grid=GridParams(
            num_gridpoints=(41, 21),
            lower_bound=(0.0, 0.0),
            upper_bound=(LENGTH, 0.5e-3),
            coordinates="cylindrical",
        ),
        bcs_field=FieldBCs(
            x_lower=grounded,
            x_upper=grounded,
            y_lower=FieldBoundaryCondition.neumann(0.0),
            y_upper=grounded,
        ),
        beams=[beam],
        iterations=1,
        diagnostic_planes=[PLANE],
    )
    return BeamOptics(config).run()


def test_the_analyser_steps_at_the_energy_per_charge():
    angle = np.radians(20.0)
    model = _model(angle)
    energy = 0.5 * MASS * atomic_mass * SPEED**2 / e
    potentials = energy * np.array(
        [0.5, 0.99 * np.cos(angle) ** 2, 1.01 * np.cos(angle) ** 2, 0.99, 1.01]
    )
    normal = retarding_potential(model, PLANE, potentials).sel(species="EMI+")
    np.testing.assert_allclose(normal, [1e-9, 1e-9, 0.0, 0.0, 0.0])
    full = retarding_potential(model, PLANE, potentials, normal=False)
    np.testing.assert_allclose(full.sel(species="EMI+"), [1e-9, 1e-9, 1e-9, 1e-9, 0.0])
    assert full.potential.attrs["units"] == "V"


def test_the_time_of_flight_steps_at_the_arrival():
    model = _model()
    arrival = 0.5 / SPEED
    signal = time_of_flight(model, PLANE, 0.5, [0.0, 0.99 * arrival, 1.01 * arrival])
    np.testing.assert_allclose(signal.sel(species="EMI+"), [1e-9, 1e-9, 0.0])
    # the mass per charge from the step: 2 W t^2 / L^2 (W the energy per charge)
    energy = 0.5 * MASS * atomic_mass * SPEED**2 / e
    assert 2 * energy * e * arrival**2 / 0.5**2 / atomic_mass == pytest.approx(MASS)


def test_the_faraday_cup_sees_the_angle():
    angle = 20.0  # out to 0.36 mm at the plane, inside the cylinder
    model = _model(np.radians(angle))
    cup = faraday_cup(model, PLANE, 0.1, bins=90, apex=0.0)
    per_sr = cup.sel(species="EMI+")
    assert float(cup.angle[np.argmax(per_sr.values)]) == pytest.approx(angle, abs=1.0)
    edges = np.radians(np.linspace(0.0, 90.0, 91))
    solid = 2 * np.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    assert float(np.sum(per_sr.values * solid)) == pytest.approx(1e-9)
    with pytest.raises(ValueError, match="beyond"):
        faraday_cup(model, PLANE, 0.5e-3, apex=0.0)
    with pytest.raises(ValueError, match="apex"):
        faraday_cup(model, PLANE, 0.1)


def test_an_emitter_without_fragmentation():
    config = emitter_and_extractor(15e-6, 20.0, 300e-6, 1800.0, cells=10, levels=2)
    beams = apex_emission(
        config.objects["tip"], 1e-7, [EmittedSpecies("EMI+", 1.0, MASS)]
    )
    plane = config.grid.upper_bound[0] - 10e-6
    model = BeamOptics(config.replace(beams=beams, diagnostic_planes=[plane])).run()
    ds = emitter_performance(model, plane)
    assert float(ds.neutral_thrust) == 0.0 and ds.neutral_rate.shape == (0, 45)
    cup = faraday_cup(model, plane, 0.01, bins=9)
    edges = np.radians(np.linspace(0.0, 90.0, 10))
    solid = 2 * np.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    assert float(np.sum(cup.sel(species="EMI+").values * solid)) == pytest.approx(
        float(ds.plane_current)
    )
