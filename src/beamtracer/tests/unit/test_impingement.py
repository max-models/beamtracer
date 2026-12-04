"""What an emitter's beam leaves on its extractor: the planar slice and the mass flow."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import atomic_mass, e

from beamtracer import BeamOptics
from beamtracer.electrospray import (
    ApexEmissionParams,
    EmittedSpecies,
    apex_emission,
    emitter_and_extractor,
    emitter_performance,
)

EMI = [EmittedSpecies("EMI+", 1.0, 111.17)]


def _plane(config) -> float:
    return config.grid.upper_bound[0] - 5e-6


def test_the_planar_slice_emits_from_both_flanks():
    config = emitter_and_extractor(
        15e-6, 20.0, 300e-6, 1800.0, planar=True, misalignment=30e-6
    )
    tip = config.objects["tip"]
    assert config.grid.coordinates == "cartesian"
    assert config.grid.lower_bound[1] == -config.grid.upper_bound[1]
    assert tip.position == 30e-6
    finest = config.refinement[-1]
    assert 0.5 * (finest.lower[1] + finest.upper[1]) == pytest.approx(30e-6)
    (beam,) = apex_emission(
        tip, 1e-3, EMI, cap_angle=30.0, num_particles=20, planar=True
    )
    position = np.array(beam.position)
    velocity = np.array(beam.velocity)
    # mirror images about the tip's centre line, normals within the cap
    np.testing.assert_allclose(position[::-1, 1] - 30e-6, -(position[:, 1] - 30e-6))
    np.testing.assert_allclose(position[::-1, 0], position[:, 0])
    np.testing.assert_allclose(velocity[::-1, 1], -velocity[:, 1])
    angle = np.degrees(np.arctan2(np.abs(velocity[:, 1]), velocity[:, 0]))
    assert angle.max() < 30.0
    assert sum(beam.current) == pytest.approx(1e-3)
    with pytest.raises(ValueError, match="on the axis"):
        apex_emission(tip, 1e-7, EMI)
    with pytest.raises(ValueError, match="planar slice"):
        emitter_and_extractor(15e-6, 20.0, 300e-6, 1800.0, misalignment=30e-6)


def test_the_extractor_takes_the_mass_of_the_ions_it_stops():
    config = emitter_and_extractor(15e-6, 20.0, 300e-6, 1800.0, aperture_radius=150e-6)
    plane = _plane(config)
    model = BeamOptics(
        config,
        emission=ApexEmissionParams(EMI, current=3e-7, cap_angle=45.0),
        diagnostic_planes=[plane],
    ).run()
    trace = model.state.trace
    assert trace.species is not None and trace.species.shape == trace.current.shape
    performance = emitter_performance(model, plane)
    current = float(performance.electrode_current.sel(electrode="extractor"))
    mass = float(performance.electrode_mass_flow.sel(electrode="extractor"))
    assert 0.0 < current < 3e-7
    assert mass == pytest.approx(current / e * 111.17 * atomic_mass)
    assert float(performance.electrode_mass_flow.sel(electrode="tip")) == 0.0


def test_a_misaligned_tip_sends_its_beam_into_the_slit():
    currents = []
    for misalignment in (0.0, 50e-6):
        config = emitter_and_extractor(
            15e-6, 20.0, 300e-6, 1800.0,
            aperture_radius=150e-6, planar=True, misalignment=misalignment,
        )  # fmt: skip
        plane = _plane(config)
        model = BeamOptics(
            config,
            emission=ApexEmissionParams(EMI, current=1e-3, cap_angle=30.0),
            diagnostic_planes=[plane],
        ).run()
        performance = emitter_performance(model, plane)
        currents.append(float(performance.electrode_current.sel(electrode="extractor")))
    assert currents[0] == 0.0
    assert currents[1] > 0.05e-3
