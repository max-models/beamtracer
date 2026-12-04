"""Field-evaporated emission: the law, its configuration and the self-consistent current."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import constants

from beamtracer import BeamOptics, BeamOpticsConfig
from beamtracer.electrospray import (
    ApexEmissionParams,
    EmittedSpecies,
    FieldEvaporation,
    emitter_and_extractor,
    emitter_performance,
)

SPECIES = [
    EmittedSpecies("EMI+", 0.6, 111.17),
    EmittedSpecies("(EMI-BF4)EMI+", 0.4, 309.15),
]
PLANE = 640e-6


def _config(voltage: float = 1800.0, **emission) -> BeamOpticsConfig:
    """A small emitter with its extractor, emitting ``SPECIES``."""
    return emitter_and_extractor(
        10e-6, 49.3, 100e-6, voltage,
        iterations=40, diagnostic_planes=[PLANE],
        emission=ApexEmissionParams(SPECIES, num_particles=10, **emission),
    )  # fmt: skip


def test_the_evaporated_current_density_by_hand():
    law = FieldEvaporation(enhancement=1.0)
    field = 1.5e9
    # the barrier is lowered by sqrt(e^3 E / (4 pi eps0)): 1.47 eV at 1.5 V/nm
    lowering = np.sqrt(constants.e * field / (4 * np.pi * constants.epsilon_0))
    assert lowering == pytest.approx(1.4703, rel=1e-3)
    kt = constants.k * 300.0
    expected = (
        kt / constants.h * constants.epsilon_0 * field
        * np.exp(-(1.7 - lowering) * constants.e / kt)
    )  # fmt: skip
    assert law.current_density(field) == pytest.approx(expected)
    assert law.current_density(field) == pytest.approx(1.12e7, rel=0.02)
    # above the field where the barrier vanishes the exponent stays at one
    strong = (1.7 / 3.7947e-5) ** 2 * 1.5
    assert law.current_density(strong) == pytest.approx(
        kt / constants.h * constants.epsilon_0 * strong
    )


def test_the_emitted_current_rises_with_the_apex_field():
    law = FieldEvaporation(solvation_energy="1.6 eV", area="1e-15 m2")
    apex = np.array([3e7, 4e7, 5e7, 6e7])
    current = law.current(apex)
    assert np.all(np.diff(current) > 0.0)
    assert current[1] == pytest.approx(1e-15 * law.current_density(30 * 4e7))
    with pytest.raises(ValueError, match="positive"):
        FieldEvaporation(temperature=0.0)


def test_the_emission_parameters_and_their_checks():
    emission = ApexEmissionParams(
        [{"name": "EMI+", "fraction": 1.0, "mass": "111.17 u"}],
        law={"enhancement": 25.0, "solvation_energy": "1.6 eV"},
    )
    assert emission.species[0] == EmittedSpecies("EMI+", 1.0, 111.17)
    assert emission.law == FieldEvaporation(solvation_energy=1.6, enhancement=25.0)
    with pytest.raises(ValueError, match="one of them"):
        ApexEmissionParams(SPECIES)
    with pytest.raises(ValueError, match="one of them"):
        ApexEmissionParams(SPECIES, current=1e-7, law=FieldEvaporation())
    with pytest.raises(ValueError, match="relaxation"):
        ApexEmissionParams(SPECIES, current=1e-7, relaxation=0.0)
    config = _config(law=FieldEvaporation(), relaxation=0.3)
    again = BeamOpticsConfig.from_dict(config.to_dict())
    assert again.emission == config.emission
    with pytest.raises(ValueError, match="'emitter_tip' electrode named 'needle'"):
        _config(current=1e-7, electrode="needle")


def test_a_given_current_is_emitted_as_it_is():
    model = BeamOptics(_config(current=2e-7)).run()
    assert model.species_names == ["EMI+", "(EMI-BF4)EMI+"]
    assert model.emission_current == 2e-7
    assert model.emission_history == []
    performance = emitter_performance(model, PLANE)
    assert float(performance.emitted_current) == pytest.approx(2e-7)
    assert float(performance.plane_current) + float(
        performance.lost_current
    ) == pytest.approx(2e-7, rel=1e-6)


def test_the_current_of_the_apex_field_is_self_consistent():
    law = FieldEvaporation(enhancement=33.0)
    model = BeamOptics(_config(2000.0, law=law)).run()
    history = model.emission_history
    assert len(history) == len(model.state.history)
    first, last = history[0], history[-1]
    # the vacuum field of the first iteration evaporates more than the beam lets through:
    # its space charge lowers the apex field until the current matches it
    assert last["apex_field"] < first["apex_field"]
    assert last["current"] < 0.5 * first["law_current"]
    assert last["current"] == pytest.approx(law.current(last["apex_field"]), rel=0.01)
    assert model.emission_current == last["current"]
    assert model.surface_fields()["tip"] == pytest.approx(last["apex_field"], rel=0.01)
    performance = emitter_performance(model, PLANE)
    assert float(performance.emitted_current) == pytest.approx(last["current"])


def test_a_field_too_weak_to_evaporate_emits_nothing():
    law = FieldEvaporation(solvation_energy=100.0)
    model = BeamOptics(_config(law=law)).run()
    assert model.emission_current == 0.0
    assert model.stats["launched"] == 0


def test_a_node_almost_on_the_apex_keeps_the_surface_field_finite():
    # with 30 cells the finest box has a node a hair off the apex
    coarse = emitter_and_extractor(10e-6, 49.3, 100e-6, 1500.0, cells=30, levels=4)
    fine = emitter_and_extractor(10e-6, 49.3, 100e-6, 1500.0, cells=40, levels=6)
    tip = BeamOptics(coarse, iterations=1).run().surface_fields()["tip"]
    reference = BeamOptics(fine, iterations=1).run().surface_fields()["tip"]
    assert tip == pytest.approx(reference, rel=0.1)


def test_an_overshooting_current_is_mixed_in_more_slowly():
    law = FieldEvaporation(enhancement=33.0)
    model = BeamOptics(_config(2000.0, law=law, relaxation=1.0)).run()
    history = model.emission_history
    weights = [h["weight"] for h in history]
    assert weights[0] == 1.0
    assert weights[-1] < 1.0
    assert np.all(np.diff(weights) <= 0.0)
    last = history[-1]
    assert last["current"] == pytest.approx(law.current(last["apex_field"]), rel=0.01)
