"""Tests of the electrospray emitter problem, on a coarse mesh."""

from __future__ import annotations

import numpy as np
import pytest
from plasmacoll import EMI_BF4

from beamtracer.electrospray import FieldEvaporation, emitter_performance
from beamtracer.optimization import optimize, scan
from beamtracer.optimization.emitter import Emitter

#: Few rings, no fragmentation: a solve takes a fraction of a second.
COARSE = Emitter(num_particles=20, cells=30, levels=4)


def test_the_emitter_configuration() -> None:
    config = COARSE.config({"gap": 200e-6, "voltage": 2000.0})
    tip, extractor = config.objects["tip"], config.objects["extractor"]
    assert tip.bc_value == 2000.0 and extractor.bc_value == 0.0
    assert extractor.vertices[0][0] == pytest.approx(COARSE.height + 200e-6)
    # the domain keeps its length, the plane its place
    assert config.grid.upper_bound[0] == pytest.approx(
        COARSE.config().grid.upper_bound[0], abs=COARSE.config().grid.deltas[0]
    )
    assert config.diagnostic_planes == [COARSE.plane]
    assert config.emission.current == 300e-9 and config.fragmentation is None
    assert [s.name for s in config.emission.species] == [
        EMI_BF4.cluster(n) for n in range(3)
    ]
    law = Emitter(
        law=FieldEvaporation(), fragmentation=[EMI_BF4.fragmentation(1, "1.5 us")]
    )
    config = law.config()
    assert config.emission.current is None and config.emission.law == FieldEvaporation()
    assert config.fragmentation.strata == 16
    with pytest.raises(KeyError, match="unknown"):
        COARSE.config({"height": 1e-4})


def test_a_design_that_does_not_fit_is_a_failed_evaluation() -> None:
    problem = COARSE.problem({"gap": (100e-6, 800e-6)})
    evaluation = problem.evaluate({"gap": 700e-6})
    assert not evaluation.ok
    assert "no drift" in str(evaluation.failure)
    with pytest.raises(ValueError, match="objective"):
        COARSE.problem({"gap": (100e-6, 400e-6)}, objective="thrust")


def test_the_evaluation_measures_divergence_and_impingement() -> None:
    emitter = Emitter(num_particles=20, cells=30, levels=4, min_thrust=1e-7)
    model = emitter.solve()
    evaluation = emitter.measure(model)
    performance = emitter_performance(model, emitter.plane)
    assert evaluation.ok
    assert evaluation.objectives["divergence"] == pytest.approx(
        float(performance.half_angle_95)
    )
    landed = float(performance.electrode_mass_flow.sel(electrode="extractor"))
    assert evaluation.objectives["impingement"] == pytest.approx(
        landed / float(performance.mass_flow)
    )
    assert evaluation.constraints["impingement"] == pytest.approx(
        evaluation.objectives["impingement"] - 0.01
    )
    thrust = evaluation.diagnostics["thrust"]
    assert 0.0 < thrust < 1e-7
    assert evaluation.constraints["thrust"] == pytest.approx(1.0 - thrust / 1e-7)
    assert not evaluation.feasible or evaluation.constraints["thrust"] <= 0.0
    assert COARSE.measure(model).constraints["thrust"] == -1.0


@pytest.mark.slow
def test_a_wider_hole_takes_less_and_the_search_finds_it() -> None:
    emitter = Emitter(num_particles=20, cells=30, levels=4, cap_angle=40.0)
    problem = emitter.problem(
        {"aperture": (80e-6, 300e-6)}, objective="impingement", constraints=()
    )
    apertures = np.array([100e-6, 150e-6, 200e-6, 250e-6])
    grid = scan(problem, {"aperture": apertures})
    share = [e.objectives["impingement"] for e in grid.evaluations]
    assert np.all(np.diff(share) <= 0.0)
    assert share[0] > 0.1
    # the narrowest hole that keeps the ions off the extractor, at most 1% of the mass
    limited = emitter.problem(
        {"aperture": (80e-6, 300e-6)},
        objective="divergence",
        constraints=("impingement",),
    )
    result = optimize(limited, seed=1, popsize=4, maxiter=4)
    best = result.best
    assert best is not None and best.feasible
    assert best.objectives["impingement"] <= 0.01
