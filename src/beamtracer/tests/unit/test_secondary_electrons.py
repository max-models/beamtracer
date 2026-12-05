"""Secondary electrons of an emitter's extractor: where trajectories end and where the electrons go."""

from __future__ import annotations

import numpy as np
import pytest
from plasmacoll import EMI_BF4
from scipy import constants

from beamtracer import BeamOptics
from beamtracer.config import FragmentationParams
from beamtracer.electrospray import (
    ApexEmissionParams,
    EmittedSpecies,
    _ends,
    emitter_and_extractor,
    emitter_performance,
    secondary_electrons,
)
from beamtracer.solver.tracer import ELECTRODE

EMI = [EmittedSpecies("EMI+", 1.0, 111.17)]


def _model(numpy: bool = False, **settings) -> BeamOptics:
    """An emitter whose wide start cap sends most of its ions onto the extractor."""
    config = emitter_and_extractor(
        15e-6, 20.0, 300e-6, 1800.0, aperture_radius=150e-6, cells=30, levels=4
    )
    emission = settings.pop(
        "emission", ApexEmissionParams(EMI, current=3e-7, cap_angle=45.0)
    )
    model = BeamOptics(
        config,
        emission=emission,
        diagnostic_planes=[config.grid.upper_bound[0] - 5e-6],
        **settings,
    )
    if numpy:
        model.tracer.compiled = False
    return model.run()


def test_the_trajectories_end_inside_what_they_hit():
    model = _model(numpy=True)
    trace = model.state.trace
    assert trace.end is not None and trace.end.shape == (3, trace.status.size)
    assert trace.end_velocity is not None
    hit = trace.status == ELECTRODE
    assert hit.sum() > 10
    px, py = model.tracer._project(trace.end[:, hit])
    np.testing.assert_array_equal(model.mesh.inside_solid(px, py), trace.electrode[hit])
    # the ions arrive at the beam's energy: 1800 eV
    speed = np.linalg.norm(trace.end_velocity[:, hit], axis=0)
    energy = 0.5 * model.species_mass[0] * speed**2 / constants.e
    np.testing.assert_allclose(energy, 1800.0, rtol=0.05)


def test_the_ends_of_a_compiled_trace_are_traced_again():
    model = _model()
    trace = model.state.trace
    ends = _ends(model)
    assert ends.end is not None
    if trace.end is None:  # the compiled tracer ran
        np.testing.assert_array_equal(ends.status, trace.status)
        np.testing.assert_array_equal(ends.electrode, trace.electrode)
    else:
        assert ends is trace


def test_the_extractor_electrons_stream_back_to_the_emitter():
    model = _model()
    electrons = secondary_electrons(model, 0.3)
    performance = emitter_performance(model, model.config.diagnostic_planes[0])
    ions = float(performance.electrode_current.sel(electrode="extractor"))
    assert float(electrons.ion_current) == pytest.approx(ions)
    assert ions > 0.5 * 3e-7
    emitted = float(electrons.emitted_electron_current)
    # singly charged ions: 0.3 electrons per ion
    assert emitted == pytest.approx(0.3 * ions)
    current = electrons.electron_current
    assert float(current.sum()) == pytest.approx(emitted)
    assert electrons.attrs["unresolved_impacts"] == 0
    # the struck face looks at the tip: its electrons fall back to the emitter
    back = float(current.sel(destination="tip") + current.sel(destination="substrate"))
    assert back == pytest.approx(emitted)
    assert float(electrons.emitter_current) == pytest.approx(3e-7 + back)
    assert float(electrons.electrode_current) == pytest.approx(
        ions + emitted - float(current.sel(destination="extractor"))
    )
    # twice the yield, twice the electrons
    double = secondary_electrons(model, 0.6, polar=2, azimuth=2, energy=5.0)
    assert float(double.emitted_electron_current) == pytest.approx(2.0 * emitted)
    assert float(secondary_electrons(model, 0.0).electron_current.sum()) == 0.0


def test_the_neutral_fragments_free_electrons_too():
    species = [
        EmittedSpecies(EMI_BF4.cluster(n), fraction, EMI_BF4.cluster_mass(n))
        for n, fraction in ((0, 0.5), (1, 0.5))
    ]
    model = _model(
        emission=ApexEmissionParams(
            species, current=3e-7, cap_angle=45.0, num_particles=20
        ),
        fragmentation=FragmentationParams(
            [EMI_BF4.fragmentation(1, "50 ns")], strata=4
        ),
    )
    assert model.state.trace.end is not None
    ions = secondary_electrons(model)
    rate = float(ions.neutral_rate)
    assert rate > 0.0
    both = secondary_electrons(model, neutral_yield=0.5)
    assert float(both.emitted_electron_current) == pytest.approx(
        float(ions.emitted_electron_current) + 0.5 * constants.e * rate
    )


def test_the_checks():
    model = _model(iterations=1)
    with pytest.raises(ValueError, match="no electrode 'grid'"):
        secondary_electrons(model, electrode="grid")
    with pytest.raises(ValueError, match="negative"):
        secondary_electrons(model, -0.1)
    config = model.config.replace(
        objects={"extractor": model.config.objects["extractor"]}, emission=None
    )
    with pytest.raises(ValueError, match="emitter_tip"):
        secondary_electrons(BeamOptics(config, iterations=1).run())


def test_a_misaligned_blade_lights_up_one_side_of_the_slit():
    config = emitter_and_extractor(
        15e-6, 20.0, 300e-6, 1800.0,
        aperture_radius=150e-6, planar=True, misalignment=50e-6, cells=30, levels=4,
    )  # fmt: skip
    model = BeamOptics(
        config,
        emission=ApexEmissionParams(EMI, current=1e-3, cap_angle=30.0),
    ).run()
    electrons = secondary_electrons(model, 0.3)
    ions = float(electrons.ion_current)
    assert ions > 0.05e-3
    assert float(electrons.emitted_electron_current) == pytest.approx(0.3 * ions)
    assert float(electrons.electron_current.sum()) == pytest.approx(0.3 * ions)
    # the ions strike the side the tip leans to
    trace = _ends(model)
    hit = (trace.status == ELECTRODE) & (trace.electrode == 1)
    assert np.all(trace.end[1, hit] > 0.0)
