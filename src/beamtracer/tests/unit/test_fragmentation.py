"""Fragmentation in flight: decay statistics, products, neutrals and the emitter's outputs."""

from __future__ import annotations

import numpy as np
import pytest
from plasmacoll import EMI_BF4, Decay
from scipy.constants import atomic_mass, e

from beamtracer import (
    BeamOptics,
    BeamOpticsConfig,
    ChargeChangingParams,
    FieldBCs,
    FieldBoundaryCondition,
    FragmentationParams,
    GridParams,
    ObjectParams,
    ParticleBeam,
)
from beamtracer.electrospray import (
    EmittedSpecies,
    apex_emission,
    emitter_and_extractor,
    emitter_performance,
)
from beamtracer.solver.fragmentation import Fragmentation, NeutralFragments
from beamtracer.solver.tracer import ELECTRODE, TRANSMITTED, BeamTracer

LENGTH = 1e-3
SPEED = 2e4
DIMER, MONOMER = EMI_BF4.cluster_mass(1), EMI_BF4.cluster_mass(0)


def _drift(beams, channels, *, strata=64, objects=None, **settings):
    """A field-free cylinder: every face and electrode grounded, no space charge."""
    grounded = FieldBoundaryCondition.dirichlet(0.0)
    return BeamOpticsConfig(
        grid=GridParams(
            num_gridpoints=(41, 11),
            lower_bound=(0.0, 0.0),
            upper_bound=(LENGTH, 0.25e-3),
            coordinates="cylindrical",
        ),
        bcs_field=FieldBCs(
            x_lower=grounded,
            x_upper=grounded,
            y_lower=FieldBoundaryCondition.neumann(0.0),
            y_upper=grounded,
        ),
        objects=objects or {},
        beams=beams,
        fragmentation=FragmentationParams(channels, strata=strata),
        iterations=1,
        diagnostic_planes=[LENGTH - 1e-6],
        **settings,
    )


def _beam(name, mass, current=1e-9, angle=0.0):
    velocity = SPEED * np.array([np.cos(angle), np.sin(angle), 0.0])
    return ParticleBeam(
        name, position=[(0.0, 1e-6, 0.0)], velocity=[velocity], current=[current],
        mass=mass,
    )  # fmt: skip


def emitter_performance_free(model):
    """The thrust through the plane of a field-free model (ions plus neutrals)."""
    hits = model.plane(LENGTH - 1e-6)
    ions = np.sum(
        hits.current / e * model.species_mass[hits.species] * hits.velocity[0]
    )
    neutrals = model.state.trace.neutrals
    index, _ = neutrals.crossing(LENGTH - 1e-6)
    return ions + np.sum(
        neutrals.rate[index] * neutrals.mass[index] * neutrals.velocity[0, index]
    )


def test_the_surviving_share_is_exponential():
    lifetime = 2.0 * LENGTH / SPEED  # half a lifetime to the plane
    decay = EMI_BF4.fragmentation(1, lifetime=lifetime)
    model = BeamOptics(_drift([_beam(decay.parent, DIMER)], [decay])).run()
    assert model.species_names == [decay.parent, f"EMI+ from {decay.parent}"]
    hits = model.plane(LENGTH - 1e-6)
    survived = hits.current[hits.species == 0].sum() / 1e-9
    assert survived == pytest.approx(np.exp(-0.5 * (1 - 1e-3)), abs=1.0 / 64)
    assert hits.current.sum() == pytest.approx(1e-9)  # the ions keep the current
    # the products and the neutrals keep the parent's velocity
    np.testing.assert_allclose(hits.velocity[0], SPEED, rtol=1e-9)
    neutrals = model.state.trace.neutrals
    assert len(neutrals) == np.sum(hits.species == 1)
    np.testing.assert_allclose(neutrals.velocity[0], SPEED, rtol=1e-9)
    assert np.all(neutrals.status == TRANSMITTED)
    assert neutrals.rate.sum() * e == pytest.approx(1e-9 * (1 - survived))
    np.testing.assert_allclose(neutrals.mass, (DIMER - MONOMER) * atomic_mass)
    # the momentum through the plane is the emitted momentum
    ds = emitter_performance_free(model)
    emitted = 1e-9 / e * DIMER * atomic_mass * SPEED
    assert ds == pytest.approx(emitted, rel=1e-9)


def test_a_chain_of_decays():
    """Trimers to dimers to monomers: the monomers' share of two successive decays."""
    t = LENGTH / SPEED
    k1, k2 = 1.0 / t, 0.5 / t
    trimer = EMI_BF4.fragmentation(2, lifetime=1.0 / k1)
    dimer = EMI_BF4.fragmentation(1, lifetime=1.0 / k2)
    beam = _beam(trimer.parent, EMI_BF4.cluster_mass(2))
    model = BeamOptics(_drift([beam], [trimer, dimer], strata=256)).run()
    names = model.species_names
    assert names[1:] == [
        f"{trimer.ion} from {trimer.parent}",
        "EMI+ from " + dimer.parent,
    ]
    hits = model.plane(LENGTH - 1e-6)
    share = [hits.current[hits.species == k].sum() / 1e-9 for k in range(3)]
    t *= 1 - 1e-3
    both = 1 - (k2 * np.exp(-k1 * t) - k1 * np.exp(-k2 * t)) / (k2 - k1)
    assert share[0] == pytest.approx(np.exp(-k1 * t), abs=0.01)
    assert share[2] == pytest.approx(both, abs=0.02)
    assert sum(share) == pytest.approx(1.0)
    assert model.species_charge.tolist() == [1.0, 1.0, 1.0]


def test_neutrals_hit_an_electrode():
    """Neutrals born early on a path toward a ring electrode end on it."""
    decay = EMI_BF4.fragmentation(1, lifetime=1e-12)
    ring = ObjectParams(
        "aperture2d", "dirichlet", 0.0, axis=0, position=0.0,
        vertices=((0.6e-3, 0.1e-3), (0.6e-3, 0.2e-3), (0.7e-3, 0.2e-3), (0.7e-3, 0.1e-3)),
    )  # fmt: skip
    beam = _beam(decay.parent, DIMER, angle=np.arctan(0.15 / 0.65))
    model = BeamOptics(_drift([beam], [decay], strata=4, objects={"ring": ring})).run()
    neutrals = model.state.trace.neutrals
    assert np.all(neutrals.status == ELECTRODE) and np.all(neutrals.electrode == 0)
    np.testing.assert_allclose(np.hypot(*neutrals.end[1:]), 0.15e-3, rtol=0.1)
    assert model.stats["electrode"] == 4
    assert np.sum(model.state.trace.current) == pytest.approx(1e-9)


def test_the_settings_and_their_checks():
    decay = EMI_BF4.fragmentation(1, lifetime="1 us", barrier_lowering="5 eV nm/V")
    config = _drift([_beam(decay.parent, DIMER)], [decay], strata=8)
    again = BeamOpticsConfig.from_dict(config.to_dict())
    assert again.fragmentation == config.fragmentation
    assert again.fragmentation.channels[0].barrier_lowering == pytest.approx(5e-9)
    with pytest.raises(ValueError, match="strata"):
        FragmentationParams([decay], strata=0)
    with pytest.raises(ValueError, match="strata"):
        Fragmentation([decay], [decay.parent], strata=0)
    with pytest.raises(ValueError, match="one decay channel"):
        Fragmentation([decay, decay], [decay.parent])
    gas = ChargeChangingParams({"gas": {"+": {"0": 1e-20}}}, {"gas": 1e19})
    with pytest.raises(ValueError, match="do not combine"):
        BeamOptics(config.replace(charge_changing=gas))
    tracer = BeamTracer(BeamOptics(config).mesh, None, fragmentation=None)
    tracer.fragmentation = Fragmentation([decay], [decay.parent])
    with pytest.raises(ValueError, match="fragmentation"):
        tracer.compiled = True
        tracer._use_compiled()
    # a stable beam, and the depths of the strata
    fragmentation = Fragmentation([decay], ["EMI+", decay.parent], strata=4)
    source, current, stratum = fragmentation.stratify(
        np.array([0, 1]), np.array([1.0, 2.0])
    )
    np.testing.assert_array_equal(source, [0, 1, 1, 1, 1])
    np.testing.assert_allclose(current, [1.0, 0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(stratum, [-1, 0, 1, 2, 3])
    depths = fragmentation.depths(stratum, np.zeros(5, dtype=int))
    assert depths[0] == np.inf
    np.testing.assert_allclose(depths[1:], -np.log(1 - (np.arange(4) + 0.5) / 4))
    assert len(NeutralFragments.concatenate([NeutralFragments()])) == 0


def test_an_emitter_with_its_extractor():
    config = emitter_and_extractor(
        15e-6, 20.0, 300e-6, 1800.0, aperture_radius=100e-6, cells=20, levels=4
    )
    species = [
        EmittedSpecies(EMI_BF4.cluster(n), f, EMI_BF4.cluster_mass(n))
        for n, f in ((0, 0.5), (1, 0.4), (2, 0.1))
    ]
    # a wide cap: some of the beam hits the extractor
    beams = apex_emission(config.objects["tip"], 3e-7, species, cap_angle=60.0)
    channels = [
        EMI_BF4.fragmentation(1, lifetime="20 ns", barrier_lowering="5 eV nm/V"),
        EMI_BF4.fragmentation(2, lifetime="20 ns"),
    ]
    plane = config.grid.upper_bound[0] - 10e-6
    model = BeamOptics(
        config.replace(
            beams=beams,
            fragmentation=FragmentationParams(channels, strata=8),
            diagnostic_planes=[plane],
            tolerance=1e-2,
        )
    ).run()
    ds = emitter_performance(model, plane, bins=18)
    assert ds.emitted_current == pytest.approx(3e-7)
    extractor = float(ds.electrode_current.sel(electrode="extractor"))
    assert 0.0 < extractor < 3e-7
    reached = float(ds.plane_current) + float(ds.electrode_current.sum())
    assert reached + float(ds.lost_current) == pytest.approx(3e-7, rel=1e-6)
    assert float(ds.transmission) == pytest.approx(float(ds.plane_current) / 3e-7)
    assert float(ds.current.sum()) == pytest.approx(float(ds.plane_current))
    assert float(ds.neutral_thrust) > 0.0
    assert float(ds.electrode_neutrals.sel(electrode="extractor")) > 0.0
    assert 0.0 < float(ds.efficiency) < 1.0
    assert 0.0 < float(ds.angular_efficiency) < 1.0
    assert 0.0 < float(ds.half_angle_95) < 90.0
    assert list(ds.channel.values) == [c.name for c in channels]
    # most of this beam is lost: the specific impulse is below the monomers'
    speed = np.sqrt(2 * 1800 * e / (species[0].mass * atomic_mass))
    assert 0.0 < float(ds.specific_impulse) < float(ds.transmission) * speed / 9.80665
    with pytest.raises(ValueError, match="emitter_tip"):
        emitter_performance(BeamOptics(_drift([], [channels[0]])).run(), plane)


def test_decay_rates_follow_the_field():
    decay = Decay("A", "B", "C", 300.0, 100.0, 1e-6, barrier_lowering=1e-10)
    fragmentation = Fragmentation([decay], ["A", "D"])
    rates = fragmentation.rates(np.array([0, 0, 1, 2]), np.array([0.0, 1e9, 1e9, 0.0]))
    np.testing.assert_allclose(rates, [1e6, 1e6 * np.e, 0.0, 0.0])
