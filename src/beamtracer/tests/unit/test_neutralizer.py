"""A traced neutralizer channel against the global model alone; placeholder data."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
from scipy import constants

from beamtracer.beamline import ApertureGrid, Markers, beamlet_markers
from beamtracer.config import BeamOpticsConfig, BeamSpecies
from beamtracer.model import BeamOptics
from beamtracer.sections import FieldBCs, FieldBoundaryCondition, GridParams

globalplasma = pytest.importorskip("globalplasma.neutralizer")

from beamtracer.neutralizer import NeutralizerChannel  # noqa: E402


def neutralizer(**overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return globalplasma.illustrative_deuterium_neutralizer(
            gas_inflow=6.0e21, **overrides
        )


@pytest.fixture(scope="module")
def parallel():
    channel = NeutralizerChannel(neutralizer(), beam_width=0.06, num_particles=40)
    return channel, channel.solve()


def test_a_parallel_beam_reproduces_the_global_model_along_the_axis(parallel) -> None:
    _, result = parallel
    assert result.converged
    assert result.transmission == pytest.approx(1.0, abs=1e-9)
    axis = result.axis
    assert result.neutral_fraction == pytest.approx(axis.neutral_fraction, abs=2e-4)
    along_axis = np.trapezoid(axis.fractions, axis.position, axis=0) / axis.position[-1]
    assert result.path_fractions == pytest.approx(along_axis, abs=2e-4)
    assert result.plasma.electron_density == pytest.approx(
        axis.plasma.electron_density, rel=1e-3
    )
    assert sum(result.exit_fractions.values()) == pytest.approx(1.0, abs=1e-9)


def test_a_diverging_beam_loses_particles_and_neutrals_on_the_walls() -> None:
    channel = NeutralizerChannel(
        neutralizer(), beam_width=0.08, divergence=0.01, num_particles=60
    )
    result = channel.solve()
    assert result.converged
    assert 0.5 < result.transmission < 0.95
    assert result.neutral_fraction < result.axis.neutral_fraction
    # particles lost early feed the plasma less
    assert result.path_fractions.sum() < 1.0 - 1e-3
    assert result.plasma.electron_density < result.axis.plasma.electron_density
    # the wide angles are the ones lost: the neutrals that leave diverge less
    assert 0.0 < result.neutral_divergence < 0.01


def test_the_beam_case_is_checked(parallel) -> None:
    channel, _ = parallel
    config = channel.beam_config(1e19, 1e17)
    assert config.charge_changing.densities == {"gas": 1e19, "plasma": 1e17}
    assert config.compensation[0].fraction == 1.0
    with pytest.raises(ValueError, match="fit in the channel"):
        NeutralizerChannel(neutralizer(), beam_width=0.2)
    with pytest.raises(ValueError, match="divide"):
        NeutralizerChannel(neutralizer(), beam_width=0.06, cell=0.007).beam_config(
            1e19, 1e17
        )


def test_analog_trajectories_reproduce_the_parallel_beam(parallel) -> None:
    """One state per trajectory: the same neutral fraction, within the statistics."""
    num = 1000
    channel = NeutralizerChannel(
        neutralizer(), beam_width=0.06, num_particles=num, mode="analog", seed=5
    )
    result = channel.solve()
    _, reference = parallel
    assert result.converged
    assert result.transmission == pytest.approx(1.0, abs=1e-9)
    fraction = reference.neutral_fraction
    spread = np.sqrt(fraction * (1.0 - fraction) / num)
    assert result.neutral_fraction == pytest.approx(fraction, abs=4.0 * spread)
    assert result.path_fractions == pytest.approx(
        reference.path_fractions, abs=4.0 * 0.5 / np.sqrt(num)
    )
    hits = result.model.plane(channel.exit_plane).fractions
    assert set(np.unique(hits)) <= {0.0, 1.0}


#: The speed (m/s) of the illustrative 1 MeV deuterium beam.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    MASS = globalplasma.illustrative_deuterium_neutralizer().beam.mass
SPEED = np.sqrt(2.0 * 1e6 * constants.e / MASS)


def markers(y, z=0.0, power=1e5, x=0.0, slope=0.0, state=0) -> Markers:
    """Negative deuterium ions of 1 MeV at the places ``y``, moving along ``x``."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    along = SPEED / np.sqrt(1.0 + np.asarray(slope) ** 2)
    position = np.stack(np.broadcast_arrays(x, y, z))
    velocity = np.stack(np.broadcast_arrays(along, slope * along, 0.0 * y))
    return Markers(position, velocity, power, state)


def sheet(num: int = 40, width: float = 0.06, power: float = 1e7) -> Markers:
    """The starts of the uniform sheet of ``num`` trajectories, spread along ``z``."""
    y = width * ((np.arange(num) + 0.5) / num - 0.5)
    return markers(y, z=np.linspace(-0.8, 0.8, num), power=power / num)


def test_markers_on_the_starts_of_the_sheet_give_its_result(parallel) -> None:
    _, reference = parallel
    given = neutralizer()
    before = dataclasses.replace(given.beam)
    # the beam of the neutralizer given counts for its mass only, and stays
    given.beam = dataclasses.replace(given.beam, energy=2e4, current=1.0)
    channel = NeutralizerChannel(given, incoming=sheet())
    assert (given.beam.energy, given.beam.current) == (2e4, 1.0)
    assert channel.channel.beam.current == pytest.approx(before.current, rel=1e-12)
    result = channel.solve()
    assert result.converged
    assert result.missed == 0.0
    assert result.exit_fractions == pytest.approx(reference.exit_fractions, rel=1e-9)
    assert result.transmission == pytest.approx(reference.transmission, rel=1e-9)
    assert result.path_fractions == pytest.approx(reference.path_fractions, rel=1e-9)
    assert result.plasma.electron_density == pytest.approx(
        reference.plasma.electron_density, rel=1e-9
    )


def test_the_global_model_gets_the_rate_and_mean_energy_of_what_enters() -> None:
    """Two energies and powers inside, a third beside the opening."""
    beam = markers([0.0, 0.01, 0.2], power=[1e5, 3e5, 2e5])
    beam.velocity[:, 1] *= 0.5
    channel = NeutralizerChannel(neutralizer(), incoming=beam)
    rates = np.array([1e5 / 1e6, 3e5 / 2.5e5, 2e5 / 1e6]) / constants.e
    fast = channel.channel.beam
    assert fast.particle_rate == pytest.approx(rates[:2].sum(), rel=1e-12)
    energy = (rates[0] * 1e6 + rates[1] * 2.5e5) / rates[:2].sum()
    assert fast.energy == pytest.approx(energy, rel=1e-12)
    assert channel.missed == pytest.approx(rates[2] / rates.sum(), rel=1e-12)


def test_the_opening_and_the_way_to_it() -> None:
    """Markers fly straight to the entrance; the edges of the opening belong to it."""
    rise = 0.02
    beam = Markers.concatenate(
        [
            markers([0.0, 0.0], x=[-1.0, 0.5], slope=rise),  # one from before, one past
            markers([0.049], x=-1.0, slope=rise),  # drifts out of the opening
            markers([0.05, 0.0, 0.0], z=[0.0, 0.85, -0.86]),
        ]
    )
    channel = NeutralizerChannel(neutralizer(), incoming=beam)
    assert channel.entering is not None
    assert np.all(channel.entering.position[0] == 0.0)
    assert channel.entering.position[1] == pytest.approx([rise, -0.5 * rise, 0.05, 0.0])
    assert channel.missed == pytest.approx(2.0 / 6.0, rel=1e-12)
    assert beam.position[0] == pytest.approx([-1.0, 0.5, -1.0, 0.0, 0.0, 0.0])


def test_cross_sections_are_taken_at_the_energy_of_the_markers() -> None:
    given = neutralizer()
    transitions = given.data.transitions.cross_sections
    transitions["gas"] = {
        **transitions["gas"],
        ("-", "0"): lambda energy: 1e-20 * (1e6 / energy),
    }
    given.data = globalplasma.BeamCrossSections(
        transitions, {"-": lambda energy: 1e-20 * (1e6 / energy), "0": 8e-21}
    )
    slow = markers([0.0])
    slow.velocity *= 0.5
    config = NeutralizerChannel(given, incoming=slow).beam_config(1e19, 1e17)
    gas = config.charge_changing.cross_sections["gas"]
    assert gas["-"]["0"] == pytest.approx(4e-20, rel=1e-12, abs=0.0)
    ionization = config.charge_changing.ionization["gas"]
    assert ionization["-"] == pytest.approx(4e-20, rel=1e-12, abs=0.0)
    assert ionization["0"] == 8e-21
    # numbers are used as they are
    fixed = NeutralizerChannel(neutralizer(), incoming=slow).beam_config(1e19, 1e17)
    assert fixed.charge_changing.cross_sections["gas"]["-"]["0"] == 1.2e-20


def test_every_marker_keeps_its_own_power_and_direction() -> None:
    """A marker of a tenth of the power hits the wall; the others pass."""
    coarse = {"cell": 0.01, "max_iterations": 2}
    beam = markers([0.0, 0.04], power=[9e5, 1e5], slope=np.array([0.0, 0.05]))
    result = NeutralizerChannel(neutralizer(), incoming=beam, **coarse).solve()
    assert result.transmission == pytest.approx(0.9, rel=1e-9)
    # with the slope to the other side the same marker passes through the channel
    beam = markers([0.0, 0.04], power=[9e5, 1e5], slope=np.array([0.0, -0.025]))
    result = NeutralizerChannel(neutralizer(), incoming=beam, **coarse).solve()
    assert result.transmission == pytest.approx(1.0, rel=1e-9)


def test_the_neutrals_keep_the_divergence_of_the_markers() -> None:
    slope = np.linspace(-5e-3, 5e-3, 9)
    beam = markers(4.0 * slope, slope=slope)
    result = NeutralizerChannel(
        neutralizer(), incoming=beam, cell=0.01, max_iterations=2
    ).solve()
    assert result.transmission == pytest.approx(1.0, rel=1e-9)
    assert result.neutral_divergence == pytest.approx(np.std(slope), rel=1e-6)


def test_a_slanted_path_along_the_height_is_longer() -> None:
    beam = markers([0.0])
    beam.velocity[2] = 0.05 * beam.velocity[0]
    result = NeutralizerChannel(
        neutralizer(), incoming=beam, cell=0.01, max_iterations=2
    ).solve()
    assert result.path_fractions.sum() == pytest.approx(np.hypot(1.0, 0.05), rel=1e-6)


@pytest.mark.parametrize("mode", ["fractions", "analog"])
def test_a_beam_lost_on_the_walls_leaves_nothing_at_the_exit(mode) -> None:
    beam = markers(np.linspace(-0.04, 0.04, 9), slope=0.05)
    result = NeutralizerChannel(
        neutralizer(), incoming=beam, cell=0.01, max_iterations=2, mode=mode
    ).solve()
    assert result.exit_fractions == {"-": 0.0, "0": 0.0, "+": 0.0}
    assert result.transmission == 0.0
    assert np.isnan(result.neutral_divergence)
    assert 0.0 < result.path_fractions.sum() < 1.0


def test_analog_mode_takes_markers() -> None:
    channel = NeutralizerChannel(
        neutralizer(), incoming=sheet(200), mode="analog", seed=5, max_iterations=2
    )
    result = channel.solve()
    assert result.transmission == pytest.approx(1.0, abs=1e-9)
    hits = result.model.plane(channel.exit_plane).fractions
    assert set(np.unique(hits)) <= {0.0, 1.0}


def test_an_accelerators_beamlets_go_through_the_neutralizer() -> None:
    """Accelerator, markers, grid of apertures, neutralizer: no particle is lost."""
    gap = 0.1
    accelerator = BeamOptics(
        BeamOpticsConfig(
            grid=GridParams(
                ndim=2,
                num_gridpoints=(21, 11),
                lower_bound=(0.0, 0.0),
                upper_bound=(gap, 0.05),
                coordinates="cylindrical",
            ),
            bcs_field=FieldBCs(
                x_lower=FieldBoundaryCondition.dirichlet(0.0),
                x_upper=FieldBoundaryCondition.dirichlet(9.9e5),
                y_lower=FieldBoundaryCondition.neumann(0.0),
                y_upper=FieldBoundaryCondition.neumann(0.0),
            ),
            beams=[
                BeamSpecies(
                    "D-",
                    200.0,
                    (0.0, 0.0),
                    (0.0, 0.006),
                    charge=-1.0,
                    mass=2.014,
                    energy=1e4,
                    transverse_temperature=20.0,
                    num_particles=30,
                )
            ],
            iterations=3,
            diagnostic_planes=[0.95 * gap],
        )
    ).run()
    beamlet = beamlet_markers(
        accelerator.plane(0.95 * gap), mass=MASS, cylindrical=True, copies=3
    )
    beam = ApertureGrid.regular(3, 3, (0.048, 0.3)).markers(beamlet)
    result = NeutralizerChannel(
        neutralizer(), incoming=beam, compensation=0.9, max_iterations=2
    ).solve()
    channel = NeutralizerChannel(neutralizer(), incoming=beam)
    assert channel.entering is not None
    given = np.sum(beam.power / (0.5 * MASS * np.sum(beam.velocity**2, axis=0)))
    entering = channel.channel.beam.particle_rate
    assert 0.0 < result.missed < 1.0
    assert entering + result.missed * given == pytest.approx(given, rel=1e-12)
    trace = result.model.state.trace
    stopped = trace.current[trace.end[0] < channel.exit_plane].sum()
    on_walls = stopped * 1.7 / constants.e / entering
    assert on_walls > 0.0
    assert result.transmission + on_walls == pytest.approx(1.0, rel=1e-9)


def _bad(name: str) -> Markers:
    """Markers with one thing wrong."""
    beam = markers([0.0, 0.01])
    if name == "power":
        beam.power[1] = -1.0
    elif name == "no power":
        beam.power[1] = np.nan
    elif name == "infinite power":
        beam.power[1] = np.inf
    elif name == "place":
        beam.position[1, 1] = np.nan
    elif name == "back":
        beam.velocity[0, 1] *= -1.0
    elif name == "sideways":
        beam.velocity[0, 1] = 0.0
    elif name == "neutral":
        beam.state[1] = 1
    elif name == "beside":
        beam.position[1] += 1.0
    elif name == "dark":
        beam.power[:] = 0.0
    return beam


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("power", "finite powers"),
        ("no power", "finite powers"),
        ("infinite power", "finite powers"),
        ("place", "finite positions"),
        ("back", "along"),
        ("sideways", "along"),
        ("neutral", "select them"),
        ("beside", "no incoming marker"),
        ("dark", "no incoming marker"),
    ],
)
def test_bad_markers_are_refused(name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        NeutralizerChannel(neutralizer(), incoming=_bad(name))


def test_markers_without_power_are_dropped() -> None:
    beam = markers(
        [0.0, 0.01, 0.2, 0.0], power=[1.0, 0.0, 0.0, 0.0], state=[0, 0, 0, 1]
    )
    channel = NeutralizerChannel(neutralizer(), incoming=beam)
    assert channel.entering is not None
    assert len(channel.entering) == 1
    assert channel.missed == 0.0


def test_the_beam_is_given_once() -> None:
    with pytest.raises(ValueError, match="either"):
        NeutralizerChannel(neutralizer())
    with pytest.raises(ValueError, match="either"):
        NeutralizerChannel(neutralizer(), beam_width=0.06, incoming=sheet())
    with pytest.raises(ValueError, match="own divergence"):
        NeutralizerChannel(neutralizer(), incoming=sheet(), divergence="1 mrad")
