"""A traced neutralizer channel against the global model alone; placeholder data."""

from __future__ import annotations

import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from scipy import constants
from scipy.linalg import solve_banded

from beamtracer.beamline import ApertureGrid, Markers, beamlet_markers
from beamtracer.config import BeamOpticsConfig, BeamSpecies
from beamtracer.model import BeamOptics
from beamtracer.sections import FieldBCs, FieldBoundaryCondition, GridParams

globalplasma = pytest.importorskip("globalplasma.neutralizer")

from beamtracer.neutralizer import (  # noqa: E402
    NeutralizerBank,
    NeutralizerChannel,
    plasma_compensation,
)


def neutralizer(**overrides):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return globalplasma.illustrative_deuterium_neutralizer(
            **{"gas_inflow": 6.0e21, **overrides}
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
def test_analog_mode_takes_markers() -> None:
    channel = NeutralizerChannel(
        neutralizer(), incoming=sheet(200), mode="analog", seed=5, max_iterations=2
    )
    result = channel.solve()
    assert result.transmission == pytest.approx(1.0, abs=1e-9)
    hits = result.model.plane(channel.exit_plane).fractions
    assert set(np.unique(hits)) <= {0.0, 1.0}


@pytest.mark.slow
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


def _density(debye: float, temperature: float = 1.0) -> float:
    """The electron density (m^-3) with the Debye length ``debye`` (m)."""
    return constants.epsilon_0 * temperature / (constants.e * debye**2)


def _slab(half_beam: float, half_channel: float, debye: float) -> float:
    """The compensated share of a slab beam's charge, by finite volumes on half of it."""
    size = min(debye, half_beam) / 60.0
    inside = int(np.ceil(half_beam / size))
    size = half_beam / inside  # the beam ends on a face
    outside = round((half_channel - half_beam) / size)
    num = inside + outside
    bands = np.zeros((3, num))
    bands[0, 1:] = bands[2, :-1] = -1.0
    bands[1] = 2.0 + (size / debye) ** 2
    bands[1, 0] -= 1.0  # the symmetry plane
    bands[1, -1] += 1.0  # the wall, half a cell away
    charge = np.where(np.arange(num) < inside, size**2, 0.0)  # rho / eps_0 = 1
    potential = solve_banded((1, 1), bands, charge)
    return float(potential[:inside].sum() * size / debye**2 / half_beam)


@pytest.mark.parametrize("debye", [0.01, 0.1, 1.0, 10.0, 100.0])
@pytest.mark.parametrize("filling", [0.2, 0.6, 1.0])
def test_the_compensation_solves_the_slabs_equation(debye, filling) -> None:
    half = 0.02
    share = plasma_compensation(
        2.0 * half,
        2.0 * half / filling,
        electron_density=_density(debye * half),
        electron_temperature=1.0,
    )
    exact = _slab(half, half / filling, debye * half)
    assert share == pytest.approx(exact, abs=1e-4)
    # also where the plasma hardly screens
    assert share == pytest.approx(exact, rel=1e-2)


def test_the_limits_of_the_compensation() -> None:
    def share(density, temperature=1.0, beam=0.0, width=0.04):
        return plasma_compensation(
            width,
            0.1,
            electron_density=density,
            electron_temperature=temperature,
            beam_density=beam,
        )

    # a dense plasma: the boundary layer at the beam's edge is left
    thin = 0.02 / 1e5
    assert 1.0 - share(_density(thin)) == pytest.approx(0.5e-5, rel=1e-6)
    assert share(0.0) == 0.0
    assert share(1e15, temperature=0.0) == 1.0
    # a negative beam expels the electrons there are, not more
    assert share(1e15, temperature=0.0, beam=4e15) == 0.25
    assert share(_density(thin), beam=2.0 * _density(thin)) == 0.5
    assert share(_density(thin), beam=1.0) == share(_density(thin))
    # the walls carry a part of the charge of a beam that fills the channel
    assert 0.0 < share(_density(0.02), width=0.1) < 1.0
    fills = plasma_compensation(
        0.04, 0.04, electron_density=_density(0.02), electron_temperature=1.0
    )
    assert 0.0 < fills < share(_density(0.02))
    # units
    assert plasma_compensation(
        "4 cm", "10 cm", electron_density="1e9 cm-3", electron_temperature="1 eV"
    ) == pytest.approx(share(1e15), rel=1e-12)


@pytest.mark.parametrize(
    "change",
    [
        {"electron_density": np.nan},
        {"electron_density": -1.0},
        {"electron_temperature": np.nan},
        {"electron_temperature": -1.0},
        {"beam_density": np.nan},
        {"beam_density": -1.0},
        {"beam_width": 0.2},
        {"beam_width": 0.0},
        {"beam_width": np.nan},
    ],
)
def test_impossible_plasmas_and_beams_are_refused(change) -> None:
    given = {
        "beam_width": 0.04,
        "channel_width": 0.1,
        "electron_density": 1e15,
        "electron_temperature": 1.0,
        "beam_density": 1e14,
    }
    with pytest.raises(ValueError, match=next(iter(change)).split("_")[0]):
        plasma_compensation(**{**given, **change})


@pytest.mark.slow
def test_the_compensation_follows_from_the_channels_own_plasma() -> None:
    """A thin gas, whose plasma compensates the beam in part."""
    settings = {"beam_width": 0.06, "cell": 0.01, "num_particles": 20}
    thin = neutralizer(cusp=None, gas_inflow=3e20)
    channel = NeutralizerChannel(thin, compensation="plasma", **settings)
    result = channel.solve()
    assert result.converged
    speed = np.sqrt(2.0 * thin.beam.energy * constants.e / thin.beam.mass)
    own = plasma_compensation(
        0.06,
        0.1,
        electron_density=result.plasma.electron_density,
        electron_temperature=result.plasma.electron_temperature,
        beam_density=thin.beam.particle_rate / (speed * 0.06 * thin.height),
    )
    assert 0.8 < own < 0.99
    assert result.compensation == pytest.approx(own, abs=channel.tolerance)
    region = result.model.config.compensation[0]
    assert region.fraction == result.compensation
    # the space charge left widens the beam
    assert result.neutral_divergence > 1e-4
    # the same as with that number given
    fixed = NeutralizerChannel(thin, compensation=result.compensation, **settings)
    assert fixed.solve().neutral_divergence == pytest.approx(
        result.neutral_divergence, rel=1e-3
    )


@pytest.mark.slow
def test_the_compensation_is_iterated_with_the_plasma() -> None:
    """So little plasma that a part of the beam is lost, and the plasma with it."""
    thin = neutralizer(cusp=None, gas_inflow=2e19)
    channel = NeutralizerChannel(
        thin, beam_width=0.08, compensation="plasma", cell=0.01, num_particles=10
    )
    result = channel.solve()
    assert result.converged
    assert result.transmission < 0.9
    before = channel.compensation_in(result.axis.plasma)
    own = channel.compensation_in(result.plasma)
    assert abs(before - own) > 100.0 * channel.tolerance
    assert result.compensation == pytest.approx(own, abs=channel.tolerance)


@pytest.mark.slow
def test_a_compensation_that_still_moves_is_not_converged(monkeypatch) -> None:
    shares = iter([1.0, 0.999, 1.0, 1.0])
    monkeypatch.setattr(
        NeutralizerChannel, "compensation_in", lambda self, plasma: next(shares)
    )
    result = NeutralizerChannel(
        neutralizer(), beam_width=0.06, cell=0.01, num_particles=10
    ).solve()
    # the paths of a beam without losses settle in the second iteration
    assert result.converged
    assert result.iterations == 3


def test_the_electrons_are_counted_against_the_beam_at_the_entrance() -> None:
    given = neutralizer()
    channel = NeutralizerChannel(given, beam_width=0.05, compensation="plasma")
    density = 10.0 / constants.e / (SPEED * 0.05 * 1.7)  # 10 A over 50 mm x 1.7 m
    cold = SimpleNamespace(electron_density=0.3 * density, electron_temperature=0.0)
    assert channel.compensation_in(cold) == pytest.approx(0.3, rel=1e-6)


def test_the_width_of_markers_is_that_of_the_sheet_alike() -> None:
    given = neutralizer()
    even = NeutralizerChannel(given, incoming=sheet(2000))
    assert even.width_at_entrance == pytest.approx(0.06, rel=1e-6)
    # weighted with the particles, not the power
    beam = markers([-0.01, 0.01], power=[1e5, 1e5])
    beam.velocity[:, 1] *= 0.5  # four times the particles
    width = NeutralizerChannel(given, incoming=beam).width_at_entrance
    assert width == pytest.approx(np.sqrt(12.0 * 0.2 * 0.8) * 0.02, rel=1e-12)
    # two columns at the walls, and a single marker
    wide = NeutralizerChannel(given, incoming=markers([-0.05, 0.05]))
    assert wide.width_at_entrance == given.width
    pencil = NeutralizerChannel(given, incoming=markers([0.01]))
    assert pencil.width_at_entrance == pencil.cell
    point = NeutralizerChannel(given, incoming=markers(np.full(7, 0.013)))
    assert point.width_at_entrance == point.cell
    # a beam narrower than a cell keeps its width on every mesh
    for cell in (0.001, 0.005, 0.01):
        narrow = NeutralizerChannel(given, incoming=sheet(2000, 0.002), cell=cell)
        assert narrow.width_at_entrance == pytest.approx(0.002, rel=1e-6)


@pytest.mark.slow
def test_the_plasma_compensates_markers_like_the_sheet() -> None:
    """The markers' width, current and energy count, not those of the neutralizer's beam."""
    thin = neutralizer(cusp=None, gas_inflow=3.0e20)
    settings = {"cell": 0.01, "max_iterations": 20}
    alike = NeutralizerChannel(
        thin, beam_width=0.06, compensation="plasma", num_particles=40, **settings
    ).solve()
    # sparse electrons: the share is their density over the beam's
    sparse = SimpleNamespace(electron_density=1e12, electron_temperature=0.0)
    thin.beam = dataclasses.replace(thin.beam, energy=2e4, current=1.0)
    channel = NeutralizerChannel(
        thin, incoming=sheet(), compensation="plasma", **settings
    )
    result = channel.solve()
    assert result.converged and alike.converged
    assert 0.5 < result.compensation < 0.99
    # 40 markers: their rms width is that of the sheet to 1 / 40^2
    assert result.compensation == pytest.approx(alike.compensation, rel=1e-3)
    assert result.neutral_fraction == pytest.approx(alike.neutral_fraction, rel=1e-4)
    rate = 1e7 / (0.5 * thin.beam.mass * SPEED**2)
    beam_density = rate / (SPEED * channel.width_at_entrance * thin.height)
    assert channel.compensation_in(sparse) == pytest.approx(
        1e12 / beam_density, rel=1e-6
    )


def test_the_compensation_setting_is_checked() -> None:
    given = neutralizer()
    for value in ("debye", np.nan, 1.5, -0.1):
        with pytest.raises(ValueError, match="compensation"):
            NeutralizerChannel(given, beam_width=0.06, compensation=value)
    channel = NeutralizerChannel(given, beam_width=0.06, compensation="plasma")
    with pytest.raises(ValueError, match="give the compensation"):
        channel.beam_config(1e19, 1e17)
    config = channel.beam_config(1e19, 1e17, 0.5)
    assert config.compensation[0].fraction == 0.5


#: Fast settings of the channels.
COARSE = {"cell": 0.01, "max_iterations": 3}


def shifted(beam: Markers, y: float) -> Markers:
    """The beam moved by ``y``."""
    return dataclasses.replace(beam, position=beam.position + [[0.0], [y], [0.0]])


def fan(num: int = 12, power: float = 1e7) -> Markers:
    """A column that diverges by up to 30 mrad: a part of it hits the walls."""
    return markers(
        np.linspace(-0.03, 0.03, num),
        power=power / num,
        slope=np.linspace(-0.03, 0.03, num),
    )


@pytest.mark.slow
def test_a_bank_of_one_channel_is_that_channel() -> None:
    result = NeutralizerBank(neutralizer(), [0.0], COARSE).solve(fan())
    alone = NeutralizerChannel(neutralizer(), incoming=fan(), **COARSE).solve()
    (one,) = result.channels
    assert one is not None
    assert one.exit_fractions == alone.exit_fractions
    assert np.array_equal(one.path_fractions, alone.path_fractions)
    assert one.neutral_divergence == alone.neutral_divergence
    assert one.plasma.densities == alone.plasma.densities
    assert result.missed == 0.0
    assert result.exit_fractions == pytest.approx(alone.exit_fractions, rel=1e-15)
    assert alone.transmission < 0.9


@pytest.mark.slow
def test_equal_channels_give_equal_results() -> None:
    pitch = 0.16
    beam = Markers.concatenate([shifted(fan(), y) for y in (-pitch / 2, pitch / 2)])
    result = NeutralizerBank(neutralizer(), [-pitch / 2, pitch / 2], COARSE).solve(beam)
    alone = NeutralizerChannel(neutralizer(), incoming=fan(), **COARSE).solve()
    for one in result.channels:
        assert one is not None
        assert one.exit_fractions == pytest.approx(alone.exit_fractions, rel=1e-12)
        assert one.plasma.electron_density == pytest.approx(
            alone.plasma.electron_density, rel=1e-12
        )
    assert result.exit_fractions == pytest.approx(alone.exit_fractions, rel=1e-12)
    assert result.transmission == pytest.approx(alone.transmission, rel=1e-12)
    assert result.neutral_fraction == result.exit_fractions["0"]


@pytest.fixture(scope="module")
def uneven():
    """Three channels in no order: full, empty, weak; and markers on the walls between."""
    slow = shifted(fan(power=2e6), -0.2)
    slow.velocity *= 0.7
    beside = markers([0.1, 0.2], z=[0.0, 0.9], power=[3e5, 4e5])
    beam = Markers.concatenate([shifted(fan(), 0.2), slow, beside])
    before = beam.position.copy()
    result = NeutralizerBank(neutralizer(), ["20 cm", "0 cm", "-20 cm"], COARSE).solve(
        beam
    )
    assert np.array_equal(beam.position, before)
    return beam, result


@pytest.mark.slow
def test_an_uneven_beam_is_counted_whole(uneven) -> None:
    beam, result = uneven
    assert result.centres == pytest.approx([0.2, 0.0, -0.2])
    full, empty, weak = result.channels
    assert empty is None
    assert result.power == pytest.approx([1e7, 0.0, 2e6], rel=1e-12)
    assert result.missed_power == pytest.approx(7e5, rel=1e-12)
    assert result.power.sum() + result.missed_power == pytest.approx(
        beam.total_power, rel=1e-12
    )
    rates = np.array([1e7, 0.0, 2e6 / 0.49]) / (1e6 * constants.e)
    assert result.particles == pytest.approx(rates, rel=1e-9)
    missed = 7e5 / (1e6 * constants.e)
    assert result.missed_particles == pytest.approx(missed, rel=1e-9)
    assert result.missed == pytest.approx(missed / (rates.sum() + missed), rel=1e-9)
    for state, share in result.exit_fractions.items():
        leaving = rates[0] * full.exit_fractions[state]
        leaving += rates[2] * weak.exit_fractions[state]
        assert share == pytest.approx(leaving / (rates.sum() + missed), rel=1e-9)
    # the weak beam makes less plasma
    assert weak.plasma.electron_density < full.plasma.electron_density
    assert result.converged == (full.converged and weak.converged)


@pytest.mark.slow
@pytest.mark.parametrize("engine", ["scipy", "h5netcdf"])
def test_the_banks_dataset_is_read_back(uneven, tmp_path, engine) -> None:
    pytest.importorskip(engine)
    _, result = uneven
    dataset = result.to_dataset()
    dataset.to_netcdf(tmp_path / "bank.nc", engine=engine)
    with xr.open_dataset(tmp_path / "bank.nc", engine=engine) as read:
        xr.testing.assert_allclose(read.load(), dataset)
        assert read.exit_fraction.sel(state="0").values == pytest.approx(
            [
                result.channels[0].neutral_fraction,
                0.0,
                result.channels[2].neutral_fraction,
            ]
        )
        assert read.iterations.values[1] == 0
        assert np.isnan(read.electron_density.values[1])
        assert float(read.missed_power) == pytest.approx(7e5)


@pytest.mark.slow
@pytest.mark.parametrize("centres", [(-0.05, 0.05), (0.3, 0.4), (0.7, 0.6)])
def test_a_marker_on_a_shared_edge_is_counted_once(centres) -> None:
    edge = 0.5 * sum(centres)
    beam = markers([edge, edge - 0.03, edge + 0.03])
    result = NeutralizerBank(neutralizer(), centres, COARSE).solve(beam)
    assert result.power == pytest.approx([2e5, 1e5])
    assert result.missed_particles == 0.0


def test_impossible_banks_are_refused() -> None:
    given = neutralizer()
    for centres in ([], [0.0, np.nan]):
        with pytest.raises(ValueError, match="finite centres"):
            NeutralizerBank(given, centres)
    with pytest.raises(ValueError, match="overlap"):
        NeutralizerBank(given, [0.2, 0.0, 0.09])
    bank = NeutralizerBank(given, [-0.1, 0.1])
    for beam in (markers([0.0]), markers([0.1], power=0.0)):
        with pytest.raises(ValueError, match="no incoming marker"):
            bank.solve(beam)
