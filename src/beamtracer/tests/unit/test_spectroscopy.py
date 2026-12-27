"""Doppler spectra of a beam against the formulas of the shift, the width and the rate."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from scipy import constants

from beamtracer.beamline import Markers, gaussian_beam
from beamtracer.solver.charge_changing import AxialProfile
from beamtracer.spectroscopy import (
    BALMER_ALPHA,
    LineOfSight,
    beam_spectra,
    doppler_wavelength,
    line_spectrum,
    peak_moments,
)

MASS = constants.m_p + constants.m_e
REST = BALMER_ALPHA["H"]
#: 1 MeV hydrogen: beta = 0.046.
SPEED = np.sqrt(2.0 * 1e6 * constants.e / MASS)
BETA = SPEED / constants.c
GAMMA = 1.0 / np.sqrt(1.0 - BETA**2)
DENSITY, SIGMA = 1e18, 1e-21
EDGES = np.linspace(620e-9, 700e-9, 80001)  # bins of 1 pm


def pencil(x: float = -1.0, power: float = 1e3, state: str = "0") -> Markers:
    """One marker on the x axis."""
    states = ("-", "0", "+")
    return Markers([[x], [0], [0]], [[SPEED], [0], [0]], power, states.index(state))


def sight(angle: float, distance: float, radius: float, **settings) -> LineOfSight:
    """A lens that sees the origin's light leaving at ``angle`` to the x axis."""
    to_lens = np.array([np.cos(angle), np.sin(angle), 0.0])
    return LineOfSight(tuple(distance * to_lens), tuple(-to_lens), radius, **settings)


def spectra(markers: Markers, sights, **settings) -> xr.Dataset:
    arguments = {
        "mass": MASS,
        "density": DENSITY,
        "cross_section": SIGMA,
        "wavelengths": EDGES,
    }
    return beam_spectra(markers, sights, **(arguments | settings))


@pytest.mark.parametrize("degrees", [35.0, 90.0, 130.0])
def test_a_pencil_beam_has_the_relativistic_shift(degrees) -> None:
    """From ahead (35 degrees) the light is blue-shifted, from behind red-shifted."""
    angle = np.radians(degrees)
    exact = REST * GAMMA * (1.0 - BETA * np.cos(angle))
    assert doppler_wavelength(REST, SPEED, angle) == pytest.approx(
        exact, rel=1e-14, abs=0.0
    )
    mean = peak_moments(spectra(pencil(), sight(angle, 2.0, 1e-3))).centre.item()
    # at 90 degrees only the time dilation is left, 0.7 nm
    assert mean - REST == pytest.approx(exact - REST, rel=1e-3, abs=0.0)


def test_the_width_of_the_peak_is_the_divergence() -> None:
    angle, divergence = np.radians(60.0), 5e-3
    beam = gaussian_beam(
        40000, power=1e3, speed=SPEED, width=1e-6, divergence=divergence, x=-0.05
    )
    result = peak_moments(spectra(beam, sight(angle, 100.0, 0.02), lens_points=4))
    actual = beam.rms_angle[0]
    assert result.width.item() == pytest.approx(
        REST * GAMMA * BETA * np.sin(angle) * actual, rel=0.02, abs=0.0
    )
    assert actual == pytest.approx(divergence, rel=0.02)


@pytest.mark.parametrize("degrees", [40.0, 90.0, 150.0])
def test_the_photons_are_the_emission_integral_times_the_solid_angle(degrees) -> None:
    angle, distance, radius = np.radians(degrees), 100.0, 0.02
    result = spectra(pencil(), sight(angle, distance, radius))
    particles = 1e3 / (0.5 * MASS * SPEED**2)
    emitted = particles * DENSITY * SIGMA * 2.0 * radius / np.sin(angle)
    assert result.emitted.item() == pytest.approx(emitted, rel=1e-9)
    beaming = 1.0 / (GAMMA * (1.0 - BETA * np.cos(angle))) ** 2
    share = np.pi * radius**2 / distance**2 / (4.0 * np.pi)
    assert result.detected.item() == pytest.approx(emitted * share * beaming, rel=1e-3)
    recorded = (result.spectrum * result.bin_width).sum().item()
    assert recorded == pytest.approx(result.detected.item(), rel=1e-12)


def test_lenses_all_around_collect_every_photon() -> None:
    """The beaming factor moves photons forward and keeps their number (beta = 0.6)."""
    cosines, weights = np.polynomial.legendre.leggauss(20)
    velocity = np.array([[0.6 * constants.c], [0.0], [0.0]])
    radius, total = 1e-7, 0.0
    for cosine, weight in zip(cosines, weights, strict=True):
        lens = sight(np.arccos(cosine), 1.0, radius)
        _, photons = line_spectrum(
            np.zeros((3, 1)), velocity, [7.0], lens, EDGES, lens_points=1
        )
        total += 2.0 * np.pi * weight * photons / (np.pi * radius**2)
    assert total == pytest.approx(7.0, rel=1e-6)


def test_the_instrument_function_keeps_the_photons_and_adds_its_width() -> None:
    beam = gaussian_beam(
        2000, power=1e3, speed=SPEED, width=1e-6, divergence=5e-3, x=-0.05
    )
    edges = np.linspace(620e-9, 700e-9, 1601)
    lens, fwhm = sight(np.radians(60.0), 100.0, 0.02), 0.5e-9
    sharp = spectra(beam, lens, wavelengths=edges)
    broad = spectra(beam, lens, wavelengths=edges, width=fwhm)
    assert (broad.spectrum * broad.bin_width).sum().item() == pytest.approx(
        sharp.detected.item(), rel=1e-9
    )
    # the width with the instrument's share left in, then without it
    raw = peak_moments(broad.assign_attrs(instrument_width=0.0)).width.item()
    plain = peak_moments(sharp).width.item()
    assert raw == pytest.approx(np.hypot(plain, fwhm / 2.354820045), rel=5e-3, abs=0.0)
    assert peak_moments(broad).width.item() == pytest.approx(plain, rel=0.01, abs=0.0)


def test_one_of_two_peaks_is_cut_out() -> None:
    """The half-energy atoms of a beam of molecular ions have a peak of their own."""
    half = pencil()
    half.velocity = half.velocity / np.sqrt(2.0)
    lens = sight(np.radians(35.0), 2.0, 1e-3)
    both = spectra(Markers.concatenate([pencil(), half]), lens)
    alone = [peak_moments(spectra(m, lens)).centre.item() for m in (pencil(), half)]
    middle = 0.5 * sum(alone)
    assert alone[0] < middle < alone[1]
    lower = peak_moments(both, upper=middle)
    upper = peak_moments(both, lower=f"{middle * 1e9} nm")
    assert lower.centre.item() == pytest.approx(alone[0], abs=1e-15)
    assert upper.centre.item() == pytest.approx(alone[1], abs=1e-15)
    assert peak_moments(both).width.item() > 100 * lower.width.item()


def test_the_emission_follows_the_gas_density() -> None:
    lens = sight(np.radians(90.0), 1.0, 0.1)
    profile = AxialProfile((-0.05, 0.05), (1e18, 3e18))  # held beyond the points
    result = spectra(pencil(), lens, density=profile, steps=400)
    particles = 1e3 / (0.5 * MASS * SPEED**2)
    column = 0.05 * 1e18 + 0.1 * 2e18 + 0.05 * 3e18
    assert result.emitted.item() == pytest.approx(particles * SIGMA * column, rel=1e-5)
    # not symmetric: from the middle of the view to its end
    half = spectra(pencil(0.0), lens, density=profile, steps=400).emitted.item()
    column = 0.05 * 2.5e18 + 0.05 * 3e18
    assert half == pytest.approx(particles * SIGMA * column, rel=1e-5)


def test_the_path_starts_at_the_marker_and_ends_at_the_plane() -> None:
    lens = sight(np.radians(90.0), 1.0, 0.1)
    whole = spectra(pencil(), lens).emitted.item()
    assert spectra(pencil(0.05), lens).emitted.item() == pytest.approx(0.25 * whole)
    cut = spectra(pencil(), lens, end=-0.05).emitted.item()
    assert cut == pytest.approx(0.25 * whole)
    assert spectra(pencil(), lens, end=-0.2).emitted.item() == 0.0
    # a marker that starts beyond the end
    assert spectra(pencil(0.0), lens, end=-0.05).emitted.item() == 0.0
    # looking along the beam against it: the marker flies into the lens' plane
    along = LineOfSight((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.1)
    metre = whole / 0.2
    assert spectra(pencil(0.0), along).emitted.item() == pytest.approx(metre)
    # looking after it: it never leaves the view
    after = LineOfSight((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.1, name="after")
    with pytest.raises(ValueError, match="never leaves the view of 'after'"):
        spectra(pencil(), after)
    assert spectra(pencil(), after, end=2.0).emitted.item() == pytest.approx(2 * metre)
    with pytest.raises(ValueError, match=r"along \+x"):
        backwards = pencil()
        backwards.velocity = -backwards.velocity
        spectra(backwards, lens, end=1.0)


def test_a_beam_that_stays_in_view_is_refused_in_every_direction() -> None:
    """Round-off tilts an oblique beam against a line of sight parallel to it."""
    directions = np.random.default_rng(4).normal(size=(200, 3))
    directions[:, 0] = np.abs(directions[:, 0])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for d in directions:
        lens = LineOfSight((0.0, 0.0, 0.0), tuple(d), 0.1)
        beam = Markers(d[:, None], SPEED * d[:, None], 1e3, 1)
        start, end = lens.path_in_view(beam.position, beam.velocity, np.array([np.inf]))
        assert start == 0.0 and np.isinf(end)
        with pytest.raises(ValueError, match="never leaves"):
            spectra(beam, lens, wavelengths=EDGES[::8000])
        # a metre of it, up to a plane
        metre = spectra(beam, lens, wavelengths=EDGES[::8000], end=2.0 * d[0])
        particles = 1e3 / (0.5 * MASS * SPEED**2)
        assert metre.emitted.item() == pytest.approx(particles * DENSITY * SIGMA)


def test_a_path_along_the_edge_of_a_cone_never_leaves_it() -> None:
    rng = np.random.default_rng(5)
    for angle in rng.uniform(0.05, 1.2, 100):
        lens = LineOfSight((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.1, acceptance=angle)
        turn = rng.uniform(0.0, 2.0 * np.pi)
        edge = np.array(
            [np.sin(angle) * np.cos(turn), np.sin(angle) * np.sin(turn), np.cos(angle)]
        )[:, None]
        _, end = lens.path_in_view(
            np.array([[0.0], [0.0], [0.5]]), edge, np.array([np.inf])
        )
        assert np.isinf(end)


def test_the_lens_sees_the_source_from_all_its_points() -> None:
    """A wide lens: its solid angle, and the spread of the angles over it."""
    source, still = np.zeros((3, 1)), np.zeros((3, 1))
    wide = sight(np.radians(90.0), 1.0, 0.3)
    _, photons = line_spectrum(source, still, [1.0], wide, EDGES, lens_points=2000)
    # the share of the sphere behind a disc seen from its axis
    assert photons == pytest.approx(0.5 * (1.0 - 1.0 / np.hypot(1.0, 0.3)), rel=1e-5)
    # a disc has the rms width R / 2 along each of its axes
    moving = np.array([[SPEED], [0.0], [0.0]])
    lens = sight(np.radians(90.0), 1.0, 0.02)
    light, _ = line_spectrum(source, moving, [1.0], lens, EDGES, lens_points=2000)
    centres = 0.5 * (EDGES[1:] + EDGES[:-1])
    mean = np.average(centres, weights=light)
    width = np.sqrt(np.average((centres - mean) ** 2, weights=light))
    assert width == pytest.approx(REST * GAMMA * BETA * 0.01, rel=5e-3, abs=0.0)


def test_the_view_of_a_cone_against_points_on_the_path() -> None:
    """The exact ends of the paths against 20001 points on each, in random directions."""
    rng = np.random.default_rng(3)
    lens = LineOfSight((0.3, -0.2, 0.1), (1.0, 2.0, -0.5), 0.05, acceptance=0.4)
    position = rng.uniform(-1.0, 1.0, (3, 200))
    velocity = rng.normal(size=(3, 200))
    length = np.full(200, 3.0)
    start, end = lens.path_in_view(position, velocity, length)
    s = np.linspace(0.0, 3.0, 20001)
    unit = velocity / np.linalg.norm(velocity, axis=0)
    for k in range(200):
        seen = lens.contains(position[:, [k]] + unit[:, [k]] * s)
        inside = s[seen]
        if inside.size:
            assert abs(inside[0] - start[k]) <= 1.6e-4
            assert abs(inside[-1] - end[k]) <= 1.6e-4
        else:
            assert end[k] - start[k] <= 1.6e-4
    assert 20 < np.count_nonzero(end > start) < 180


def test_only_the_states_with_a_cross_section_emit() -> None:
    lens = sight(np.radians(90.0), 1.0, 0.1)
    neutral = spectra(pencil(), lens).emitted.item()
    assert neutral > 0.0
    assert spectra(pencil(state="+"), lens).emitted.item() == 0.0
    both = Markers.concatenate([pencil(), pencil(state="-")])
    given = {"0": SIGMA, "-": "3e-17 cm2"}
    assert spectra(both, lens, cross_section=given).emitted.item() == pytest.approx(
        4.0 * neutral
    )
    with pytest.raises(ValueError, match="unknown state"):
        spectra(pencil(), lens, cross_section={"2+": SIGMA})


def test_a_cross_section_of_the_energy() -> None:
    lens = sight(np.radians(90.0), 1.0, 0.1)
    slow = pencil()
    slow.velocity = slow.velocity / 2.0  # 250 keV
    beam = Markers.concatenate([pencil(), slow])
    seen = []

    def sigma(energy):
        seen.append(energy)
        return SIGMA * 1e6 / energy

    result = spectra(beam, lens, cross_section=sigma)
    np.testing.assert_allclose(seen[0], [1e6, 2.5e5], rtol=1e-12)
    # four times the particles for the same power, four times the cross section
    expected = 17.0 * spectra(pencil(), lens).emitted.item()
    assert result.emitted.item() == pytest.approx(expected)


@pytest.mark.parametrize("by_beamlet", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_without_light_the_spectrum_is_zero(tmp_path, by_beamlet, empty) -> None:
    lens = sight(np.radians(90.0), 1.0, 0.1)
    beam = pencil()
    beam.position[2] = 0.5  # beside the view
    beam.beamlet = np.array([4])
    if empty:
        beam = beam.subset(slice(0, 0))
    edges = np.linspace(650e-9, 660e-9, 11)
    result = spectra(beam, lens, wavelengths=edges, by_beamlet=by_beamlet)
    assert result.sizes["wavelength"] == 10 and result.sizes["sight"] == 1
    assert ("beamlet" in result.sizes) is by_beamlet
    assert float(np.abs(result.spectrum).sum() + result.detected.sum()) == 0.0
    assert np.isnan(peak_moments(result).centre).all()
    result.to_netcdf(tmp_path / "spectra.nc", engine="scipy")
    with xr.open_dataset(tmp_path / "spectra.nc", engine="scipy") as again:
        xr.testing.assert_identical(again.load(), result)


def test_light_outside_the_range_is_only_counted() -> None:
    result = spectra(
        pencil(),
        sight(np.radians(35.0), 2.0, 1e-3),
        wavelengths=np.linspace(655e-9, 657e-9, 5),
    )
    assert result.detected.item() > 0.0
    assert float(result.spectrum.sum()) == 0.0


def test_the_beamlets_add_up_and_the_lens_points_do_not_matter() -> None:
    parts = []
    for index, y in enumerate((-0.02, 0.0, 0.02)):
        part = gaussian_beam(
            300, power=1.0 + index, speed=SPEED, width=1e-3, divergence=5e-3, x=-0.5
        )
        part.position[1] += y
        part.beamlet = np.full(300, 10 * index)
        parts.append(part)
    beam = Markers.concatenate(parts)
    sights = [
        sight(np.radians(60.0), 50.0, 0.1, name="near"),
        sight(np.radians(120.0), 50.0, 0.1, name="behind"),
    ]
    whole = spectra(beam, sights)
    single = spectra(beam, sights, by_beamlet=True)
    assert single.beamlet.values.tolist() == [0, 10, 20]
    np.testing.assert_allclose(
        single.spectrum.sum("beamlet"), whole.spectrum, rtol=1e-9
    )
    np.testing.assert_allclose(
        single.emitted.sel(sight="near") / single.emitted.sel(sight="near", beamlet=0),
        [1.0, 2.0, 3.0],
        rtol=0.02,
    )
    few = spectra(beam, sights, lens_points=10)
    np.testing.assert_allclose(few.detected, whole.detected, rtol=1e-4)
    assert whole.detected.sel(sight="near") > whole.detected.sel(sight="behind")


def test_sources_beside_and_behind_the_lens_are_not_seen() -> None:
    lens = LineOfSight((0.0, 0.0, 0.0), (0.0, 0.0, 2.0), 0.1)
    assert lens.direction == (0.0, 0.0, 1.0)
    points = np.array([[0.0, 0.0, 0.0, 0.2], [0.0, 0.05, 0.0, 0.0], [-1, 0.0, 1, 1]])
    assert lens.contains(points).tolist() == [False, False, True, False]
    velocity, rate = np.zeros((3, 4)), np.ones(4)
    _, photons = line_spectrum(points, velocity, rate, lens, EDGES)
    _, alone = line_spectrum(points[:, 2:3], velocity[:, :1], [1.0], lens, EDGES)
    assert photons == alone > 0.0
    on_lens = lens.lens_points(500)
    assert np.all(on_lens[2] == 0.0)
    radii = np.hypot(on_lens[0], on_lens[1])
    assert radii.max() <= 0.1
    assert np.mean(radii**2) == pytest.approx(0.5 * 0.1**2, rel=1e-6)


def test_units_are_converted() -> None:
    lens = LineOfSight(("0 m", "100 cm", "0 m"), (0, -1, 0), "10 cm", "0 deg")
    plain = LineOfSight((0.0, 1.0, 0.0), (0.0, -1.0, 0.0), 0.1)
    assert lens.lens == (0.0, 1.0, 0.0) and lens.radius == pytest.approx(0.1)
    given = spectra(
        pencil(),
        lens,
        mass="1.007825 u",
        density="1e12 cm-3",
        cross_section="1e-17 cm2",
        wavelengths=["650 nm", "655 nm", "665 nm"],
        rest="656.279 nm",
        end="1 m",
    )
    expected = spectra(pencil(), plain, mass=MASS, wavelengths=[650e-9, 655e-9, 665e-9])
    np.testing.assert_allclose(given.spectrum, expected.spectrum, rtol=1e-6)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"lens": (0.0, np.nan, 0.0)}, "finite"),
        ({"lens": (0.0, 0.0)}, r"\(x, y, z\)"),
        ({"direction": (0.0, 0.0, 0.0)}, "zero"),
        ({"radius": 0.0}, "radius"),
        ({"radius": np.nan}, "radius"),
        ({"acceptance": -0.1}, "acceptance"),
        ({"acceptance": 0.5 * np.pi}, "acceptance"),
    ],
)
def test_wrong_lines_of_sight_are_refused(settings, message) -> None:
    right = {"lens": (0.0, 1.0, 0.0), "direction": (0.0, -1.0, 0.0), "radius": 0.1}
    with pytest.raises(ValueError, match=message):
        LineOfSight(**(right | settings))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"cross_section": -1e-21}, "cross section"),
        ({"cross_section": {"+": np.nan}}, "cross section"),
        ({"cross_section": lambda energy: -energy}, "cross section"),
        ({"density": -1.0}, "density"),
        ({"density": AxialProfile((0.0, 1.0), (1.0, np.nan))}, "density"),
        ({"mass": 0.0}, "mass"),
        ({"end": np.nan}, "end"),
        ({"width": -1e-9}, "width"),
        ({"rest": 0.0}, "rest"),
        ({"steps": 0}, "steps"),
        ({"lens_points": 0}, "point"),
        ({"wavelengths": [6e-7]}, "edges"),
        ({"wavelengths": [7e-7, 6e-7]}, "increase"),
        ({"by_beamlet": True}, "beamlet"),
    ],
)
def test_wrong_settings_are_refused(settings, message) -> None:
    with pytest.raises(ValueError, match=message):
        spectra(pencil(), sight(1.0, 1.0, 0.1), **settings)


def test_wrong_beams_and_sources_are_refused() -> None:
    lens = sight(1.0, 1.0, 0.1)
    with pytest.raises(ValueError, match="at least one line"):
        spectra(pencil(), [])
    with pytest.raises(ValueError, match="different names"):
        same = sight(1.0, 1.0, 0.1, name="a")
        spectra(pencil(), [same, same])
    for change in ({"power": [np.nan]}, {"power": [-1.0]}, {"velocity": np.zeros(3)}):
        beam = {"position": np.zeros(3), "velocity": [SPEED, 0, 0], "power": 1.0}
        with pytest.raises(ValueError, match="finite|rest"):
            spectra(Markers(**(beam | change), state=1), lens)
    here, still = np.zeros((3, 1)), np.zeros((3, 1))
    with pytest.raises(ValueError, match="one entry"):
        line_spectrum(here, still, [1.0, 2.0], lens, EDGES)
    with pytest.raises(ValueError, match="finite"):
        line_spectrum(here, still, [np.inf], lens, EDGES)
    with pytest.raises(ValueError, match="negative"):
        line_spectrum(here, still, [-1.0], lens, EDGES)
    with pytest.raises(ValueError, match="slower than light"):
        line_spectrum(here, still + 3e8, [1.0], lens, EDGES)
