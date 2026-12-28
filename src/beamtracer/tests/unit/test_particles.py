"""Single particles from the markers of a beam, and markers from them."""

import numpy as np
import pytest
from scipy import constants

from beamtracer.beamline import Markers
from beamtracer.particles import TimedParticles, draw_particles

MASS = constants.m_p
#: A window with about 1e5 particles of `beam` (1 W of protons near 5e4 eV).
DURATION = 1.25e-9


def beam(num=400, power=1.0, seed=1):
    """Markers of unequal power and speed, their angles correlated with their places.

    The speeds differ by up to a factor of 2, and the power goes with the place, so a
    wrong weighting (by power instead of particles) shows.
    """
    rng = np.random.default_rng(seed)
    position = np.zeros((3, num))
    position[1:] = rng.normal(0.0, 4e-3, (2, num))
    speed = rng.uniform(2e6, 4e6, num)
    slope = 0.8 * position[1:] + rng.normal(0.0, 5e-3, (2, num))
    direction = np.vstack([np.ones(num), slope])
    velocity = speed * direction / np.linalg.norm(direction, axis=0)
    share = rng.uniform(0.2, 1.8, num) * (1.0 + 40.0 * np.abs(position[1]))
    return Markers(position, velocity, power * share / share.sum(), 1)


def rates(markers):
    """The particles per second of every marker."""
    return markers.power / (0.5 * MASS * np.sum(markers.velocity**2, axis=0))


def moments(position, velocity, weight):
    """Mean energy, rms size, rms angle, emittance in (y, y'), weighted by particles."""
    w = weight / weight.sum()
    energy = 0.5 * MASS * np.sum(velocity**2, axis=0)
    y = position[1] - np.sum(w * position[1])
    a = velocity[1] / velocity[0]
    a = a - np.sum(w * a)
    yy, aa, ya = np.sum(w * y * y), np.sum(w * a * a), np.sum(w * y * a)
    return np.array(
        [np.sum(w * energy), np.sqrt(yy), np.sqrt(aa), np.sqrt(yy * aa - ya * ya)]
    )


def errors(position, velocity, weight, num):
    """The standard errors of `moments` for ``num`` particles drawn from these.

    By resampling: the spread of the moments over 40 draws of ``num`` particles.
    """
    rng = np.random.default_rng(7)
    sets = []
    for _ in range(40):
        k = rng.choice(weight.size, size=num, p=weight / weight.sum())
        sets.append(moments(position[:, k], velocity[:, k], np.ones(num)))
    return np.std(sets, axis=0)


def assert_moments(markers, position, velocity, num):
    """``num`` particles at ``position`` have the moments of ``markers``."""
    weight = rates(markers)
    exact = moments(markers.position, markers.velocity, weight)
    got = moments(position, velocity, np.ones(position.shape[1]))
    sigma = errors(markers.position, markers.velocity, weight, num)
    np.testing.assert_array_less(np.abs(got - exact), 5.0 * sigma)


@pytest.mark.slow
def test_round_trip_moments_and_current():
    """Current, energy, size, angle and emittance of the markers, particles and back."""
    markers = beam()
    total = rates(markers).sum()
    particles = draw_particles(markers, mass=MASS, duration=DURATION)
    num = len(particles)
    assert num > 5e4
    assert abs(num / DURATION - total) < 5.0 * np.sqrt(total / DURATION)
    assert_moments(markers, particles.position, particles.velocity, num)
    back = particles.to_markers(DURATION)
    assert len(back) == num
    assert rates(back).sum() == pytest.approx(num / DURATION, rel=1e-12)
    np.testing.assert_allclose(rates(back), 1.0 / DURATION)
    assert back.total_power == pytest.approx(
        markers.total_power, rel=5.0 / np.sqrt(num) * 1.5
    )
    assert_moments(markers, back.position, back.velocity, num)
    assert np.all(back.state == 1)
    assert back.states == markers.states


def test_times_are_sorted_in_the_window():
    particles = draw_particles(beam(), mass=MASS, duration=DURATION, start=3e-6)
    assert np.all(np.diff(particles.time) >= 0.0)
    assert particles.time[0] >= 3e-6
    assert particles.time[-1] < 3e-6 + DURATION


def test_counts_are_poisson():
    """Variance over mean is 1 in equal time slices and for the total over seeds."""
    markers = beam()
    particles = draw_particles(markers, mass=MASS, duration=DURATION)
    counts = np.histogram(particles.time, bins=1000, range=(0.0, DURATION))[0]
    # the dispersion of n samples has the standard error sqrt(2 / (n - 1))
    assert counts.var(ddof=1) / counts.mean() == pytest.approx(1.0, abs=5 * 0.045)
    short = DURATION / 200
    totals = np.array(
        [
            len(draw_particles(markers, mass=MASS, duration=short, seed=s))
            for s in range(400)
        ]
    )
    assert totals.mean() == pytest.approx(rates(markers).sum() * short, rel=0.02)
    assert totals.var(ddof=1) / totals.mean() == pytest.approx(1.0, abs=5 * 0.071)


@pytest.mark.parametrize("watched", [False, True])
def test_downstream_plane_without_fields(watched):
    """At a plane, the markers made back have the moments of the drifted markers."""
    markers = beam()
    x = 1.0
    drifted = markers.drift_to(x)
    # flight times from 0.25 to 0.5 us: they differ by far more than the emission time
    if not watched:
        particles = draw_particles(markers, mass=MASS, duration=DURATION)
        crossed = particles.crossing(x)
        assert len(crossed) == len(particles)
        assert np.ptp(crossed.time) > 50 * DURATION
        back = crossed.to_markers(DURATION)
    else:
        # emit for 1.2 us at a larger weight, watch the plane while all speeds arrive
        duration, start, window = 1.2e-6, 6e-7, 5e-7
        with pytest.warns(UserWarning, match="weight"):
            particles = draw_particles(
                markers, mass=MASS, duration=duration, weight=500.0
            )
        crossed = particles.crossing(x)
        back = crossed.to_markers(window, start=start)
    np.testing.assert_allclose(back.position[0], x)
    num = len(back)
    weight = 500.0 if watched else 1.0
    time = window if watched else DURATION
    total = rates(markers).sum()
    assert abs(num * weight / time - total) < 5.0 * np.sqrt(total * weight / time)
    assert rates(back).sum() == pytest.approx(num * weight / time, rel=1e-12)
    assert_moments(drifted, back.position, back.velocity, num)


def test_crossing_times_and_particles_left_out():
    velocity = np.array(
        [[2.0, -1.0, 0.0, 4.0, 1.0], [1.0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0]]
    )
    position = np.zeros((3, 5))
    position[0] = [0.0, 0.0, 0.0, 2.0, 1.0]
    particles = TimedParticles(position, velocity, np.arange(5.0), MASS)
    crossed = particles.crossing(1.0)
    # backwards, along the plane and beyond it are left out; on it counts
    np.testing.assert_allclose(crossed.time, [0.5, 4.0])
    np.testing.assert_allclose(crossed.position, [[1.0, 1.0], [0.5, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(particles.time, np.arange(5.0))
    np.testing.assert_allclose(particles.position, position)


def test_window_of_to_markers_is_half_open():
    particles = TimedParticles(
        np.zeros((3, 4)), np.ones((3, 4)), [0.0, 1.0, 2.0, 3.0], MASS, weight=2.0
    )
    back = particles.to_markers(2.0, start=1.0)
    assert len(back) == 2
    np.testing.assert_allclose(back.power, 2.0 * 0.5 * MASS * 3.0 / 2.0)


def test_states_and_beamlets_follow():
    markers = Markers(
        np.zeros((3, 2)), [[1e6, 2e6], [0, 0], [0, 0]], 1e-3, [0, 2], beamlet=[5, 9]
    )
    particles = draw_particles(markers, mass=MASS, duration=1e-9)
    fast = particles.velocity[0] == 2e6
    assert 0 < fast.sum() < len(particles)
    np.testing.assert_array_equal(particles.state, np.where(fast, 2, 0))
    np.testing.assert_array_equal(particles.beamlet, np.where(fast, 9, 5))
    back = particles.to_markers(1e-9)
    np.testing.assert_array_equal(back.state, particles.state)
    np.testing.assert_array_equal(back.beamlet, particles.beamlet)


def test_no_markers():
    empty = Markers(np.zeros((3, 0)), np.zeros((3, 0)), 0.0, 0)
    particles = draw_particles(empty, mass=MASS, duration=1.0)
    assert len(particles) == 0
    assert len(particles.crossing(1.0)) == 0
    assert len(particles.to_markers(1.0)) == 0
    assert len(particles.to_markers(1.0, start=0.0)) == 0


def test_window_shorter_than_the_time_between_particles():
    markers = beam()
    short = 1e-6 / rates(markers).sum()
    particles = draw_particles(markers, mass=MASS, duration=short)
    assert len(particles) == 0
    assert particles.to_markers(short).total_power == 0.0


def test_neutral_markers():
    markers = beam()
    assert np.all(np.array(markers.states)[markers.state] == "0")
    particles = draw_particles(markers, mass=MASS, duration=DURATION / 100)
    assert len(particles) > 0
    assert np.all(particles.state == 1)


def test_marker_without_power_gives_nothing():
    markers = Markers(np.zeros((3, 2)), [[0.0, 1e6], [0, 0], [0, 0]], [0.0, 1e-3], 1)
    particles = draw_particles(markers, mass=MASS, duration=1e-9)
    assert len(particles) > 0
    assert np.all(particles.velocity[0] == 1e6)


def test_weight(recwarn):
    markers = beam()
    real = draw_particles(markers, mass=MASS, duration=DURATION)
    fine = draw_particles(markers, mass=MASS, duration=DURATION, weight=0.5)
    draw_particles(markers, mass=MASS, duration=DURATION, weight=1.0)
    assert not recwarn.list
    with pytest.warns(UserWarning, match="exaggerates"):
        draw_particles(markers, mass=MASS, duration=DURATION, weight=1.01)
    assert len(fine) == pytest.approx(2 * len(real), rel=0.03)
    with pytest.warns(UserWarning, match="exaggerates"):
        heavy = draw_particles(markers, mass=MASS, duration=DURATION, weight=10.0)
    assert len(heavy) == pytest.approx(len(real) / 10, rel=0.1)
    assert heavy.to_markers(DURATION).total_power == pytest.approx(
        markers.total_power, rel=0.1
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize("name", ["mass", "duration", "weight"])
def test_bad_numbers(name, bad):
    arguments = {"mass": MASS, "duration": 1e-9, "weight": 1.0, name: bad}
    with pytest.raises(ValueError, match=name):
        draw_particles(beam(), **arguments)
    with pytest.raises(ValueError, match=name):
        if name == "duration":
            TimedParticles(np.zeros((3, 1)), np.ones((3, 1)), 0.0, MASS).to_markers(bad)
        else:
            TimedParticles(
                np.zeros((3, 1)), np.ones((3, 1)), 0.0, **{"mass": MASS, name: bad}
            )


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_bad_start(bad):
    with pytest.raises(ValueError, match="start"):
        draw_particles(beam(), mass=MASS, duration=1e-9, start=bad)
    particles = TimedParticles(np.zeros((3, 1)), np.ones((3, 1)), 0.0, MASS)
    with pytest.raises(ValueError, match="start"):
        particles.to_markers(1.0, start=bad)


@pytest.mark.parametrize("power", [-1.0, np.nan, np.inf])
def test_bad_power(power):
    markers = Markers(np.zeros((3, 1)), [[1e6], [0], [0]], power, 1)
    with pytest.raises(ValueError, match="power"):
        draw_particles(markers, mass=MASS, duration=1e-9)


@pytest.mark.parametrize("speed", [0.0, np.nan, np.inf])
def test_power_without_velocity(speed):
    markers = Markers(np.zeros((3, 1)), [[speed], [0], [0]], 1.0, 1)
    with pytest.raises(ValueError, match="velocity"):
        draw_particles(markers, mass=MASS, duration=1e-9)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_power_without_position(bad):
    markers = Markers([[0.0], [bad], [0.0]], [[1e6], [0], [0]], 1e-3, 1)
    with pytest.raises(ValueError, match="position"):
        draw_particles(markers, mass=MASS, duration=1e-9)


def test_marker_without_power_needs_no_position():
    markers = Markers(
        [[0.0, np.nan], [0, 0], [0, 0]], [[1e6, 0.0], [0, 0], [0, 0]], [1e-3, 0.0], 1
    )
    particles = draw_particles(markers, mass=MASS, duration=1e-9)
    assert len(particles) > 0
    assert np.all(particles.position == 0.0)


def test_seed():
    markers = beam()
    one = draw_particles(markers, mass=MASS, duration=1e-11, seed=3)
    two = draw_particles(markers, mass=MASS, duration=1e-11, seed=3)
    rng = draw_particles(
        markers, mass=MASS, duration=1e-11, seed=np.random.default_rng(3)
    )
    other = draw_particles(markers, mass=MASS, duration=1e-11, seed=4)
    for name in ("position", "velocity", "time", "state"):
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))
        np.testing.assert_array_equal(getattr(one, name), getattr(rng, name))
    assert not np.array_equal(one.time, other.time)
    assert len(draw_particles(markers, mass=MASS, duration=1e-11, seed=None)) > 0


def test_quantities():
    units = pytest.importorskip("astropy.units")
    markers = beam()
    plain = draw_particles(markers, mass=MASS, duration=1e-11)
    given = draw_particles(
        markers, mass=MASS * units.kg, duration=10 * units.ps, start="0 s"
    )
    np.testing.assert_allclose(given.time, plain.time)
