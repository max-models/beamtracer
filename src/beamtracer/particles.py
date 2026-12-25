"""Single particles at given times from the steady streams of `Markers`, and back.

`beamtracer.beamline.Markers` are streams: each carries a power, so a number of
particles per second. A particle code follows single particles instead.
`draw_particles` draws them from the markers over a time window, and
`TimedParticles.to_markers` makes markers again from the particles that cross a
plane, each at its own time (`TimedParticles.crossing` for straight lines).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from methodcard import method
from plasma_params.units import to_unit

from beamtracer.beamline import Markers

__all__ = ["TimedParticles", "draw_particles"]


def _positive(value: Any, unit: str, name: str) -> float:
    number = float(to_unit(value, unit, name))
    if not (np.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {number}")
    return number


def _finite(value: Any, unit: str, name: str) -> float:
    number = float(to_unit(value, unit, name))
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


@dataclass
@method(
    equations={
        "crossing": r"t' = t + \frac{x - x_0}{v_x}, \qquad \mathbf x' = \mathbf x + \mathbf v\, (t' - t)",
        "power": r"P = \frac{W\, \tfrac12 m |\mathbf v|^2}{T}",
    },
    assumptions=(
        r"`crossing`: straight lines, no field; only particles with $v_x > 0$ that have not passed the plane",
        r"`to_markers`: $T$ is the time over which the particles counted were emitted, or with `start` the window they are counted in; a window at a plane gives the steady current only while particles of all speeds arrive",
    ),
)
class TimedParticles:
    """Single particles, each at a time.

    Attributes:
        position: ``(3, N)`` in m, at ``time``.
        velocity: ``(3, N)`` in m/s.
        time: ``(N,)`` in s.
        mass: The mass of a real particle, in kg.
        weight: The real particles each particle stands for.
        state: ``(N,)`` index into ``states``.
        states: The charge-state names.
        beamlet: ``(N,)`` as `Markers.beamlet`, or None.
    """

    position: np.ndarray
    velocity: np.ndarray
    time: np.ndarray
    mass: float
    weight: float = 1.0
    state: np.ndarray | int = 0
    states: tuple[str, ...] = ("-", "0", "+")
    beamlet: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Check the shapes and the numbers."""
        self.position = np.asarray(self.position, dtype=float).reshape(3, -1)
        self.velocity = np.asarray(self.velocity, dtype=float).reshape(3, -1)
        num = self.position.shape[1]
        if self.velocity.shape[1] != num:
            raise ValueError("position and velocity need the same number of particles")
        self.time = np.broadcast_to(np.asarray(self.time, dtype=float), (num,)).copy()
        self.mass = _positive(self.mass, "kg", "mass")
        self.weight = _positive(self.weight, "", "weight")
        self.states = tuple(self.states)
        state = np.broadcast_to(np.asarray(self.state, dtype=int), (num,)).copy()
        if num and (state.min() < 0 or state.max() >= len(self.states)):
            raise ValueError("state must index states")
        self.state = state
        if self.beamlet is not None:
            self.beamlet = np.broadcast_to(
                np.asarray(self.beamlet, dtype=np.int64), (num,)
            ).copy()

    def subset(self, index: np.ndarray | slice) -> TimedParticles:
        """The particles at ``index``."""
        return TimedParticles(
            self.position[:, index],
            self.velocity[:, index],
            self.time[index],
            self.mass,
            self.weight,
            np.asarray(self.state)[index],
            self.states,
            None if self.beamlet is None else self.beamlet[index],
        )

    def crossing(self, x: float) -> TimedParticles:
        """The particles that reach the plane ``x`` (m), there, at their crossing times.

        They move on straight lines. Those moving backwards or along the plane,
        and those already beyond it, are left out. The order is kept, so the times
        need not be sorted any more.
        """
        x = _finite(x, "m", "x")
        ahead = (self.velocity[0] > 0.0) & (self.position[0] <= x)
        crossed = self.subset(ahead)
        flight = (x - crossed.position[0]) / crossed.velocity[0]
        crossed.position = crossed.position + crossed.velocity * flight
        crossed.time = crossed.time + flight
        return crossed

    def to_markers(self, duration: float, *, start: float | None = None) -> Markers:
        """One marker per particle: its place, velocity and ``weight`` particles in ``duration``.

        Without ``start`` all particles count and ``duration`` (s) is the time over
        which they were emitted. With ``start`` only the particles with a time in
        ``[start, start + duration)`` count, e.g. those crossing a plane
        (`crossing`) in a window.
        """
        duration = _positive(duration, "s", "duration")
        counted = self
        if start is not None:
            start = _finite(start, "s", "start")
            counted = self.subset((self.time >= start) & (self.time < start + duration))
        energy = 0.5 * counted.mass * np.sum(counted.velocity**2, axis=0)
        return Markers(
            counted.position,
            counted.velocity,
            counted.weight * energy / duration,
            counted.state,  # type: ignore[arg-type]
            counted.states,
            counted.beamlet,
        )

    def __len__(self) -> int:
        """The number of particles."""
        return self.position.shape[1]


@method(
    equations={
        "rate": r"r_k = \frac{P_k}{\tfrac12 m |\mathbf v_k|^2} \quad [\mathrm{s^{-1}}]",
        "number": r"N_k \sim \mathrm{Poisson}\left(\frac{r_k T}{W}\right), \qquad t \sim U(t_0, t_0 + T)",
    },
    assumptions=(
        r"the markers are steady and independent streams: each particle has the position and velocity of its marker",
        r"$W = 1$ draws the real particles; a larger weight exaggerates the fluctuations and collisions of the beam",
    ),
)
def draw_particles(
    markers: Markers,
    *,
    mass: float,
    duration: float,
    start: float = 0.0,
    weight: float = 1.0,
    seed: int | np.random.Generator | None = 0,
) -> TimedParticles:
    """The particles that ``markers`` emit between ``start`` and ``start + duration``.

    The emission is a Poisson process: each marker gives a Poisson number of
    particles with the mean of its particle current times ``duration`` over
    ``weight``, at random times, each at the marker's position with its velocity
    and state. ``mass`` (kg) is that of a beam particle; ``duration`` and
    ``start`` are in s. The particles are sorted by time. A ``weight`` above 1
    warns.
    """
    mass = _positive(mass, "kg", "mass")
    duration = _positive(duration, "s", "duration")
    start = _finite(start, "s", "start")
    weight = _positive(weight, "", "weight")
    if weight > 1.0:
        warnings.warn(
            f"a weight of {weight:g} real particles exaggerates the collisions of the beam",
            UserWarning,
            stacklevel=2,
        )
    power = markers.power
    if not np.all(np.isfinite(power) & (power >= 0.0)):
        raise ValueError("the markers need finite powers of 0 or more")
    energy = 0.5 * mass * np.sum(markers.velocity**2, axis=0)
    emitting = power > 0.0
    if not np.all(np.isfinite(energy[emitting]) & (energy[emitting] > 0.0)):
        raise ValueError("a marker with power needs a finite velocity that is not 0")
    if not np.all(np.isfinite(markers.position[:, emitting])):
        raise ValueError("a marker with power needs a finite position")
    mean = np.zeros_like(power)
    mean[emitting] = power[emitting] / energy[emitting] * duration / weight
    rng = np.random.default_rng(seed)
    marker = np.repeat(np.arange(len(markers)), rng.poisson(mean))
    time = start + duration * rng.random(marker.size)
    order = np.argsort(time, kind="stable")
    marker, time = marker[order], time[order]
    return TimedParticles(
        markers.position[:, marker],
        markers.velocity[:, marker],
        time,
        mass,
        weight,
        markers.state[marker],
        markers.states,
        None if markers.beamlet is None else markers.beamlet[marker],
    )
