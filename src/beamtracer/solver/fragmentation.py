"""Fragmentation in flight: beam ions that decay into a lighter ion and a neutral.

A cluster ion, an ionic liquid's dimer ``(AB)A+`` for instance, breaks up into ``A+`` and
the neutral pair ``AB`` after a random time whose rate may grow with the field
(`plasmacoll.Decay`). Both products keep the parent's velocity: the ion goes on with its
smaller mass in the field, the neutral flies straight.

`Fragmentation` splits every trajectory of a decaying species into ``strata`` copies of
equal current, each decaying when the time integral of the rate reaches its stratum's
depth, the quantile ``-ln(1 - (j + 1/2) / strata)`` of the exponential distribution:
the decays of a trajectory are then sampled evenly, without random noise. The ion goes on
as a species of its own (``"<ion> from <parent>"``) and may decay again; the neutrals are
recorded where they are born (`NeutralFragments`) and flown straight to an electrode or
out of the mesh after the trace (`fly`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from plasmacoll import Decay

#: Irrational steps of the later decays of a stratum (fractional parts of square roots of
#: primes): each generation's depths fill the unit interval independently of the first's.
_STEPS = np.sqrt([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0]) % 1.0


@dataclass
class NeutralFragments:
    """The neutral fragments of a trace, one row per decay event.

    ``position`` and ``velocity`` ``(3, N)`` at the decay [m, m/s] (Cartesian, ``x`` the
    axis), ``rate`` the number of neutrals per second [1/s], ``mass`` [kg], ``channel``
    the decay channel and ``species`` the decaying species. After `fly`: ``status`` (as
    the trajectories': transmitted, backward, wall or electrode), ``electrode`` the
    electrode hit (-1: none) and ``end`` ``(3, N)`` where the neutral leaves.
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))
    rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mass: np.ndarray = field(default_factory=lambda: np.zeros(0))
    channel: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    species: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    status: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    electrode: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    end: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))

    @staticmethod
    def concatenate(parts: Sequence[NeutralFragments]) -> NeutralFragments:
        """Join the events of several traces (e.g. of the MPI ranks)."""
        names = ("position", "velocity", "end")
        return NeutralFragments(
            **{
                name: np.concatenate(
                    [getattr(p, name) for p in parts], axis=1 if name in names else 0
                )
                for name in NeutralFragments.__dataclass_fields__
            }
        )

    def crossing(self, x: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the neutrals crossing the plane ``x`` on their way: index and point.

        A neutral crosses it when the plane lies between its birth and its end.
        """
        vx = self.velocity[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x - self.position[0]) / vx
            t_end = (self.end[0] - self.position[0]) / vx
        mine = np.flatnonzero((t >= 0.0) & (t <= t_end) & (vx != 0.0))
        point = self.position[:, mine] + self.velocity[:, mine] * t[mine]
        return mine, point

    def __len__(self) -> int:
        """Return the number of decay events."""
        return int(self.rate.size)


@method(
    equations={
        "depth": r"\int_{t_0}^{t_\mathrm{d}} k(|\mathbf{E}(\mathbf{x}(t))|)\, dt = \tau_j, \qquad \tau_j = -\ln\left(1 - \frac{j + 1/2}{M}\right), \quad j = 0, \dots, M - 1",
        "products": r"\mathbf{v}_\mathrm{ion} = \mathbf{v}_\mathrm{neutral} = \mathbf{v}(t_\mathrm{d}), \qquad \frac{q}{m} \to \frac{q}{m_\mathrm{ion}}, \qquad \dot N_\mathrm{neutral} = \frac{I}{|q|}",
    },
    assumptions=(
        r"the rate $k$ of the channel (`plasmacoll.Decay.rate`) at the field strength of the step's start, the integral by the rectangle rule over each step; the decay at the step's end",
        r"each trajectory split into $M$ = `strata` copies of current $I / M$, copy $j$ decaying at the quantile depth $\tau_j$: the decay times sampled evenly instead of at random",
        r"a later decay of the same copy (a trimer's dimer) at the depth $-\ln(1 - u_g)$, $u_g = \{(j + 1/2)\, \alpha_g\}$ with $\alpha_g$ the fractional part of the square root of the $g$-th prime: the pairs of a copy's decay quantiles fill the unit square (a lattice rule) instead of lying on a line",
        r"the neutral flies straight from the decay; the ion keeps the charge and the current",
    ),
)
class Fragmentation:
    """Decay channels of the beam species in the tracer (see the module docstring).

    ``channels`` are `plasmacoll.Decay`; a beam species decays by the channel whose
    ``parent`` is its name, a product ion by the one whose ``parent`` is the ion's name.
    ``species_names`` are the beams' names, in order; ``strata`` the copies of every
    decaying trajectory.
    """

    def __init__(
        self,
        channels: Sequence[Decay],
        species_names: Sequence[str],
        strata: int = 16,
    ) -> None:
        """Index the channels by species and append the product species."""
        if strata < 1:
            raise ValueError(f"strata must be at least 1, got {strata}")
        self.channels = list(channels)
        self.strata = int(strata)
        parents = [c.parent for c in self.channels]
        if len(set(parents)) != len(parents):
            raise ValueError("one decay channel per parent species")
        beams = list(species_names)
        #: The names of all species: the beams, then the ion of every channel.
        self.names = beams + [f"{c.ion} from {c.parent}" for c in self.channels]
        chemical = beams + [c.ion for c in self.channels]
        #: The decay channel of every species (-1: stable).
        self.channel_of = np.array(
            [parents.index(name) if name in parents else -1 for name in chemical],
            dtype=np.int64,
        )
        #: The species index of every channel's ion.
        self.product = len(beams) + np.arange(len(self.channels), dtype=np.int64)
        self.ion_mass = np.array([c.masses_kg[1] for c in self.channels])
        self.neutral_mass = np.array([c.masses_kg[2] for c in self.channels])

    def stratify(
        self, species: np.ndarray, current: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split the decaying trajectories into the strata.

        Returns the index of the trajectory each new one copies, the current of each and
        its stratum (-1 for the stable ones, which are not split).
        """
        decaying = self.channel_of[species] >= 0
        copies = np.where(decaying, self.strata, 1)
        source = np.repeat(np.arange(species.size), copies)
        first = np.cumsum(copies) - copies
        stratum = np.arange(source.size) - np.repeat(first, copies)
        stratum[~decaying[source]] = -1
        return source, current[source] / copies[source], stratum

    def depths(self, stratum: np.ndarray, generation: np.ndarray) -> np.ndarray:
        """Return the depths of the next decays of strata at their generation."""
        step = np.where(
            generation > 0,
            _STEPS[(np.maximum(generation, 1) - 1) % _STEPS.size],
            1.0 / self.strata,
        )
        u = ((stratum + 0.5) * step) % 1.0
        return np.where(stratum >= 0, -np.log1p(-u), np.inf)

    def rates(self, species: np.ndarray, field_strength: np.ndarray) -> np.ndarray:
        """Return the decay rate [1/s] of every particle, 0 for stable species."""
        channel = self.channel_of[species]
        rate = np.zeros(species.size)
        for number, decay in enumerate(self.channels):
            mine = channel == number
            if mine.any():
                rate[mine] = xp.to_numpy(decay.rate(field_strength[mine]))
        return rate


def fly(
    neutrals: NeutralFragments,
    mesh: Any,
    project: Callable[[np.ndarray], np.ndarray],
    step: float,
) -> None:
    """Fly the neutrals straight until they hit an electrode or leave the mesh.

    Marches every neutral in steps of ``step`` [m] along its path, checking the
    electrodes at each point (``project`` maps Cartesian points to the mesh's ``(x, y)``,
    ``(x, r)`` in cylindrical geometry), and sets ``status``, ``electrode`` and ``end``.
    """
    from beamtracer.solver.tracer import BACKWARD, ELECTRODE, TRANSMITTED, WALL

    n = len(neutrals)
    neutrals.status = np.full(n, TRANSMITTED, dtype=np.int8)
    neutrals.electrode = np.full(n, -1, dtype=np.int32)
    neutrals.end = neutrals.position.copy()
    if not n:
        return
    (x0, y0), (x1, y1) = mesh.origin, mesh.upper
    speed = np.linalg.norm(neutrals.velocity, axis=0)
    direction = neutrals.velocity / np.where(speed > 0.0, speed, 1.0)
    active = np.flatnonzero(speed > 0.0)
    neutrals.status[speed == 0.0] = WALL
    s = 0.0
    while active.size:
        s += step
        point = neutrals.position[:, active] + direction[:, active] * s
        px, py = project(point)
        done = np.full(active.size, -1, dtype=np.int8)
        done[px >= x1] = TRANSMITTED
        done[(done < 0) & (px < x0)] = BACKWARD
        out_y = py > y1 if mesh.cylindrical else (py > y1) | (py < y0)
        done[(done < 0) & out_y] = WALL
        hit = np.full(active.size, -1, dtype=np.int32)
        if mesh.electrodes:
            check = done < 0
            hit[check] = mesh.inside_solid(px[check], py[check])
            done[check & (hit >= 0)] = ELECTRODE
        finished = done >= 0
        rows = active[finished]
        neutrals.status[rows] = done[finished]
        neutrals.electrode[rows] = hit[finished]
        neutrals.end[:, rows] = point[:, finished]
        active = active[~finished]
