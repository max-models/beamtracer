"""Beam particles.

Single particles of a steady beam, drawn from its markers, and the markers made back.

`Markers` are streams: each carries a power. `draw_particles` draws the single
particles they emit in a time window, at random times, as a particle code needs them.
The particles move on straight lines here; `TimedParticles.crossing` gives each its
time at a plane, and `TimedParticles.to_markers` turns those that cross in a window
into markers again.

The beam is 10 mW of 40 keV hydrogen atoms with a spread of speeds. The first figure
shows the particles emitted per 10 ps: a Poisson process, so the variance of the number
is its mean. The second shows the rate of arrival at a plane 1 m downstream: it rises
as the fast atoms arrive, is steady while atoms of all speeds do, and falls with the
slow ones. A window on the steady part gives the current of the beam.
"""

import numpy as np
import plasma_plots as pp
from scipy import constants, stats

from beamtracer.beamline import Markers, gaussian_beam
from beamtracer.particles import draw_particles

#: The mass of a hydrogen atom [kg] and the plane watched [m].
MASS, PLANE = constants.m_p + constants.m_e, 1.0
#: How long the atoms are emitted, and the window watched at the plane [s].
EMISSION, START, WINDOW = 3e-7, 4.2e-7, 1.5e-7


def beam() -> Markers:
    """10 mW of 40 keV atoms, with speeds spread by 5 %."""
    speed = np.sqrt(2.0 * 40e3 * constants.e / MASS)
    parts = [
        gaussian_beam(
            200, power=0.002, speed=speed * f, width=5e-3, divergence=5e-3, seed=k
        )
        for k, f in enumerate((0.9, 0.95, 1.0, 1.05, 1.1))
    ]
    return Markers.concatenate(parts)


def main() -> None:
    """Draw the particles, watch a plane and compare."""
    markers = beam()
    particles = draw_particles(markers, mass=MASS, duration=EMISSION)
    rate = np.sum(markers.power / (0.5 * MASS * np.sum(markers.velocity**2, axis=0)))
    counts, edges = np.histogram(particles.time, bins=30000, range=(0.0, EMISSION))
    print(f"{len(particles)} particles; variance / mean of the counts per 10 ps "
          f"{counts.var() / counts.mean():.3f}")  # fmt: skip
    crossed = particles.crossing(PLANE)
    back = crossed.to_markers(WINDOW, start=START)
    print(f"power at the plane {back.total_power * 1e3:.3f} mW of "
          f"{markers.total_power * 1e3:.0f} mW; "
          f"width {back.position[1].std() * 1e3:.2f} mm, drifted markers "
          f"{markers.drift_to(PLANE).position[1].std() * 1e3:.2f} mm")  # fmt: skip

    with pp.figure(figsize=(8, 3.2), title="Particles emitted per 10 ps") as fig:
        ax = fig[0]
        values = np.arange(counts.min(), counts.max() + 1)
        poisson = stats.poisson.pmf(values, counts.mean())
        ax.hist(counts, bins=np.append(values, values[-1] + 1) - 0.5, label="drawn")
        ax.plot(values, poisson * counts.size, "o-", color="k", ms=3, label="Poisson")
        ax.set_xlabel("particles in 10 ps")
        ax.set_ylabel("number of intervals")
        ax.legend()

    with pp.figure(figsize=(8, 3.2), title="Arrival at 1 m") as fig:
        ax = fig[0]
        arrived, edges = np.histogram(crossed.time, bins=120, range=(0.0, 7.5e-7))
        ax.stairs(arrived / np.diff(edges), edges * 1e9, label="particles")
        ax.axhline(rate, color="k", lw=1, label="current of the markers")
        ax.axvspan(START * 1e9, (START + WINDOW) * 1e9, color="C2", alpha=0.15,
                   label="window")  # fmt: skip
        ax.set_xlabel("time [ns]")
        ax.set_ylabel("particles per second")
        ax.legend(loc="upper left")


if __name__ == "__main__":
    main()
