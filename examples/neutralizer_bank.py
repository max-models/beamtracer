"""Neutralizer bank.

A beam of four columns of beamlets through the four channels of a gas neutralizer.

The beamlets of an accelerator grid come in four columns, each aimed at the channel in
front of it. `NeutralizerBank` traces every column through its own channel, coupled to a
global model of the plasma it makes there: the charge states change on the gas and the
plasma, and what hits the walls is lost.

Here the two inner columns carry the full power, the first has half of it, and the last is
steered 6 mrad to the side. The first figure shows the footprint at the entrance with the
openings, the second the neutral fraction of each channel. The weak column is
neutralized as well as the others, since the gas does the work; the steered one loses a
part of its beam on a wall. The cross sections and rates are globalplasma's illustrative
placeholders, not data.

It needs globalplasma: ``uv pip install "beamtracer[neutralizer]"``.
"""

import warnings

import numpy as np
import plasma_plots as pp
from globalplasma.neutralizer import Neutralizer, illustrative_deuterium_neutralizer
from scipy import constants

from beamtracer.beamline import ApertureGrid, Markers, gaussian_beam
from beamtracer.neutralizer import NeutralizerBank

#: The centres of the channels in y [m].
CENTRES = 0.16 * (np.arange(4) - 1.5)
#: The apertures of one column: places across and along it [m].
ACROSS, ALONG = 0.02 * (np.arange(4) - 1.5), 0.1 * (np.arange(14) - 6.5)
#: The power of each column [W] and the slope it is steered by [rad].
POWER, STEERING = (5e6, 10e6, 10e6, 10e6), (0.0, 0.0, 0.0, 6e-3)
#: The way from the grid to the neutralizer [m].
DRIFT = 1.0


def neutralizer() -> Neutralizer:
    """One gas channel, 3 m long, 0.1 m wide and 1.7 m high."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return illustrative_deuterium_neutralizer(cusp=None, gas_inflow=6e21)


def beam(mass: float) -> Markers:
    """The beamlets of all columns, 1 MeV negative ions with a divergence of 5 mrad."""
    speed = np.sqrt(2.0 * 1e6 * constants.e / mass)
    column, y, z = (
        a.ravel() for a in np.meshgrid(np.arange(4), ACROSS, ALONG, indexing="ij")
    )
    steering = np.array([np.array(STEERING)[column], 0.0 * y])
    grid = ApertureGrid(np.array([CENTRES[column] + y, z]), steering=steering)
    share = np.array(POWER)[column] / (ACROSS.size * ALONG.size)
    # a beamlet of its own for each aperture, so their markers do not repeat
    beamlets = [
        gaussian_beam(
            6,
            power=1.0,
            speed=speed,
            width=3e-3,
            divergence=5e-3,
            x=-DRIFT,
            state="-",
            seed=index,
        )
        for index in range(len(grid))
    ]
    return grid.markers(beamlets, power=share)


def main() -> None:
    """Trace the columns through their channels."""
    channel = neutralizer()
    markers = beam(channel.beam.mass)
    bank = NeutralizerBank(
        channel, CENTRES, {"cell": 0.01, "compensation": "plasma", "tolerance": 1e-4}
    )
    result = bank.solve(markers)
    data = result.to_dataset()
    print(data)
    print(
        f"{result.neutral_fraction:.3f} of the ions leave as neutrals, "
        f"{result.missed:.3f} miss the openings"
    )

    with pp.figure(figsize=(8, 5), title="Beam at the entrance") as fig:
        ax = fig[0]
        footprint = markers.drift_to(0.0).footprint(bins=(64, 60))
        image = ax.pcolormesh(
            footprint.y * 1e3, footprint.z * 1e3, footprint.T * 1e-6, cmap="viridis"
        )
        ax.figure.colorbar(image, ax=ax, label="power density [MW/m$^2$]")
        for centre in CENTRES:
            for edge in (-0.5, 0.5):
                ax.axvline((centre + edge * channel.width) * 1e3, color="w", lw=1)
        ax.set_xlabel("y [mm]")
        ax.set_ylabel("z [mm]")

    with pp.figure(figsize=(8, 3.6), title="Neutrals behind each channel") as fig:
        ax = fig[0]
        ax.plot(
            data.centre * 1e3,
            data.exit_fraction.sum("state"),
            "o",
            label="transmission",
        )
        ax.plot(
            data.centre * 1e3,
            data.exit_fraction.sel(state="0"),
            "s",
            label="neutral fraction",
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("centre of the channel [mm]")
        ax.set_ylabel("per entering particle")
        ax.legend(loc="lower left")


if __name__ == "__main__":
    main()
