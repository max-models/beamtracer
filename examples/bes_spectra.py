"""Beam emission spectra.

The Doppler-shifted light of a beam of hydrogen atoms, as a spectrometer behind a lens sees it.

Atoms of the beam excited by the residual gas radiate the Balmer alpha line. Their motion
shifts it: `beam_spectra` follows the markers of the beam through the view of each
`LineOfSight` and adds up the photons that reach the lens, each with its own angle to the
atom's velocity.

Here a beamlet of 100 keV atoms with a divergence of 10 mrad passes three lenses that look
at the same place at 50, 60 and 70 degrees to the beam. The first figure shows the shifted
peaks: the smaller the angle, the larger the shift. The second takes the
beam's divergence back out of the width of each peak, without and with the lens' own share:
the lens sees each atom from a range of angles, which widens the peak as the divergence does.
The cross section is a placeholder; it sets the height of the peaks only.
"""

import numpy as np
import plasma_plots as pp
import xarray as xr
from scipy import constants

from beamtracer.beamline import Markers, gaussian_beam
from beamtracer.spectroscopy import (
    BALMER_ALPHA,
    LineOfSight,
    beam_spectra,
    peak_moments,
)

#: The mass of a hydrogen atom [kg], its energy [J] and the beam's divergence [rad].
MASS, ENERGY = constants.m_p + constants.m_e, 100e3 * constants.e
SPEED, DIVERGENCE = np.sqrt(2.0 * ENERGY / MASS), 10e-3
#: The place the lenses look at [m], their distance from it and their radius [m].
PLACE, DISTANCE, RADIUS = 1.0, 2.0, 0.02
ANGLES = np.radians([50.0, 60.0, 70.0])
#: The instrument's full width at half maximum [m].
INSTRUMENT = 0.1e-9
WAVELENGTHS = np.linspace(645e-9, 657e-9, 601)


def beam() -> Markers:
    """A beamlet of 10 kW."""
    return gaussian_beam(
        20000, power=10e3, speed=SPEED, width=3e-3, divergence=DIVERGENCE
    )


def sights(radius: float) -> list[LineOfSight]:
    """The three lenses, in the plane of x and y."""
    lenses = []
    for angle in ANGLES:
        to_lens = np.array([np.cos(angle), np.sin(angle), 0.0])
        lens = np.array([PLACE, 0.0, 0.0]) + DISTANCE * to_lens
        name = f"{np.degrees(angle):.0f} degrees"
        lenses.append(LineOfSight(tuple(lens), tuple(-to_lens), radius, name=name))
    return lenses


def spectra(markers: Markers, radius: float, width: float) -> xr.Dataset:
    """The spectra with lenses of ``radius`` and an instrument of ``width``."""
    return beam_spectra(
        markers,
        sights(radius),
        mass=MASS,
        density=1e18,
        cross_section=1e-21,  # a placeholder
        wavelengths=WAVELENGTHS,
        width=width,
    )


def divergence_of(result: xr.Dataset, view: float = 0.0) -> np.ndarray:
    """The rms angle [rad] that the width of each peak stands for.

    ``view`` [rad] is the rms spread of the angles from which the lens sees the beam,
    subtracted in quadrature.
    """
    beta = SPEED / constants.c
    per_radian = BALMER_ALPHA["H"] * beta * np.sin(ANGLES) / np.sqrt(1.0 - beta**2)
    angle = peak_moments(result).width.values / per_radian
    return np.sqrt(angle**2 - view**2)


def main() -> None:
    """Make the spectra, and take the divergence back out of them."""
    markers = beam()
    result = spectra(markers, RADIUS, INSTRUMENT)
    # the spread of the angles along y: points of the lens and places in its view,
    # each uniform over a disc of the lens' radius (rms RADIUS / 2 along one axis)
    view = np.sqrt(2.0) * 0.5 * RADIUS / DISTANCE
    raw, corrected = divergence_of(result), divergence_of(result, view)
    for name, count, one, two in zip(
        result.sight.values, result.detected.values, raw, corrected, strict=True
    ):
        print(f"{name}: {count:.2e} photons/s, divergence {one * 1e3:.2f} mrad, "
              f"without the lens' share {two * 1e3:.2f} mrad")  # fmt: skip

    with pp.figure(figsize=(8, 3.6), title="Shifted peaks") as fig:
        ax = fig[0]
        for name in result.sight.values:
            ax.plot(
                result.wavelength * 1e9,
                result.spectrum.sel(sight=name) * 1e-9,
                label=name,
            )
        ax.axvline(BALMER_ALPHA["H"] * 1e9, color="k", lw=1, ls="--", label="at rest")
        ax.set_xlabel("wavelength [nm]")
        ax.set_ylabel("photons per s and nm")
        ax.legend()

    with pp.figure(figsize=(8, 3.6), title="Divergence from the peaks") as fig:
        ax = fig[0]
        degrees = np.degrees(ANGLES)
        ax.plot(degrees, raw * 1e3, "o", label="width of the peak")
        ax.plot(degrees, corrected * 1e3, "s", label="without the lens' share")
        ax.axhline(DIVERGENCE * 1e3, color="k", lw=1, label="the beam's")
        ax.set_xlabel("angle to the beam [degrees]")
        ax.set_ylabel("rms angle [mrad]")
        ax.legend()


if __name__ == "__main__":
    main()
