"""The apertures of a whole grid: the local state of each, and the beamlet it emits.

A grid of hundreds of apertures is not traced aperture by aperture. The plasma in front of
the grid changes over many aperture pitches, so each aperture sees a locally even source:
a few numbers (the extracted current density, the electron ratio, a voltage), its *state*.
`SourceMap` gives every aperture of an `beamtracer.beamline.ApertureGrid` its state from
fields over the grid; the beamlet an aperture emits is then a function of its state alone,
the same for every aperture, which a library of traced beamlets tabulates.

The fields are functions of ``(y, z)`` (m) or labelled arrays over ``y`` and ``z``
(`xarray.DataArray`, interpolated linearly), or constants. `linear_profile`,
`parabolic_profile` and `gaussian_humps` make the profiles of studies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr
from methodcard import method
from plasmacoll.units import to_unit

from beamtracer.beamline import ApertureGrid

__all__ = [
    "Profile",
    "SourceMap",
    "gaussian_humps",
    "linear_profile",
    "parabolic_profile",
]

#: A field over the grid: a function of ``(y, z)`` (m), a labelled array over ``y`` and
#: ``z``, or a constant.
Profile = Callable[[np.ndarray, np.ndarray], np.ndarray] | xr.DataArray | float


def linear_profile(
    mean: float,
    slope: Sequence[float] = (0.0, 0.0),
    centre: Sequence[float] = (0.0, 0.0),
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``mean + slope_y (y - c_y) + slope_z (z - c_z)``: a source tilted across the grid.

    ``slope`` is per metre in ``y`` and ``z``; a top-to-bottom tilt is a slope in ``z``.
    """
    sy, sz = (float(s) for s in slope)
    cy, cz = (float(c) for c in to_unit(centre, "m", "centre"))

    def profile(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return mean + sy * (np.asarray(y) - cy) + sz * (np.asarray(z) - cz)

    return profile


def parabolic_profile(
    peak: float,
    half_widths: Sequence[float],
    drop: float,
    centre: Sequence[float] = (0.0, 0.0),
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``peak (1 - drop ((y - c_y)^2 / a^2 + (z - c_z)^2 / b^2))``: a source peaked at ``centre``.

    ``half_widths`` ``(a, b)`` (m): at ``y = c_y + a`` the value has fallen by the fraction
    ``drop`` of the peak.
    """
    a, b = (float(w) for w in to_unit(half_widths, "m", "half_widths"))
    cy, cz = (float(c) for c in to_unit(centre, "m", "centre"))

    def profile(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        u = (np.asarray(y) - cy) / a
        v = (np.asarray(z) - cz) / b
        return peak * (1.0 - drop * (u**2 + v**2))

    return profile


def gaussian_humps(
    base: float,
    centres: Sequence[Sequence[float]],
    amplitudes: Sequence[float],
    widths: Sequence[float],
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``base + sum_k A_k exp(-|r - c_k|^2 / (2 w_k^2))``: one hump in front of each driver.

    ``centres`` ``(K, 2)`` the humps' ``(y, z)`` (m), ``amplitudes`` ``(K,)`` in the
    field's unit, ``widths`` ``(K,)`` their standard deviations (m).
    """
    c = np.asarray(to_unit(centres, "m", "centres"), dtype=float).reshape(-1, 2)
    a = np.broadcast_to(np.asarray(amplitudes, dtype=float), (c.shape[0],))
    w = np.broadcast_to(
        np.asarray(to_unit(widths, "m", "widths"), dtype=float), (c.shape[0],)
    )

    def profile(y: np.ndarray, z: np.ndarray) -> np.ndarray:
        y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
        total = np.full(np.broadcast_shapes(y.shape, z.shape), float(base))
        for (cy, cz), amplitude, width in zip(c, a, w, strict=True):
            total = total + amplitude * np.exp(
                -((y - cy) ** 2 + (z - cz) ** 2) / (2.0 * width**2)
            )
        return total

    return profile


def _evaluate(profile: Profile, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The profile at the points ``(y, z)``."""
    if isinstance(profile, xr.DataArray):
        missing = {"y", "z"} - set(profile.dims)
        if missing:
            raise ValueError(
                f"a gridded profile needs the dims y and z, missing {missing}"
            )
        at = profile.interp(
            y=xr.DataArray(y.ravel(), dims="point"),
            z=xr.DataArray(z.ravel(), dims="point"),
        )
        values = np.asarray(at.values, dtype=float).reshape(y.shape)
        if np.isnan(values).any():
            raise ValueError("an aperture lies outside the gridded profile")
        return values
    if callable(profile):
        return np.broadcast_to(np.asarray(profile(y, z), dtype=float), y.shape).copy()
    return np.full(y.shape, float(profile))


@dataclass
@method(
    equations={
        "state": r"s_i = \frac{1}{p_y p_z} \int_{\mathrm{cell}\ i} f(y, z)\, \mathrm dy\, \mathrm dz \approx \frac{1}{n^2} \sum_{k, l = 1}^{n} f\!\left(c_{y,i} + \left(\tfrac{k - 1/2}{n} - \tfrac12\right) p_y,\ c_{z,i} + \left(\tfrac{l - 1/2}{n} - \tfrac12\right) p_z\right)",
        "current": r"I_i = j_i A",
    },
    assumptions=(
        r"the state of an aperture is its field averaged over its cell of $p_y \times p_z$ by the midpoint rule on $n \times n$ points (exact for a field linear in $y$ and $z$), or the value at its centre with no cell",
        r"a gridded field is interpolated linearly and must cover every point asked for",
    ),
)
class SourceMap:
    """The local state of every aperture of a grid, from fields over the grid.

    Attributes:
        fields: The named fields of the state, e.g. ``{"current_density": ...,
            "electron_ratio": ...}``: each a function of ``(y, z)`` (m), an
            `xarray.DataArray` over ``y`` and ``z``, or a constant.
        cell: ``(p_y, p_z)`` (m), the cell each aperture averages its fields over (the
            pitch of the grid), or ``None`` for the value at the aperture's centre.
        samples: The midpoint rule's points per side of a cell.

    `states` gives the fields' values aperture by aperture, `current` the current of
    each aperture from a current density, and `to_dataset` both as a dataset over the
    apertures.
    """

    fields: Mapping[str, Profile]
    cell: Sequence[float] | None = None
    samples: int = 4
    _cell: tuple[float, float] | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        """Convert the cell and check the settings."""
        self.fields = dict(self.fields)
        if not self.fields:
            raise ValueError("a source map needs at least one field")
        if self.cell is not None:
            cy, cz = (float(c) for c in to_unit(self.cell, "m", "cell"))
            if cy <= 0.0 or cz <= 0.0:
                raise ValueError("the cell needs positive sides")
            self._cell = (cy, cz)
        if int(self.samples) != self.samples or self.samples < 1:
            raise ValueError(f"samples must be a positive integer, got {self.samples}")
        self.samples = int(self.samples)

    def _points(self, grid: ApertureGrid) -> tuple[np.ndarray, np.ndarray]:
        """The sample points ``(M, n^2)`` of every aperture's cell, or its centre."""
        y, z = grid.centres
        if self._cell is None:
            return y[:, None], z[:, None]
        n = self.samples
        offset = (np.arange(n) + 0.5) / n - 0.5
        dy, dz = np.meshgrid(offset * self._cell[0], offset * self._cell[1])
        return y[:, None] + dy.ravel(), z[:, None] + dz.ravel()

    def states(self, grid: ApertureGrid) -> dict[str, np.ndarray]:
        """``{name: (M,)}``: every field at every aperture of ``grid``, in its order."""
        y, z = self._points(grid)
        return {
            name: _evaluate(profile, y, z).mean(axis=1)
            for name, profile in self.fields.items()
        }

    def state(self, grid: ApertureGrid, index: int) -> dict[str, float]:
        """The state of aperture ``index`` of ``grid``, as a library takes it."""
        return {
            name: float(values[index]) for name, values in self.states(grid).items()
        }

    def current(
        self, grid: ApertureGrid, area: Any, density: str = "current_density"
    ) -> np.ndarray:
        """``(M,)`` the current of every aperture: its ``density`` (A/m^2) times ``area`` (m^2)."""
        if density not in self.fields:
            raise KeyError(f"the source map has no field {density!r}")
        area = float(to_unit(area, "m^2", "area"))
        return self.states(grid)[density] * area

    def to_dataset(self, grid: ApertureGrid) -> xr.Dataset:
        """The states of the apertures of ``grid`` over the dim ``aperture``, with ``y`` and ``z``."""
        y, z = grid.centres
        return xr.Dataset(
            {name: ("aperture", values) for name, values in self.states(grid).items()},
            coords={
                "aperture": np.arange(len(grid)),
                "y": ("aperture", y, {"units": "m"}),
                "z": ("aperture", z, {"units": "m"}),
            },
        )
