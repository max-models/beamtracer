"""The apertures of a whole grid: the local state of each, and the beamlet it emits.

A grid of hundreds of apertures is not traced aperture by aperture. The plasma in front of
the grid changes over many aperture pitches, so each aperture sees a locally even source:
a few numbers (the extracted current density, the electron ratio, a voltage), its *state*.
`SourceMap` gives every aperture of an `beamtracer.beamline.ApertureGrid` its state from
fields over the grid; the beamlet an aperture emits is then a function of its state alone,
the same for every aperture, which `BeamletLibrary` tabulates: beamlets traced once on a
grid of states (with `beamtracer.BeamOptics`, as markers at the exit of the accelerator)
and interpolated between them.

The fields are functions of ``(y, z)`` (m) or labelled arrays over ``y`` and ``z``
(`xarray.DataArray`, interpolated linearly), or constants. `linear_profile`,
`parabolic_profile` and `gaussian_humps` make the profiles of studies.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import to_unit

from beamtracer.beamline import ApertureGrid, Markers
from beamtracer.optimization.pool import default_context

__all__ = [
    "BeamletLibrary",
    "Profile",
    "SourceMap",
    "beamlet_moments",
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


#: The phase-space coordinates a library interpolates: transverse positions (m) and slopes.
PHASE = ("y", "y_slope", "z", "z_slope")


def _phase(markers: Markers) -> np.ndarray:
    """``(4, N)`` the markers' ``(y, y', z, z')``."""
    p, v = markers.position, markers.velocity
    return np.vstack([p[1], v[1] / v[0], p[2], v[2] / v[0]])


def beamlet_moments(markers: Markers) -> dict[str, Any]:
    """The power-weighted moments of a beamlet a library interpolates.

    ``power`` (W), ``fractions`` of the power per charge state, ``x`` the mean position
    along the beam (m), ``speed`` the mean speed (m/s), ``mean`` ``(4,)`` and
    ``covariance`` ``(4, 4)`` of ``(y, y', z, z')`` (`PHASE`).
    """
    weight = markers.power
    total = float(weight.sum())
    if len(markers) == 0 or total <= 0.0:
        raise ValueError("a beamlet needs markers that carry power")
    u = _phase(markers)
    mean = np.average(u, axis=1, weights=weight)
    d = u - mean[:, None]
    return {
        "power": total,
        "fractions": np.bincount(
            markers.state, weights=weight, minlength=len(markers.states)
        )
        / total,
        "x": float(np.average(markers.position[0], weights=weight)),
        "speed": float(
            np.average(np.linalg.norm(markers.velocity, axis=0), weights=weight)
        ),
        "mean": mean,
        "covariance": (d * weight) @ d.T / total,
    }


def _grid_points(
    axes: Mapping[str, Sequence[float] | np.ndarray],
) -> list[dict[str, float]]:
    """The states of a tensor grid's points, in C order (the last axis fastest)."""
    names = list(axes)
    return [
        dict(zip(names, map(float, values), strict=True))
        for values in itertools.product(*axes.values())
    ]


def _sqrt_psd(matrix: np.ndarray, inverse: bool = False) -> np.ndarray:
    """The symmetric square root of a positive semi-definite matrix, or its pseudo-inverse."""
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    values = np.clip(values, 0.0, None)
    keep = values > 1e-12 * max(values.max(), 0.0)
    root = np.zeros_like(values)
    if inverse:
        root[keep] = 1.0 / np.sqrt(values[keep])
    else:
        root[keep] = np.sqrt(values[keep])
    return (vectors * root) @ vectors.T


def _mapped(markers: Markers, target: Mapping[str, Any]) -> Markers:
    """``markers`` mapped linearly onto the moments ``target`` (`beamlet_moments`).

    The power of each state is scaled to the target's fractions (a state the markers do
    not have cannot be made), the total to its power; then ``(y, y', z, z')`` is mapped by
    ``u' = m_1 + C_1^{1/2} C_0^{-1/2} (u - m_0)`` (the covariance becomes ``C_1``), every
    speed is scaled by the ratio of the mean speeds and every position shifted along ``x``.
    """
    own = beamlet_moments(markers)
    fractions = np.asarray(target["fractions"], dtype=float)
    ratio = np.divide(
        fractions,
        own["fractions"],
        out=np.zeros_like(fractions),
        where=own["fractions"] > 0.0,
    )
    power = markers.power * ratio[markers.state]
    power *= target["power"] / power.sum()
    scaled = Markers(
        markers.position, markers.velocity, power, markers.state, markers.states
    )
    own = beamlet_moments(scaled)
    u = _phase(scaled)
    transform = _sqrt_psd(np.asarray(target["covariance"])) @ _sqrt_psd(
        own["covariance"], inverse=True
    )
    u = np.asarray(target["mean"])[:, None] + transform @ (u - own["mean"][:, None])
    speed = np.linalg.norm(scaled.velocity, axis=0) * (target["speed"] / own["speed"])
    vx = speed / np.sqrt(1.0 + u[1] ** 2 + u[3] ** 2)
    position = np.vstack([scaled.position[0] + (target["x"] - own["x"]), u[0], u[2]])
    velocity = np.vstack([vx, u[1] * vx, u[3] * vx])
    return Markers(position, velocity, power, scaled.state, scaled.states)


@method(
    equations={
        "weights": r"w_{\mathbf k} = \prod_a \left( (1 - t_a) [k_a = i_a] + t_a [k_a = i_a + 1] \right), \qquad t_a = \frac{s_a - s_{a, i_a}}{s_{a, i_a + 1} - s_{a, i_a}}",
        "moments": r"P = \sum_{\mathbf k} w_{\mathbf k} P_{\mathbf k}, \quad \mathbf m = \sum_{\mathbf k} w_{\mathbf k} \mathbf m_{\mathbf k}, \quad C = \sum_{\mathbf k} w_{\mathbf k} C_{\mathbf k} \quad (\text{also the state fractions, } \bar x, \bar v)",
        "electrode_power": r"P_e = \sum_{\mathbf k} w_{\mathbf k} P_{e, \mathbf k} \quad (\text{the electrons' power on electrode } e)",
        "map": r"\mathbf u' = \mathbf m + C^{1/2} C_0^{-1/2} (\mathbf u - \mathbf m_0), \qquad \mathbf u = (y, y', z, z')",
    },
    assumptions=(
        r"the beamlets tabulated on a tensor grid of states; between them the moments interpolated multilinearly in the cell of the state, outside the grid an error",
        r"`mapped`: the nearest point's markers mapped linearly onto the interpolated moments, so the core follows the table smoothly and the halo keeps the nearest point's shape; $C$ the covariance about each point's own mean, $C^{1/2}$ the symmetric root",
        r"`mixture`: the markers of the cell's corners with their powers times $w_{\mathbf k}$, exact at the points and two beams, not one in between, elsewhere",
    ),
)
class BeamletLibrary:
    """Beamlets tabulated over the local state of an aperture, and interpolated.

    Attributes:
        axes: The values of each state variable, increasing, e.g.
            ``{"current_density": [...], "electron_ratio": [...]}``.
        beamlets: The beamlet at every point of the grid of ``axes``, in C order (the
            last axis fastest), as `Markers` at the exit plane.
        electrodes: The names of the electrodes whose electron power is tabulated.
        electrode_powers: ``(points, electrodes)`` the power (W) the electrons of one
            aperture put on each of them, at every point.

    `build` traces the beamlets, `beamlet` gives the beamlet of any state inside the grid,
    `moments` its moments, `electrode_power` the electrons' power on the electrodes, and
    `to_dataset` / `from_dataset` store the library.
    """

    def __init__(
        self,
        axes: Mapping[str, Sequence[float] | np.ndarray],
        beamlets: Sequence[Markers],
        electrode_powers: Sequence[Mapping[str, float]] | None = None,
    ) -> None:
        """Check the axes and that there is a beamlet for every point.

        ``electrode_powers`` are the electrons' powers of every point, ``{electrode: W}``
        (`beamtracer.BeamOptics.electron_powers`); without them the library has no
        electrodes.
        """
        self.axes = {
            name: np.asarray(values, dtype=float) for name, values in axes.items()
        }
        if not self.axes:
            raise ValueError("a beamlet library needs at least one state variable")
        for name, values in self.axes.items():
            if values.ndim != 1 or values.size < 1 or np.any(np.diff(values) <= 0.0):
                raise ValueError(f"the axis {name!r} needs increasing values")
        self.shape = tuple(values.size for values in self.axes.values())
        self.beamlets = list(beamlets)
        if len(self.beamlets) != int(np.prod(self.shape)):
            raise ValueError(
                f"{len(self.beamlets)} beamlets for {int(np.prod(self.shape))} points"
            )
        if len({b.states for b in self.beamlets}) != 1:
            raise ValueError("the beamlets of a library need the same states")
        self._moments = [beamlet_moments(b) for b in self.beamlets]
        powers = (
            [{}] * len(self.beamlets) if electrode_powers is None else electrode_powers
        )
        if len(powers) != len(self.beamlets):
            raise ValueError(
                f"electrode powers of {len(powers)} points for {len(self.beamlets)} beamlets"
            )
        self.electrodes = tuple(powers[0])
        if any(set(p) != set(self.electrodes) for p in powers):
            raise ValueError(
                "the points of a library need the powers of the same electrodes"
            )
        self.electrode_powers = np.array(
            [[float(p[name]) for name in self.electrodes] for p in powers]
        ).reshape(len(powers), len(self.electrodes))
        if not np.all(
            np.isfinite(self.electrode_powers) & (self.electrode_powers >= 0.0)
        ):
            raise ValueError("the electrode powers need to be finite and >= 0")

    @property
    def names(self) -> tuple[str, ...]:
        """The state variables, in the order of the axes."""
        return tuple(self.axes)

    def points(self) -> list[dict[str, float]]:
        """The states of the grid's points, in the order of ``beamlets``."""
        return _grid_points(self.axes)

    @classmethod
    def build(
        cls,
        axes: Mapping[str, Sequence[float] | np.ndarray],
        beamlet: Callable[
            [dict[str, float]], Markers | tuple[Markers, dict[str, float]]
        ],
        workers: int = 1,
    ) -> BeamletLibrary:
        """Trace the beamlet of every point of the grid of ``axes``.

        ``beamlet`` gives the markers of a state (a mapping from every axis name to its
        value), e.g. a `beamtracer.BeamOptics` run reduced with
        `beamtracer.beamline.beamlet_markers`; or the markers and the electrons' power on
        the electrodes, ``{electrode: W}`` (`beamtracer.BeamOptics.electron_powers`), which
        the library then tabulates too. With ``workers > 1`` the points are traced in
        that many processes: ``beamlet`` must then be an importable module-level function.
        """
        points = _grid_points(axes)
        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=default_context()) as pool:
                results = list(pool.map(beamlet, points))
        else:
            results = [beamlet(point) for point in points]
        pairs = [r if isinstance(r, tuple) else (r, {}) for r in results]
        return cls(axes, [markers for markers, _ in pairs], [p for _, p in pairs])

    def _cell(self, state: Mapping[str, float]) -> list[tuple[int, float]]:
        """The flat indices of the corners of the state's cell and their weights."""
        missing = set(self.names) - set(state)
        if missing:
            raise KeyError(f"the state needs {sorted(missing)}")
        per_axis = []
        for name, values in self.axes.items():
            s = float(state[name])
            slack = 1e-12 * max(abs(values[0]), abs(values[-1]), 1e-300)
            if not values[0] - slack <= s <= values[-1] + slack:
                raise ValueError(
                    f"{name} = {s} is outside the library ({values[0]} to {values[-1]})"
                )
            if values.size == 1:
                per_axis.append([(0, 1.0)])
                continue
            i = int(
                np.clip(
                    np.searchsorted(values, s, side="right") - 1, 0, values.size - 2
                )
            )
            t = float(np.clip((s - values[i]) / (values[i + 1] - values[i]), 0.0, 1.0))
            per_axis.append([(i, 1.0 - t), (i + 1, t)])
        corners = []
        for combo in itertools.product(*per_axis):
            weight = float(np.prod([w for _, w in combo]))
            if weight > 0.0:
                index = int(np.ravel_multi_index([k for k, _ in combo], self.shape))
                corners.append((index, weight))
        return corners

    def moments(self, state: Mapping[str, float]) -> dict[str, Any]:
        """The interpolated moments of the beamlet of ``state`` (`beamlet_moments`)."""
        corners = self._cell(state)
        moments = {}
        for key in ("power", "fractions", "x", "speed", "mean", "covariance"):
            moments[key] = sum(w * self._moments[k][key] for k, w in corners)
        return moments

    def electrode_power(self, state: Mapping[str, float]) -> dict[str, float]:
        """The electrons' power (W) on each electrode for one aperture in ``state``.

        Interpolated as the `moments`; empty for a library without electrodes.
        """
        corners = self._cell(state)
        power = np.sum([w * self.electrode_powers[k] for k, w in corners], axis=0)
        return {name: float(p) for name, p in zip(self.electrodes, power, strict=True)}

    def beamlet(self, state: Mapping[str, float], method: str = "mapped") -> Markers:
        """The beamlet of ``state``: at a point of the grid its own markers.

        Between the points, ``"mapped"`` maps the nearest point's markers onto the
        interpolated moments; ``"mixture"`` joins the corners' markers, each with its
        power times its weight.
        """
        corners = self._cell(state)
        if len(corners) == 1:
            return self.beamlets[corners[0][0]]
        if method == "mixture":
            return Markers.concatenate(
                [
                    Markers(
                        self.beamlets[k].position,
                        self.beamlets[k].velocity,
                        w * self.beamlets[k].power,
                        self.beamlets[k].state,
                        self.beamlets[k].states,
                    )
                    for k, w in corners
                ]
            )
        if method != "mapped":
            raise ValueError(f"method must be 'mapped' or 'mixture', got {method!r}")
        nearest = max(corners, key=lambda corner: corner[1])[0]
        return _mapped(self.beamlets[nearest], self.moments(state))

    def to_dataset(self) -> xr.Dataset:
        """The library as one dataset: the markers of every point, padded to the longest."""
        count = np.array([len(b) for b in self.beamlets], dtype=np.int32)
        size = int(count.max())
        points = len(self.beamlets)
        position = np.zeros((points, 3, size))
        velocity = np.zeros((points, 3, size))
        power = np.zeros((points, size))
        state = np.zeros((points, size), dtype=np.int32)
        for k, b in enumerate(self.beamlets):
            n = len(b)
            position[k, :, :n], velocity[k, :, :n] = b.position, b.velocity
            power[k, :n], state[k, :n] = b.power, b.state
        index = np.array(list(itertools.product(*(range(n) for n in self.shape))))
        coords: dict[str, Any] = {
            f"axis_{name}": (f"axis_{name}", values)
            for name, values in self.axes.items()
        }
        data = {
            "position": (("point", "component", "marker"), position, {"units": "m"}),
            "velocity": (("point", "component", "marker"), velocity, {"units": "m/s"}),
            "power": (("point", "marker"), power, {"units": "W"}),
            "state": (("point", "marker"), state),
            "count": ("point", count),
        }
        if self.electrodes:  # netCDF 3 reads no dimension of length 0 back
            coords["electrode"] = np.array(self.electrodes, dtype=str)
            data["electrode_power"] = (
                ("point", "electrode"),
                self.electrode_powers,
                {"units": "W"},
            )
        for a, name in enumerate(self.names):
            data[f"index_{name}"] = ("point", index[:, a].astype(np.int32))
        return xr.Dataset(
            data,
            coords={
                **coords,
                "component": ["x", "y", "z"],
            },
            attrs={
                "names": ",".join(self.names),
                "states": ",".join(self.beamlets[0].states),
                "electrodes": ",".join(self.electrodes),
            },
        )

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset) -> BeamletLibrary:
        """The library `to_dataset` stored."""
        names_of_electrodes = dataset.attrs.get("electrodes")
        if names_of_electrodes is None or (
            names_of_electrodes and "electrode_power" not in dataset
        ):
            raise KeyError(
                "the dataset has no 'electrode_power', the electrons' power on the "
                "electrodes: it was stored by an older version, build the library again"
            )
        powers = None
        if names_of_electrodes:
            electrodes = [str(name) for name in dataset["electrode"].values]
            table = dataset["electrode_power"].transpose("point", "electrode").values
            powers = [dict(zip(electrodes, row, strict=True)) for row in table]
        names = str(dataset.attrs["names"]).split(",")
        states = tuple(str(dataset.attrs["states"]).split(","))
        axes = {name: dataset[f"axis_{name}"].values for name in names}
        beamlets = []
        for k in range(dataset.sizes["point"]):
            n = int(dataset["count"].values[k])
            beamlets.append(
                Markers(
                    dataset["position"].values[k, :, :n],
                    dataset["velocity"].values[k, :, :n],
                    dataset["power"].values[k, :n],
                    dataset["state"].values[k, :n],
                    states,
                )
            )
        return cls(axes, beamlets, powers)
