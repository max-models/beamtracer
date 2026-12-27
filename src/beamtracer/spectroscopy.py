"""Doppler spectra of a beam: a synthetic beam emission spectroscopy (BES) diagnostic.

Beam emission spectroscopy looks at the light of the beam's own atoms: collisions with the
residual gas excite them, and they radiate a line (the Balmer alpha line of hydrogen) at a
wavelength shifted by their motion. The shift tells the angle between the beam and the line
of sight and the beam's energy, the width of the shifted peak its divergence.

`beam_spectra` makes the spectra a spectrometer would record from the `Markers` of a beam:

- each marker is a stream of particles on a straight line. Inside the view of a
  `LineOfSight` it emits photons along its path, at a rate given by the local gas density
  and the excitation cross section. Nothing is sampled: every step of the path carries
  its photon rate as a weight;
- the emission is isotropic in the atom's own frame. In the laboratory the photon has the
  relativistic Doppler shift of its direction, and the photons are beamed forward;
- the light is collected by a lens. The path to every point of the lens has its own angle to
  the velocity, so the finite lens broadens the peak: the lens is sampled;
- the spectrometer spreads every wavelength over a Gaussian, the instrument function.

`line_spectrum` does the same for any sources given as plain arrays (points, velocities and
photon rates), e.g. the marker steps of a particle code. The spectra come as an `xarray.Dataset`
over the wavelength, the line of sight and, if asked for, the beamlet.

Positions and wavelengths are in m; all physical arguments take astropy Quantities or strings
too (``"656.28 nm"``, ``"1e18 m-3"``), converted with `plasma_params.units`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr
from methodcard import method
from numpy.typing import ArrayLike
from plasma_params.units import convert_units, to_array, to_unit, unit_metadata
from scipy import constants
from scipy.special import erf

from beamtracer.beamline import Markers
from beamtracer.solver.charge_changing import AxialProfile, Density

__all__ = [
    "BALMER_ALPHA",
    "LineOfSight",
    "beam_spectra",
    "doppler_wavelength",
    "line_spectrum",
    "peak_moments",
]

#: The wavelength of the Balmer alpha line in air [m].
BALMER_ALPHA = {"H": 656.279e-9, "D": 656.101e-9}

#: The most (source, lens point) pairs handled at once.
_BLOCK = 2_000_000

#: Paths at a smaller angle [rad] to a line of sight are parallel to it: round-off tilts them.
_PARALLEL = 1e-12

#: The full width at half maximum of a Gaussian over its standard deviation.
_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))

#: An excitation cross section [m^2]: a number, or a function of the energies [eV].
CrossSection = float | Callable[[np.ndarray], Any]


@dataclass(frozen=True)
class LineOfSight:
    """A lens and the cone of space it looks at.

    The view is the cone around the axis from the lens' centre along ``direction``: at
    the distance ``a`` its radius is ``radius + a tan(acceptance)``. Without acceptance it
    is a cylinder of the lens' radius (a collimated view).

    Attributes:
        lens: The centre ``(x, y, z)`` of the lens [m].
        direction: Where it looks, from the lens to the beam (any length).
        radius: The radius of the lens [m].
        acceptance: The half-angle of the cone [rad].
        name: The label in the spectra.

    The lens, its radius and the acceptance take Quantities or strings too.
    """

    lens: tuple[float, float, float] = field(metadata=unit_metadata("m"))
    direction: tuple[float, float, float]
    radius: float = field(metadata=unit_metadata("m"))
    acceptance: float = field(default=0.0, metadata=unit_metadata("rad"))
    name: str = ""

    def __post_init__(self) -> None:
        """Convert the units and check the values."""
        convert_units(self)
        lens = np.asarray(self.lens, dtype=float)
        direction = np.asarray(self.direction, dtype=float)
        if lens.shape != (3,) or direction.shape != (3,):
            raise ValueError("lens and direction are (x, y, z)")
        if not np.all(np.isfinite(lens)) or not np.all(np.isfinite(direction)):
            raise ValueError("lens and direction must be finite")
        length = float(np.linalg.norm(direction))
        if length == 0.0:
            raise ValueError("the direction of a line of sight cannot be zero")
        if not (np.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError(f"the lens needs a radius > 0, got {self.radius}")
        if not 0.0 <= self.acceptance < 0.5 * np.pi:
            raise ValueError(f"acceptance must be in [0, pi/2), got {self.acceptance}")
        object.__setattr__(self, "lens", tuple(lens.tolist()))
        object.__setattr__(self, "direction", tuple((direction / length).tolist()))

    def _split(
        self, vectors: np.ndarray, origin: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> tuple[np.ndarray, np.ndarray]:
        """The part along the axis ``(N,)`` and the rest ``(3, N)`` of vectors from ``origin``."""
        axis = np.array(self.direction)
        q = vectors - np.array(origin)[:, None]
        along = axis @ q
        return along, q - np.outer(axis, along)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Whether each of the points ``(3, N)`` is in view (in front of the lens)."""
        along, across = self._split(np.asarray(points, dtype=float), self.lens)
        width = self.radius + along * np.tan(self.acceptance)
        return (along > 0.0) & (np.linalg.norm(across, axis=0) <= width)

    def lens_points(self, num: int) -> np.ndarray:
        """``(3, num)`` points of equal area on the lens (a sunflower pattern)."""
        axis = np.array(self.direction)
        # any direction well away from the axis spans the lens' plane with it
        helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
        first = np.cross(axis, helper)
        first /= np.linalg.norm(first)
        second = np.cross(axis, first)
        k = np.arange(num)
        r = self.radius * np.sqrt((k + 0.5) / num)
        angle = k * np.pi * (3.0 - np.sqrt(5.0))
        return (
            np.array(self.lens)[:, None]
            + np.outer(first, r * np.cos(angle))
            + np.outer(second, r * np.sin(angle))
        )

    def path_in_view(
        self, position: np.ndarray, velocity: np.ndarray, length: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The part ``(start, end)`` [m] of each straight path that is in view.

        The paths start at ``position`` ``(3, N)`` along ``velocity`` and end after
        ``length`` ``(N,)``, which may be infinite. A path out of view has
        ``start == end``; one that stays in view for ever has ``end = inf``.
        """
        slope = np.tan(self.acceptance)
        unit = velocity / np.linalg.norm(velocity, axis=0)
        a0, q = self._split(position, self.lens)
        a1, u = self._split(unit)
        u = np.where(np.linalg.norm(u, axis=0) < _PARALLEL, 0.0, u)
        # |q + s u|^2 - (r0 + r1 s)^2 = A s^2 + 2 B s + C, q and u across the axis
        r0, r1 = self.radius + slope * a0, slope * a1
        u2 = np.sum(u**2, axis=0)
        qa = u2 - r1**2
        # a path along the edge of the cone: what is left of the difference is round-off
        qa = np.where(np.abs(qa) < _PARALLEL * (u2 + r1**2), 0.0, qa)
        qb = np.sum(q * u, axis=0) - r0 * r1
        qc = np.sum(q**2, axis=0) - r0**2
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.sqrt(qb**2 - qa * qc)
            # the stable form of the two roots
            big = -(qb + np.copysign(root, qb))
            cuts = np.stack([big / qa, qc / big, -a0 / a1])
        cuts = np.where(np.isfinite(cuts), cuts, 0.0)
        cuts = np.clip(cuts, 0.0, length)
        nodes = np.sort(
            np.vstack([np.zeros_like(length), cuts, length]), axis=0
        )  # (5, N)
        # the view is convex: the pieces whose middle is in view are neighbours
        low, high = nodes[:-1], nodes[1:]
        middle = np.where(np.isfinite(high), 0.5 * (low + high), low + 1.0)
        start = np.full(length.shape, np.inf)
        end = np.zeros(length.shape)
        for lo, hi, s in zip(low, high, middle, strict=True):
            inside = (hi > lo) & self.contains(position + unit * s)
            start = np.where(inside, np.minimum(start, lo), start)
            end = np.where(inside, np.maximum(end, hi), end)
        seen = end > start
        return np.where(seen, start, 0.0), np.where(seen, end, 0.0)


def doppler_wavelength(rest: float, speed: float, angle: float) -> float:
    """The wavelength [m] of a line emitted by an atom of ``speed`` [m/s].

    ``rest`` [m] is the line's wavelength in the atom's frame, ``angle`` [rad] that between
    the velocity and the direction of the photon.
    """
    rest = to_unit(rest, "m", "rest")
    beta = to_unit(speed, "m/s", "speed") / constants.c
    cosine = np.cos(to_unit(angle, "rad", "angle"))
    return rest * (1.0 - beta * cosine) / np.sqrt(1.0 - beta**2)


def _edges(wavelengths: ArrayLike) -> np.ndarray:
    """The checked edges of the wavelength bins [m]."""
    edges = np.asarray(to_array(wavelengths, "m", "wavelengths"), dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("wavelengths are the edges of at least one bin")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("the edges of the wavelength bins must increase")
    return edges


def _instrument(edges: np.ndarray, width: float) -> np.ndarray:
    """The share of the light of each bin (column) recorded in each bin (row)."""
    sigma = width / _FWHM
    centres = 0.5 * (edges[1:] + edges[:-1])
    below = 0.5 * (1.0 + erf((edges[:, None] - centres) / (np.sqrt(2.0) * sigma)))
    return np.diff(below, axis=0)


def _check_width(width: float) -> float:
    width = float(to_unit(width, "m", "width"))
    if not (np.isfinite(width) and width >= 0.0):
        raise ValueError(f"the instrument's width must be >= 0, got {width}")
    return width


def _positive_line(rest: float) -> float:
    rest = float(to_unit(rest, "m", "rest"))
    if not (np.isfinite(rest) and rest > 0.0):
        raise ValueError(f"the rest wavelength must be > 0, got {rest}")
    return rest


@method(
    equations={
        "doppler": r"\lambda = \lambda_0\, \gamma\, (1 - \beta \cos\theta), \qquad \cos\theta = \hat{\mathbf v} \cdot \hat{\mathbf n}",
        "beaming": r"\frac{dN}{d\Omega} = \frac{\dot N}{4\pi}\, \frac{1}{\gamma^2 (1 - \beta \cos\theta)^2}",
        "collected": r"\dot N_\mathrm{lens} = \frac{A}{M} \sum_{m=1}^{M} \frac{dN}{d\Omega}\bigg|_{\mathbf n_m} \frac{a}{d_m^3}, \qquad \mathbf n_m = \frac{\mathbf p_m - \mathbf x}{d_m}",
        "instrument": r"S_i = \sum_j N_j \int_{\mathrm{bin}\,i} \frac{e^{-(\lambda - \lambda_j)^2 / 2 \sigma^2}}{\sqrt{2\pi}\,\sigma}\, d\lambda, \qquad \sigma = \frac{w}{2 \sqrt{2 \ln 2}}",
    },
    assumptions=(
        r"isotropic point sources in the atom's frame, radiating where they are excited: the flight during the lifetime of the level is left out",
        r"$\mathbf p_m$ are $M$ points of equal area $A/M$ on the lens, $a$ the distance of the source from the lens' plane, $d_m$ that from the point; the lens is seen whole from every source in view",
        r"the instrument function has the full width at half maximum $w$ and acts on the light already in the bins, from their centres $\lambda_j$; light outside the range is not spread into it",
    ),
)
def line_spectrum(
    position: np.ndarray,
    velocity: np.ndarray,
    rate: np.ndarray,
    sight: LineOfSight,
    wavelengths: ArrayLike,
    *,
    rest: float = BALMER_ALPHA["H"],
    width: float = 0.0,
    lens_points: int = 100,
) -> tuple[np.ndarray, float]:
    """The photons per second that a lens collects from moving point sources.

    Args:
        position: ``(3, N)`` the sources [m]. Those out of view give nothing.
        velocity: ``(3, N)`` their velocities [m/s].
        rate: ``(N,)`` the photons each emits per second, into all directions.
        sight: The lens and its view.
        wavelengths: The edges of the wavelength bins [m].
        rest: The wavelength of the line in the atom's frame [m].
        width: The full width at half maximum of the instrument function [m].
        lens_points: The points sampled on the lens.

    Returns:
        ``(bins,)`` the photons per second recorded in each bin, and those collected at
        any wavelength.
    """
    edges = _edges(wavelengths)
    rest, width = _positive_line(rest), _check_width(width)
    if lens_points < 1:
        raise ValueError("the lens needs at least one point")
    position = np.asarray(to_array(position, "m", "position"), dtype=float)
    velocity = np.asarray(to_array(velocity, "m/s", "velocity"), dtype=float)
    position, velocity = position.reshape(3, -1), velocity.reshape(3, -1)
    rate = np.asarray(to_array(rate, "1/s", "rate"), dtype=float).ravel()
    if not position.shape[1] == velocity.shape[1] == rate.size:
        raise ValueError("position, velocity and rate need one entry per source")
    if not all(np.all(np.isfinite(a)) for a in (position, velocity, rate)):
        raise ValueError("the sources must be finite")
    if np.any(rate < 0.0):
        raise ValueError("a source cannot emit a negative rate")
    beta = velocity / constants.c
    if np.any(np.sum(beta**2, axis=0) >= 1.0):
        raise ValueError("a source must be slower than light")
    seen = sight.contains(position) & (rate > 0.0)
    position, beta, rate = position[:, seen], beta[:, seen], rate[seen]
    axis, points = np.array(sight.direction), sight.lens_points(lens_points)
    area = np.pi * sight.radius**2 / lens_points
    recorded, collected = np.zeros(edges.size - 1), 0.0
    block = max(1, _BLOCK // lens_points)
    for first in range(0, rate.size, block):
        part = slice(first, first + block)
        x, b = position[:, part], beta[:, part]
        ray = points[:, None, :] - x[:, :, None]  # (3, sources, lens points)
        distance = np.sqrt(np.sum(ray**2, axis=0))
        # gamma (1 - beta cos theta), the ratio of the wavelengths
        shift = 1.0 - np.einsum("is,ism->sm", b, ray) / distance
        shift /= np.sqrt(1.0 - np.sum(b**2, axis=0))[:, None]
        before = axis @ (x - np.array(sight.lens)[:, None])
        photons = (rate[part] * before)[:, None] * area / distance**3
        photons /= 4.0 * np.pi * shift**2
        recorded += np.histogram(rest * shift, bins=edges, weights=photons)[0]
        collected += float(photons.sum())
    if width > 0.0:
        recorded = _instrument(edges, width) @ recorded
    return recorded, collected


def _cross_sections(
    given: CrossSection | Mapping[str, CrossSection], states: Sequence[str]
) -> dict[str, CrossSection]:
    """The cross section of every state that emits."""
    if not isinstance(given, Mapping):
        given = {"0": given}
    unknown = set(given) - set(states)
    if unknown:
        raise ValueError(f"unknown state(s) {sorted(unknown)}: the beam has {states}")
    checked: dict[str, CrossSection] = {}
    for s, value in given.items():
        if callable(value):
            checked[s] = value
            continue
        number = float(to_unit(value, "m2", f"cross_section[{s!r}]"))
        if not (np.isfinite(number) and number >= 0.0):
            raise ValueError(f"the cross section of state {s!r} must be >= 0")
        checked[s] = number
    return checked


@method(
    equations={
        "rate": r"\frac{d\dot N_\gamma}{ds} = \frac{P_k}{\tfrac12 m v_k^2}\; n(x)\, \sigma_\mathrm{ex}(E_k)",
        "view": r"|\mathbf q|^2 - a^2 \le (R + a \tan\alpha)^2, \quad a = \mathbf q \cdot \hat{\mathbf d} > 0, \qquad \mathbf q = \mathbf x - \mathbf x_\mathrm{lens}",
        "steps": r"\dot N_\gamma = \sum_{i=1}^{n} \Delta s\, \frac{d\dot N_\gamma}{ds}\bigg|_{s_i}, \qquad \Delta s = \frac{s_1 - s_0}{n}, \quad s_i = s_0 + (i - \tfrac12) \Delta s",
    },
    assumptions=(
        r"every marker $k$ is a stream of $P_k / (\tfrac12 m v_k^2)$ particles per second on a straight line that keeps its power: the gas does not attenuate the beam on the way",
        r"$s_0, s_1$ is the part of the path inside the view (a cone of half-angle $\alpha$ from the lens' rim), found exactly; $n$ midpoints on it",
        r"the emission of the excited level only: no cascades, no Stark splitting, no background light",
    ),
    components=("beamtracer.spectroscopy.line_spectrum",),
)
def beam_spectra(
    markers: Markers,
    sights: Sequence[LineOfSight] | LineOfSight,
    *,
    mass: float,
    density: Density,
    cross_section: CrossSection | Mapping[str, CrossSection],
    wavelengths: ArrayLike,
    rest: float = BALMER_ALPHA["H"],
    end: float | None = None,
    width: float = 0.0,
    steps: int = 32,
    lens_points: int = 100,
    by_beamlet: bool = False,
) -> xr.Dataset:
    """The spectra of a beam's light, one per line of sight.

    Args:
        markers: The beam. Each marker is followed from its position along its velocity.
        sights: The lines of sight.
        mass: The mass of a beam particle [kg].
        density: The gas density [m^-3], uniform or an `AxialProfile` along x.
        cross_section: The cross section [m^2] for exciting the line, a number or a
            function of the particle energies [eV]: that of the neutrals (state ``"0"``), or
            ``{state: cross section}``; the other states do not emit.
        wavelengths: The edges of the wavelength bins [m].
        rest: The wavelength of the line in the atom's frame [m] (`BALMER_ALPHA`).
        end: The plane x [m] where the beam ends, e.g. on a calorimeter.
        width: The full width at half maximum of the instrument function [m].
        steps: The points at which each marker's path in view is sampled.
        lens_points: The points sampled on the lens.
        by_beamlet: One spectrum for each beamlet (`Markers.beamlet`); a beam without
            markers has the one beamlet 0.

    Returns:
        A dataset over ``sight``, ``wavelength`` (the bins' centres) and, with
        ``by_beamlet``, ``beamlet``: ``spectrum`` [1/(s m)], the photons ``detected`` at
        any wavelength [1/s] and those ``emitted`` in view into all directions [1/s].
    """
    if isinstance(sights, LineOfSight):
        sights = [sights]
    sights = list(sights)
    if not sights:
        raise ValueError("at least one line of sight is needed")
    names = [s.name or f"sight {k}" for k, s in enumerate(sights)]
    if len(set(names)) != len(names):
        raise ValueError(f"the lines of sight need different names, got {names}")
    if by_beamlet and markers.beamlet is None:
        raise ValueError("by_beamlet needs markers with a beamlet index")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    edges, rest = _edges(wavelengths), _positive_line(rest)
    width = _check_width(width)
    mass = float(to_unit(mass, "kg", "mass"))
    if not (np.isfinite(mass) and mass > 0.0):
        raise ValueError(f"mass must be > 0, got {mass}")
    if not isinstance(density, AxialProfile):
        density = float(to_unit(density, "m-3", "density"))
        if not (np.isfinite(density) and density >= 0.0):
            raise ValueError(f"the gas density must be >= 0, got {density}")
        density = AxialProfile((0.0, 1.0), (density, density))
    if not np.all(np.isfinite([density.x, density.density])):
        raise ValueError("the gas density must be finite")
    if not all(
        np.all(np.isfinite(a))
        for a in (markers.position, markers.velocity, markers.power)
    ) or np.any(markers.power < 0.0):
        raise ValueError("the markers must be finite, with powers >= 0")

    speed = np.linalg.norm(markers.velocity, axis=0)
    if np.any(speed == 0.0):
        raise ValueError("a marker at rest is not a stream")
    # photons per metre of path and per unit gas density
    emission = np.zeros(len(markers))
    energy = 0.5 * mass * speed**2
    for state, sigma in _cross_sections(cross_section, markers.states).items():
        mine = markers.state == markers.states.index(state)
        value = sigma(energy[mine] / constants.e) if callable(sigma) else sigma
        value = np.broadcast_to(np.asarray(value, dtype=float), (int(mine.sum()),))
        if not np.all(np.isfinite(value)) or np.any(value < 0.0):
            raise ValueError(f"the cross section of state {state!r} must be >= 0")
        emission[mine] = markers.power[mine] / energy[mine] * value
    length = np.full(len(markers), np.inf)
    if end is not None:
        end = float(to_unit(end, "m", "end"))
        if not np.isfinite(end):
            raise ValueError("end must be finite")
        if np.any(markers.velocity[0] <= 0.0):
            raise ValueError("with an end plane the markers must move along +x")
        length = np.maximum(
            (end - markers.position[0]) * speed / markers.velocity[0], 0
        )

    beamlets = np.zeros(1, dtype=np.int64)
    if by_beamlet and len(markers):
        beamlets = np.unique(markers.beamlet)  # type: ignore[arg-type]
    shape = (len(sights), beamlets.size)
    spectrum = np.zeros((*shape, edges.size - 1))
    detected, emitted = np.zeros(shape), np.zeros(shape)
    share = (np.arange(steps) + 0.5) / steps
    for i, sight in enumerate(sights):
        start, stop = sight.path_in_view(markers.position, markers.velocity, length)
        seen = np.flatnonzero((stop > start) & (emission > 0.0))
        if np.any(np.isinf(stop[seen])):
            raise ValueError(
                f"the beam never leaves the view of {names[i]!r}: give the plane 'end' "
                "where it stops"
            )
        step = (stop[seen] - start[seen]) / steps
        s = start[seen] + np.outer(share, stop[seen] - start[seen])  # (steps, seen)
        unit = markers.velocity[:, seen] / speed[seen]
        points = markers.position[:, None, seen] + unit[:, None, :] * s
        rate = emission[seen] * density(points[0]) * step
        velocity = np.broadcast_to(markers.velocity[:, None, seen], points.shape)
        for j, beamlet in enumerate(beamlets):
            own = (
                np.flatnonzero(markers.beamlet[seen] == beamlet)  # type: ignore[index]
                if by_beamlet
                else np.arange(seen.size)
            )
            emitted[i, j] = rate[:, own].sum()
            spectrum[i, j], detected[i, j] = line_spectrum(
                points[:, :, own],
                velocity[:, :, own],
                rate[:, own],
                sight,
                edges,
                rest=rest,
                width=width,
                lens_points=lens_points,
            )
    dims: tuple[str, ...] = ("sight", "beamlet")
    if not by_beamlet:
        dims = ("sight",)
        spectrum, detected, emitted = spectrum[:, 0], detected[:, 0], emitted[:, 0]
    dataset = xr.Dataset(
        {
            "spectrum": (
                (*dims, "wavelength"),
                spectrum / np.diff(edges),
                {"units": "1/(s m)", "long_name": "photons per wavelength"},
            ),
            "detected": (
                dims,
                detected,
                {"units": "1/s", "long_name": "photons collected by the lens"},
            ),
            "emitted": (
                dims,
                emitted,
                {"units": "1/s", "long_name": "photons emitted in view"},
            ),
            "bin_width": (
                ("wavelength",),
                np.diff(edges),
                {"units": "m", "long_name": "width of the wavelength bins"},
            ),
        },
        coords={
            "sight": ("sight", names, {"long_name": "line of sight"}),
            "wavelength": (
                "wavelength",
                0.5 * (edges[1:] + edges[:-1]),
                {"units": "m", "long_name": "wavelength"},
            ),
        },
        attrs={"rest_wavelength": rest, "instrument_width": width},
    )
    if by_beamlet:
        dataset = dataset.assign_coords(
            beamlet=("beamlet", beamlets, {"long_name": "beamlet"})
        )
    return dataset


@method(
    equations={
        "mean": r"\bar\lambda = \frac{\sum_i S_i \Delta\lambda_i \lambda_i}{\sum_i S_i \Delta\lambda_i}",
        "width": r"\sigma_\lambda^2 = \frac{\sum_i S_i \Delta\lambda_i (\lambda_i - \bar\lambda)^2}{\sum_i S_i \Delta\lambda_i} - \frac{w^2}{8 \ln 2}",
        "divergence": r"\sigma_\lambda \approx \lambda_0\, \gamma \beta \sin\theta\; \delta \quad \text{(a beam of rms angle } \delta \text{ in the plane of view, small lens)}",
    },
    assumptions=(
        r"the moments of the whole range given: choose it around the shifted peak",
        r"the instrument's width $w$ is subtracted in quadrature, not below zero; the lens' own share of the width stays",
    ),
)
def peak_moments(
    spectra: xr.Dataset, lower: float | None = None, upper: float | None = None
) -> xr.Dataset:
    """The mean wavelength and the rms width of the light between two wavelengths.

    ``spectra`` is the dataset of `beam_spectra`; ``lower`` and ``upper`` [m] cut out one
    peak. The variables ``centre`` (the mean) and ``width`` [m] are NaN where there is no light.
    """
    wavelength = spectra.wavelength
    keep = xr.ones_like(wavelength, dtype=bool)
    if lower is not None:
        keep &= wavelength >= to_unit(lower, "m", "lower")
    if upper is not None:
        keep &= wavelength <= to_unit(upper, "m", "upper")
    light = (spectra.spectrum * spectra.bin_width).where(keep, 0.0)
    total = light.sum("wavelength")
    total = total.where(total > 0.0)
    mean = (light * wavelength).sum("wavelength") / total
    variance = (light * (wavelength - mean) ** 2).sum("wavelength") / total
    instrument = (spectra.attrs["instrument_width"] / _FWHM) ** 2
    result = xr.Dataset(
        {"centre": mean, "width": np.sqrt((variance - instrument).clip(min=0.0))}
    )
    result["centre"].attrs = {"units": "m", "long_name": "mean wavelength"}
    result["width"].attrs = {"units": "m", "long_name": "rms width"}
    return result
