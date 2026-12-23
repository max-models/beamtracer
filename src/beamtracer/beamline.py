"""The beamline after the accelerator: neutrals through the duct to the port.

The beam leaves the traced region (`beamtracer.model.BeamOptics`, the
neutralizer) as `Markers`: points in 3D with a velocity, a power and a charge
state. `beamlet_markers` makes them from a beamlet traced in 2D, and
`ApertureGrid` places a beamlet at every aperture of the grid with its aim: a copy of
one beamlet, or a beamlet and a power of its own for each aperture. Beyond it no field
acts on the neutrals, so they move on straight lines and no mesh is needed: `Duct` intersects each line with the walls, given as
simgeometry shapes (`simgeometry.crossings.crossings`), and stops it at the
first wall it enters or at the port, the plane ``x = port``. The beam moves along
``+x``.

On the way the duct gas reionizes the neutrals. A neutral leaves the neutral state
at the rate ``sum_t n_t(x) sigma_t`` per unit length, ``sigma_t`` the cross sections
out of the neutral state on target ``t`` (`plasmacoll.ChargeStateTransitions`);
its free path is sampled from the exponential distribution of the line density along
its path, ``int n_t ds = int n_t dx |v| / v_x``. A reionized neutral stops where it is
born; the transitions back into the neutral state are not followed, as a reionized
particle leaves the beam.

`FieldRegion` pushes charged markers through static electric and magnetic
fields to the walls: the residual-ion dump, whose plates deflect the ions left after the
neutralizer out of the beam, and the stray field of the tokamak, which bends the ions
reionized in the duct onto its walls.

`Calorimeter` records the power map of the beam on its tiles, and
`fit_footprint` and `divergence_from_widths` infer the beam's width and
divergence from such maps the way the experiments do, to set against the markers'
own `Markers.rms_angle`.

`beamline_summary` adds up where the power went, and
`Markers.to_dataset` hands the neutrals at the port on in plasma-data's beam-marker
layout (`plasma_data.beam_markers`), placed in the tokamak's frame with a
`plasma_data.Placement`. The same placement samples the tokamak's field along the
beamline (`Placement.field_in_beamline`), as a field map for a `FieldRegion`. Every
marker keeps the index of its beamlet (`Markers.beamlet`, set by `ApertureGrid`)
through the beamline and into the dataset.

The settings of the beamline (`gaussian_beam`, `beamlet_markers`, `ApertureGrid`,
`Duct`, `FieldRegion`, `Calorimeter` and the positions of `box_field` and
`profile_field`) are SI, masses in kg, and take astropy Quantities or strings
astropy parses too (``"5 mm"``, ``2 * u.mrad``), converted with `plasma_params.units`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
import xarray as xr
from methodcard import ConvergenceProblem, method
from mpiparticles import boris_velocity
from plasma_data import FieldMap, Placement, beam_markers, check_beam_markers
from plasma_params.units import (
    convert_units,
    to_array,
    to_unit,
    unit_field,
    unit_metadata,
)
from scipy import constants
from simgeometry.crossings import crossings

from beamtracer.solver.charge_changing import AxialProfile, Density
from beamtracer.solver.tracer import PlaneHits

__all__ = [
    "ApertureGrid",
    "Calorimeter",
    "Duct",
    "DuctResult",
    "FieldRegion",
    "Markers",
    "RegionResult",
    "beamlet_markers",
    "beamlet_markers_3d",
    "beamline_summary",
    "box_field",
    "divergence_from_widths",
    "fit_footprint",
    "gaussian_beam",
    "profile_field",
]

#: A crossing this close to the end of a line counts as reaching the port.
PORT_TOLERANCE = 1e-9


def _as_profile(density: Density) -> AxialProfile:
    if isinstance(density, AxialProfile):
        return density
    return AxialProfile((0.0, 1.0), (float(density), float(density)))


@dataclass
@method(
    equations={
        "weight": r"w = \frac{P}{\tfrac12 m |\mathbf v|^2} \quad [\mathrm{s^{-1}}]",
        "rms_angle": r"\theta_{y,z} = \sqrt{\left\langle (s - \langle s \rangle)^2 \right\rangle_P}, \qquad s = \frac{v_y}{v_x}, \ \frac{v_z}{v_x}",
        "drift": r"\mathbf x \leftarrow \mathbf x + \mathbf v\, \frac{x_\mathrm{plane} - x}{v_x}",
        "placed": r"\mathbf x' = R\, (\mathbf x - x_0 \hat{\mathbf x}) + \mathbf o, \qquad R = [\hat{\mathbf e}_x, \hat{\mathbf e}_z \times \hat{\mathbf e}_x, \hat{\mathbf e}_z] \quad \text{(`plasma\_data.Placement`)}",
    },
    assumptions=(
        r"markers are streams of particles on straight lines (no field acts on them outside a `FieldRegion`); $\langle\cdot\rangle_P$ weighted by the power",
        r"`placed`: $\hat{\mathbf e}_x$ along `direction`, $\hat{\mathbf e}_z$ the part of `up` normal to it",
        r"the weight (particles per second) is what freeofcharge reads as a neutral beam; the dataset carries the particle mass, so the reader sees the same power",
    ),
)
class Markers:
    """Beam markers in 3D.

    Attributes:
        position: ``(3, N)`` in m.
        velocity: ``(3, N)`` in m/s.
        power: ``(N,)`` in W.
        state: ``(N,)`` index into ``states``.
        states: The charge-state names.
        beamlet: ``(N,)`` the index of the beamlet (the aperture of the grid) each
            marker comes from, or None when the beam is one beamlet. It follows the
            markers through the beamline and into `to_dataset`.
    """

    position: np.ndarray
    velocity: np.ndarray
    power: np.ndarray
    state: np.ndarray
    states: tuple[str, ...] = ("-", "0", "+")
    beamlet: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Check the shapes."""
        self.position = np.asarray(self.position, dtype=float).reshape(3, -1)
        self.velocity = np.asarray(self.velocity, dtype=float).reshape(3, -1)
        num = self.position.shape[1]
        self.power = np.broadcast_to(np.asarray(self.power, dtype=float), (num,)).copy()
        self.state = np.broadcast_to(np.asarray(self.state, dtype=int), (num,)).copy()
        self.states = tuple(self.states)
        if self.velocity.shape[1] != num:
            raise ValueError("position and velocity need the same number of markers")
        if num and (self.state.min() < 0 or self.state.max() >= len(self.states)):
            raise ValueError("state must index states")
        if self.beamlet is not None:
            self.beamlet = np.broadcast_to(
                np.asarray(self.beamlet, dtype=np.int64), (num,)
            ).copy()

    @staticmethod
    def concatenate(parts: Sequence[Markers]) -> Markers:
        """The markers of all ``parts``, which share their states.

        The beamlet indices are kept when every part has them.
        """
        states = {p.states for p in parts}
        if len(states) != 1:
            raise ValueError("the markers to join need the same states")
        beamlets = [p.beamlet for p in parts]
        return Markers(
            np.hstack([p.position for p in parts]),
            np.hstack([p.velocity for p in parts]),
            np.concatenate([p.power for p in parts]),
            np.concatenate([p.state for p in parts]),
            states.pop(),
            None if any(b is None for b in beamlets) else np.concatenate(beamlets),  # type: ignore[arg-type]
        )

    def subset(self, index: np.ndarray | slice) -> Markers:
        """The markers at ``index``."""
        return Markers(
            self.position[:, index],
            self.velocity[:, index],
            self.power[index],
            self.state[index],
            self.states,
            None if self.beamlet is None else self.beamlet[index],
        )

    @property
    def total_power(self) -> float:
        """The power of all markers, in W."""
        return float(self.power.sum())

    def footprint(
        self,
        bins: int | tuple[int, int] = 40,
        extent: tuple[float, float, float, float] | None = None,
    ) -> xr.DataArray:
        """The power density (W/m^2) of the markers over ``(y, z)``.

        ``extent`` is ``(y_min, y_max, z_min, z_max)``, the markers' range by default.
        """
        y, z = self.position[1], self.position[2]
        if extent is None:
            extent = (y.min(), y.max(), z.min(), z.max())
        hist, ye, ze = np.histogram2d(
            y,
            z,
            bins=bins,
            range=((extent[0], extent[1]), (extent[2], extent[3])),
            weights=self.power,
        )
        area = np.outer(np.diff(ye), np.diff(ze))
        return xr.DataArray(
            hist / area,
            dims=("y", "z"),
            coords={
                "y": ("y", 0.5 * (ye[1:] + ye[:-1]), {"units": "m"}),
                "z": ("z", 0.5 * (ze[1:] + ze[:-1]), {"units": "m"}),
            },
            name="power_density",
            attrs={"units": "W/m^2", "long_name": "power density"},
        )

    def along_x(self, edges: Sequence[float]) -> xr.DataArray:
        """The power (W/m) of the markers per unit length in ``x``, between ``edges``."""
        e = np.asarray(edges, dtype=float)
        hist, _ = np.histogram(self.position[0], bins=e, weights=self.power)
        return xr.DataArray(
            hist / np.diff(e),
            dims=("x",),
            coords={"x": ("x", 0.5 * (e[1:] + e[:-1]), {"units": "m"})},
            name="power_per_length",
            attrs={"units": "W/m", "long_name": "power per length"},
        )

    @property
    def rms_angle(self) -> np.ndarray:
        """``(2,)`` the power-weighted rms of the slopes ``v_y / v_x`` and ``v_z / v_x``."""
        slope = self.velocity[1:] / self.velocity[0]
        mean = np.average(slope, axis=1, weights=self.power)
        return np.sqrt(
            np.average((slope - mean[:, None]) ** 2, axis=1, weights=self.power)
        )

    def placed(self, placement: Placement) -> Markers:
        """The markers in another frame, e.g. the tokamak's.

        The beamline frame has ``x`` along the beam and ``z`` up; ``placement``
        (`plasma_data.Placement`) takes its point ``(axis_point, 0, 0)`` to the
        ``origin``, its ``x`` axis to the ``direction`` and its ``z`` axis to the
        part of ``up`` normal to the direction (``y`` completes the right-handed
        frame).
        """
        return Markers(
            placement.points_to_machine(self.position),
            placement.vectors_to_machine(self.velocity),
            self.power,
            self.state,
            self.states,
            self.beamlet,
        )

    def to_dataset(self, mass: float, placement: Placement | None = None) -> xr.Dataset:
        """The markers in plasma-data's beam-marker layout (`plasma_data.beam_markers`).

        ``mass`` (kg) is that of the beam particles; ``weight`` is the particles
        per second, the power over the kinetic energy, and the dataset carries the
        mass, the charge ``state`` of every marker and its ``beamlet`` if known.
        With a ``placement`` the markers (in the beamline frame) are written in
        the machine's frame, the placement in the attributes. freeofcharge reads
        the neutrals (``freeofcharge.NeutralBeam.from_dataset``).
        """
        energy = 0.5 * mass * np.sum(self.velocity**2, axis=0)
        return beam_markers(
            self.position,
            self.velocity,
            self.power / energy,
            mass=mass,
            state=np.array(self.states)[self.state],
            states=self.states,
            beamlet=self.beamlet,
            placement=placement,
            source="beamtracer",
        )

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset) -> Markers:
        """The markers of a dataset in plasma-data's beam-marker layout, in its frame."""
        check_beam_markers(dataset)
        states = tuple(str(s) for s in dataset.attrs["states"])
        index = {s: k for k, s in enumerate(states)}
        return cls(
            dataset.position.values,
            dataset.velocity.values,
            dataset.power.values,
            np.array([index[str(s)] for s in dataset.state.values], dtype=int),
            states,
            dataset.beamlet.values if "beamlet" in dataset else None,
        )

    def drift_to(self, x: float) -> Markers:
        """The markers moved on straight lines to the plane ``x``."""
        time = (x - self.position[0]) / self.velocity[0]
        return Markers(
            self.position + self.velocity * time,
            self.velocity,
            self.power,
            self.state,
            self.states,
            self.beamlet,
        )

    def __len__(self) -> int:
        """The number of markers."""
        return self.position.shape[1]


@method(
    equations={
        "sampling": r"y, z \sim \mathcal N(0, w^2), \qquad s_y, s_z \sim \mathcal N(0, \theta^2), \qquad \mathbf v = v \frac{(1, s_y, s_z)}{|(1, s_y, s_z)|}",
        "width": r"w(L) = \sqrt{w^2 + (L \theta)^2}",
    },
    assumptions=(r"a round beam along $+x$; every marker carries $P / N$",),
)
def gaussian_beam(
    num: int,
    *,
    power: float,
    speed: float,
    width: float,
    divergence: float,
    x: float = 0.0,
    state: str = "0",
    states: Sequence[str] = ("-", "0", "+"),
    seed: int | np.random.Generator | None = 0,
) -> Markers:
    """A round Gaussian beam along ``+x``, starting in the plane ``x`` (m).

    Each of ``y`` and ``z`` has the standard deviation ``width`` (m), and each of the
    slopes ``v_y / v_x`` and ``v_z / v_x`` has the standard deviation ``divergence``
    (rad); at a distance ``L`` the width is ``sqrt(width^2 + (L divergence)^2)``
    exactly. Every marker carries ``power / num`` (W) at ``speed`` (m/s). The
    physical arguments take Quantities or strings too.
    """
    power = to_unit(power, "W", "power")
    speed = to_unit(speed, "m/s", "speed")
    width = to_unit(width, "m", "width")
    divergence = to_unit(divergence, "rad", "divergence")
    x = to_unit(x, "m", "x")
    rng = np.random.default_rng(seed)
    position = np.zeros((3, num))
    position[0] = x
    position[1:] = rng.normal(0.0, width, (2, num))
    slope = rng.normal(0.0, divergence, (2, num))
    direction = np.vstack([np.ones(num), slope])
    velocity = speed * direction / np.linalg.norm(direction, axis=0)
    states = tuple(states)
    return Markers(
        position,
        velocity,
        np.full(num, power / num),
        np.full(num, states.index(state)),
        states,
    )


def _crossings(
    hits: PlaneHits,
    mass: Any,
    charge: float,
    states: tuple[str, ...],
    state: str,
    species: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The forward crossings: points, velocities, powers and the shares of the states."""
    keep = hits.direction > 0
    if species is not None:
        keep &= hits.species == species
    point, speed = hits.point[:, keep], hits.velocity[:, keep]
    speed2 = np.sum(speed**2, axis=0)
    power = hits.current[keep] / (charge * constants.e) * 0.5 * mass * speed2
    if hits.fractions is None:
        share = np.zeros((len(states), power.size))
        share[states.index(state)] = 1.0
    else:
        share = np.asarray(hits.fractions, dtype=float)[:, keep]
        if share.shape[0] != len(states):
            raise ValueError("the fractions need one row per state")
    return point, speed, power, share


@method(
    equations={
        "power": r"P = \frac{I}{z e} \cdot \tfrac12 m v^2 \ \text{(cylindrical)}, \qquad P = \frac{I}{z e} \cdot \tfrac12 m v^2\, \ell \ \text{(planar, slit length } \ell)",
        "states": r"P_s = P\, F_s / n_\mathrm{copies}",
        "copies": r"\text{cylindrical: rotated about } x \text{ by } \varphi \sim U(0, 2\pi); \qquad \text{planar: } z \sim U(-\ell/2, \ell/2)",
    },
    assumptions=(
        r"only the forward crossings of the plane, of one beam species if given; $z$ the charge the current counts, in e",
        r"one marker per trajectory and state with a share, repeated `copies` times",
    ),
)
def beamlet_markers(
    hits: PlaneHits,
    *,
    mass: float,
    cylindrical: bool,
    copies: int = 1,
    charge: float = 1.0,
    slit_length: float | None = None,
    states: Sequence[str] = ("-", "0", "+"),
    state: str = "-",
    species: int | None = None,
    seed: int | np.random.Generator | None = 0,
) -> Markers:
    """The 3D markers of a beamlet traced in 2D, from its crossings of a plane.

    ``hits`` are the crossings of a diagnostic plane
    (`beamtracer.model.BeamOptics.plane`). In cylindrical geometry a trajectory
    stands for a ring: each becomes ``copies`` markers at random azimuths, its point
    and velocity rotated about the axis. In planar geometry it stands for a slit's
    section per unit depth: each becomes ``copies`` markers spread at random over
    ``z`` in ``(-slit_length / 2, slit_length / 2)``, carrying the current times the
    slit length. The power of a trajectory is its particle current ``I / (charge e)``
    (``charge`` the charge of the particles the current counts, in e) times their
    kinetic energy, ``mass`` (kg) each; with charge-state ``fractions`` it is split
    into one marker per state, else all is in ``state``. Only the forward crossings
    count, of the beam ``species`` (an index) if given. ``mass`` and
    ``slit_length`` (m) take Quantities or strings too.
    """
    mass = to_unit(mass, "kg", "mass")
    slit_length = to_unit(slit_length, "m", "slit_length")
    if copies < 1:
        raise ValueError("copies must be at least 1")
    if not cylindrical and slit_length is None:
        raise ValueError("a planar beamlet needs the slit_length")
    states = tuple(states)
    rng = np.random.default_rng(seed)
    point, speed, power, share = _crossings(hits, mass, charge, states, state, species)
    if not cylindrical:
        power = power * float(slit_length)  # type: ignore[arg-type]
    # one marker per (trajectory, state) with a share, then the copies
    s_index, t_index = np.nonzero(share > 0.0)
    marker_power = power[t_index] * share[s_index, t_index] / copies
    t_index = np.repeat(t_index, copies)
    s_index = np.repeat(s_index, copies)
    marker_power = np.repeat(marker_power, copies)
    position = point[:, t_index].copy()
    velocity = speed[:, t_index].copy()
    if cylindrical:
        angle = rng.uniform(0.0, 2.0 * np.pi, t_index.size)
        c, s = np.cos(angle), np.sin(angle)
        for vector in (position, velocity):
            y, z = vector[1].copy(), vector[2].copy()
            vector[1] = c * y - s * z
            vector[2] = s * y + c * z
    else:
        position[2] = rng.uniform(-0.5, 0.5, t_index.size) * float(slit_length)  # type: ignore[arg-type]
    return Markers(position, velocity, marker_power, s_index, states)


@method(
    equations={
        "power": r"P = \frac{I}{z e} \cdot \tfrac12 m v^2, \qquad P_s = P\, F_s",
        "mirror": r"(y, v_y) \to (-y, -v_y) \ \text{and/or} \ (z, v_z) \to (-z, -v_z)",
    },
    assumptions=(
        r"only the forward crossings of the plane, of one beam species if given; $z$ the charge the current counts, in e",
        r"a beamlet traced in part of its domain by symmetry is mirrored about its axis: each mirror plane doubles the markers, and their power, so the domain's share of the current $I$ becomes the whole beamlet's",
    ),
)
def beamlet_markers_3d(
    hits: PlaneHits,
    *,
    mass: float,
    charge: float = 1.0,
    mirror: Sequence[str] = (),
    states: Sequence[str] = ("-", "0", "+"),
    state: str = "-",
    species: int | None = None,
) -> Markers:
    """The markers of a beamlet traced in 3D, from its crossings of a plane.

    Each forward crossing becomes a marker per state with a share, carrying its
    particle current ``I / (charge e)`` times its kinetic energy (``mass`` in kg).
    ``mirror`` names the symmetry planes (``"y"``, ``"z"``) through the beamlet's axis
    of a domain traced in part, as ``symmetry_planes=["y_min", "z_min"]`` with the
    beamlet on the domain's corner: the markers are mirrored there into the whole
    beamlet. Only the crossings of the beam ``species`` (an index) count if given.
    """
    mass = to_unit(mass, "kg", "mass")
    states = tuple(states)
    unknown = set(mirror) - {"y", "z"}
    if unknown:
        raise ValueError(f"the mirror planes are 'y' and 'z', got {sorted(unknown)}")
    point, speed, power, share = _crossings(hits, mass, charge, states, state, species)
    s_index, t_index = np.nonzero(share > 0.0)
    markers = Markers(
        point[:, t_index],
        speed[:, t_index],
        power[t_index] * share[s_index, t_index],
        s_index,
        states,
    )
    for axis in sorted(set(mirror)):
        flip = np.ones((3, 1))
        flip[{"y": 1, "z": 2}[axis]] = -1.0
        image = Markers(
            markers.position * flip,
            markers.velocity * flip,
            markers.power,
            markers.state,
            states,
        )
        markers = Markers.concatenate([markers, image])
    return markers


def _rotation_from_x(direction: np.ndarray) -> np.ndarray:
    """The rotation taking the unit vector along ``x`` to the unit ``direction``."""
    d = direction / np.linalg.norm(direction)
    axis = np.cross([1.0, 0.0, 0.0], d)
    sine, cosine = np.linalg.norm(axis), d[0]
    if sine < 1e-15:
        return np.eye(3)
    k = axis / sine
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sine * cross + (1 - cosine) * cross @ cross


@dataclass
@method(
    equations={
        "slopes": r"\mathbf s = -\frac{\mathbf c}{\mathbf f} + \mathbf s_\mathrm{steer}, \qquad \mathbf c = (c_y, c_z), \ \mathbf f = (f_y, f_z)",
        "rotation": r"R = I + \sin\vartheta\, K + (1 - \cos\vartheta)\, K^2, \qquad R\, \hat{\mathbf x} = \frac{(1, s_y, s_z)}{|(1, s_y, s_z)|}",
        "copy": r"\mathbf x' = R\, (\mathbf x - \bar x \hat{\mathbf x}) + (\bar x, c_y, c_z)",
        "power": r"p_n \leftarrow p_n \frac{P_i}{\sum_n p_n} \quad \text{(aperture } i \text{ given the power } P_i)",
    },
    assumptions=(
        r"$K$ the cross-product matrix of the unit rotation axis $\hat{\mathbf x} \times \hat{\mathbf d}$ (Rodrigues); the identity below a sine of $10^{-15}$",
        r"an aperture carries the power of its beamlet's markers $p_n$, unless a power $P_i$ is given for it; a flat grid has $f = \infty$; $\bar x$ the mean $x$ of the beamlet's markers",
        r"the beamlets do not act on each other: every aperture's beamlet is placed as it is",
        r"the markers of aperture $k$ carry the beamlet index $k$ (`Markers.beamlet`), the order of `centres`",
    ),
)
class ApertureGrid:
    """The apertures of an accelerator grid, each emitting a beamlet.

    A beamlet is traced about the ``x`` axis; `beamlets` moves it to its aperture's
    centre, turned to the aperture's aim, and `markers` joins the beamlets of all
    apertures. Every aperture emits a copy of one beamlet, or a beamlet of its own
    (an uneven source, a library of beamlets), with its own power if one is given.
    The grid lies in the plane of the beamlet's markers.

    Attributes:
        centres: ``(2, M)`` the apertures' ``(y, z)`` (m).
        focal_length: ``(f_y, f_z)`` (m), the distance at which the grid's curvature
            aims the beamlets of each direction at the axis: a beamlet at ``y`` gets
            the slope ``-y / f_y``. ``inf`` for a flat grid.
        steering: ``(2, M)`` further slopes (rad) of each beamlet in ``y`` and ``z``,
            e.g. from aperture offsets.

    Each takes a Quantity (or a string) too.
    """

    centres: np.ndarray = dataclasses.field(metadata=unit_metadata("m", array=True))
    focal_length: tuple[float, float] = (np.inf, np.inf)
    steering: np.ndarray | None = unit_field("rad", None, array=True)

    def __post_init__(self) -> None:
        """Convert the units and check the shapes."""
        convert_units(self)
        self.centres = np.asarray(self.centres, dtype=float).reshape(2, -1)
        steering = (
            np.zeros_like(self.centres) if self.steering is None else self.steering
        )
        self.steering = np.broadcast_to(
            np.asarray(steering, dtype=float), self.centres.shape
        ).copy()
        focal_length = to_unit(self.focal_length, "m", "focal_length")
        self.focal_length = (float(focal_length[0]), float(focal_length[1]))

    @classmethod
    def regular(
        cls,
        rows: int,
        columns: int,
        pitch: tuple[float, float],
        **kwargs: Any,
    ) -> ApertureGrid:
        """``rows`` (along ``z``) by ``columns`` (along ``y``) apertures, centred on the axis.

        ``pitch`` is the spacing ``(in y, in z)`` (m, or Quantities); ``kwargs`` go to
        the grid.
        """
        pitch = to_unit(pitch, "m", "pitch")
        y = (np.arange(columns) - 0.5 * (columns - 1)) * pitch[0]
        z = (np.arange(rows) - 0.5 * (rows - 1)) * pitch[1]
        yy, zz = np.meshgrid(y, z, indexing="xy")
        return cls(np.vstack([yy.ravel(), zz.ravel()]), **kwargs)

    @property
    def slopes(self) -> np.ndarray:
        """``(2, M)`` the slopes ``v_y / v_x`` and ``v_z / v_x`` of each beamlet's axis."""
        f = np.array(self.focal_length)[:, None]
        assert self.steering is not None
        return -self.centres / f + self.steering

    def beamlets(
        self,
        beamlet: Markers | Sequence[Markers] | Callable[[int], Markers],
        power: Any = None,
    ) -> list[Markers]:
        """The beamlet of every aperture, at its centre and turned to its aim.

        The markers of aperture ``k`` (the order of ``centres``) get the beamlet
        index ``k`` (`Markers.beamlet`).

        Args:
            beamlet: The beamlet about the ``x`` axis: one `Markers` copied to every
                aperture, one per aperture (in the order of ``centres``), or a
                function of the aperture's index giving its `Markers`.
            power: ``(M,)`` the power of each aperture's beamlet (W, or a Quantity);
                its markers are scaled to it. ``None`` keeps each beamlet's own
                power. An aperture with zero power emits no markers.
        """
        count = len(self)
        if isinstance(beamlet, Markers):
            own = [beamlet] * count
        elif callable(beamlet):
            own = [beamlet(index) for index in range(count)]
        else:
            own = list(beamlet)
        if len(own) != count:
            raise ValueError(f"{len(own)} beamlets for {count} apertures")
        if power is None:
            scale = np.ones(count)
        else:
            power = np.asarray(to_unit(power, "W", "power"), dtype=float)
            if power.shape != (count,):
                raise ValueError(f"power needs one value for each of {count} apertures")
            if np.any(power < 0.0):
                raise ValueError("an aperture's power cannot be negative")
            total = np.array([one.total_power for one in own])
            if np.any((power > 0.0) & (total <= 0.0)):
                raise ValueError("a beamlet without power cannot be scaled to a power")
            scale = np.divide(power, total, out=np.zeros(count), where=total > 0.0)
        placed = []
        for index, (one, centre, slope, factor) in enumerate(
            zip(own, self.centres.T, self.slopes.T, scale, strict=True)
        ):
            if factor == 0.0 or len(one) == 0:
                empty = one.subset(slice(0, 0))
                placed.append(
                    dataclasses.replace(empty, beamlet=np.zeros(0, dtype=np.int64))
                )
                continue
            origin = np.array([one.position[0].mean(), 0.0, 0.0])[:, None]
            rotation = _rotation_from_x(np.array([1.0, slope[0], slope[1]]))
            shift = origin + np.array([0.0, centre[0], centre[1]])[:, None]
            placed.append(
                Markers(
                    rotation @ (one.position - origin) + shift,
                    rotation @ one.velocity,
                    factor * one.power,
                    one.state,
                    one.states,
                    np.full(len(one), index),
                )
            )
        return placed

    def markers(
        self,
        beamlet: Markers | Sequence[Markers] | Callable[[int], Markers],
        power: Any = None,
    ) -> Markers:
        """The whole beam: the `beamlets` of all apertures, in the order of ``centres``."""
        return Markers.concatenate(self.beamlets(beamlet, power))

    def __len__(self) -> int:
        """The number of apertures."""
        return self.centres.shape[1]


@dataclass
class DuctResult:
    """Where the neutrals entering the duct end.

    Attributes:
        port: The neutrals reaching the port, at the port.
        wall: The neutrals stopped by a wall, at the point they hit it.
        wall_index: ``(len(wall),)`` the index of the wall each one hit.
        wall_normal: ``(3, len(wall))`` the wall's outward normal there.
        reionized: The reionized neutrals, where they were reionized, in their new
            state.
        power: The power entering, in W.
    """

    port: Markers
    wall: Markers
    wall_index: np.ndarray
    wall_normal: np.ndarray
    reionized: Markers
    power: float

    @property
    def transmission(self) -> float:
        """The share of the power reaching the port."""
        return self.port.total_power / self.power if self.power else 0.0

    @property
    def reionized_fraction(self) -> float:
        """The share of the power reionized in the duct."""
        return self.reionized.total_power / self.power if self.power else 0.0

    def wall_power(self, walls: int) -> np.ndarray:
        """The power (W) on each of the ``walls`` walls."""
        return np.bincount(self.wall_index, weights=self.wall.power, minlength=walls)

    def summary(self) -> xr.Dataset:
        """The power balance as a dataset: in, port, walls, reionized (W)."""
        return xr.Dataset(
            {
                "power_in": self.power,
                "power_port": self.port.total_power,
                "power_wall": self.wall.total_power,
                "power_reionized": self.reionized.total_power,
                "transmission": self.transmission,
                "reionized_fraction": self.reionized_fraction,
            }
        )


@dataclass
@method(
    equations={
        "depth": r"\tau(x) = \sum_t \sigma_t^\mathrm{out} \int_{x_0}^{x} n_t\, dx', \qquad \sigma_t^\mathrm{out} = \sum_{j \ne 0} \sigma_t(0 \to j)",
        "birth": r"\tau(x_\mathrm{born}) = \tau(x_0) + \xi\, \frac{v_x}{|\mathbf v|}, \qquad \xi \sim \mathrm{Exp}(1)",
        "product": r"P(j) = \frac{\sum_t n_t(x_\mathrm{born})\, \sigma_t(0 \to j)}{\sum_t n_t(x_\mathrm{born})\, \sigma_t^\mathrm{out}}",
        "walls": r"\mathbf x_\mathrm{end} = \mathbf x_0 + \mathbf v \frac{x_\mathrm{port} - x_0}{v_x}, \qquad \text{the first wall crossing of the segment, else the port}",
    },
    assumptions=(
        r"neutrals on straight lines along $+x$; a reionized neutral stops where it is born, transitions back to the neutral state are not followed",
        r"$\int n_t\, ds = \int n_t\, dx\, |\mathbf v| / v_x$ along the slanted path; $\tau$ tabulated by the trapezoidal rule on 1025 nodes plus the profile points and inverted by linear interpolation",
        r"walls are simgeometry shapes (`simgeometry.crossings.crossings`: analytic for boxes, spheres and slanted tubes, sampled otherwise); a marker starting inside a wall stops at once",
    ),
    references=(
        "[simgeometry](https://github.com/max-models/simgeometry) `crossings`",
    ),
)
class Duct:
    """The duct from the end of the traced region to the port.

    Attributes:
        walls: The solid walls, simgeometry 3D shapes; the beam runs in the space
            between them. Shapes with analytic crossings (boxes, spheres, slanted tubes)
            are exact and fast; others are sampled (see
            `simgeometry.crossings.crossings`).
        port: The plane ``x = port`` (m, or a Quantity or a string) where the duct
            ends.
        transitions: The charge-changing cross sections
            (`plasmacoll.ChargeStateTransitions`), for reionization; none
            without gas.
        gas: The target densities ``{target: n}`` (m^-3, or Quantities or strings
            such as ``"1e18 m-3"``), uniform or an
            `beamtracer.solver.charge_changing.AxialProfile` along ``x``.
        samples: The samples per line for the walls whose crossings are sampled.
        seed: The random numbers of the free paths.
    """

    walls: Sequence[Any]
    port: float = dataclasses.field(metadata=unit_metadata("m"))
    transitions: Any = None
    gas: Mapping[str, Density] | None = None
    samples: int = 64
    seed: int | np.random.Generator | None = 0

    def __post_init__(self) -> None:
        """Convert the units and check the gas against the transitions."""
        convert_units(self)
        self.walls = list(self.walls)
        self._gas: dict[str, Density] = {
            target: (
                n
                if isinstance(n, AxialProfile)
                else to_unit(n, "m-3", f"gas[{target!r}]")
            )
            for target, n in (self.gas or {}).items()
        }
        if self._gas and self.transitions is None:
            raise ValueError("gas needs the transitions")
        if self.transitions is not None:
            unknown = set(self._gas) - set(self.transitions.targets)
            if unknown:
                raise ValueError(
                    f"no cross sections for the target(s) {sorted(unknown)}"
                )
        self._rng = np.random.default_rng(self.seed)

    def _loss(self, states: Sequence[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
        """The targets, their rates out of ``"0"`` and into each of ``states`` ``(t, s)`` (m^2).

        The states are matched by name: the transitions may list them in another order.
        """
        targets = list(self._gas)
        names = tuple(self.transitions.states)
        if "0" not in names:
            raise ValueError("the transitions have no neutral state '0'")
        neutral = names.index("0")
        rates = np.zeros(len(targets))
        products = np.zeros((len(targets), len(states)))
        for k, target in enumerate(targets):
            column = self.transitions.matrix(target)[:, neutral]
            rates[k] = -column[neutral]
            for name, rate in zip(names, column, strict=True):
                if name == "0" or rate == 0.0:
                    continue
                if name not in states:
                    raise ValueError(
                        f"the transitions make {name!r}, which is not a state of the "
                        f"markers {tuple(states)}"
                    )
                products[k, states.index(name)] = rate
        return targets, rates, products

    def _optical_depth(self, start: float, rates: np.ndarray, targets: list[str]):
        """``tau(x) = sum_t sigma_t int_start^x n_t dx`` on nodes from ``start`` to the port."""
        profiles = [_as_profile(self._gas[t]) for t in targets]
        nodes = np.unique(
            np.concatenate(
                [np.linspace(start, self.port, 1025)]
                + [np.clip(np.asarray(p.x), start, self.port) for p in profiles]
            )
        )
        rate = np.zeros_like(nodes)
        for r, p in zip(rates, profiles, strict=True):
            rate += r * p(nodes)
        steps = 0.5 * (rate[1:] + rate[:-1]) * np.diff(nodes)
        return nodes, np.concatenate([[0.0], np.cumsum(steps)])

    def trace(self, markers: Markers) -> DuctResult:
        """Trace the neutral ``markers`` to the walls or the port.

        Every marker must be neutral (``"0"``) and in front of the port, moving to it;
        the ions are removed before the duct (the residual-ion dump).
        """
        if "0" not in markers.states:
            raise ValueError("the markers have no neutral state '0'")
        neutral = markers.states.index("0")
        if len(markers) and np.any(markers.state != neutral):
            raise ValueError("only neutrals enter the duct; dump the ions first")
        x0 = markers.position[0]
        vx = markers.velocity[0]
        if np.any(vx <= 0.0) or np.any(x0 >= self.port):
            raise ValueError(
                "every marker must move along +x and start before the port"
            )
        num = len(markers)
        start = markers.position
        end = start + markers.velocity * ((self.port - x0) / vx)

        # the first wall along each line, as a fraction of it (1: the port)
        first = np.ones(num)
        index = np.full(num, -1)
        normal = np.full((3, num), np.nan)
        for k, wall in enumerate(self.walls):
            inside = xp.to_numpy(wall.contains_points(start)).astype(bool)
            hit = crossings(wall, start, end, samples=self.samples)
            fraction = np.where(xp.to_numpy(hit.hit), xp.to_numpy(hit.fraction), 2.0)
            fraction = np.where(inside, 0.0, fraction)
            closer = (fraction < first) & (fraction < 1.0 - PORT_TOLERANCE)
            first = np.where(closer, fraction, first)
            index = np.where(closer, k, index)
            normal[:, closer] = np.where(
                inside[closer], np.nan, xp.to_numpy(hit.normal)[:, closer]
            )

        # the reionization point, as a fraction of the line
        born = np.full(num, np.inf)
        state = markers.state.copy()
        if self._gas and num:
            targets, rates, products = self._loss(markers.states)
            nodes, tau = self._optical_depth(float(x0.min()), rates, targets)
            stretch = np.linalg.norm(markers.velocity, axis=0) / vx
            depth = self._rng.exponential(1.0, num) / stretch + np.interp(
                x0, nodes, tau
            )
            reached = depth < tau[-1]
            x_born = np.interp(depth[reached], tau, nodes)
            born[reached] = (x_born - x0[reached]) / (self.port - x0[reached])
            # the product: by the rate of each channel there, sum_t n_t sigma_t(0 -> j)
            densities = np.array([_as_profile(self._gas[t])(x_born) for t in targets])
            weights = densities.T @ products
            cumulative = np.cumsum(weights, axis=1)
            cumulative /= cumulative[:, -1:]
            draw = self._rng.random(reached.sum())
            state[reached] = (draw[:, None] > cumulative).sum(axis=1)

        reionized = born < first
        walled = ~reionized & (index >= 0)
        passed = ~reionized & (index < 0)
        stop = np.where(reionized, born, first)
        point = start + (end - start) * stop
        moved = Markers(
            point,
            markers.velocity,
            markers.power,
            state,
            markers.states,
            markers.beamlet,
        )
        return DuctResult(
            port=moved.subset(passed),
            wall=moved.subset(walled),
            wall_index=index[walled],
            wall_normal=normal[:, walled],
            reionized=moved.subset(reionized),
            power=markers.total_power,
        )


def box_field(
    vector: Sequence[float],
    lower: Sequence[float] = (-np.inf, -np.inf, -np.inf),
    upper: Sequence[float] = (np.inf, np.inf, np.inf),
):
    """A uniform field ``vector`` inside the box from ``lower`` to ``upper``, zero outside.

    E.g. the field between two parallel plates (V/m), or a uniform stray field (T);
    ``vector`` is in the unit of the field it stands for. The corners ``lower`` and
    ``upper`` are in m, or Quantities or strings.
    """
    value = np.asarray(vector, dtype=float)[:, None]
    lo = np.asarray(to_unit(lower, "m", "lower"), dtype=float)[:, None]
    hi = np.asarray(to_unit(upper, "m", "upper"), dtype=float)[:, None]

    def field(points: np.ndarray) -> np.ndarray:
        inside = np.all((points >= lo) & (points <= hi), axis=0)
        return value * inside

    return field


def profile_field(x: Sequence[float], values: Sequence[Sequence[float]]):
    """A field along ``x``: ``values`` is ``(3, len(x))``, linear between, held beyond.

    E.g. the stray field of the tokamak along the beamline (T); ``values`` is in the
    unit of the field it stands for, ``x`` in m (or a Quantity).
    """
    nodes = np.asarray(to_array(x, "m", "x"), dtype=float)
    table = np.asarray(values, dtype=float).reshape(3, nodes.size)
    if nodes.size < 2 or np.any(np.diff(nodes) <= 0.0):
        raise ValueError("a profile needs at least two increasing x")

    def field(points: np.ndarray) -> np.ndarray:
        return np.vstack([np.interp(points[0], nodes, row) for row in table])

    return field


@dataclass
class RegionResult:
    """Where the markers crossing a `FieldRegion` end.

    Attributes:
        exit: The markers reaching the exit plane, there.
        wall: The markers stopped by a wall, at the point they hit it.
        wall_index: ``(len(wall),)`` the index of the wall each one hit.
        wall_normal: ``(3, len(wall))`` the wall's outward normal there.
        lost: The markers still in the region after ``max_steps``.
        power: The power entering, in W.
        trajectories: The paths ``(3, steps)`` of the first ``save`` markers.
        work: The power the electric field gave the markers, in W: what leaves
            (exit, walls, lost) is ``power + work``.
    """

    exit: Markers
    wall: Markers
    wall_index: np.ndarray
    wall_normal: np.ndarray
    lost: Markers
    power: float
    trajectories: list[np.ndarray]
    work: float = 0.0

    def wall_power(self, walls: int) -> np.ndarray:
        """The power (W) on each of the ``walls`` walls."""
        return np.bincount(self.wall_index, weights=self.wall.power, minlength=walls)

    def summary(self) -> xr.Dataset:
        """The power balance as a dataset: in, exit, walls, lost, the field's work (W)."""
        return xr.Dataset(
            {
                "power_in": self.power,
                "power_exit": self.exit.total_power,
                "power_wall": self.wall.total_power,
                "power_lost": self.lost.total_power,
                "power_work": self.work,
            }
        )


def _boris_problem() -> ConvergenceProblem:
    """A proton on one radian of its Larmor circle in a uniform field, against the circle."""
    mass, field, speed = constants.m_p, 0.1, 1.0e5
    radius = mass * speed / (constants.e * field)
    markers = Markers(
        np.zeros((3, 1)), np.array([[speed], [0.0], [0.0]]), np.ones(1), np.array([2])
    )
    # a proton turns clockwise about +z
    exact = radius * np.array([np.sin(1.0), np.cos(1.0) - 1.0, 0.0])

    def error(step: float) -> float:
        region = FieldRegion(
            [],
            exit=1.0e9,
            mass=mass,
            magnetic=box_field((0.0, 0.0, field)),
            step=step * radius,
            max_steps=round(1.0 / step),
        )
        end = region.trace(markers).lost.position[:, 0]
        return float(np.linalg.norm(end - exact) / radius)

    return ConvergenceProblem(error, steps=[0.1, 0.05, 0.025, 0.0125])


@dataclass
@method(
    equations={
        "kick": r"\mathbf v^- = \mathbf v^{n-1/2} + \eta \mathbf E, \qquad \eta = \frac{q \Delta t}{2m}",
        "rotation": r"\mathbf t = \eta \mathbf B, \quad \mathbf s = \frac{2\mathbf t}{1 + t^2}, \quad \mathbf v' = \mathbf v^- + \mathbf v^- \times \mathbf t, \quad \mathbf v^+ = \mathbf v^- + \mathbf v' \times \mathbf s",
        "update": r"\mathbf v^{n+1/2} = \mathbf v^+ + \eta \mathbf E, \qquad \mathbf x^{n+1} = \mathbf x^n + \mathbf v^{n+1/2} \Delta t, \qquad \Delta t = \frac{\ell}{|\mathbf v|}",
    },
    order=2,
    assumptions=(
        r"the fields at $\mathbf x^n$; the leapfrog starts from the velocity pushed back half a step; neutrals move straight",
        r"steps of path length $\ell$ = `step`, each tested against the walls and the exit plane as a straight segment, so $\ell$ must be well below the radius of curvature",
        r"the rotation is exact for the angle $2 \arctan |\mathbf t|$ and keeps $|\mathbf v|$ without an electric field",
        r"the order is in the step, for the position on the Larmor circle",
        r"a marker keeps its particles per second, so its power follows its kinetic energy, $P = P_0\,|\mathbf v|^2 / |\mathbf v_0|^2$ with the last half-step velocity: the work of the electric field reaches the walls",
    ),
    references=(
        "J. P. Boris, Proc. Fourth Conf. Numerical Simulation of Plasmas, 3 (1970)",
    ),
    problem=_boris_problem,
)
class FieldRegion:
    """Markers through static electric and magnetic fields, to the walls or an exit plane.

    The residual-ion dump (plates biased to deflect the ions out of the beam) or a
    stretch of the beamline in the stray field. Every marker moves by the Boris scheme
    in steps of ``step`` (m) along its path, its charge set by its state; the neutrals
    move on straight lines. Each step is tested against the walls as a straight segment
    (`simgeometry.crossings.crossings`), so ``step`` should be well below the
    radius of curvature.

    Attributes:
        walls: The solid walls, simgeometry 3D shapes.
        exit: The plane ``x = exit`` (m) where the region ends.
        mass: The mass of the beam particles (kg).
        electric: ``E(points)``, ``(3, N)`` in V/m at ``(3, N)`` points, or a
            `plasma_data.FieldMap` with ``e_field_*``; none if absent.
        magnetic: ``B(points)`` in T, the same way (a map with ``b_field_*``);
            `box_field` and `profile_field` make simple ones.
        charges: The charge of each state, in e.
        step: The path length per step (m).
        max_steps: The steps after which a marker counts as lost.
        save: Keep the paths of the first ``save`` markers.
        samples: The samples per step for the walls whose crossings are sampled.

    ``exit``, ``mass`` and ``step`` take Quantities or strings too.
    """

    walls: Sequence[Any]
    exit: float = dataclasses.field(metadata=unit_metadata("m"))
    mass: float = dataclasses.field(metadata=unit_metadata("kg"))
    electric: Any = None
    magnetic: Any = None
    charges: Mapping[str, float] | None = None
    step: float = unit_field("m", 5e-3)
    max_steps: int = 10_000
    save: int = 0
    samples: int = 16

    def _map_field(self, which: Any, kind: str) -> Any:
        """A field map as the function of its ``kind`` of field, else ``which``."""
        if not isinstance(which, FieldMap):
            return which
        if which.frame != "cartesian":
            raise ValueError(
                f"a FieldRegion needs a 'cartesian' field map, got {which.frame!r}"
            )
        return which.points_function(kind)

    def __post_init__(self) -> None:
        """Convert the units and fill in the charges."""
        convert_units(self)
        self.walls = list(self.walls)
        self._charges = dict(self.charges or {"-": -1.0, "0": 0.0, "+": 1.0})
        self._electric = self._map_field(self.electric, "electric")
        self._magnetic = self._map_field(self.magnetic, "magnetic")
        if self.step <= 0.0:
            raise ValueError("step must be positive")

    def _field(self, which: Any, points: np.ndarray) -> np.ndarray:
        if which is None:
            return np.zeros_like(points)
        return np.asarray(which(points), dtype=float).reshape(points.shape)

    def _boris(
        self, x: np.ndarray, v: np.ndarray, qm: np.ndarray, dt: np.ndarray
    ) -> np.ndarray:
        """The velocity after ``dt`` in the fields at ``x`` (the Boris rotation).

        The compiled `mpiparticles.boris_velocity`, with a charge over mass and a time
        step per marker; ``v`` is not changed.
        """
        velocity = np.array(v, dtype=float, order="C")
        boris_velocity(
            velocity,
            self._field(self._electric, x),
            self._field(self._magnetic, x),
            dt,
            qm,
        )
        return velocity

    def trace(self, markers: Markers) -> RegionResult:
        """Push the ``markers`` until each hits a wall or crosses the exit plane."""
        missing = set(markers.states) - set(self._charges)
        if missing:
            raise ValueError(f"no charge for the state(s) {sorted(missing)}")
        num = len(markers)
        charge = np.array([self._charges[s] for s in markers.states])[markers.state]
        qm = charge * constants.e / self.mass
        x = markers.position.copy()
        v = markers.velocity.copy()
        outcome = np.full(num, -2)  # -2 lost, -1 exit, k wall k
        normal = np.full((3, num), np.nan)
        paths = [[x[:, k].copy()] for k in range(min(self.save, num))]

        active = np.arange(num)
        for k, wall in enumerate(self.walls):
            inside = xp.to_numpy(wall.contains_points(x)).astype(bool)
            outcome[inside & (outcome == -2)] = k
        active = active[outcome[active] == -2]
        done = x[0] >= self.exit
        outcome[active[done[active]]] = -1
        active = active[~done[active]]

        # the leapfrog starts from the velocity half a step back
        if active.size:
            xa, va = x[:, active], v[:, active]
            dt = self.step / np.linalg.norm(va, axis=0)
            v[:, active] = self._boris(xa, va, qm[active], -0.5 * dt)

        for _ in range(self.max_steps):
            if active.size == 0:
                break
            xa, va, q = x[:, active], v[:, active], qm[active]
            dt = self.step / np.linalg.norm(va, axis=0)
            vn = self._boris(xa, va, q, dt)
            xn = xa + vn * dt

            # the first event along the step: a wall, or the exit plane
            first = np.full(active.size, 2.0)
            which = np.full(active.size, -2)
            step_normal = np.full((3, active.size), np.nan)
            for k, wall in enumerate(self.walls):
                hit = crossings(wall, xa, xn, samples=self.samples)
                fraction = np.where(
                    xp.to_numpy(hit.hit), xp.to_numpy(hit.fraction), 2.0
                )
                closer = fraction < first
                first = np.where(closer, fraction, first)
                which = np.where(closer, k, which)
                step_normal[:, closer] = xp.to_numpy(hit.normal)[:, closer]
            with np.errstate(divide="ignore", invalid="ignore"):
                to_exit = (self.exit - xa[0]) / (xn[0] - xa[0])
            leaves = (xn[0] >= self.exit) & (to_exit <= first)
            first = np.where(leaves, to_exit, first)
            which = np.where(leaves, -1, which)
            stops = first <= 1.0
            point = np.where(stops, xa + (xn - xa) * np.minimum(first, 1.0), xn)
            x[:, active] = point
            v[:, active] = vn
            for k in range(len(paths)):
                where = np.flatnonzero(active == k)
                if where.size:
                    paths[k].append(point[:, where[0]].copy())
            ended = active[stops]
            outcome[ended] = which[stops]
            normal[:, ended] = step_normal[:, stops]
            active = active[~stops]

        # every marker keeps its particles per second: its power follows its energy
        start = np.sum(markers.velocity**2, axis=0)
        gain = np.sum(v**2, axis=0) / np.where(start > 0.0, start, 1.0)
        moved = Markers(
            x, v, markers.power * gain, markers.state, markers.states, markers.beamlet
        )
        walled = outcome >= 0
        return RegionResult(
            exit=moved.subset(outcome == -1),
            wall=moved.subset(walled),
            wall_index=outcome[walled],
            wall_normal=normal[:, walled],
            lost=moved.subset(outcome == -2),
            power=markers.total_power,
            trajectories=[np.array(p).T for p in paths],
            work=moved.total_power - markers.total_power,
        )


@dataclass
@method(
    equations={
        "map": r"p_{ab} = \frac{1}{A_{ab}} \sum_{k \in \text{tile } ab} P_k \quad [\mathrm{W/m^2}]",
    },
    assumptions=(
        r"the markers drift on straight lines to the face (backwards for one already past it); those outside the face pass by",
        r"tiles of equal area on the face extent, closed bounds",
    ),
)
class Calorimeter:
    """A flat calorimeter of ``tiles`` in the plane ``x = position``, facing the beam.

    It is closed: every marker crossing its face lands on it. The markers move there on
    straight lines (no field), and each tile takes the power of the markers landing on
    it; the markers outside the face pass by.

    Attributes:
        position: The plane ``x`` of its face (m).
        extent: ``(y_min, y_max, z_min, z_max)`` of the face (m).
        tiles: The number of tiles ``(in y, in z)``.

    ``position`` and ``extent`` take Quantities or strings too.
    """

    position: float = dataclasses.field(metadata=unit_metadata("m"))
    extent: tuple[float, float, float, float] = dataclasses.field(
        metadata=unit_metadata("m")
    )
    tiles: tuple[int, int] = (40, 40)

    def __post_init__(self) -> None:
        """Convert the units."""
        convert_units(self)

    def measure(self, markers: Markers) -> xr.DataArray:
        """The power density (W/m^2) on each tile, over ``(y, z)`` at the tile centres."""
        landed = markers.drift_to(self.position)
        y0, y1, z0, z1 = self.extent
        on = (
            (landed.position[1] >= y0)
            & (landed.position[1] <= y1)
            & (landed.position[2] >= z0)
            & (landed.position[2] <= z1)
        )
        power_map = landed.subset(on).footprint(bins=self.tiles, extent=self.extent)
        return power_map.assign_attrs(position=self.position)


@method(
    equations={
        "gaussian": r"p(y, z) = p_0 \exp\left(-\frac{(y - c_y)^2}{2 w_y^2} - \frac{(z - c_z)^2}{2 w_z^2}\right)",
    },
    assumptions=(
        r"an unweighted least-squares fit (`scipy.optimize.curve_fit`) on the tile centres, started from the map's power-weighted centre and widths and its maximum",
        r"no bounds and no fallback: a failed fit raises",
    ),
)
def fit_footprint(power_map: xr.DataArray) -> dict[str, float]:
    """Fit a 2D Gaussian (axes along ``y`` and ``z``) to a calorimeter map.

    Returns its ``centre_y``, ``centre_z``, ``width_y``, ``width_z`` (the standard
    deviations, m) and ``peak`` (W/m^2), as the experiments infer the beam's width.
    """
    from scipy.optimize import curve_fit

    y = power_map.y.values
    z = power_map.z.values
    yy, zz = np.meshgrid(y, z, indexing="ij")
    data = power_map.values.ravel()

    def gaussian(points, peak, cy, cz, wy, wz):
        py, pz = points
        return peak * np.exp(-0.5 * ((py - cy) / wy) ** 2 - 0.5 * ((pz - cz) / wz) ** 2)

    weights = power_map.values / power_map.values.sum()
    cy, cz = float(np.sum(weights * yy)), float(np.sum(weights * zz))
    wy = float(np.sqrt(np.sum(weights * (yy - cy) ** 2)))
    wz = float(np.sqrt(np.sum(weights * (zz - cz) ** 2)))
    guess = (float(power_map.max()), cy, cz, wy, wz)
    values, _ = curve_fit(gaussian, (yy.ravel(), zz.ravel()), data, p0=guess)
    peak, cy, cz, wy, wz = values
    return {
        "centre_y": float(cy),
        "centre_z": float(cz),
        "width_y": float(abs(wy)),
        "width_z": float(abs(wz)),
        "peak": float(peak),
    }


@method(
    equations={
        "widths": r"w^2(L) = w_0^2 + (L \theta)^2",
    },
    assumptions=(
        r"linear least squares of $w^2$ on the columns $(1, L^2)$, at least two distances; negative $w_0^2$ or $\theta^2$ clipped to 0",
    ),
)
def divergence_from_widths(
    distances: Sequence[float], widths: Sequence[float]
) -> tuple[float, float]:
    """The source width and the divergence from beam widths at several distances.

    A least-squares fit of ``width^2 = w_0^2 + (L theta)^2`` to the ``widths`` (m) at the
    ``distances`` ``L`` (m) from the source; returns ``(w_0, theta)`` (m, rad).
    """
    distance = np.asarray(distances, dtype=float)
    width = np.asarray(widths, dtype=float)
    if distance.size < 2:
        raise ValueError("the divergence needs widths at two distances at least")
    matrix = np.vstack([np.ones_like(distance), distance**2]).T
    (w0_squared, theta_squared), *_ = np.linalg.lstsq(matrix, width**2, rcond=None)
    return float(np.sqrt(max(w0_squared, 0.0))), float(np.sqrt(max(theta_squared, 0.0)))


@method(
    equations={
        "balance": r"P_\mathrm{port} + \sum_\mathrm{parts} P_\mathrm{wall} = P_\mathrm{in} + W \quad \text{(to a relative } 10^{-9})",
        "halo": r"P_\mathrm{halo} = \sum_{|\mathbf r_k - \bar{\mathbf r}| > r_\mathrm{halo}} P_k, \qquad \bar{\mathbf r} = \langle (y, z) \rangle_P",
    },
    assumptions=(
        r"the balance is checked, a mismatch raises; $W$ the work of the fields (`RegionResult.work`)",
    ),
)
def beamline_summary(
    port: Markers,
    walls: Mapping[str, Markers],
    *,
    power: float,
    work: float = 0.0,
    halo_radius: float | None = None,
    footprint_extent: tuple[float, float, float, float] | None = None,
    bins: int = 40,
) -> xr.Dataset:
    """The power balance of a beamline as a dataset.

    ``port`` are the markers through the port, ``walls`` the markers each part of the
    beamline stopped (e.g. ``{"dump": ..., "duct": ...}``), and ``power`` the power
    that entered (W), ``work`` what the fields gave the markers on the way (W, the
    `RegionResult.work` of the regions). The balance
    ``port + sum(walls) = power + work`` is checked. With
    ``halo_radius`` (m), the power at the port farther than that from the beam's centre
    is the halo; with ``footprint_extent`` the dataset holds the power density at the
    port over ``(y, z)``.
    """
    names = list(walls)
    on_walls = np.array([walls[n].total_power for n in names])
    total = port.total_power + on_walls.sum()
    if not np.isclose(total, power + work, rtol=1e-9, atol=0.0):
        raise ValueError(
            f"the powers add up to {total} W, not the {power} W that entered "
            f"and the {work} W the fields gave"
        )
    data: dict[str, Any] = {
        "power_in": ((), power, {"units": "W"}),
        "power_work": ((), work, {"units": "W"}),
        "power_port": ((), port.total_power, {"units": "W"}),
        "power_on": ("part", on_walls, {"units": "W"}),
        "transmission": ((), port.total_power / power if power else 0.0),
    }
    if halo_radius is not None and len(port):
        centre = np.average(port.position[1:], axis=1, weights=port.power)
        r = np.hypot(*(port.position[1:] - centre[:, None]))
        data["power_halo"] = (
            (),
            float(port.power[r > halo_radius].sum()),
            {"units": "W"},
        )
    dataset = xr.Dataset(data, coords={"part": names})
    if footprint_extent is not None:
        dataset["footprint"] = port.footprint(bins=bins, extent=footprint_extent)
    return dataset
