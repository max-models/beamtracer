"""The push of neighbouring beamlets, and of the solid plate beyond the last aperture.

Inside an accelerator the space charge of every beamlet reaches into its neighbours'
apertures and turns them outwards. Poisson's equation is linear in the beam's charge for
fixed electrodes, so the field of all beamlets is the sum of the fields of each, and the
kick of a beamlet from all others is a sum over its neighbours of one kernel, the kick per
ampere of a neighbour at a lattice offset ``(m, n)`` (pitches in ``y`` and ``z``):

    kick_i = sum_j K(r_i - r_j) I_j.

`neighbour_kernel` measures ``K`` from the runs of one small array of apertures
(`aperture_plate`): with no current, and with only the centre aperture lit; current-free
test beamlets through the other apertures see the field without changing it. A third run
with the centre aperture closed gives the kick of a missing aperture in the vacuum field
(``M``), which `NeighbourKernel.edge_kicks` sums over the solid plate around a grid.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import to_unit

from beamtracer.beamline import ApertureGrid
from beamtracer.config import BeamOpticsConfig
from beamtracer.model import BeamOptics
from beamtracer.sections import ObjectParams, ShapeParams
from beamtracer.steering import CENTROID, SHAPE, plane_centroid

__all__ = [
    "CASES",
    "NeighbourKernel",
    "aperture_beam_name",
    "aperture_beamlets",
    "aperture_plate",
    "neighbour_kernel",
]

#: The runs of `neighbour_kernel`: no current anywhere, the centre aperture lit, the
#: centre aperture closed (no current).
CASES = ("vacuum", "lit", "closed")


def aperture_beam_name(m: int, n: int) -> str:
    """The name of the beam through the aperture at lattice site ``(m, n)``."""
    return f"aperture {m} {n}"


def _site(name: str) -> tuple[int, int] | None:
    """The lattice site of a beam named by `aperture_beam_name`, or None."""
    parts = name.split()
    if len(parts) != 3 or parts[0] != "aperture":
        return None
    return int(parts[1]), int(parts[2])


def aperture_plate(
    start: float,
    end: float,
    radius: float,
    pitch: Sequence[float],
    sites: Iterable[tuple[int, int]],
    potential: float,
    margin: int = 1,
    shifts: Mapping[tuple[int, int], Sequence[float]] | None = None,
) -> ObjectParams:
    """A grid plate from ``x = start`` to ``end`` with round apertures at lattice sites.

    The aperture at site ``(m, n)`` is centred at ``(m p_y, n p_z)``, moved by
    ``shifts[(m, n)]`` ``(dy, dz)`` if given, with ``radius``; the plate is solid around it
    within the cell of the site, and solid in every other cell of the sites' bounding box
    widened by ``margin`` cells (a site left out is a closed aperture). One electrode at
    ``potential`` (V), a union of a tile per cell. Lengths in m, or Quantities.

    Keep the surfaces off the mesh's nodes (the radius, the faces, the shifted centres
    plus or minus the radius): a node exactly on a surface is put on one side of it by
    rounding, differently on either side of an aperture, which turns the beamlets.
    """
    start, end, radius = (
        float(to_unit(value, "m", name))
        for value, name in ((start, "start"), (end, "end"), (radius, "radius"))
    )
    py, pz = (float(p) for p in to_unit(pitch, "m", "pitch"))
    open_sites = {(int(m), int(n)) for m, n in sites}
    if not open_sites:
        raise ValueError("aperture_plate needs at least one site")
    if not start < end or radius <= 0.0:
        raise ValueError("aperture_plate needs start < end and a positive radius")
    if 2.0 * radius >= min(py, pz):
        raise ValueError("the apertures overlap: 2 radius must be below the pitch")
    moved = {
        (int(m), int(n)): tuple(float(d) for d in to_unit(shift, "m", "shifts"))
        for (m, n), shift in (shifts or {}).items()
    }
    if set(moved) - open_sites:
        raise ValueError(f"shifts of closed sites: {sorted(set(moved) - open_sites)}")
    for dy, dz in moved.values():
        if abs(dy) + radius >= 0.5 * py or abs(dz) + radius >= 0.5 * pz:
            raise ValueError("a shifted aperture must stay inside its cell")
    ms = [m for m, _ in open_sites]
    ns = [n for _, n in open_sites]
    shapes = []
    for m in range(min(ms) - margin, max(ms) + margin + 1):
        for n in range(min(ns) - margin, max(ns) + margin + 1):
            lower = (start, (m - 0.5) * py, (n - 0.5) * pz)
            upper = (end, (m + 0.5) * py, (n + 0.5) * pz)
            if (m, n) in open_sites:
                dy, dz = moved.get((m, n), (0.0, 0.0))
                shapes.append(
                    ShapeParams(
                        "aperture3d",
                        axis="x",
                        center_coords=(m * py + dy, n * pz + dz),
                        vertices=((start, radius), (end, radius)),
                        lower_bound=lower,
                        upper_bound=upper,
                    )
                )
            else:
                shapes.append(
                    ShapeParams(
                        "cuboid",
                        midpoint=tuple(
                            0.5 * (a + b) for a, b in zip(lower, upper, strict=True)
                        ),
                        side_lengths=tuple(
                            b - a for a, b in zip(lower, upper, strict=True)
                        ),
                    )
                )
    return ObjectParams.union(shapes, potential)


def _lattice(centres: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """``(2, M)`` the lattice sites of aperture centres, relative to the first."""
    scaled = (centres - centres[:, :1]) / pitch[:, None]
    sites = np.rint(scaled)
    if not np.allclose(scaled, sites, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"the apertures are not on the kernel's lattice of pitch {tuple(pitch)} m"
        )
    return sites.astype(np.int64)


@dataclass
@method(
    equations={
        "kick": r"\Delta c_i = \sum_{j \ne i} K(\mathbf m_i - \mathbf m_j)\, I_j",
        "edge": r"\Delta c_i^\mathrm{edge} = \sum_{s \notin \mathrm{grid}} M(\mathbf m_i - \mathbf s)",
        "kernel": r"K(\mathbf m) = \frac{c_\mathbf m^\mathrm{lit} - c_\mathbf m^\mathrm{vacuum}}{I_0}, \qquad M(\mathbf m) = c_\mathbf m^\mathrm{closed} - c_\mathbf m^\mathrm{vacuum}",
    },
    assumptions=(
        r"$c = (y, y', z, z')$ the centroid of a beamlet at the exit plane; $\mathbf m$ lattice offsets in pitches; $K = M = 0$ beyond the measured offsets",
        r"Poisson's equation is linear in the space charge for fixed electrodes: the beamlets' fields add; the neighbours' shapes answering back are left out (second order)",
        r"a closed aperture changes the vacuum field by $M$ wherever it is, and closed apertures add (first order)",
        r"the kernel's sign and symmetry follow the measured array: mirrored at a symmetry plane, $y$ components odd in $m$, $z$ components odd in $n$",
    ),
)
class NeighbourKernel:
    """The kick of a beamlet per ampere of a neighbour, and per missing aperture.

    Attributes:
        pitch: ``(p_y, p_z)`` the lattice pitch (m).
        offsets: ``(2, K)`` the lattice offsets ``(m, n)`` of the kernel's columns.
        kick: ``(4, K)`` the change of the centroid (`beamtracer.steering.CENTROID`)
            per ampere of the beamlet at each offset (m/A, rad/A).
        missing: ``(4, K)`` the change of the centroid by a closed aperture at each
            offset, in the vacuum field (m, rad).
    """

    pitch: tuple[float, float]
    offsets: np.ndarray
    kick: np.ndarray
    missing: np.ndarray

    def __post_init__(self) -> None:
        """Check the shapes; the offset ``(0, 0)`` (the beamlet itself) is left out."""
        self.pitch = tuple(float(p) for p in to_unit(self.pitch, "m", "pitch"))  # type: ignore[assignment]
        self.offsets = np.asarray(self.offsets, dtype=np.int64).reshape(2, -1)
        count = self.offsets.shape[1]
        self.kick = np.asarray(self.kick, dtype=float).reshape(4, count)
        self.missing = np.asarray(self.missing, dtype=float).reshape(4, count)
        if np.any(np.all(self.offsets == 0, axis=0)):
            raise ValueError("the kernel has no entry at the offset (0, 0)")
        if len({tuple(o) for o in self.offsets.T}) != count:
            raise ValueError("the kernel's offsets repeat")

    @property
    def reach(self) -> int:
        """The largest offset of the kernel in either direction (pitches)."""
        return int(np.max(np.abs(self.offsets)))

    def _table(self, values: np.ndarray) -> np.ndarray:
        """``(4, 2R + 1, 2R + 1)`` the values on the offsets ``-R .. R``, zero elsewhere."""
        r = self.reach
        table = np.zeros((4, 2 * r + 1, 2 * r + 1))
        table[:, self.offsets[0] + r, self.offsets[1] + r] = values
        return table

    def _sum(self, values: np.ndarray, sites: np.ndarray, sources: np.ndarray):
        """``(4, M, S)`` the kernel ``values`` of each site from each source site."""
        r = self.reach
        dm = sites[0][:, None] - sources[0][None, :]
        dn = sites[1][:, None] - sources[1][None, :]
        inside = (np.abs(dm) <= r) & (np.abs(dn) <= r)
        table = self._table(values)
        return np.where(
            inside, table[:, np.clip(dm + r, 0, 2 * r), np.clip(dn + r, 0, 2 * r)], 0.0
        )

    def kicks(
        self, grid: ApertureGrid, currents: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """``(4, M)`` the centroid change of every aperture's beamlet by its neighbours.

        ``currents`` ``(M,)`` the current of each aperture's beamlet (A), e.g. from
        `beamtracer.apertures.SourceMap.current`.
        """
        current = np.asarray(currents, dtype=float)
        if current.shape != (len(grid),):
            raise ValueError(f"{current.size} currents for {len(grid)} apertures")
        sites = _lattice(grid.centres, np.array(self.pitch))
        return np.einsum("cij,j->ci", self._sum(self.kick, sites, sites), current)

    def edge_kicks(self, grid: ApertureGrid) -> np.ndarray:
        """``(4, M)`` the centroid change by the solid plate around the grid.

        Every lattice site within the kernel's reach of an aperture that is not one of the
        grid's is a closed aperture.
        """
        sites = _lattice(grid.centres, np.array(self.pitch))
        r = self.reach
        ms = np.arange(sites[0].min() - r, sites[0].max() + r + 1)
        ns = np.arange(sites[1].min() - r, sites[1].max() + r + 1)
        mm, nn = np.meshgrid(ms, ns, indexing="ij")
        every = np.vstack([mm.ravel(), nn.ravel()])
        taken = {tuple(s) for s in sites.T}
        closed = every[:, [tuple(s) not in taken for s in every.T]]
        return self._sum(self.missing, sites, closed).sum(axis=2)

    def to_dataset(self) -> xr.Dataset:
        """The kernel over ``component`` and ``offset``, with the offsets ``m`` and ``n``."""
        return xr.Dataset(
            {
                "kick": (("component", "offset"), self.kick),
                "missing": (("component", "offset"), self.missing),
            },
            coords={
                "component": list(CENTROID),
                "m": ("offset", self.offsets[0]),
                "n": ("offset", self.offsets[1]),
            },
            attrs={"pitch_y": self.pitch[0], "pitch_z": self.pitch[1]},
        )

    @classmethod
    def from_dataset(cls, data: xr.Dataset) -> NeighbourKernel:
        """The kernel of `to_dataset`."""
        return cls(
            (float(data.attrs["pitch_y"]), float(data.attrs["pitch_z"])),
            np.vstack([data["m"].values, data["n"].values]),
            data["kick"].transpose("component", "offset").values,
            data["missing"].transpose("component", "offset").values,
        )


def aperture_beamlets(model: BeamOptics, plane: float) -> xr.Dataset:
    """The beamlet through every aperture at the plane ``x = plane``, after a run.

    The beams named by `aperture_beam_name` that cross the plane, over the dim
    ``aperture`` with their lattice sites ``m`` and ``n``: ``centroid`` and ``shape``
    (`beamtracer.steering.CENTROID`, `beamtracer.steering.SHAPE`), the rms emittances
    ``emittance_y`` and ``emittance_z`` (m rad, of ``(y, y')`` and ``(z, z')`` about the
    centroid) and the ``current`` crossing (A; with symmetry planes, the part of the
    beamlet in the domain). Weighted by the current of each crossing, or equally for a
    current-free test beamlet.
    """
    hits = model.plane(plane)
    sites, rows = [], []
    for index, name in enumerate(model.species_names):
        site = _site(name)
        keep = (hits.species == index) & (hits.direction > 0)
        if site is None or not keep.any():
            continue
        centroid, shape, current = plane_centroid(hits, index)
        weight = np.abs(hits.current[keep])
        if weight.sum() <= 0.0:
            weight = np.ones_like(weight)
        point, velocity = hits.point[:, keep], hits.velocity[:, keep]
        emittance = []
        for axis in (1, 2):
            position = point[axis] - np.average(point[axis], weights=weight)
            slope = velocity[axis] / velocity[0]
            slope = slope - np.average(slope, weights=weight)
            moments = np.cov(np.vstack([position, slope]), aweights=weight, bias=True)
            emittance.append(float(np.sqrt(max(np.linalg.det(moments), 0.0))))
        sites.append(site)
        rows.append((centroid, shape, emittance, current))
    count = len(sites)
    return xr.Dataset(
        {
            "centroid": (
                ("aperture", "component"),
                np.reshape([r[0] for r in rows], (count, 4)),
            ),
            "shape": (
                ("aperture", "shape_component"),
                np.reshape([r[1] for r in rows], (count, 4)),
            ),
            "emittance_y": ("aperture", [r[2][0] for r in rows], {"units": "m rad"}),
            "emittance_z": ("aperture", [r[2][1] for r in rows], {"units": "m rad"}),
            "current": ("aperture", [r[3] for r in rows], {"units": "A"}),
        },
        coords={
            "m": ("aperture", np.array([s[0] for s in sites], dtype=np.int64)),
            "n": ("aperture", np.array([s[1] for s in sites], dtype=np.int64)),
            "component": list(CENTROID),
            "shape_component": list(SHAPE),
        },
    )


def _centroids(
    config: BeamOpticsConfig, plane: float
) -> dict[tuple[int, int], np.ndarray]:
    """The exit centroid of the beamlet through every named aperture that crosses."""
    model = BeamOptics(config)
    model.run()
    data = aperture_beamlets(model, plane)
    return {
        (int(m), int(n)): centroid
        for m, n, centroid in zip(
            data.m.values, data.n.values, data.centroid.values, strict=True
        )
    }


def _mirrored(
    sites: list[tuple[int, int]], values: np.ndarray, planes: Sequence[str]
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """The kernel on the offsets mirrored at the symmetry planes ``y_min`` and ``z_min``."""
    columns = dict(zip(sites, values.T, strict=True))
    for plane, axis, odd in (("y_min", 0, (0, 1)), ("z_min", 1, (2, 3))):
        if plane not in planes:
            continue
        for site, value in list(columns.items()):
            if site[axis] == 0:
                value = value.copy()
                value[list(odd)] = 0.0  # on the plane: no push across it
                columns[site] = value
                continue
            image = list(site)
            image[axis] = -site[axis]
            flipped = value.copy()
            flipped[list(odd)] *= -1.0
            columns[(image[0], image[1])] = flipped
    keys = sorted(columns)
    return keys, np.array([columns[k] for k in keys]).T


def neighbour_kernel(
    build: Callable[[str], BeamOpticsConfig],
    current: float,
    pitch: Sequence[float],
    plane: float,
) -> NeighbourKernel:
    """Measure the kick of a beamlet per ampere of a neighbour, and per closed aperture.

    Args:
        build: Returns the configuration of a small array of apertures for a case of
            `CASES`: ``"vacuum"``, no beam carries current; ``"lit"``, only the beamlet
            of the centre aperture (site ``(0, 0)``, on the ``x`` axis) carries its
            current; ``"closed"``, the centre aperture is closed and no beam carries
            current. The beams through the apertures are named by `aperture_beam_name`
            (the others, current-free, are test beamlets); the plates can come from
            `aperture_plate`. The configuration records ``plane`` and may have the
            symmetry planes ``y_min`` and ``z_min`` through the centre aperture.
        current: The lit beamlet's current (A), all of it, also where only a part of it
            is in a domain with symmetry planes.
        pitch: ``(p_y, p_z)`` the lattice pitch (m).
        plane: The exit plane ``x`` (m).

    Runs three models.
    """
    if current <= 0.0:
        raise ValueError("the lit beamlet's current must be positive")
    found = {case: _centroids(build(case), plane) for case in CASES}
    planes = build("vacuum").symmetry_planes
    vacuum = found["vacuum"]
    sites = sorted(s for s in vacuum if s != (0, 0))
    for case in ("lit", "closed"):
        lost = [s for s in sites if s not in found[case]]
        if lost:
            raise ValueError(f"no test beamlet of {lost} crosses the plane in {case!r}")
    kick = np.array([(found["lit"][s] - vacuum[s]) / current for s in sites]).T
    missing = np.array([found["closed"][s] - vacuum[s] for s in sites]).T
    keys, kick = _mirrored(sites, kick, planes)
    _, missing = _mirrored(sites, missing, planes)
    return NeighbourKernel(tuple(pitch), np.array(keys).T, kick, missing)  # type: ignore[arg-type]
