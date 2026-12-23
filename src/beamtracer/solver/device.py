"""The device a trace runs on: the host (NumPy) or a CUDA GPU (CuPy).

The compiled kernels run their CUDA versions on CuPy arrays, so a tracer with
``device="gpu"`` keeps the positions, velocities, fields and buffers of a trace on the
device and copies back only the results (the node charges, the statuses, the plane
crossings, selected and sorted there). The field solve and the mesh stay on the host.

A GPU trace runs in single precision unless asked otherwise: float64 runs at 1/64 of the
float32 rate on consumer GPUs. Its kernel then works in cell units (`TraceUnits`).

Nothing of CuPy is imported until a GPU trace is asked for, so the package runs without
it; a GPU trace without it raises a ``ValueError`` that names the missing kernel.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from simgeometry.solid_records import scale_records

__all__ = [
    "DEVICES",
    "PRECISIONS",
    "SINGLE_SLABS",
    "BeamStart",
    "KeptStart",
    "TraceUnits",
    "array_module",
    "gpu_available",
    "plane_records",
    "start_electrodes",
    "trace_precision",
]

#: The devices a tracer takes: the host CPU, or a CUDA GPU through CuPy.
DEVICES = ("cpu", "gpu")

#: The precisions of a trace: the host tracers take ``"float64"`` alone.
PRECISIONS = ("float64", "float32")

#: The charge grids that the threads of a single-precision trace share out: a float sum of
#: ``N`` equal charges stops growing at ``N = 2**24``, and fewer threads meet at a node.
SINGLE_SLABS = 8


@functools.cache
def gpu_available() -> bool:
    """Whether CuPy finds a CUDA device (a GPU trace needs it).

    False with cunumpy's fake CuPy (``CUNUMPY_FAKE_CUPY``): it stands in for the arrays
    of the CuPy code paths on the host and cannot compile a CUDA kernel.

    Examples:
        >>> isinstance(gpu_available(), bool)
        True
    """
    try:
        cupy = importlib.import_module("cupy")
    except ImportError:
        return False
    if getattr(cupy, "__cunumpy_fake__", False):
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except (cupy.cuda.runtime.CUDARuntimeError, OSError, RuntimeError):
        return False


def array_module(device: str) -> Any:
    """Return the array module of ``device``: NumPy, or CuPy for ``"gpu"``.

    Raises:
        ValueError: If the device is not one of `DEVICES`.
        ImportError: If ``"gpu"`` is asked for without CuPy.
    """
    if device == "cpu":
        return np
    if device == "gpu":
        return importlib.import_module("cupy")
    raise ValueError(f"device must be one of {DEVICES}, got {device!r}")


def trace_precision(device: str, precision: str | None) -> str:
    """The precision of a trace on ``device``: ``None`` is float32 on the GPU, else float64.

    Raises:
        ValueError: If it is not one of `PRECISIONS`, or float32 on the host.

    Examples:
        >>> trace_precision("cpu", None), trace_precision("gpu", None)
        ('float64', 'float32')
    """
    if precision is None:
        return "float32" if device == "gpu" else "float64"
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision == "float32" and device != "gpu":
        raise ValueError("a float32 trace needs the GPU tracer (device 'gpu')")
    return precision


def array_module_of(array: Any) -> Any:
    """The module of ``array``: NumPy, or CuPy for a device array."""
    return np if isinstance(array, np.ndarray) else importlib.import_module("cupy")


@dataclass(frozen=True)
class TraceUnits:
    """The units a compiled trace computes in: SI in double precision, cells in single.

    In single precision lengths are in cells from ``origin``, velocities in the speed that
    the largest charge-to-mass ratio gains over one volt (times ``sqrt(2)``) and currents
    in the largest one. The square of an electron's SI acceleration overflows a float32
    above about 1e8 V/m; in these units every quantity is within a few powers of
    ten of one, and the nodes are whole numbers.

    Attributes:
        dtype: The kernel's type of real numbers.
        length: Unit of length [m].
        speed: Unit of velocity [m/s].
        current: Unit of the trajectories' currents.
        origin: The point at zero, one coordinate per axis [m].
    """

    dtype: Any = np.float64
    length: float = 1.0
    speed: float = 1.0
    current: float = 1.0
    origin: tuple[float, ...] = (0.0, 0.0, 0.0)

    @classmethod
    def cells(
        cls,
        h: float,
        origin: tuple[float, ...],
        charge_to_mass: Any,
        current: Any,
    ) -> TraceUnits:
        """The single-precision units of a beam on a mesh of spacing ``h`` [m]."""
        ratio = float(abs(charge_to_mass).max()) if charge_to_mass.size else 0.0
        largest = float(abs(current).max()) if current.size else 0.0
        return cls(
            np.float32, float(h), ratio**0.5 or 1.0, largest or 1.0,
            tuple(map(float, origin)),
        )  # fmt: skip

    @property
    def single(self) -> bool:
        """Whether the trace runs in single precision, in cell units."""
        return self.dtype == np.float32

    def position(self, value: Any, axis: int) -> Any:
        """Coordinates [m] along ``axis`` in these units."""
        return (value - self.origin[axis]) / self.length if self.single else value

    def _column(self, x: Any) -> Any:
        return array_module_of(x).asarray(self.origin)[:, None]

    def positions(self, x: Any) -> Any:
        """Points ``(3, n)`` [m] in these units."""
        return (x - self._column(x)) / self.length if self.single else x

    def points(self, x: Any) -> Any:
        """Points ``(3, n)`` in these units, back in [m]."""
        return x * self.length + self._column(x) if self.single else x

    def solids(self, records: np.ndarray) -> np.ndarray:
        """Records of solids (`simgeometry.solid_records`) in these units."""
        if not self.single:
            return records
        x, y, z = self.origin
        return scale_records(records, (x, y, z), self.length)

    def boxes(self, patch_real: np.ndarray, ndim: int) -> np.ndarray:
        """The patches' origins, spacings and extents ``(P, 3 ndim + 1)`` in these units."""
        if not self.single:
            return patch_real
        out = patch_real.copy()
        for axis in range(ndim):
            for column in (axis, ndim + 1 + axis, 2 * ndim + 1 + axis):
                out[:, column] = self.position(patch_real[:, column], axis)
        out[:, ndim] /= self.length
        return out

    @property
    def ratio(self) -> float:
        """The factor of a charge-to-mass ratio [C/kg] acting on a field in [V/m]."""
        return self.length / self.speed**2

    @property
    def time(self) -> float:
        """The unit of time [s]."""
        return self.length / self.speed


@dataclass(frozen=True)
class BeamStart:
    """A beam at the start of a trace: arrays on the tracer's device, in its units.

    The field does not enter, so it is the same in every trace of the beam. A trace works
    on copies of what the kernel writes (`BeamStart.states`).
    """

    units: TraceUnits
    x: Any
    v: Any
    #: The charge-to-mass ratios and the signed currents, of the kernel's real type.
    qm: Any
    dq: Any
    #: The currents [A] and the species, for the plane crossings.
    current: Any
    species: Any
    status: Any
    electrode: Any
    #: The trajectories that do not start in an electrode.
    active: Any
    cells: Any
    subcells: Any

    def states(self) -> tuple[Any, Any, Any, Any]:
        """Copies of the positions, velocities, statuses and electrodes."""
        return tuple(a.copy() for a in (self.x, self.v, self.status, self.electrode))  # type: ignore[return-value]


class KeptStart:
    """The start of the beam traced last, kept on the GPU.

    A Vlasov iteration traces one beam many times; it is then moved to the device once.
    The host arrays of a kept beam are made read-only: changing them in place, which a
    kept start would miss, raises an error. A trace of other arrays replaces the start.
    """

    _FIELDS = ("position", "velocity", "charge", "mass", "current", "species")

    def __init__(self) -> None:
        """Keep nothing yet."""
        self._arrays: tuple[np.ndarray, ...] = ()
        self._settings: tuple[Any, ...] = ()
        self._start: BeamStart | None = None
        #: Whether the trajectories are ordered by their steps (`order`).
        self.ordered = False

    def get(
        self, particles: Any, settings: tuple[Any, ...], make: Callable[[], BeamStart]
    ) -> BeamStart:
        """The kept start of ``particles`` with these ``settings``, or a new one."""
        arrays = tuple(getattr(particles, name) for name in self._FIELDS)
        same = len(self._arrays) == len(arrays) and all(
            a is b for a, b in zip(arrays, self._arrays, strict=True)
        )
        if self._start is None or not same or settings != self._settings:
            self._start = None  # frees the memory of the old one first
            self.ordered = False
            self._start = make()
            self._arrays, self._settings = arrays, settings
            for array in arrays:
                array.flags.writeable = False
        return self._start

    def order(self, steps: Any) -> None:
        """Order the trajectories of the kept beam by their ``steps`` in a trace.

        The threads of a GPU run in groups of 32 that end with their longest trajectory:
        neighbours of equal length leave none waiting. The longest come first, so that
        none of them starts last.
        """
        if self._start is None or self.ordered:
            return
        active = self._start.active
        longest_first = array_module_of(active).argsort(-steps[active])
        self._start = replace(self._start, active=active[longest_first])
        self.ordered = True


def start_electrodes(
    index: tuple[Any, ...], cells: Any, subcells: Any, parts: int
) -> tuple[Any, Any]:
    """The electrodes at points given by their fractional cell ``index`` on each axis.

    As the kernels test the end of a step: from the sub-cells of the cells that touch an
    electrode (`BeamTracer._electrode_lookup`). Returns the electrode of every point (-1:
    none) and the points off the mesh or in a sub-cell cut by a surface, left to the
    electrodes' own test.
    """
    module = array_module_of(cells)
    base = [
        module.clip(s.astype(np.int64), 0, n - 1)
        for s, n in zip(index, cells.shape, strict=True)
    ]
    cell = cells[tuple(base)]
    found = module.full(cell.shape, -1, dtype=np.int64)
    near = module.flatnonzero(cell >= 0)
    if near.size:
        at = cell[near]
        for s, i in zip(index, base, strict=True):
            part = ((s[near] - i[near]) * parts).astype(np.int64)
            at = at * parts + module.clip(part, 0, parts - 1)
        found[near] = subcells[at]
    # points off the mesh have no cell (one on a face may be off it by rounding)
    for s, n in zip(index, cells.shape, strict=True):
        found[(s < -1e-9) | (s > n + 1e-9)] = -2
    cut = module.flatnonzero(found == -2)
    found[cut] = -1
    return found, cut


def plane_records(
    hits: Any, counts: Any, current: Any, species: Any, units: TraceUnits
) -> tuple[np.ndarray, ...]:
    """The crossings of one plane in the order of the steps, made on the device.

    Args:
        hits: The kernel's records ``(n, capacity, 8)`` of the plane.
        counts: The crossings of every trajectory, ``(n,)``.
        current: The current of every trajectory, on the device of ``hits``.
        species: The species of every trajectory, there too.
        units: The units of the records.

    Returns:
        The points and velocities ``(3, crossings)`` in SI units, the currents, the
        species and the directions (+1 or -1) of the crossings, on the host.
    """
    module = array_module_of(hits)
    k, c = module.nonzero(module.arange(hits.shape[1])[None, :] < counts[:, None])
    record = hits[k, c]
    # nonzero lists the trajectories in order, and the sort is stable
    order = module.argsort(record[:, 7].astype(np.int32), kind="stable")
    k, record = k[order], record[order].T.astype(np.float64)
    columns = (
        units.points(record[0:3]),
        record[3:6] * units.speed,
        current[k],
        species[k].astype(np.int32),
        record[6].astype(np.int8),
    )
    if module is np:
        return columns
    return tuple(module.asnumpy(module.ascontiguousarray(a)) for a in columns)
