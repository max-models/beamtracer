"""The magnets of the grids: their field as a map and the kicks they give the beamlets.

The magnets are any object with ``magnetic_field(points)``, B [T] at points ``(3, n)``
[m], as `simgeometry.magnets.Magnets`. `magnet_field_map` samples it for
`beamtracer.config.FieldMapParams`, over one aperture cell or over a layout. A weak
transverse field turns a beamlet by its integral along the beam, wherever it lies, so
`magnet_kicks` takes the integrals of `field_integrals` and the steering coefficients
that `beamtracer.steering.steering_response` measured with uniform fields.

The integral misses what an electric lens does with a beamlet the field has already moved.
Where the field changes sign across a lens, as with magnets in a grid, the two integrals
nearly cancel and what is missed can exceed their sum. There, measure the answer to the
map itself: give `steering_response` a perturbation that sets the ``strength`` of
`magnet_field_map`; a row with the opposite magnets has the opposite kick.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_data import FieldMap

from beamtracer.steering import SteeringResponse

__all__ = ["field_integrals", "magnet_field_map", "magnet_kicks"]

_AXES = ("x", "y", "z")
#: The centroid's slopes that `magnet_kicks` returns, in the order of its columns.
_SLOPES = ("y_slope", "z_slope")


def _samples(lower: float, upper: float, spacing: float) -> np.ndarray:
    """Evenly spaced points from ``lower`` to ``upper``, no further apart than ``spacing``."""
    # a whole number of spacings must not gain one by rounding
    count = int(np.ceil((upper - lower) / spacing * (1.0 - 1e-6))) + 1
    return np.linspace(lower, upper, max(count, 2))


def magnet_field_map(
    magnets: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    spacing: float | Sequence[float],
    strength: float = 1.0,
) -> FieldMap:
    """Sample the field of magnets on a regular grid, as a map that `BeamOptics` reads.

    Args:
        magnets: ``magnetic_field(points)`` gives B [T] at points ``(3, n)`` [m].
        lower: The box's lower corner ``(x, y, z)`` [m].
        upper: Its upper corner.
        spacing: The largest distance [m] between the nodes, or one per axis.
        strength: A factor on B, e.g. a perturbation of
            `beamtracer.steering.steering_response`.

    The box has to cover the grid of the run: the map refuses points outside it (it
    is widened by one part in 1e9, for the rounding of the grid's nodes).
    """
    low, high = np.asarray(lower, float), np.asarray(upper, float)
    step = np.broadcast_to(np.asarray(spacing, float), (3,))
    if (
        low.shape != (3,)
        or high.shape != (3,)
        or not np.all(np.isfinite([low, high]))
        or not np.all(low < high)
    ):
        raise ValueError(
            f"the box needs (x, y, z) with lower < upper: {lower}, {upper}"
        )
    if not np.all(step > 0.0):
        raise ValueError(f"spacing must be positive, got {spacing}")
    margin = 1e-9 * (high - low)
    axes = [
        _samples(a, b, h) for a, b, h in zip(low - margin, high + margin, step, strict=True)
    ]  # fmt: skip
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.stack([c.ravel() for c in mesh])
    b = np.asarray(xp.to_numpy(magnets.magnetic_field(xp.asarray(points))), float)
    b = b * strength
    if not np.all(np.isfinite(b)):
        raise ValueError("the magnets' field is not finite everywhere in the box")
    return FieldMap.from_arrays(
        dict(zip(_AXES, axes, strict=True)),
        {
            f"b_field_{axis}": component.reshape(mesh[0].shape)
            for axis, component in zip(_AXES, b, strict=True)
        },
        source="beamtracer.magnets.magnet_field_map",
        outside="error",
    )


def field_integrals(
    field_map: FieldMap,
    points: np.ndarray,
    x_min: float,
    x_max: float,
    spacing: float,
) -> np.ndarray:
    """``(N, 2)``: ``int B_y dx`` and ``int B_z dx`` [T m] along ``x`` through each point.

    Args:
        field_map: A 3D cartesian map with a magnetic field.
        points: ``(N, 2)`` the ``(y, z)`` of the lines, e.g. the aperture centres.
        x_min: Where the integral starts [m]: the emission surface, since a field
            upstream of it does not turn the beam.
        x_max: Where it ends: where the field has decayed, or the plane of the kick.
        spacing: The largest distance [m] between the samples (trapezoidal rule).
    """
    lines = np.atleast_2d(np.asarray(points, float))
    if lines.ndim != 2 or lines.shape[1] != 2 or not np.all(np.isfinite(lines)):
        raise ValueError(f"points must be finite (N, 2) of (y, z), got {points}")
    if not x_min < x_max:
        raise ValueError(f"the integral needs x_min < x_max, got {x_min}, {x_max}")
    if not spacing > 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if field_map.dims != _AXES or field_map.frame != "cartesian":
        raise ValueError("field_integrals needs a 3D cartesian map")
    if not len(lines):
        return np.zeros((0, 2))
    ends = np.array([[x_min, *lines.min(axis=0)], [x_max, *lines.max(axis=0)]])
    for axis, name in enumerate(_AXES):
        nodes = field_map.dataset[name].values
        slack = 1e-9 * (nodes[-1] - nodes[0])
        if ends[0, axis] < nodes[0] - slack or ends[1, axis] > nodes[-1] + slack:
            raise ValueError(
                f"the map spans {name} = {nodes[0]:g} to {nodes[-1]:g} m, the integral "
                f"needs {ends[0, axis]:g} to {ends[1, axis]:g} m"
            )
    x = _samples(x_min, x_max, spacing)
    shape = (x.size, len(lines))
    b = field_map.evaluate(
        (
            np.broadcast_to(x[:, None], shape),
            np.broadcast_to(lines[:, 0], shape),
            np.broadcast_to(lines[:, 1], shape),
        ),
        "magnetic",
    )[..., 1:]
    return np.sum(0.5 * (b[1:] + b[:-1]) * np.diff(x)[:, None, None], axis=0)


@method(
    equations={
        "momentum": r"\Delta p_y = -q \int B_z\, dx, \qquad \Delta p_z = q \int B_y\, dx",
        "kick": r"\Delta c = \sum_{j \in \{B_y, B_z\}} \frac{1}{L} \frac{\partial c}{\partial B_j} \int B_j\, dx, \qquad c \in \{y', z'\}",
    },
    assumptions=(
        r"first order in the field: the deflection stays small and $B$ does not vary across the beamlet",
        r"the integral turns the beamlet wherever the field lies; $B_x$ and what an electric lens does with a beamlet the field has moved are left out, which matters where the integral nearly cancels across a lens",
        "exit slopes only: the exit position also depends on where along x the field is",
    ),
)
def magnet_kicks(
    response: SteeringResponse, box_length: float, integrals: np.ndarray
) -> np.ndarray:
    """``(N, 2)``: the change of ``(y', z')`` [rad] of each beamlet from the magnets.

    Args:
        response: From `beamtracer.steering.steering_response` with perturbations
            ``"B_y"`` and ``"B_z"`` [T], uniform fields in a box of ``box_length``
            along ``x``. A component whose integrals are all zero may be missing.
        box_length: That length [m].
        integrals: ``(N, 2)`` from `field_integrals` [T m].
    """
    values = np.atleast_2d(np.asarray(integrals, float))
    if values.ndim != 2 or values.shape[1] != 2 or not np.all(np.isfinite(values)):
        raise ValueError(f"integrals must be finite (N, 2), got {integrals}")
    if not box_length > 0.0:
        raise ValueError(f"box_length must be positive, got {box_length}")
    kicks = np.zeros_like(values)
    for column, name in enumerate(("B_y", "B_z")):
        if not np.any(values[:, column]):
            continue
        if name not in response.names:
            raise KeyError(f"the response has no perturbation {name!r}")
        coefficient = np.array([response.coefficient(c, name) for c in _SLOPES])
        kicks += np.outer(values[:, column], coefficient) / box_length
    return kicks
