"""How a beamlet is steered: its exit centroid's answer to weak transverse perturbations.

Over the width of one beamlet the field of a neighbour, of a magnet or of a displaced
aperture is almost uniform: a dipole, which turns the beamlet without changing its shape,
to first order. So a beamlet answers to such perturbations with a few numbers, the
derivatives of its exit centroid ``(y, y', z, z')`` with respect to each perturbation, and
the answers to several perturbations add.

`steering_response` measures them by central differences: the caller builds the
configuration of the beamlet for given perturbation values (an aperture moved by an
offset, a `beamtracer.config.UniformField` in a gap, ...), and every perturbation is
run at plus and minus its step about the unperturbed beamlet. `SteeringResponse` holds
the derivatives, the second differences and the change of the beamlet's shape, which
tell how far the first order holds.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr
from methodcard import method

from beamtracer.config import BeamOpticsConfig
from beamtracer.model import BeamOptics
from beamtracer.solver.tracer import PlaneHits

__all__ = [
    "CENTROID",
    "SHAPE",
    "SteeringResponse",
    "plane_centroid",
    "steering_response",
]

#: The components of a beamlet's centroid: positions (m) and slopes ``v_y / v_x``,
#: ``v_z / v_x`` (rad).
CENTROID = ("y", "y_slope", "z", "z_slope")
#: The components of a beamlet's shape about its centroid: rms sizes (m) and rms slopes
#: (rad).
SHAPE = ("rms_y", "rms_y_slope", "rms_z", "rms_z_slope")


def plane_centroid(
    hits: PlaneHits, species: int | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """The centroid and shape of a 3D beamlet's forward crossings of a plane.

    Returns ``(centroid, shape, current)``: ``centroid`` ``(y, y', z, z')`` and ``shape``
    the rms about it (`CENTROID`, `SHAPE`), weighted by the absolute current of each
    crossing, of one species (by index) or of all, and the current they carry (A).
    Crossings that carry no current at all (a test beamlet) are weighted equally.
    """
    keep = hits.direction > 0
    if species is not None:
        keep &= hits.species == species
    if not keep.any():
        raise ValueError(f"no beam crosses the plane x = {hits.position_x}")
    weight = np.abs(hits.current[keep])
    if weight.sum() <= 0.0:
        weight = np.ones_like(weight)
    point, velocity = hits.point[:, keep], hits.velocity[:, keep]
    values = np.vstack(
        [
            point[1],
            velocity[1] / velocity[0],
            point[2],
            velocity[2] / velocity[0],
        ]
    )
    centroid = np.average(values, axis=1, weights=weight)
    shape = np.sqrt(
        np.average((values - centroid[:, None]) ** 2, axis=1, weights=weight)
    )
    return centroid, shape, float(np.sum(hits.current[keep]))


@dataclass
@method(
    equations={
        "first": r"\frac{\partial c_k}{\partial p_j} \approx \frac{c_k(+\delta_j) - c_k(-\delta_j)}{2 \delta_j}",
        "second": r"\frac{\partial^2 c_k}{\partial p_j^2} \approx \frac{c_k(+\delta_j) - 2 c_k(0) + c_k(-\delta_j)}{\delta_j^2}",
        "kick": r"\Delta c_k = \sum_j \frac{\partial c_k}{\partial p_j}\, p_j",
    },
    assumptions=(
        r"$c = (y, y', z, z')$ the current-weighted centroid of the beamlet's forward crossings of the exit plane; one perturbation $p_j$ at a time, the others zero",
        r"the kick of several perturbations is the sum of their first-order kicks: good while $|\partial^2 c / \partial p^2|\, |p| \ll |\partial c / \partial p|$",
    ),
)
class SteeringResponse:
    """The steering of a beamlet: its exit centroid's derivatives by each perturbation.

    Attributes:
        names: The perturbations, in the order of the columns.
        steps: ``(P,)`` the step of each perturbation's central difference.
        centroid: ``(4,)`` the unperturbed exit centroid (`CENTROID`).
        shape: ``(4,)`` the unperturbed rms sizes and slopes (`SHAPE`).
        first: ``(4, P)`` the derivatives of the centroid.
        second: ``(4, P)`` its second derivatives.
        shape_change: ``(4, P)`` the change of the shape over a step, the larger of the
            plus and minus runs, relative to the unperturbed shape.
        current: The unperturbed beamlet's current at the exit plane (A).
    """

    names: tuple[str, ...]
    steps: np.ndarray
    centroid: np.ndarray
    shape: np.ndarray
    first: np.ndarray
    second: np.ndarray
    shape_change: np.ndarray
    current: float

    def coefficient(self, component: str, perturbation: str) -> float:
        """The derivative of one centroid component (`CENTROID`) by one perturbation."""
        return float(
            self.first[CENTROID.index(component), self.names.index(perturbation)]
        )

    def kick(self, values: Mapping[str, float]) -> np.ndarray:
        """``(4,)`` the first-order change of the centroid for the perturbation ``values``."""
        unknown = set(values) - set(self.names)
        if unknown:
            raise KeyError(f"no response to {sorted(unknown)}; known: {self.names}")
        p = np.array([float(values.get(name, 0.0)) for name in self.names])
        return self.first @ p

    def to_dataset(self) -> xr.Dataset:
        """The response as a dataset over ``component`` and ``perturbation``."""
        coords = {
            "component": list(CENTROID),
            "perturbation": list(self.names),
            "shape_component": list(SHAPE),
        }
        return xr.Dataset(
            {
                "first": (("component", "perturbation"), self.first),
                "second": (("component", "perturbation"), self.second),
                "shape_change": (
                    ("shape_component", "perturbation"),
                    self.shape_change,
                ),
                "step": ("perturbation", self.steps),
                "centroid": ("component", self.centroid),
                "shape": ("shape_component", self.shape),
            },
            coords=coords,
            attrs={"current": self.current},
        )


def _run(
    build: Callable[[dict[str, float]], BeamOpticsConfig],
    values: dict[str, float],
    plane: float,
    species: str | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The exit centroid, shape and current of the beamlet built for ``values``."""
    model = BeamOptics(build(values))
    model.run()
    index = None if species is None else model.species_names.index(species)
    return plane_centroid(model.plane(plane), index)


def steering_response(
    build: Callable[[dict[str, float]], BeamOpticsConfig],
    steps: Mapping[str, float],
    plane: float,
    species: str | None = None,
) -> SteeringResponse:
    """Measure how the exit centroid of a beamlet answers to each perturbation.

    Args:
        build: Returns the beamlet's configuration for perturbation values, a mapping
            from every name of ``steps`` to its value (zero: unperturbed). The
            configuration must record the plane ``plane`` (``diagnostic_planes``); on a
            3D grid (the centroid needs ``z``).
        steps: The step of each perturbation's central difference, in its unit (m for
            an offset, V/m for a field, T for a magnetic field, ...): small enough for
            the answer to be linear, large enough to stand out of the sampling noise.
        plane: The exit plane ``x`` (m).
        species: The beam whose centroid is measured (by name), or all of them.

    Runs ``2 P + 1`` models: the beamlet unperturbed and each perturbation at its plus
    and minus step.
    """
    names = tuple(steps)
    if not names:
        raise ValueError("steering_response needs at least one perturbation")
    delta = np.array([float(steps[name]) for name in names])
    if np.any(delta <= 0.0):
        raise ValueError("every step must be positive")
    zero = dict.fromkeys(names, 0.0)
    centroid, shape, current = _run(build, zero, plane, species)
    count = len(names)
    first, second = np.zeros((4, count)), np.zeros((4, count))
    shape_change = np.zeros((4, count))
    for k, name in enumerate(names):
        plus = _run(build, {**zero, name: delta[k]}, plane, species)
        minus = _run(build, {**zero, name: -delta[k]}, plane, species)
        first[:, k] = (plus[0] - minus[0]) / (2.0 * delta[k])
        second[:, k] = (plus[0] - 2.0 * centroid + minus[0]) / delta[k] ** 2
        scale = np.where(shape > 0.0, shape, 1.0)
        shape_change[:, k] = (
            np.maximum(np.abs(plus[1] - shape), np.abs(minus[1] - shape)) / scale
        )
    return SteeringResponse(
        names, delta, centroid, shape, first, second, shape_change, current
    )
