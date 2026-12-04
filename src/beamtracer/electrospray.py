"""Electrospray emitters: the vacuum field of a hyperboloidal tip facing a plane.

`HyperboloidField` is the exact potential between a hyperboloid of revolution at a
voltage and a grounded plane, in prolate spheroidal coordinates, the standard model of the
field at an emitter tip. `tip_facing_plane` sets the beam tracer up with that geometry,
the tip an `simgeometry.EmitterTip2D` electrode and the exact potential on the open
faces, so the solved field can be checked against it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from methodcard import method

from beamtracer.config import BeamOpticsConfig, RefinementParams
from beamtracer.sections import (
    FieldBCs,
    FieldBoundaryCondition,
    GridParams,
    ObjectParams,
)


@method(
    equations={
        "coordinates": r"\eta = \frac{\sqrt{(s + c)^2 + r^2} - \sqrt{(s - c)^2 + r^2}}{2 c}, \qquad c = \frac{d}{\eta_0}, \qquad \eta_0 = \cos\theta = \sqrt{\frac{d}{d + R}}",
        "potential": r"\phi = V \frac{\operatorname{artanh} \eta}{\operatorname{artanh} \eta_0}",
        "apex_field": r"E_\mathrm{apex} = \frac{V}{R\, \eta_0 \operatorname{artanh} \eta_0} \approx \frac{2 V}{R \ln(4 d / R)} \quad (d \gg R)",
    },
    assumptions=(
        r"the tip is the whole hyperboloid sheet $\eta = \eta_0$ (apex radius $R$, asymptotic half-angle $\theta$ with $\tan^2\theta = R / d$), the plane $\eta = 0$ at distance $d$ from the apex",
        r"vacuum: Laplace's equation, no space charge",
        r"$s$ the distance from the plane toward the tip, $r$ the distance from the axis",
    ),
    references=(
        "E. W. Eyring, S. S. Mackeown and R. A. Millikan, Phys. Rev. 31, 900 (1928)",
        "M. Gamero-Castaño and J. Fernández de la Mora, J. Chem. Phys. 113, 815 (2000)",
    ),
)
class HyperboloidField:
    """The potential between a hyperboloidal tip at ``voltage`` and a grounded plane.

    ``apex_radius`` [m] is the tip's radius of curvature at the apex, ``gap`` [m] the
    distance from the apex to the plane and ``voltage`` [V] the tip's potential. The tip
    is the hyperboloid sheet whose centre lies on the plane, so its half-angle follows
    from the two lengths (`half_angle`).
    """

    def __init__(self, apex_radius: float, gap: float, voltage: float) -> None:
        """Store the geometry; compute the spheroidal coordinates of the tip."""
        if not apex_radius > 0.0 or not gap > 0.0:
            raise ValueError("the apex radius and the gap must be positive")
        self.apex_radius = float(apex_radius)
        self.gap = float(gap)
        self.voltage = float(voltage)
        #: The tip's spheroidal coordinate, cos of its half-angle.
        self.eta0 = float(np.sqrt(self.gap / (self.gap + self.apex_radius)))
        #: The distance of the foci from the plane.
        self.focus = self.gap / self.eta0

    @property
    def half_angle(self) -> float:
        """Return the asymptotic half-angle of the tip [deg]."""
        return float(np.degrees(np.arccos(self.eta0)))

    @property
    def apex_field(self) -> float:
        """Return the field strength at the apex [V/m]."""
        return abs(self.voltage) / (
            self.apex_radius * self.eta0 * np.arctanh(self.eta0)
        )

    def eta(self, s: Any, r: Any) -> np.ndarray:
        """Return the spheroidal coordinate at distance ``s`` from the plane, radius ``r``."""
        s, r, c = np.asarray(s, dtype=float), np.asarray(r, dtype=float), self.focus
        return (np.hypot(s + c, r) - np.hypot(s - c, r)) / (2.0 * c)

    def potential(self, s: Any, r: Any) -> np.ndarray:
        """Return the potential [V] at ``(s, r)``; ``voltage`` inside the tip."""
        eta = np.minimum(self.eta(s, r), self.eta0)
        return self.voltage * np.arctanh(eta) / np.arctanh(self.eta0)

    def axis_field(self, s: Any) -> np.ndarray:
        """Return the field strength [V/m] on the axis between the plane and the apex."""
        s = np.asarray(s, dtype=float)
        c = self.focus
        return abs(self.voltage) / (c * (1.0 - (s / c) ** 2) * np.arctanh(self.eta0))

    def expression(self, plane: float) -> str:
        """Return the potential as an expression of ``x`` and ``y`` (= ``r``) [V].

        For the tip pointing toward ``+x`` with the plane at ``x = plane``: a boundary
        value for the beam tracer's faces (`FieldBoundaryCondition.dirichlet`).
        """
        c, s = repr(self.focus), f"({plane!r} - x)"
        eta = f"(sqrt(({s} + {c})**2 + y**2) - sqrt(({s} - {c})**2 + y**2)) / (2 * {c})"
        return (
            f"{self.voltage!r} * atanh(Min({eta}, {self.eta0!r})) "
            f"/ atanh({self.eta0!r})"
        )


def tip_facing_plane(
    apex_radius: float,
    gap: float,
    voltage: float,
    *,
    height: float | None = None,
    cells: int = 20,
    levels: int = 4,
    **settings: Any,
) -> BeamOpticsConfig:
    """Return the beam tracer's configuration of a tip facing a grounded plane.

    The tip (`ObjectParams` of type ``"emitter_tip"``, at ``voltage``) stands on the
    axis from its base at ``x = 0`` to its apex at ``x = height`` (default ``gap``), the
    plane is the face ``x = height + gap`` and the other open faces (the base face and
    the outer radius, at half the length) hold the exact potential of `HyperboloidField`.
    The grid has ``cells`` cells across the radius, twice that along ``x``; ``levels``
    nested boxes, each twice as fine and half as large, refine the apex. ``settings``
    override fields of `BeamOpticsConfig` (e.g. ``beams``).
    """
    field = HyperboloidField(apex_radius, gap, voltage)
    height = gap if height is None else float(height)
    length = height + gap
    width = 0.5 * min(gap, height)
    expression = field.expression(length)
    defaults: dict[str, Any] = {
        "grid": GridParams(
            ndim=2,
            num_gridpoints=(2 * cells + 1, cells + 1),
            lower_bound=(0.0, 0.0),
            upper_bound=(length, 0.5 * length),
            coordinates="cylindrical",
        ),
        "bcs_field": FieldBCs(
            x_lower=FieldBoundaryCondition.dirichlet(expression),
            x_upper=FieldBoundaryCondition.dirichlet(0.0),
            y_lower=FieldBoundaryCondition.neumann(0.0),
            y_upper=FieldBoundaryCondition.dirichlet(expression),
        ),
        "objects": {
            "tip": ObjectParams(
                "emitter_tip",
                "dirichlet",
                voltage,
                axis=0,
                position=0.0,
                base=0.0,
                apex=height,
                apex_radius=apex_radius,
                half_angle=field.half_angle,
            )
        },
        "beams": [],
        "refinement": [
            RefinementParams(
                level,
                (height - width / 2 ** (level - 1), 0.0),
                (height + width / 2 ** (level - 1), width / 2 ** (level - 1)),
            )
            for level in range(1, levels + 1)
        ],
    }
    return BeamOpticsConfig(**{**defaults, **settings})
