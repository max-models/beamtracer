"""Electrospray emitters: the vacuum field of a hyperboloidal tip facing a plane.

`HyperboloidField` is the exact potential between a hyperboloid of revolution at a
voltage and a grounded plane, in prolate spheroidal coordinates, the standard model of the
field at an emitter tip. `tip_facing_plane` sets the beam tracer up with that geometry,
the tip an `simgeometry.EmitterTip2D` electrode and the exact potential on the open
faces, so the solved field can be checked against it. `apex_emission` launches the
ion beams of an emitter from the apex: a prescribed current shared by species
(`EmittedSpecies`, e.g. monomers, dimers and trimers of an ionic liquid).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from methodcard import method
from plasmacoll.units import convert_units, unit_field
from scipy import constants

from beamtracer.config import BeamOpticsConfig, ParticleBeam, RefinementParams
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


@dataclass(frozen=True)
class EmittedSpecies:
    """One ion species of an emitter: its share of the current.

    ``fraction`` of the emitted current, ``mass`` [u] and ``charge`` [e] (negative for
    anions); the mass takes Quantities or strings too (``"309.15 u"``).
    """

    name: str
    fraction: float
    mass: float = unit_field("u", 1.0)
    charge: float = 1.0

    def __post_init__(self) -> None:
        """Convert the mass and check the values."""
        convert_units(self)
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"the fraction must be in [0, 1], got {self.fraction}")
        if not self.mass > 0.0 or self.charge == 0.0:
            raise ValueError("an emitted species needs a positive mass and a charge")


@method(
    equations={
        "launch": r"\mathbf{x}_k = \mathbf{c} + (R + \delta)(\cos\alpha_k, \sin\alpha_k), \qquad \mathbf{v}_k = v_0 (\cos\alpha_k, \sin\alpha_k), \qquad \tfrac{1}{2} m v_0^2 = W_0",
        "bands": r"\cos\alpha_k = 1 - \left(k - \tfrac{1}{2}\right) \frac{1 - \cos\alpha_e}{N}, \qquad I_{s,k} = \frac{f_s I}{N}",
    },
    assumptions=(
        r"the emission is spread uniformly over the spherical cap of the apex within the polar angle $\alpha_e$ of the axis ($\mathbf{c}$ the centre of the apex circle, $R$ the apex radius): equal-area bands, one trajectory (ring) each, normal to the surface",
        r"the Taylor cone at the apex is not resolved: the cap, the start energy $W_0$ and the offset $\delta$ off the surface are inputs, to be fitted to measured beams",
        r"species $s$ carries the share $f_s$ of the current $I$; every species starts on the same bands",
    ),
)
def apex_emission(
    tip: ObjectParams,
    current: float,
    species: Sequence[EmittedSpecies],
    *,
    cap_angle: float = 10.0,
    energy: float = 1.0,
    offset: float | None = None,
    num_particles: int = 50,
) -> list[ParticleBeam]:
    """Return the beams emitted from the apex of an ``"emitter_tip"`` electrode.

    ``current`` [A] is the emitted current, shared by the ``species`` by their
    fractions (which sum to one). The trajectories start on the spherical cap of the
    apex within ``cap_angle`` [deg] of the axis, ``offset`` [m] (default 1% of the apex
    radius) off the surface, with ``energy`` [eV] along the normal, ``num_particles``
    rings per species carrying equal currents (see the method card). The tip's axis must
    be the axis of the cylindrical grid (``axis=0``, ``position=0``). One `ParticleBeam`
    per species, in the order given.
    """
    if tip.type != "emitter_tip":
        raise ValueError(f"emission needs an 'emitter_tip' electrode, not {tip.type!r}")
    if tip.axis != 0 or tip.position != 0.0:
        raise ValueError("the tip must lie on the axis (axis=0, position=0)")
    total = sum(s.fraction for s in species)
    if not species or abs(total - 1.0) > 1e-9:
        raise ValueError(f"the species' fractions must sum to 1, got {total}")
    if not 0.0 < cap_angle <= 90.0:
        raise ValueError(f"cap_angle must be in (0, 90] degrees, got {cap_angle}")
    if not current > 0.0 or not energy > 0.0 or num_particles < 1:
        raise ValueError("the current, the energy and num_particles must be positive")
    assert tip.apex is not None and tip.base is not None
    assert tip.apex_radius is not None
    radius = float(tip.apex_radius)
    offset = 0.01 * radius if offset is None else float(offset)
    direction = 1.0 if tip.apex > tip.base else -1.0
    centre = tip.apex - direction * radius
    k = np.arange(num_particles) + 0.5
    cos_alpha = 1.0 - k * (1.0 - np.cos(np.radians(cap_angle))) / num_particles
    sin_alpha = np.sqrt(1.0 - cos_alpha**2)
    normal = np.stack(
        [direction * cos_alpha, sin_alpha, np.zeros(num_particles)], axis=1
    )
    position = normal * (radius + offset)
    position[:, 0] += centre
    beams = []
    for s in species:
        speed = np.sqrt(2.0 * energy * constants.e / (s.mass * constants.atomic_mass))
        beams.append(
            ParticleBeam(
                s.name,
                position=tuple(map(tuple, position)),
                velocity=tuple(map(tuple, normal * speed)),
                current=(s.fraction * current / num_particles,) * num_particles,
                charge=s.charge,
                mass=s.mass,
            )
        )
    return beams
