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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from plasma_params.units import convert_units, dataclass_to_dict, unit_field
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
        "evaporation": r"j = e\, \frac{k T}{h} \frac{\varepsilon_0 E_c}{e} \exp\left(-\frac{\max(\Delta G - G(E_c), 0)}{k T}\right), \qquad G(E) = \sqrt{\frac{e^3 E}{4 \pi \varepsilon_0}}, \qquad E_c = \beta E_\mathrm{apex}",
        "current": r"I = A\, j(\beta E_\mathrm{apex})",
    },
    assumptions=(
        r"ion evaporation from the tip of the Taylor cone (Iribarne and Thomson): an activated process over the solvation energy $\Delta G$, lowered by the image-charge (Schottky) term $G(E)$",
        r"beyond the field where $G(E_c) = \Delta G$ (about 2 V/nm for 1.7 eV) the barrier is gone and the rate is held at its value there, times the field",
        r"the cone is not resolved: its field $E_c$ is the apex field of the tip times the enhancement $\beta$, its emitting area $A$; both are to be fitted to measured currents",
    ),
    references=(
        "J. V. Iribarne and B. A. Thomson, J. Chem. Phys. 64, 2287 (1976)",
        "M. Gamero-Castaño and J. Fernández de la Mora, J. Chem. Phys. 113, 815 (2000)",
    ),
)
@dataclass(frozen=True)
class FieldEvaporation:
    """Ion evaporation from an unresolved Taylor cone at the apex of a tip.

    ``solvation_energy`` [eV] (``Delta G``), the liquid's ``temperature`` [K], the
    ``enhancement`` of the field from the tip's apex to the cone's tip and the cone's
    emitting ``area`` [m^2] (see the method card). Each takes Quantities or strings too.
    """

    solvation_energy: float = unit_field("eV", 1.7)
    temperature: float = unit_field("K", 300.0)
    enhancement: float = 30.0
    area: float = unit_field("m2", np.pi * (20e-9) ** 2)

    def __post_init__(self) -> None:
        """Convert the units and check the values."""
        convert_units(self)
        if not (
            self.solvation_energy > 0.0
            and self.temperature > 0.0
            and self.enhancement > 0.0
            and self.area > 0.0
        ):
            raise ValueError("the evaporation law's parameters must be positive")

    def current_density(self, field: Any) -> np.ndarray:
        """Return the evaporated current density [A/m^2] at the cone's ``field`` [V/m]."""
        field = np.abs(np.asarray(field, dtype=float))
        kt = constants.k * self.temperature / constants.e
        lowering = np.sqrt(constants.e * field / (4.0 * np.pi * constants.epsilon_0))
        return (
            constants.k * self.temperature / constants.h
            * constants.epsilon_0 * field
            * np.exp(-np.maximum(self.solvation_energy - lowering, 0.0) / kt)
        )  # fmt: skip

    def current(self, apex_field: Any) -> np.ndarray:
        """Return the emitted current [A] at the tip's ``apex_field`` [V/m]."""
        return self.area * self.current_density(
            self.enhancement * np.asarray(apex_field)
        )


@dataclass(frozen=True)
class ApexEmissionParams:
    """The beams emitted from an ``"emitter_tip"`` electrode, in a `BeamOpticsConfig`.

    ``species`` (`EmittedSpecies`) share the emitted current: ``current`` [A], or, with
    ``law`` (`FieldEvaporation`), the current of the apex field, updated every Vlasov
    iteration from the field with the beam's space charge, mixed in its logarithm with
    ``relaxation`` (the share of the new value, halved whenever the current overshoots
    without settling; `BeamOptics.emission_history`). ``electrode`` names the tip in
    ``objects``; ``cap_angle``, ``energy``, ``offset`` and ``num_particles`` are those of
    `apex_emission`. Mappings are read too (a configuration file's form).
    """

    species: Sequence[Any]
    current: float | None = unit_field("A", None)
    law: Any = None
    electrode: str = "tip"
    cap_angle: float = 10.0
    energy: float = unit_field("eV", 1.0)
    offset: float | None = unit_field("m", None)
    num_particles: int = 50
    relaxation: float = 0.5

    def __post_init__(self) -> None:
        """Convert the units, read the species and the law, check the choice."""
        convert_units(self)
        species = tuple(
            s if isinstance(s, EmittedSpecies) else EmittedSpecies(**s)
            for s in self.species
        )
        object.__setattr__(self, "species", species)
        if isinstance(self.law, Mapping):
            object.__setattr__(self, "law", FieldEvaporation(**self.law))
        if (self.current is None) == (self.law is None):
            raise ValueError("give the emission a current or a law, one of them")
        if not 0.0 < self.relaxation <= 1.0:
            raise ValueError(f"relaxation must be in (0, 1], got {self.relaxation}")

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration-file form."""
        params = dataclass_to_dict(self)
        params["species"] = [dataclass_to_dict(s) for s in self.species]
        params["law"] = None if self.law is None else dataclass_to_dict(self.law)
        return params


@method(
    equations={
        "surface": r"\rho(u) = \tan\theta \sqrt{u^2 + 2 a u}, \quad a = \frac{R}{\tan^2\theta}; \qquad \text{normal at } \alpha \text{ to the axis where } u + a = \frac{a}{\sqrt{1 - \tan^2\theta \tan^2\alpha}}",
        "launch": r"\mathbf{x}_k = \mathbf{s}(\alpha_k) + \delta\, \mathbf{n}_k, \qquad \mathbf{v}_k = v_0 \mathbf{n}_k, \qquad \tfrac{1}{2} m v_0^2 = W_0, \qquad A(\alpha_k) = \frac{k - 1/2}{N} A(\alpha_e), \qquad I_{s,k} = \frac{f_s I}{N}",
    },
    assumptions=(
        r"the emission is spread uniformly over the tip's surface where its normal lies within $\alpha_e < 90^\circ - \theta$ of the axis ($A(\alpha)$ the area of that part, $u$ the distance behind the apex, $\theta$ the tip's half-angle): rings of equal area, one trajectory each, normal to the surface",
        r"the Taylor cone at the apex is not resolved: the cap, the start energy $W_0$ and the offset $\delta$ off the surface are inputs, to be fitted to measured beams",
        r"species $s$ carries the share $f_s$ of the current $I$; every species starts on the same bands",
        r"in a planar slice the area is the arc length along both flanks, and $I$ a current per unit length",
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
    planar: bool = False,
) -> list[ParticleBeam]:
    """Return the beams emitted from the apex of an ``"emitter_tip"`` electrode.

    ``current`` [A] is the emitted current, shared by the ``species`` by their
    fractions (which sum to one). The trajectories start on the part of the tip whose
    normal lies within ``cap_angle`` [deg] of the axis (less than 90° minus the tip's
    half-angle), ``offset`` [m] (default 1% of the apex radius) off the surface, with
    ``energy`` [eV] along the normal, ``num_particles`` rings of equal area per species
    carrying equal currents (see the method card). The tip's axis must
    be the axis of the cylindrical grid (``axis=0``, ``position=0``). One `ParticleBeam`
    per species, in the order given.

    With ``planar`` the tip is the planar slice of a blade along ``x`` (``axis=0``, at
    any ``position``) and ``current`` is per unit length [A/m]: the trajectories start
    on both flanks, at points of equal arc length instead of rings of equal area.
    """
    if tip.type != "emitter_tip":
        raise ValueError(f"emission needs an 'emitter_tip' electrode, not {tip.type!r}")
    if tip.axis != 0 or (tip.position != 0.0 and not planar):
        raise ValueError("the tip must lie on the axis (axis=0, position=0)")
    total = sum(s.fraction for s in species)
    if not species or abs(total - 1.0) > 1e-9:
        raise ValueError(f"the species' fractions must sum to 1, got {total}")
    assert tip.half_angle is not None
    if not 0.0 < cap_angle < 90.0 - tip.half_angle:
        raise ValueError(
            f"cap_angle must be in (0, {90.0 - tip.half_angle:g}) degrees (90 minus "
            f"the tip's half-angle), got {cap_angle}"
        )
    if not current > 0.0 or not energy > 0.0 or num_particles < 1:
        raise ValueError("the current, the energy and num_particles must be positive")
    assert tip.apex is not None and tip.base is not None
    assert tip.apex_radius is not None
    radius = float(tip.apex_radius)
    offset = 0.01 * radius if offset is None else float(offset)
    direction = 1.0 if tip.apex > tip.base else -1.0
    tan_theta = np.tan(np.radians(tip.half_angle))
    a = radius / tan_theta**2

    def surface(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # the distance behind the apex and the radius where the normal is at alpha
        w = a / np.sqrt(1.0 - (tan_theta * np.tan(alpha)) ** 2)
        return w - a, tan_theta * np.sqrt(np.maximum(w**2 - a**2, 0.0))

    # the area (planar: the arc length) of the surface out to every normal angle, on a
    # fine table
    table = np.linspace(0.0, np.radians(cap_angle), 4097)
    u, rho = surface(table)
    weight = 1.0 if planar else np.pi * (rho[1:] + rho[:-1])
    area = np.concatenate(
        [[0.0], np.cumsum(weight * np.hypot(np.diff(u), np.diff(rho)))]
    )
    k = np.arange(num_particles) + 0.5
    if planar:
        # both flanks: equal arc lengths from one edge of the cap to the other
        share = 2.0 * k / num_particles - 1.0
        side = np.sign(share)
        alpha = np.interp(np.abs(share) * area[-1], area, table)
    else:
        side = np.ones(num_particles)
        alpha = np.interp(k / num_particles * area[-1], area, table)
    u, rho = surface(alpha)
    normal = np.stack(
        [direction * np.cos(alpha), side * np.sin(alpha), np.zeros(num_particles)],
        axis=1,
    )
    position = normal * offset
    position[:, 0] += tip.apex - direction * u
    position[:, 1] += float(tip.position or 0.0) + side * rho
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


def emitter_and_extractor(
    apex_radius: float,
    half_angle: float,
    gap: float,
    voltage: float,
    *,
    height: float = 150e-6,
    aperture_radius: float = 250e-6,
    thickness: float = 100e-6,
    drift: float = 300e-6,
    radius: float | None = None,
    extractor_voltage: float = 0.0,
    cells: int = 40,
    levels: int = 5,
    planar: bool = False,
    misalignment: float = 0.0,
    **settings: Any,
) -> BeamOpticsConfig:
    """Return the beam tracer's configuration of an emitter tip and its extractor.

    The tip (`ObjectParams` ``"emitter_tip"``, ``apex_radius`` [m], ``half_angle``
    [deg]) stands on its substrate, the face ``x = 0`` at ``voltage`` [V], with its apex
    at ``x = height``. The extractor, a plate ``thickness`` thick with a round hole of
    ``aperture_radius`` [m], starts ``gap`` [m] downstream of the apex at
    ``extractor_voltage``; the beam drifts ``drift`` [m] beyond it to the grounded face
    ``x_upper``. The outer face at ``radius`` (default the plate's outer edge, twice
    the aperture radius) has no normal field. The grid has ``cells`` cells across the
    radius, ``levels`` nested boxes refine the apex (each twice as fine, half as large,
    the first half a gap wide). ``settings`` override fields of `BeamOpticsConfig`.

    With ``planar`` the geometry is the planar slice through the axis instead (a blade
    and a slit, on a grid across both sides of the axis), with the tip ``misalignment``
    [m] off the slit's centre line: the 2D stand-in for a tip off the axis of its hole.
    """
    if misalignment and not planar:
        raise ValueError("a misaligned tip needs the planar slice (planar=True)")
    radius = 2.0 * aperture_radius if radius is None else float(radius)
    start = height + gap
    length = start + thickness + drift
    spacing = radius / cells
    width = 0.5 * gap
    defaults: dict[str, Any] = {
        "grid": GridParams(
            ndim=2,
            num_gridpoints=(
                round(length / spacing) + 1,
                (2 * cells if planar else cells) + 1,
            ),
            lower_bound=(0.0, -radius if planar else 0.0),
            upper_bound=(round(length / spacing) * spacing, radius),
            coordinates="cartesian" if planar else "cylindrical",
        ),
        "bcs_field": FieldBCs(
            x_lower=FieldBoundaryCondition.dirichlet(voltage),
            x_upper=FieldBoundaryCondition.dirichlet(0.0),
            y_lower=FieldBoundaryCondition.neumann(0.0),
            y_upper=FieldBoundaryCondition.neumann(0.0),
        ),
        "objects": {
            "tip": ObjectParams(
                "emitter_tip",
                "dirichlet",
                voltage,
                axis=0,
                position=float(misalignment),
                base=0.0,
                apex=height,
                apex_radius=apex_radius,
                half_angle=half_angle,
            ),
            "extractor": ObjectParams(
                "aperture2d",
                "dirichlet",
                extractor_voltage,
                axis=0,
                position=0.0,
                vertices=(
                    (start, aperture_radius),
                    (start, 2.0 * radius),
                    (start + thickness, 2.0 * radius),
                    (start + thickness, aperture_radius),
                ),
            ),
        },
        "beams": [],
        "refinement": [
            RefinementParams(
                level,
                (
                    height - width / 2 ** (level - 1),
                    misalignment - width / 2 ** (level - 1) if planar else 0.0,
                ),
                (
                    height + width / 2 ** (level - 1),
                    misalignment + width / 2 ** (level - 1),
                ),
            )
            for level in range(1, levels + 1)
        ],
    }
    return BeamOpticsConfig(**{**defaults, **settings})


#: Standard gravity [m/s^2], for the specific impulse.
STANDARD_GRAVITY = constants.g


def _angles(point: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """The angles [deg] of velocities ``(3, N)`` at points ``(3, N)`` to the ``x`` axis."""
    radius = np.hypot(point[1], point[2])
    radial = np.where(
        radius > 0.0,
        (point[1] * velocity[1] + point[2] * velocity[2])
        / np.where(radius > 0.0, radius, 1.0),
        np.hypot(velocity[1], velocity[2]),
    )
    return np.degrees(np.arctan2(np.abs(radial), velocity[0]))


@method(
    equations={
        "thrust": r"F = \sum_i \dot N_i\, m_i\, v_{x,i}, \qquad \dot N_i = \frac{I_i}{|q_i|} \text{ (ions)}",
        "impulse": r"I_\mathrm{sp} = \frac{F}{\dot m\, g_0}, \qquad \dot m = \sum_\mathrm{emitted} \frac{I_s\, m_s}{|q_s|}",
        "efficiency": r"\eta = \frac{F^2}{2 \dot m P}, \qquad P = I |V|, \qquad \eta_\theta = \frac{F}{\sum_i \dot N_i\, m_i\, |\mathbf{v}_i|}, \qquad \eta_\mathrm{tr} = \frac{I_\mathrm{plane}}{I}",
    },
    assumptions=(
        r"the sums run over the ions crossing the plane $x$ and the neutral fragments crossing it on their straight paths",
        r"$\dot m$ is the emitted mass flow, $P$ the emitted current $I$ times the emitter's voltage $V$: the power of the beam, without the losses of the power supply",
    ),
)
def emitter_performance(model: Any, x: float, *, bins: int = 45) -> Any:
    """Return an emitter's performance at the plane ``x`` as an `xarray.Dataset`.

    ``model`` is a `BeamOptics` that has run with ``x`` among its
    ``diagnostic_planes`` and an ``"emitter_tip"`` electrode. Scalars: the thrust (and
    its ions' and neutrals' shares) [N], the emitted mass flow [kg/s], the specific
    impulse [s], the emitted current and the current through the plane [A], the beam
    power [W], the efficiency, the angular efficiency and the transmission (see the
    method card), and the half-angle holding 95% of the ions' current through the plane
    [deg], and the ion current leaving the mesh through its sides or backward [A].
    ``electrode_current`` [A] is the ion current each electrode takes and
    ``electrode_neutrals`` [1/s] the neutrals hitting it and ``electrode_mass_flow``
    [kg/s] the propellant of both (for the build-up on an extractor). ``current`` [A] is the ions'
    current through the plane by species and angle to the axis, ``neutral_rate``
    [1/s] the neutrals' by decay channel and angle, in ``bins`` bins from 0 to 90°.
    """
    import xarray as xr

    from beamtracer.solver.tracer import ELECTRODE, TRANSMITTED

    config = model.config
    tips = [o for o in config.objects.values() if o.type == "emitter_tip"]
    if not tips:
        raise ValueError("the model has no 'emitter_tip' electrode")
    voltage = abs(float(tips[0].bc_value))
    hits = model.plane(x)
    trace = model.state.trace
    charge = np.abs(model.species_charge[hits.species]) * constants.e
    mass = model.species_mass[hits.species]
    rate = hits.current / charge
    ion_thrust = float(np.sum(rate * mass * hits.velocity[0]))
    ion_momentum = float(np.sum(rate * mass * np.linalg.norm(hits.velocity, axis=0)))
    neutral_thrust = neutral_momentum = 0.0
    neutrals = trace.neutrals
    channels = [] if config.fragmentation is None else config.fragmentation.channels
    if neutrals is not None:
        crossing, _ = neutrals.crossing(x)
        flux = neutrals.rate[crossing] * neutrals.mass[crossing]
        velocity = neutrals.velocity[:, crossing]
        neutral_thrust = float(np.sum(flux * velocity[0]))
        neutral_momentum = float(np.sum(flux * np.linalg.norm(velocity, axis=0)))
    particles, _ = model._particles(update=False)
    emitted_rate = np.abs(particles.current) / np.abs(particles.charge)
    mass_flow = float(np.sum(emitted_rate * particles.mass))
    emitted = float(np.sum(np.abs(particles.current)))
    thrust = ion_thrust + neutral_thrust
    power = emitted * voltage

    edges = np.linspace(0.0, 90.0, bins + 1)
    angle = 0.5 * (edges[1:] + edges[:-1])

    def histogram(point, velocity, weights, groups, count):
        theta = _angles(point, velocity)
        return np.array(
            [
                np.histogram(theta[groups == k], edges, weights=weights[groups == k])[0]
                for k in range(count)
            ]
        ).reshape(count, bins)

    names = list(model.species_names)
    current = histogram(
        hits.point, hits.velocity, hits.current, hits.species, len(names)
    )
    theta = _angles(hits.point, hits.velocity)
    order = np.argsort(theta)
    cumulative = np.cumsum(hits.current[order]) / max(np.sum(hits.current), 1e-300)
    half_angle = (
        float(theta[order][np.searchsorted(cumulative, 0.95)]) if theta.size else np.nan
    )
    if neutrals is not None and len(channels):
        crossing, point = neutrals.crossing(x)
        neutral_rate = histogram(
            point,
            neutrals.velocity[:, crossing],
            neutrals.rate[crossing],
            neutrals.channel[crossing],
            len(channels),
        )
    else:
        neutral_rate = np.zeros((len(channels), bins))
    electrodes = list(config.objects)
    hit = (trace.status == ELECTRODE) if trace.current is not None else None
    electrode_current = np.array(
        [
            0.0
            if hit is None
            else float(np.sum(np.abs(trace.current)[hit & (trace.electrode == k)]))
            for k in range(len(electrodes))
        ]
    )
    electrode_neutrals = np.array(
        [
            0.0
            if neutrals is None
            else float(
                np.sum(
                    neutrals.rate[
                        (neutrals.status == ELECTRODE) & (neutrals.electrode == k)
                    ]
                )
            )
            for k in range(len(electrodes))
        ]
    )
    # the propellant each electrode takes: the ions' mass at their end, and the neutrals'
    electrode_mass = np.zeros(len(electrodes))
    if hit is not None and trace.species is not None:
        ion_rate = np.abs(trace.current) / (
            np.abs(model.species_charge[trace.species]) * constants.e
        )
        ion_mass = ion_rate * model.species_mass[trace.species]
        np.add.at(electrode_mass, trace.electrode[hit], ion_mass[hit])
    if neutrals is not None:
        landed = neutrals.status == ELECTRODE
        np.add.at(
            electrode_mass,
            neutrals.electrode[landed],
            (neutrals.rate * neutrals.mass)[landed],
        )

    lost = (
        0.0
        if trace.current is None
        else float(
            np.sum(
                np.abs(trace.current)[
                    (trace.status != ELECTRODE) & (trace.status != TRANSMITTED)
                ]
            )
        )
    )

    def scalar(value, units, long_name):
        return ((), value, {"units": units, "long_name": long_name})

    data = {
        "thrust": scalar(thrust, "N", "thrust"),
        "ion_thrust": scalar(ion_thrust, "N", "thrust of the ions"),
        "neutral_thrust": scalar(neutral_thrust, "N", "thrust of the neutrals"),
        "mass_flow": scalar(mass_flow, "kg/s", "emitted mass flow"),
        "specific_impulse": scalar(
            thrust / (mass_flow * STANDARD_GRAVITY), "s", "specific impulse"
        ),
        "emitted_current": scalar(emitted, "A", "emitted current"),
        "plane_current": scalar(
            float(np.sum(hits.current)), "A", "ion current through the plane"
        ),
        "lost_current": scalar(
            lost, "A", "ion current leaving the mesh sideways or backward"
        ),
        "power": scalar(power, "W", "beam power"),
        "efficiency": scalar(thrust**2 / (2.0 * mass_flow * power), "", "efficiency"),
        "angular_efficiency": scalar(
            thrust / (ion_momentum + neutral_momentum), "", "angular efficiency"
        ),
        "transmission": scalar(
            float(np.sum(hits.current)) / emitted, "", "transmission"
        ),
        "half_angle_95": scalar(half_angle, "deg", "half-angle of 95% of the current"),
        "electrode_current": (
            ("electrode",),
            electrode_current,
            {"units": "A", "long_name": "ion current to the electrode"},
        ),
        "electrode_neutrals": (
            ("electrode",),
            electrode_neutrals,
            {"units": "1/s", "long_name": "neutrals hitting the electrode"},
        ),
        "electrode_mass_flow": (
            ("electrode",),
            electrode_mass,
            {"units": "kg/s", "long_name": "propellant hitting the electrode"},
        ),
        "current": (
            ("species", "angle"),
            current,
            {"units": "A", "long_name": "ion current through the plane"},
        ),
        "neutral_rate": (
            ("channel", "angle"),
            neutral_rate,
            {"units": "1/s", "long_name": "neutrals through the plane"},
        ),
    }
    coords = {
        "species": names,
        "channel": [c.name for c in channels],
        "electrode": electrodes,
        "angle": ("angle", angle, {"units": "deg", "long_name": "angle to the axis"}),
    }
    return xr.Dataset(data, coords=coords, attrs={"plane": float(x)})


def _plane_ions(model: Any, x: float) -> tuple[Any, np.ndarray, np.ndarray]:
    """The forward crossings of the plane ``x``, their charges [C] and masses [kg]."""
    hits = model.plane(x)
    forward = hits.direction > 0
    charge = model.species_charge[hits.species[forward]] * constants.e
    mass = model.species_mass[hits.species[forward]]
    point, velocity = hits.point[:, forward], hits.velocity[:, forward]
    return (
        (point, velocity, hits.current[forward], hits.species[forward]),
        charge,
        mass,
    )


@method(
    equations={
        "retarding": r"I(V_r) = \sum_i I_i\, [W_i / q_i > V_r], \qquad W_i = \tfrac{1}{2} m_i v_{x,i}^2 \text{ (normal) or } \tfrac{1}{2} m_i |\mathbf{v}_i|^2",
        "time_of_flight": r"I(t) = \sum_i I_i\, [t_i > t], \qquad t_i = \frac{L}{v_{x,i}}",
        "faraday_cup": r"\frac{dI}{d\Omega}(\vartheta) = \frac{1}{2 \pi \sin\vartheta\, \Delta\vartheta} \sum_{\vartheta_i \in \Delta\vartheta} I_i, \qquad \mathbf{x}_i + s\, \mathbf{v}_i \text{ on the sphere } |\mathbf{x} - \mathbf{x}_\mathrm{apex}| = D",
    },
    assumptions=(
        r"the ions crossing the diagnostic plane fly on straight, without field or decays, to the instruments beyond it",
        r"retarding-potential analyser: an ideal grid that passes the ions whose energy per charge (of the motion normal to it, or all of it) exceeds the grid's potential; the energy distribution is $-dI/dV_r$",
        r"time of flight: the beam gated off at $t = 0$ at the plane, a detector at distance $L$ beyond it: the current still arriving at time $t$",
        r"angular Faraday cup: the current per solid angle on a sphere of radius $D$ about the apex, by the polar angle $\vartheta$ of the point where each ion crosses it",
    ),
)
def retarding_potential(
    model: Any, x: float, potentials: Any, *, normal: bool = True
) -> Any:
    """Return the current [A] a retarding-potential analyser at the plane ``x`` passes.

    An `xarray.DataArray` against the retarding ``potentials`` [V] and the species: the
    ions whose energy per charge exceeds the potential, of their motion normal to the
    plane (``normal``) or of all of it. ``-dI/dV`` is the energy distribution.
    """
    import xarray as xr

    (point, velocity, current, species), charge, mass = _plane_ions(model, x)
    speed2 = velocity[0] ** 2 if normal else np.sum(velocity**2, axis=0)
    energy = 0.5 * mass * speed2 / np.abs(charge)
    potentials = np.asarray(potentials, dtype=float)
    names = list(model.species_names)
    passed = np.array(
        [
            [np.sum(current[(species == k) & (energy > v)]) for v in potentials]
            for k in range(len(names))
        ]
    ).reshape(len(names), potentials.size)
    return xr.DataArray(
        passed,
        coords={
            "species": names,
            "potential": (
                "potential",
                potentials,
                {"units": "V", "long_name": "retarding potential"},
            ),
        },
        dims=("species", "potential"),
        attrs={"units": "A", "long_name": "current through the analyser"},
    )


def time_of_flight(model: Any, x: float, distance: float, times: Any) -> Any:
    """Return the current [A] at a detector ``distance`` [m] beyond the plane ``x``.

    The beam is gated off at the plane at ``t = 0``: an `xarray.DataArray` of the
    current still arriving at the ``times`` [s], by species. Each step down is a
    species of mass per charge ``2 V t^2 / L^2`` for the ions of energy per charge ``V``.
    """
    import xarray as xr

    (point, velocity, current, species), charge, mass = _plane_ions(model, x)
    arrival = distance / velocity[0]
    times = np.asarray(times, dtype=float)
    names = list(model.species_names)
    signal = np.array(
        [
            [np.sum(current[(species == k) & (arrival > t)]) for t in times]
            for k in range(len(names))
        ]
    ).reshape(len(names), times.size)
    return xr.DataArray(
        signal,
        coords={
            "species": names,
            "time": ("time", times, {"units": "s", "long_name": "time after the gate"}),
        },
        dims=("species", "time"),
        attrs={"units": "A", "long_name": "detector current"},
    )


def faraday_cup(
    model: Any, x: float, distance: float, *, bins: int = 45, apex: float | None = None
) -> Any:
    """Return the current per solid angle [A/sr] on a sphere about the emitter's apex.

    The ions crossing the plane ``x`` fly straight on to the sphere of radius
    ``distance`` [m] about the apex (``apex`` [m] on the axis, by default that of the
    model's ``"emitter_tip"``), as an angular Faraday cup swept around it sees them: an
    `xarray.DataArray` against the polar angle (``bins`` bins from 0 to 90°) and the
    species. The sphere must lie beyond the plane.
    """
    import xarray as xr

    if apex is None:
        tips = [o for o in model.config.objects.values() if o.type == "emitter_tip"]
        if not tips:
            raise ValueError("give the apex: the model has no 'emitter_tip' electrode")
        apex = float(tips[0].apex)
    (point, velocity, current, species), charge, mass = _plane_ions(model, x)
    centre = np.array([apex, 0.0, 0.0])[:, None]
    # the distance s along v to the sphere: |p - c + s v| = D, the far root
    relative = point - centre
    a = np.sum(velocity**2, axis=0)
    b = np.sum(relative * velocity, axis=0)
    c = np.sum(relative**2, axis=0) - distance**2
    if np.any(c > 0.0):
        raise ValueError("the sphere must lie beyond the plane's crossings")
    s = (-b + np.sqrt(b**2 - a * c)) / a
    on_sphere = relative + s * velocity
    theta = np.degrees(np.arctan2(np.hypot(on_sphere[1], on_sphere[2]), on_sphere[0]))
    edges = np.linspace(0.0, 90.0, bins + 1)
    solid = (
        2.0 * np.pi * (np.cos(np.radians(edges[:-1])) - np.cos(np.radians(edges[1:])))
    )
    names = list(model.species_names)
    per_sr = np.array(
        [
            np.histogram(theta[species == k], edges, weights=current[species == k])[0]
            / solid
            for k in range(len(names))
        ]
    ).reshape(len(names), bins)
    return xr.DataArray(
        per_sr,
        coords={
            "species": names,
            "angle": (
                "angle",
                0.5 * (edges[1:] + edges[:-1]),
                {"units": "deg", "long_name": "polar angle"},
            ),
        },
        dims=("species", "angle"),
        attrs={"units": "A/sr", "long_name": "current per solid angle"},
    )


def _ends(model: Any) -> Any:
    """The `TraceResult` of the model's converged beam, with where each trajectory ends.

    The compiled tracer keeps no ends: the beam is then traced again with NumPy in the
    converged field.
    """
    import copy

    trace = model.state.trace
    if trace.end is not None:
        return trace
    tracer = copy.copy(model.tracer)
    tracer.compiled = False
    tracer.reduce = None
    particles, _ = model._particles(update=False)
    result = tracer.trace(particles)
    if model._parallel:
        for name in ("status", "electrode", "current", "species"):
            setattr(
                result,
                name,
                np.concatenate(model.comm.allgather(getattr(result, name))),
            )
        for name in ("end", "end_velocity"):
            setattr(
                result,
                name,
                np.concatenate(model.comm.allgather(getattr(result, name)), axis=1),
            )
    result.neutrals = trace.neutrals
    return result


def _in_plane(model: Any, point: np.ndarray, velocity: np.ndarray) -> tuple:
    """Cartesian points and velocities ``(3, N)`` in the mesh's plane: ``(x, y)`` or ``(x, r)``."""
    mesh = model.mesh
    if mesh.cylindrical:
        r = np.hypot(point[1], point[2])
        cy = np.where(r > 0.0, point[1] / np.where(r > 0.0, r, 1.0), 1.0)
        cz = np.where(r > 0.0, point[2] / np.where(r > 0.0, r, 1.0), 0.0)
        return np.stack([point[0], r]), np.stack(
            [velocity[0], velocity[1] * cy + velocity[2] * cz]
        )
    if mesh.symmetry_plane:
        y0 = mesh.origin[1]
        side = np.where(point[1] < y0, -1.0, 1.0)
        return np.stack([point[0], y0 + np.abs(point[1] - y0)]), np.stack(
            [velocity[0], side * velocity[1]]
        )
    return point[:2].copy(), velocity[:2].copy()


@method(
    equations={
        "electrons": r"\dot N_e = \gamma_i \sum_\mathrm{ions} \frac{I_i}{|q_i|} + \gamma_n \sum_\mathrm{neutrals} \dot N_n",
        "lambert": r"\sin^2\vartheta_k = \frac{k + 1/2}{n_\vartheta}, \qquad \varphi_l = 2 \pi \frac{l + 1/2}{n_\varphi}, \qquad |\mathbf v| = \sqrt{2 e W / m_e}",
        "emitter": r"I_\mathrm{emitter} = I_\mathrm{emitted} + I_{e \to \mathrm{tip}} + I_{e \to \mathrm{substrate}}",
        "electrode": r"I_\mathrm{electrode} = I_{i \to \mathrm{electrode}} + e \dot N_e - I_{e \to \mathrm{electrode}}",
    },
    assumptions=(
        r"every ion (and, with $\gamma_n > 0$, every neutral fragment) striking the electrode frees $\gamma$ electrons at the point where its path crosses the surface; $\gamma$ a constant, whatever the energy, angle and species",
        r"the electrons leave with one energy $W$ in a cosine (Lambert) distribution about the surface normal, sampled at $n_\vartheta \times n_\varphi$ fixed directions of equal weight, and fly in the converged field of the beam",
        r"the electrons' own space charge is left out (their current is small beside the beam's), and so is sputtering",
        r"an electron reaching the tip or its substrate (the face $x = x_\mathrm{min}$, at the tip's potential) adds to the current the emitter's supply delivers; the electrons leaving the struck electrode and not coming back add to its current",
    ),
    references=(
        "Klosterman, Rovey and Levin, J. Appl. Phys. 131, 243302 (2022): 0 to 0.55 electrons per EMI-BF4 cation",
    ),
    components=("beamtracer.solver.tracer.BeamTracer",),
)
def secondary_electrons(
    model: Any,
    electron_yield: float = 0.3,
    *,
    electrode: str = "extractor",
    neutral_yield: float = 0.0,
    energy: float = 2.0,
    polar: int = 3,
    azimuth: int = 4,
) -> Any:
    """Return where the secondary electrons of an emitter's struck electrode go.

    ``model`` is a solved `BeamOptics` with an ``"emitter_tip"`` electrode. Every ion
    reaching ``electrode`` frees ``electron_yield`` electrons (every neutral fragment
    ``neutral_yield``) of ``energy`` [eV], launched from the surface in ``polar`` by
    ``azimuth`` directions and traced in the converged field. An `xarray.Dataset`:
    ``electron_current`` [A] by destination (each electrode, ``substrate``: the face
    behind the tip, as in `emitter_and_extractor`, ``transmitted``, ``wall`` and
    ``trapped``), the ion current and neutral rate on the electrode, the electron
    current it emits, and the currents the emitter's and the electrode's supplies see:
    the electrons reaching the tip or its substrate add to the emitter's.
    """
    import copy

    import xarray as xr

    from beamtracer.solver.tracer import (
        BACKWARD,
        ELECTRODE,
        MAX_STEPS,
        TRANSMITTED,
        WALL,
        BeamParticles,
    )

    config = model.config
    electrodes = list(config.objects)
    if electrode not in electrodes:
        raise ValueError(f"no electrode {electrode!r}; the model has {electrodes}")
    tips = [name for name, o in config.objects.items() if o.type == "emitter_tip"]
    if not tips:
        raise ValueError("the model has no 'emitter_tip' electrode")
    if electron_yield < 0.0 or neutral_yield < 0.0:
        raise ValueError("the yields must not be negative")
    k = electrodes.index(electrode)
    trace = _ends(model)

    # the impacts: points, velocities and particles per second
    hit = (trace.status == ELECTRODE) & (trace.electrode == k)
    ion_charge = np.abs(model.species_charge[trace.species[hit]]) * constants.e
    ion_current = np.abs(trace.current[hit])
    points = [trace.end[:, hit]]
    velocities = [trace.end_velocity[:, hit]]
    electrons = [electron_yield * ion_current / ion_charge]
    neutrals = trace.neutrals
    neutral_rate = 0.0
    if neutrals is not None:
        landed = (neutrals.status == ELECTRODE) & (neutrals.electrode == k)
        neutral_rate = float(np.sum(neutrals.rate[landed]))
        if neutral_yield > 0.0:
            points.append(neutrals.end[:, landed])
            velocities.append(neutrals.velocity[:, landed])
            electrons.append(neutral_yield * neutrals.rate[landed])
    point, velocity = _in_plane(
        model, np.concatenate(points, axis=1), np.concatenate(velocities, axis=1)
    )
    rate = np.concatenate(electrons)
    keep = rate > 0.0
    point, velocity, rate = point[:, keep], velocity[:, keep], rate[keep]

    # where each path crossed the surface, and the normal out of the electrode
    speed = np.linalg.norm(velocity, axis=0)
    back = velocity / np.where(speed > 0.0, speed, 1.0)
    spacing = np.broadcast_to(
        model.tracer._spacing(np.vstack([point, np.zeros(point.shape[1])])),
        rate.shape,
    )
    shape = config.objects[electrode].build()
    crossing = shape.crossings(point - 2.0 * spacing * back, point)
    found = xp.to_numpy(crossing.hit).astype(bool)
    surface = np.where(found, xp.to_numpy(crossing.point), point)
    normal = np.where(found, xp.to_numpy(crossing.normal), -back)
    normal /= np.linalg.norm(normal, axis=0)
    start = surface + 0.01 * spacing * normal

    # the electrons: a cosine law about the normal, in the plane (x, y) or (x, r) with
    # z the third direction (the azimuthal one in cylindrical geometry)
    sin_polar = np.sqrt((np.arange(polar) + 0.5) / polar)
    phase = 2.0 * np.pi * (np.arange(azimuth) + 0.5) / azimuth
    sin_t = np.repeat(sin_polar, azimuth)
    cos_t = np.sqrt(1.0 - sin_t**2)
    phi = np.tile(phase, polar)
    n3 = np.vstack([normal, np.zeros(normal.shape[1])])
    t1 = np.vstack([-normal[1], normal[0], np.zeros(normal.shape[1])])
    t2 = np.zeros_like(n3)
    t2[2] = 1.0
    directions = (
        cos_t[None, :, None] * n3[:, None, :]
        + (sin_t * np.cos(phi))[None, :, None] * t1[:, None, :]
        + (sin_t * np.sin(phi))[None, :, None] * t2[:, None, :]
    )  # (3, directions, impacts)
    count = polar * azimuth
    m = directions.shape[2] * count
    electron_speed = np.sqrt(2.0 * constants.e * energy / constants.m_e)
    position = np.broadcast_to(
        np.vstack([start, np.zeros(start.shape[1])])[:, None, :], directions.shape
    )
    particles = BeamParticles(
        position=np.ascontiguousarray(position.reshape(3, m)),
        velocity=np.ascontiguousarray(electron_speed * directions.reshape(3, m)),
        charge=np.full(m, -constants.e),
        mass=np.full(m, constants.m_e),
        current=np.broadcast_to(
            constants.e * rate[None, :] / count, (count, rate.size)
        ).reshape(m),
        species=np.full(m, len(model.species_names), dtype=np.int32),
    )
    tracer = copy.copy(model.tracer)
    tracer.fragmentation = None
    tracer.charge_changing = None
    tracer.deposit_current = False
    tracer.reduce = None
    result = tracer.trace(particles)

    destinations = [*electrodes, "substrate", "transmitted", "wall", "trapped"]
    outcome = {TRANSMITTED: "transmitted", BACKWARD: "substrate", WALL: "wall"}
    outcome[MAX_STEPS] = "trapped"
    label = np.array(
        [
            electrodes[e] if s == ELECTRODE else outcome[int(s)]
            for s, e in zip(result.status, result.electrode, strict=True)
        ],
        dtype=object,
    )
    electron_current = np.array(
        [float(np.sum(particles.current[label == d])) for d in destinations]
    )
    emitted_electrons = float(constants.e * np.sum(rate))
    emitted, _ = model._particles(update=False)
    emitted_ions = float(np.sum(np.abs(emitted.current)))
    to_tip = float(
        sum(electron_current[electrodes.index(t)] for t in tips)
        + electron_current[destinations.index("substrate")]
    )
    returned = float(electron_current[k])

    def scalar(value, units, long_name):
        return ((), value, {"units": units, "long_name": long_name})

    data = {
        "electron_current": (
            ("destination",),
            electron_current,
            {"units": "A", "long_name": "secondary electron current"},
        ),
        "ion_current": scalar(
            float(np.sum(ion_current)), "A", f"ion current to the {electrode}"
        ),
        "neutral_rate": scalar(
            neutral_rate, "1/s", f"neutral fragments hitting the {electrode}"
        ),
        "emitted_electron_current": scalar(
            emitted_electrons, "A", f"secondary electron current of the {electrode}"
        ),
        "emitted_current": scalar(emitted_ions, "A", "emitted ion current"),
        "emitter_current": scalar(
            emitted_ions + to_tip, "A", "current of the emitter's supply"
        ),
        "electrode_current": scalar(
            float(np.sum(ion_current)) + emitted_electrons - returned,
            "A",
            f"current of the {electrode}'s supply",
        ),
    }
    return xr.Dataset(
        data,
        coords={"destination": destinations},
        attrs={
            "electrode": electrode,
            "electron_yield": float(electron_yield),
            "neutral_yield": float(neutral_yield),
            "energy": float(energy),
            "impacts": int(rate.size),
            "unresolved_impacts": int(np.sum(~found)),
        },
    )
