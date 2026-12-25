"""Steady-state trajectories through ion-optics fields.

Beams, tracing, space charge and diagnostic planes.

Particles move in 3D Cartesian coordinates ``(x, y, z)``. In cylindrical geometry the fields
depend on ``(x, r)`` with ``r = sqrt(y^2 + z^2)``: a trajectory stands for a ring of charge,
and the Cartesian form needs no special treatment of the axis. Each trajectory carries a
current ``I`` [A] (per unit depth [A/m] in planar geometry), a magnitude, and deposits the
charge ``sign(q) I dt`` at the midpoint of every step, with an area-weighted linear shape,
then the charge is divided by the node volumes.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scope_profiler
from cunumpy.xp import to_numpy
from methodcard import ConvergenceProblem, Rule, method
from mpiparticles import boris_velocity, lorentz_factor, proper_velocity
from scipy import constants

from beamtracer._profiling import PROFILE_TAGS
from beamtracer.kernels.deposit_trajectories_2d import kernel as deposit_trajectories_2d
from beamtracer.kernels.trace_trajectories_2d import kernel as trace_trajectories_2d
from beamtracer.solver.charge_changing import ChargeChanging, ChargeTallies
from beamtracer.solver.device import (
    DEVICES,
    SINGLE_SLABS,
    BeamStart,
    KeptStart,
    TraceUnits,
    array_module,
    array_module_of,
    gpu_available,
    plane_records,
    start_electrodes,
    trace_precision,
)
from beamtracer.solver.fields import StaggeredElectricField
from beamtracer.solver.fragmentation import Fragmentation, NeutralFragments, fly
from beamtracer.solver.mesh import IonOpticsMesh
from beamtracer.solver.parallel import (
    add_slabs,
    map_chunks,
    num_threads,
    share_of,
    trace_order,
)
from beamtracer.solver.refinement import Layout, PatchedElectricField

#: Status of a finished trajectory.
TRANSMITTED, BACKWARD, WALL, ELECTRODE, MAX_STEPS = 0, 1, 2, 3, 4
STATUS_NAMES = ("transmitted", "backward", "wall", "electrode", "max_steps")
#: Status in the compiled tracer: still moving, or stopped where an electrode surface
#: cuts its sub-cell (decided by the electrode's own test).
_ALIVE, _PAUSED = -1, -2
#: Sub-cells per cell side of the electrode lookup of the compiled tracer.
SUBCELLS = 8
#: The integrators of `BeamTracer`, numbered as in the compiled tracer.
INTEGRATORS = ("rk4", "boris")


def _geometry(mesh: IonOpticsMesh) -> int:
    """The compiled tracer's geometry: 0 planar, 1 cylindrical, 2 planar with a symmetry plane."""
    if mesh.symmetry_plane:
        return 2
    return int(mesh.cylindrical)


def _cartesian(
    components: tuple[np.ndarray, ...], cy: np.ndarray, cz: np.ndarray
) -> np.ndarray:
    """``(3, N)`` Cartesian vectors from their ``(x, r[, theta])`` components.

    ``(cy, cz)`` is the radial unit vector in ``(y, z)``; the azimuthal one is
    ``(-cz, cy)``, so that ``x, r, theta`` are right-handed.
    """
    axial, radial = components[0], components[1]
    out = np.stack([axial, radial * cy, radial * cz], axis=0)
    if len(components) > 2:
        out[1] -= components[2] * cz
        out[2] += components[2] * cy
    return out


@dataclass
class BeamParticles:
    """Particle starting states.

    Positions and velocities ``(3, N)``, charge [C], mass [kg], current [A] and species
    index per particle.
    """

    position: np.ndarray
    velocity: np.ndarray
    charge: np.ndarray
    mass: np.ndarray
    current: np.ndarray
    species: np.ndarray

    @staticmethod
    def empty() -> BeamParticles:
        """Return a set of no particles."""
        return BeamParticles(
            np.zeros((3, 0)),
            np.zeros((3, 0)),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0, dtype=np.int32),
        )

    @staticmethod
    def concatenate(parts: Sequence[BeamParticles]) -> BeamParticles:
        """Join several particle sets."""
        return BeamParticles(
            np.concatenate([p.position for p in parts], axis=1),
            np.concatenate([p.velocity for p in parts], axis=1),
            *(
                np.concatenate([getattr(p, name) for p in parts])
                for name in ("charge", "mass", "current", "species")
            ),
        )

    def subset(self, index: np.ndarray | slice) -> BeamParticles:
        """Return the particles at ``index``."""
        return BeamParticles(
            self.position[:, index],
            self.velocity[:, index],
            self.charge[index],
            self.mass[index],
            self.current[index],
            self.species[index],
        )

    def __len__(self) -> int:
        """Return the number of particles."""
        return int(self.position.shape[1])


def _gaussian_samples(num: int, sampling: str | np.random.Generator) -> np.ndarray:
    """Return ``(num, 3)`` standard normal samples, quasi-random or random."""
    if isinstance(sampling, np.random.Generator):
        return sampling.standard_normal((num, 3))
    if sampling != "sobol":
        raise ValueError(
            f"sampling must be 'sobol' or a numpy Generator, got {sampling!r}"
        )
    from scipy.stats import norm, qmc

    sobol = qmc.Sobol(d=3, scramble=False)
    sobol.fast_forward(1)  # skip the origin, whose inverse Gaussian is infinite
    return norm.ppf(sobol.random(num))


def _beam_speeds(
    energy: float,
    parallel_temperature: float,
    transverse_temperature: float,
    m: float,
    relativistic: bool,
) -> tuple[float, float, float]:
    """The speed of a beam of ``energy`` [eV] and its spreads, of particles of mass ``m`` [kg].

    Classical: ``sqrt(2 E e / m)`` and ``sqrt(T e / m)``. Relativistic: the proper speed
    ``u = sqrt(gamma^2 - 1) c`` with ``gamma = 1 + E e / (m c^2)``, the spreads those of
    ``u`` (the thermal momenta over the mass, ``sqrt(T e / m)`` for ``T << m c^2``).
    """
    if not relativistic:
        return (
            float(np.sqrt(2.0 * energy * constants.e / m)),
            float(np.sqrt(parallel_temperature * constants.e / m)),
            float(np.sqrt(transverse_temperature * constants.e / m)),
        )
    c = constants.c
    gamma = 1.0 + energy * constants.e / (m * c * c)
    return (
        float(c * np.sqrt(gamma * gamma - 1.0)),
        float(np.sqrt(parallel_temperature * constants.e / m)),
        float(np.sqrt(transverse_temperature * constants.e / m)),
    )


def _beam_rules() -> dict:
    """The SymPy rules of `beam_with_energy` (for the tests)."""
    import sympy

    j, energy, mass, length = sympy.symbols(
        "current_density energy mass length", positive=True
    )
    e, u = sympy.Float(constants.e), sympy.Float(constants.atomic_mass)

    def j_over_v(current_density, energy, mass):
        beam = beam_with_energy(
            1, current_density, 1.0, mass, energy, 0.0, 0.0, (0.0, 0.0), (0.0, 1.0),
            cylindrical=False,
        )  # fmt: skip
        return beam[1]

    def ring(current_density, length):
        beam = beam_with_energy(
            1, current_density, 1.0, 1.0, 1.0, 0.0, 0.0, (0.0, 0.0), (0.0, length),
            cylindrical=True,
        )  # fmt: skip
        return beam[0].current[0]

    return {
        "speed": Rule(
            j / sympy.sqrt(2 * energy * e / (mass * u)),
            implementation=j_over_v,
            ranges={"energy": (1.0, 1.0e4), "mass": (5.0e-4, 4.0)},
        ),
        # one ring at the middle of the line, r = s / 2
        "ring": Rule(sympy.pi * j * length**2, implementation=ring),
    }


@method(
    equations={
        "positions": r"\mathbf x_k = \mathbf a + \frac{k + 1/2}{N} (\mathbf b - \mathbf a), \qquad k = 0, \dots, N - 1",
        "velocities": r"\mathbf v = v_0 \hat{\mathbf n} + \sigma_\perp g_1 \hat{\mathbf t} + \sigma_\parallel g_2 \hat{\mathbf n} \ (+ \sigma_\perp g_3 \hat{\mathbf z} \text{ cylindrical}), \qquad \hat{\mathbf n} = (t_y, -t_x)",
        "speed": r"v_0 = \sqrt{\frac{2 E e}{m}}, \qquad \sigma_{\parallel,\perp} = \sqrt{\frac{T_{\parallel,\perp}\, e}{m}}, \qquad \rho_0 = \frac{J}{v_0}",
        "relativistic": r"\gamma_0 = 1 + \frac{E e}{m c^2}, \quad u_0 = c \sqrt{\gamma_0^2 - 1}, \qquad \mathbf u = u_0 \hat{\mathbf n} + \dots \text{ (spreads as above, in } \mathbf u), \qquad \mathbf v = \frac{\mathbf u}{\sqrt{1 + u^2/c^2}}, \quad \rho_0 = \frac{J}{v_0}",
        "ring": r"I_k = \frac{2\pi J s\, r_k}{N} \text{ (cylindrical, a ring)}, \qquad I_k = \frac{J s}{N} \text{ [A/m] (planar)}",
    },
    assumptions=(
        r"$s$ the length of the emission line from $\mathbf a$ to $\mathbf b$, $\hat{\mathbf t}$ its direction; the beam moves to its right",
        r"$g_{1,2,3}$ standard normal: an unscrambled 3D Sobol sequence (origin skipped) through the inverse normal, the same beam on every call, so the Vlasov iteration has a fixed point",
        r"the ring currents sum to $J \pi R^2$ up to the midpoint rule's $O(N^{-2})$ for a line along $r$",
    ),
    symbolic=_beam_rules,
)
def beam_with_energy(
    num_particles: int,
    current_density: float,
    charge: float,
    mass: float,
    energy: float,
    parallel_temperature: float,
    transverse_temperature: float,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    cylindrical: bool,
    species: int = 0,
    sampling: str | np.random.Generator = "sobol",
    relativistic: bool = False,
) -> tuple[BeamParticles, float]:
    """Seed a beam emitted from a line with a given energy; return it and ``J / v``.

    ``num_particles`` trajectories start evenly spaced on the line from ``start`` to ``end``
    (``(x, y)`` or ``(x, r)`` [m]), moving at ``energy`` [eV] perpendicular to it (to the
    right of the line direction), with Gaussian velocity spreads of ``parallel_temperature``
    along the motion and ``transverse_temperature`` across it (and, in cylindrical geometry,
    around the axis) [eV]. ``current_density`` [A/m^2], ``charge`` [e] and ``mass`` [u]. In
    cylindrical geometry the trajectory at radius ``r`` carries ``2 pi J s r / N`` (a ring),
    in planar geometry ``J s / N`` per unit depth, with ``s`` the line length.

    ``sampling`` ``"sobol"`` draws the velocity spreads from a 3D Sobol sequence through the
    inverse Gaussian distribution: the same beam on every call, so the
    Vlasov iteration reaches a fixed point. A `numpy.random.Generator` draws them at
    random instead.

    With ``relativistic`` the energy gives the proper speed ``u = c sqrt(gamma^2 - 1)``,
    ``gamma = 1 + E e / (m c^2)``, the spreads are drawn in the proper velocity ``u = gamma
    v``, and the particles get the velocities ``u / gamma`` (for a `BeamTracer` with
    ``relativistic=True``); ``J / v`` is taken with the speed ``u / gamma``.
    """
    q = charge * constants.e
    m = mass * constants.atomic_mass
    v, dvp, dvt = _beam_speeds(
        energy, parallel_temperature, transverse_temperature, m, relativistic
    )
    (x1, y1), (x2, y2) = start, end
    s = float(np.hypot(x2 - x1, y2 - y1))
    if s == 0.0:
        raise ValueError("the beam start line has zero length")
    tangent = np.array([x2 - x1, y2 - y1]) / s
    normal = np.array([tangent[1], -tangent[0]])
    frac = (np.arange(num_particles) + 0.5) / num_particles
    px = x1 + (x2 - x1) * frac
    py = y1 + (y2 - y1) * frac
    g = _gaussian_samples(num_particles, sampling)
    vx = normal[0] * v + tangent[0] * dvt * g[:, 0] + normal[0] * dvp * g[:, 1]
    vy = normal[1] * v + tangent[1] * dvt * g[:, 0] + normal[1] * dvp * g[:, 1]
    vz = dvt * g[:, 2] if cylindrical else np.zeros(num_particles)
    if cylindrical:
        current = 2.0 * np.pi * current_density * s * py / num_particles
    else:
        current = np.full(num_particles, current_density * s / num_particles)
    velocity = np.stack([vx, vy, vz], axis=0)
    if relativistic:  # the proper velocities u to velocities u / gamma
        velocity = velocity / lorentz_factor(velocity, constants.c)
        v = v / float(np.sqrt(1.0 + (v / constants.c) ** 2))
    particles = BeamParticles(
        position=np.stack([px, py, np.zeros(num_particles)], axis=0),
        velocity=velocity,
        charge=np.full(num_particles, q),
        mass=np.full(num_particles, m),
        current=current,
        species=np.full(num_particles, species, dtype=np.int32),
    )
    return particles, current_density / v


@dataclass
class PlaneHits:
    """Crossings of a plane ``x = position``.

    The crossing point and velocity ``(3, N)``, current, species index and the direction of
    the crossing (+1 or -1); with charge changes also the charge-state fractions
    ``(states, N)``.
    """

    position_x: float
    point: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))
    current: np.ndarray = field(default_factory=lambda: np.zeros(0))
    species: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    direction: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    fractions: np.ndarray | None = None

    def append(
        self, point, velocity, current, species, direction, fractions=None
    ) -> None:
        """Add crossings."""
        self.point = np.concatenate([self.point, point], axis=1)
        self.velocity = np.concatenate([self.velocity, velocity], axis=1)
        self.current = np.concatenate([self.current, current])
        self.species = np.concatenate([self.species, species.astype(np.int32)])
        self.direction = np.concatenate([self.direction, direction.astype(np.int8)])
        if fractions is not None:
            self.fractions = (
                fractions
                if self.fractions is None
                else np.concatenate([self.fractions, fractions], axis=1)
            )


@dataclass
class TraceResult:
    """The outcome of tracing a set of particles."""

    #: The charge density on the mesh's nodes or, with refinement, on the composite
    #: nodes (node charges, or the per-patch ones, until the trace finalizes them).
    charge_density: Any
    status: np.ndarray
    electrode: np.ndarray
    planes: list[PlaneHits]
    trajectories: list[np.ndarray]
    trajectory_species: np.ndarray
    steps: int
    #: With charge changes: every trajectory's final fractions ``(states, N)``.
    fractions: np.ndarray | None = None
    #: With charge changes: what the beam did to its targets (this rank's share).
    tallies: ChargeTallies | None = None
    #: With ``deposit_current``: the current density [A/m^2] on the base mesh's nodes,
    #: the axial component ``(nx, ny)`` in 2D, ``(3, nx, ny, nz)`` in 3D.
    current_density: np.ndarray | None = None
    #: With fragmentation: the neutral fragments, flown to where they end.
    neutrals: NeutralFragments | None = None
    #: Every trajectory's current [A] at its end (with fragmentation, after the split
    #: into strata).
    current: np.ndarray | None = None
    #: Every trajectory's species at its end (with fragmentation, a product's).
    species: np.ndarray | None = None
    #: Every trajectory's Cartesian position ``(3, N)`` [m] where it ends, the first point
    #: of its step inside an electrode or beyond the mesh (the 2D NumPy and the 3D tracer).
    end: np.ndarray | None = None
    #: Every trajectory's velocity ``(3, N)`` [m/s] at its end (where ``end`` is).
    end_velocity: np.ndarray | None = None


def _boris_problem() -> ConvergenceProblem:
    """The harmonic field of `_rk4_problem`, with Boris's kick--drift--kick."""
    mesh = IonOpticsMesh((3, 3), (0.0, 0.0), 1.0, "planar")
    tracer = BeamTracer(mesh, lambda x, y: (-x, -y), integrator="boris")
    qm = np.ones(1)

    def error(dt: float) -> float:
        x, v = np.array([[1.0], [0.0], [0.0]]), np.array([[0.0], [1.0], [0.0]])
        steps = round(2.0 / dt)
        for _ in range(steps):
            x, v = tracer._boris(x, v, None, dt, qm)
        t = steps * dt
        return float(np.hypot(x[0, 0] - np.cos(t), x[1, 0] - np.sin(t)))

    return ConvergenceProblem(error, steps=[0.2, 0.1, 0.05, 0.025])


def _rk4_problem() -> ConvergenceProblem:
    """A harmonic field ``E = -(x, y)``: a circle of unit radius, against ``cos t``."""
    mesh = IonOpticsMesh((3, 3), (0.0, 0.0), 1.0, "planar")
    tracer = BeamTracer(mesh, lambda x, y: (-x, -y))
    qm = np.ones(1)

    def error(dt: float) -> float:
        x, v = np.array([[1.0], [0.0], [0.0]]), np.array([[0.0], [1.0], [0.0]])
        steps = round(2.0 / dt)
        for _ in range(steps):
            x, v = tracer._rk4(x, v, tracer.acceleration(x, v, qm), dt, qm)
        t = steps * dt
        return float(np.hypot(x[0, 0] - np.cos(t), x[1, 0] - np.sin(t)))

    return ConvergenceProblem(error, steps=[0.2, 0.1, 0.05, 0.025])


def mirror_back(
    mesh: IonOpticsMesh, faces: Sequence[str], x: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Mirror the states ``x``, ``v`` ``(3, N)`` beyond the ``faces`` back; return which.

    ``"x_min"``: ``x -> 2 x_0 - x``, ``v_x -> -v_x``; ``"y_min"`` and ``"y_max"`` the same
    in ``y`` (planar), ``"y_max"`` in cylindrical geometry the radius ``r -> 2 r_1 - r``
    with the radial velocity reversed. The arrays are changed in place.
    """
    (x0, y0), (_, y1) = mesh.origin, mesh.upper
    back = np.zeros(x.shape[1], dtype=bool)
    if "x_min" in faces:
        m = x[0] < x0
        x[0, m] = 2.0 * x0 - x[0, m]
        v[0, m] = -v[0, m]
        back |= m
    if "y_min" in faces and not mesh.cylindrical:
        m = x[1] < y0
        x[1, m] = 2.0 * y0 - x[1, m]
        v[1, m] = -v[1, m]
        back |= m
    if "y_max" in faces:
        if mesh.cylindrical:
            r = np.hypot(x[1], x[2])
            m = r > y1
            if m.any():
                e1, e2 = x[1, m] / r[m], x[2, m] / r[m]
                radial = v[1, m] * e1 + v[2, m] * e2
                v[1, m] -= 2.0 * radial * e1
                v[2, m] -= 2.0 * radial * e2
                scale = (2.0 * y1 - r[m]) / r[m]
                x[1, m] *= scale
                x[2, m] *= scale
        else:
            m = x[1] > y1
            x[1, m] = 2.0 * y1 - x[1, m]
            v[1, m] = -v[1, m]
        back |= m
    return back


@method(
    equations={
        "rk4": r"\mathbf y^{n+1} = \mathbf y^n + \frac{\Delta t}{6}(\mathbf k_1 + 2\mathbf k_2 + 2\mathbf k_3 + \mathbf k_4), \qquad \mathbf y = (\mathbf x, \mathbf v), \quad \dot{\mathbf y} = (\mathbf v, \mathbf a(\mathbf x, \mathbf v))",
        "step": r"\Delta t = f \min\left(\frac{h}{|\mathbf v|}, \sqrt{\frac{2h}{|\mathbf a|}}\right), \qquad 0 < f \le 1",
    },
    order=4,
    assumptions=(
        r"$f$ = `step_fraction` (0.5 by default); a non-finite estimate (a particle at rest without force) falls back to $f h$",
        r"each particle has its own step; the field at the stage points",
        r"the order is that of the integrator in $\Delta t$; the plane crossings are interpolated linearly along a step",
    ),
    components=("beamtracer.solver.tracer.BeamTracer.acceleration",),
    problem=_rk4_problem,
)
class BeamTracer:
    """Trace particles through a static electric (and magnetic) field.

    ``electric`` returns ``(E_x, E_y)`` at ``(x, y)`` (``y`` is the radius in cylindrical
    geometry). ``magnetic`` returns ``(B_x, B_r)`` or ``(B_x, B_r, B_theta)`` at
    ``(x, r)`` in cylindrical geometry, ``(B_x, B_y, B_z)`` at ``(x, y)`` in planar
    geometry. ``imposed_electric`` is an external field added to ``electric``, three
    components the same way (e.g. from a `plasma_data.FieldMap`). The step of
    each particle is ``step_fraction`` times the estimate
    ``min(h / |v|, sqrt(2 h / |a|))``, integrated with the classical Runge--Kutta method.
    """

    def __init__(
        self,
        mesh: IonOpticsMesh,
        electric: (
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None
        ),
        magnetic: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]]
        | None = None,
        *,
        imposed_electric: (
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]] | None
        ) = None,
        step_fraction: float = 0.5,
        max_steps: int = 100_000,
        planes: Sequence[float] = (),
        save_trajectories: int = 0,
        charge_changing: ChargeChanging | None = None,
        fragmentation: Fragmentation | None = None,
        compiled: bool | None = None,
        device: str = "cpu",
        precision: str | None = None,
        integrator: str = "rk4",
        relativistic: bool = False,
        speed_of_light: float = constants.c,
        mirror_faces: Sequence[str] = (),
    ) -> None:
        """Set up the tracer; ``save_trajectories`` keeps every n-th trajectory (0: none).

        ``charge_changing`` lets every trajectory carry charge-state fractions that
        change on the targets it crosses, or one state that changes at sampled
        events (see `beamtracer.solver.charge_changing`). ``fragmentation`` lets beam
        ions decay in flight (`beamtracer.solver.fragmentation`). ``compiled`` chooses the
        compiled tracer (`compiled_available`) or the NumPy one; ``None`` takes the
        compiled one where it applies. ``device`` is ``"cpu"`` (the Pyccel kernel on
        the host, in OpenMP threads) or ``"gpu"`` (its CUDA version on a GPU through
        CuPy, one thread per trajectory; the messages of MPI ranks stay on the host).
        ``precision`` is ``"float32"`` (the GPU only, and its default) or ``"float64"``.
        ``integrator`` is ``"rk4"`` (`_rk4`, four field evaluations a step) or
        ``"boris"`` (`_boris`, one).

        With ``relativistic`` the particles move by the relativistic equations of motion:
        the tracer advances their proper velocities ``u = gamma v`` (made from the
        particles' velocities at the start; the plane crossings record ``u / gamma``),
        Boris's step is mpiparticles' relativistic one. ``speed_of_light`` [m/s] is ``c``.

        ``mirror_faces`` (of ``"x_min"``, ``"y_min"`` in planar geometry, ``"y_max"``) are
        symmetry planes of the trajectories (the field must have a zero normal derivative
        there): one that ends a step beyond such a face comes back mirrored
        (`mirror_back`, in the compiled tracer within its kernel) instead of ending (e.g.
        halfway to the next aperture of a grid).
        """
        if not 0.0 < step_fraction <= 1.0:
            raise ValueError(f"step_fraction must be in (0, 1], got {step_fraction}")
        self.mesh = mesh
        self.electric = electric
        self.magnetic = magnetic
        self.imposed_electric = imposed_electric
        self.step_fraction = float(step_fraction)
        #: The faces that mirror the trajectories back.
        self.mirror_faces = tuple(mirror_faces)
        allowed = (
            ("x_min", "y_max") if mesh.cylindrical else ("x_min", "y_min", "y_max")
        )
        if any(face not in allowed for face in self.mirror_faces):
            raise ValueError(
                f"mirror_faces must be among {allowed}, got {self.mirror_faces}"
            )
        if integrator not in INTEGRATORS:
            raise ValueError(
                f"integrator must be one of {INTEGRATORS}, got {integrator!r}"
            )
        self.integrator = integrator
        #: Whether the motion is relativistic, and the speed of light [m/s].
        self.relativistic = bool(relativistic)
        self.speed_of_light = float(speed_of_light)
        #: The beam's own magnetic field, a function like ``magnetic`` added to it (set by
        #: the Vlasov iteration, `beamtracer.solver.self_field`).
        self.self_magnetic: (
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]] | None
        ) = None
        #: Whether a trace also deposits the axial current density
        #: (`TraceResult.current_density`, NumPy tracer only).
        self.deposit_current = False
        self.max_steps = int(max_steps)
        self.planes = tuple(float(p) for p in planes)
        self.save_trajectories = int(save_trajectories)
        self.charge_changing = charge_changing
        if fragmentation is not None and charge_changing is not None:
            raise ValueError("fragmentation and charge changes do not combine yet")
        self.fragmentation = fragmentation
        #: The compiled tracer (True), the NumPy one (False) or the compiled one where
        #: it applies (None).
        self.compiled = compiled
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        #: The device of the compiled tracer: the host CPU or a CUDA GPU.
        self.device = device
        #: The precision of a trace, ``None`` for the device's own (`trace_precision`).
        self.precision = precision
        trace_precision(device, precision)
        self._kept = KeptStart()
        self._lookup: tuple[np.ndarray, np.ndarray] | None = None
        #: Buffer sizes of the compiled tracer: crossings per plane and trajectory,
        #: points per kept trajectory; grown when a trace needs more.
        self._capacity = (4, 1024)
        #: Sums the node charges over MPI ranks that each trace a share of the beam.
        self.reduce: Callable[[np.ndarray], np.ndarray] | None = None
        #: With MPI, this rank and the number of ranks, and a function returning the
        #: arrays of all ranks in rank order: the ranks share the electrode lookup.
        self.ranks: tuple[int, int] = (0, 1)
        self.allgather: Callable[[np.ndarray], list[np.ndarray]] | None = None
        #: The OpenMP threads of the compiled tracer (``None``: `parallel.num_threads`).
        self.threads: int | None = None
        #: The steps every trajectory took in the last compiled trace: the next one shares
        #: the work among the threads by them, if it has as many trajectories.
        self.last_steps: np.ndarray | None = None
        #: The random stream of analog charge changes, e.g. the MPI rank.
        self.stream = 0
        # Cells with an electrode node or a node next to one: only particles in these cells
        # are tested against the electrodes.
        touch = (mesh.solid >= 0) | mesh.near_solid
        self._electrode_cells = (
            touch[:-1, :-1] | touch[1:, :-1] | touch[:-1, 1:] | touch[1:, 1:]
        )

    def _velocity(self, v: np.ndarray) -> np.ndarray:
        """The velocity of the state ``v``: ``u / gamma`` with `relativistic`, else ``v``."""
        if not self.relativistic:
            return v
        return v / lorentz_factor(v, self.speed_of_light)

    # -- fields -----------------------------------------------------------------------------

    @method(
        equations={
            "motion": r"\frac{d\mathbf x}{dt} = \mathbf v, \qquad \frac{d\mathbf v}{dt} = \frac{q}{m}\left(\mathbf E + \mathbf v \times \mathbf B\right)",
            "relativistic": r"\frac{d\mathbf x}{dt} = \frac{\mathbf u}{\gamma}, \qquad \frac{d\mathbf u}{dt} = \frac{q}{m}\left(\mathbf E + \frac{\mathbf u}{\gamma} \times \mathbf B\right), \qquad \gamma = \sqrt{1 + \frac{u^2}{c^2}}",
            "planar": r"\mathbf E = (E_x, E_y, 0)(x, y) + \mathbf E_\mathrm{imp}(x, y), \qquad \mathbf B = \mathbf B(x, y)",
            "cylindrical": r"r = \sqrt{y^2 + z^2}, \qquad \mathbf E = E_x \hat{\mathbf x} + E_r \hat{\mathbf r} + \mathbf E_\mathrm{imp}, \qquad \mathbf B = B_x \hat{\mathbf x} + B_r \hat{\mathbf r} + B_\theta \hat{\boldsymbol\theta}, \qquad \hat{\boldsymbol\theta} = \hat{\mathbf x} \times \hat{\mathbf r}",
            "symmetry_plane": r"s = \operatorname{sign}(y - y_0), \quad \tilde y = y_0 + |y - y_0|: \qquad \mathbf E = (E_x, s E_y, 0)(x, \tilde y), \qquad \mathbf B = (s B_x, B_y, s B_z)(x, \tilde y)",
            "mean_charge": r"q = \bar q = e \sum_s z_s F_s \quad \text{(charge changes in fractions mode)}",
        },
        assumptions=(
            r"classical, or relativistic with `relativistic` (the state is then the proper velocity $\mathbf u = \gamma \mathbf v$, $m$ the rest mass); 3D Cartesian motion in fields of $(x, y)$ or $(x, r)$, so a trajectory crossing the axis continues at negative $y$",
            r"symmetry plane (planar): the geometry is mirrored at $y = y_0$; a trajectory crossing it continues in the mirrored field and deposits at $\tilde y$",
            r"cylindrical: a trajectory stands for a ring of charge; on the axis $\hat{\mathbf r} = 0$, so $E_r$ and $B_r$ do not act there",
            r"the imposed $\mathbf E_\mathrm{imp}$ and $\mathbf B$ (solenoids, a field map) are static and given in the plane: ``(x, y)`` or ``(x, r)``, the cylindrical ones axial, radial (and azimuthal)",
        ),
    )
    def acceleration(self, x: np.ndarray, v: np.ndarray, qm: np.ndarray) -> np.ndarray:
        """Return the acceleration ``(3, N)`` at positions ``x`` and velocities ``v``.

        With `relativistic` ``v`` is the proper velocity ``u`` and the acceleration
        ``du/dt``.
        """
        electric, magnetic = self.fields(x)
        force = electric
        if magnetic is not None:
            force += np.cross(self._velocity(v), magnetic, axis=0)
        return qm * force

    def _magnetic(
        self,
    ) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]] | None:
        """The imposed magnetic field plus the beam's own, or None for neither."""
        imposed, own = self.magnetic, self.self_magnetic
        if own is None or imposed is None:
            return own if imposed is None else imposed

        def total(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
            a, b = imposed(x, y), own(x, y)
            if len(a) < len(b):
                a = (*a, np.zeros_like(a[0]))
            return tuple(p + q for p, q in zip(a, b, strict=True))

        return total

    def fields(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the Cartesian ``E`` and ``B`` ``(3, N)`` at positions ``x`` (``B`` or None)."""
        electric = self.electric
        magnetic = self._magnetic()
        if electric is None:
            raise RuntimeError("the tracer has no electric field yet")
        if not self.mesh.cylindrical:
            y, s = x[1], None
            if self.mesh.symmetry_plane:
                # the mirrored field below the plane: E_y, B_x and B_z change sign
                y0 = self.mesh.origin[1]
                s = np.where(x[1] < y0, -1.0, 1.0)
                y = y0 + np.abs(x[1] - y0)
            ex, ey = electric(x[0], y)
            e = np.stack([ex, ey, np.zeros_like(ex)], axis=0)
            if self.imposed_electric is not None:
                e += np.stack(self.imposed_electric(x[0], y), axis=0)
            if s is not None:
                e[1] *= s
            if magnetic is None:
                return e, None
            b = np.stack(magnetic(x[0], y), axis=0)
            if s is not None:
                b[0] *= s
                b[2] *= s
            return e, b
        r = np.hypot(x[1], x[2])
        with np.errstate(invalid="ignore", divide="ignore"):
            cy = np.where(r > 0.0, x[1] / r, 0.0)
            cz = np.where(r > 0.0, x[2] / r, 0.0)
        ex, er = electric(x[0], r)
        e = _cartesian((ex, er), cy, cz)
        if self.imposed_electric is not None:
            e += _cartesian(self.imposed_electric(x[0], r), cy, cz)
        if magnetic is None:
            return e, None
        return e, _cartesian(magnetic(x[0], r), cy, cz)

    def _rk4(self, x, v, a, dt, qm):
        """One classical Runge--Kutta step of ``dx/dt = v, dv/dt = a(x, v)``.

        With `relativistic` ``v`` is the proper velocity ``u``: ``dx/dt = u / gamma``.
        """
        d = dt
        k1x, k1v = self._velocity(v), a
        u2 = v + 0.5 * d * k1v
        k2x = self._velocity(u2)
        k2v = self.acceleration(x + 0.5 * d * k1x, u2, qm)
        u3 = v + 0.5 * d * k2v
        k3x = self._velocity(u3)
        k3v = self.acceleration(x + 0.5 * d * k2x, u3, qm)
        u4 = v + d * k3v
        k4x = self._velocity(u4)
        k4v = self.acceleration(x + d * k3x, u4, qm)
        x_new = x + d / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v_new = v + d / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        return x_new, v_new

    def _kick(self, v, e, b, tau, qm):
        """Advance ``v`` by ``tau`` in the fields ``e``, ``b``: Boris's half kick, rotation, half kick.

        The compiled `mpiparticles.boris_velocity` (relativistic with `relativistic`, on the
        proper velocity); ``v`` is not changed.
        """
        velocity = np.array(v, dtype=float, order="C")
        boris_velocity(
            velocity, e, b, tau, qm,
            relativistic=self.relativistic, speed_of_light=self.speed_of_light,
        )  # fmt: skip
        return velocity

    @method(
        equations={
            "kick": r"\mathbf v^{n+1/2} = \mathcal B_{\Delta t/2}(\mathbf x^n)\, \mathbf v^n, \qquad \mathbf x^{n+1} = \mathbf x^n + \Delta t\, \mathbf v^{n+1/2}, \qquad \mathbf v^{n+1} = \mathcal B_{\Delta t/2}(\mathbf x^{n+1})\, \mathbf v^{n+1/2}",
            "boris": r"\mathcal B_\tau \mathbf v: \ \mathbf v^- = \mathbf v + \tfrac{\tau}{2} \tfrac{q}{m}\mathbf E, \ \mathbf t = \tfrac{\tau}{2}\tfrac{q}{m}\mathbf B, \ \mathbf v^+ = \mathbf v^- + (\mathbf v^- + \mathbf v^- \times \mathbf t) \times \frac{2\mathbf t}{1 + t^2}, \ \mathcal B_\tau \mathbf v = \mathbf v^+ + \tfrac{\tau}{2}\tfrac{q}{m}\mathbf E",
        },
        order=2,
        assumptions=(
            r"kick--drift--kick with the velocity at whole steps, so the step may change from one step to the next; the field at the end of a step is that of the start of the next, one evaluation a step",
            r"without $\mathbf B$ it is the velocity Verlet method; the rotation keeps $|\mathbf v|$ in a pure $\mathbf B$",
            r"the same step $\Delta t$ as `rk4`; second order against its fourth, while the interpolated field is itself second order in $h$",
            r"relativistic: $\mathcal B_\tau$ acts on $\mathbf u = \gamma \mathbf v$ with $\mathbf t = \tfrac{\tau}{2}\tfrac{q}{m}\mathbf B / \gamma^-$ (mpiparticles' relativistic Boris), and the drift is $\Delta t\, \mathbf u^{n+1/2} / \gamma^{n+1/2}$",
        ),
        components=("beamtracer.solver.tracer.BeamTracer.acceleration",),
        problem=_boris_problem,
    )
    def _boris(self, x, v, a, dt, qm):
        """One kick--drift--kick step of Boris's method from ``x``, ``v``.

        ``a`` is the acceleration at the start (or None); without a magnetic field the
        kicks are ``tau a``, as in the compiled tracer.
        """
        tau = 0.5 * dt
        if self._magnetic() is None:
            if a is None:
                a = self.acceleration(x, v, qm)
            half = v + tau * a
            x_new = x + dt * self._velocity(half)
            return x_new, half + tau * self.acceleration(x_new, half, qm)
        e, b = self.fields(x)
        half = self._kick(v, e, b, tau, qm)
        x_new = x + dt * self._velocity(half)
        e, b = self.fields(x_new)
        return x_new, self._kick(half, e, b, tau, qm)

    def _project(self, x: np.ndarray) -> np.ndarray:
        """Return the mesh coordinates ``(x, y)`` or ``(x, r)`` of Cartesian points.

        With a symmetry plane, ``y`` below it is mirrored onto the mesh.
        """
        module = array_module_of(x)
        if self.mesh.cylindrical:
            return module.stack([x[0], module.hypot(x[1], x[2])], axis=0)
        if self.mesh.symmetry_plane:
            y0 = self.mesh.origin[1]
            return module.stack([x[0], y0 + module.abs(x[1] - y0)], axis=0)
        return x[:2]

    def _near_electrode(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Return whether points lie in a cell that touches an electrode."""
        mesh = self.mesh
        i = np.clip(mesh.index_x(px).astype(np.int64), 0, mesh.shape[0] - 2)
        j = np.clip(
            ((py - mesh.origin[1]) / mesh.h).astype(np.int64), 0, mesh.shape[1] - 2
        )
        return self._electrode_cells[i, j]

    def _layout(self) -> Layout | None:
        """The composite nodes of the field's patches, or None for a field of the mesh."""
        field = self.electric
        return field.layout if isinstance(field, PatchedElectricField) else None

    def _finalize_base(self, charge: np.ndarray) -> np.ndarray:
        """Divide node values of the base mesh by its node volumes (halved on the faces)."""
        mesh = self.mesh
        h = mesh.h
        density = charge.copy()
        # the length of every node's cell along x: half of each edge (an end node's half)
        length = np.zeros(mesh.shape[0])
        length[:-1] += 0.5 * mesh.dx
        length[1:] += 0.5 * mesh.dx
        if mesh.cylindrical:
            j = np.arange(mesh.shape[1])
            r1 = (j - 0.5) * h + mesh.origin[1]
            r2 = (j + 0.5) * h + mesh.origin[1]
            ring = np.pi * (r2 * r2 - r1 * r1)
            ring[0] = np.pi * (h + mesh.origin[1]) ** 2
            density /= length[:, None] * ring[None, :]
        else:
            density /= length[:, None] * h
        density[:, 0] *= 2.0
        density[:, -1] *= 2.0
        return density

    def _finalize(self, charge: np.ndarray) -> np.ndarray:
        """Divide the node charges by the node volumes (the composite ones if refined)."""
        layout = self._layout()
        if layout is not None:
            return charge / layout.volumes
        return self._finalize_base(charge)

    def _cross(
        self,
        hits: PlaneHits,
        x,
        v,
        x_new,
        v_new,
        current,
        species,
        f=None,
        f_new=None,
        switch=None,
    ) -> None:
        """Record the particles crossing the plane ``x = hits.position_x`` in this step.

        The fractions are interpolated along the step, or with ``switch`` (the
        share of the step where each trajectory changed state) taken before or
        after it.
        """
        xp = hits.position_x
        before = x[0] - xp
        after = x_new[0] - xp
        crossed = (before < 0.0) != (after < 0.0)
        if not crossed.any():
            return
        s = before[crossed] / (before[crossed] - after[crossed])
        point = x[:, crossed] + s * (x_new[:, crossed] - x[:, crossed])
        point[0] = xp
        velocity = v[:, crossed] + s * (v_new[:, crossed] - v[:, crossed])
        direction = np.where(after[crossed] >= 0.0, 1, -1)
        fractions = None
        if f is not None:
            assert f_new is not None
            if switch is None:
                fractions = f[:, crossed] + s * (f_new[:, crossed] - f[:, crossed])
            else:
                fractions = np.where(
                    s < switch[crossed], f[:, crossed], f_new[:, crossed]
                )
        hits.append(
            point, velocity, current[crossed], species[crossed], direction, fractions
        )

    def _inside(self, x: np.ndarray, x_new: np.ndarray) -> np.ndarray:
        """The share of every step from ``x`` to ``x_new`` before it leaves the mesh."""
        mesh = self.mesh
        start, end = self._project(x), self._project(x_new)
        share = np.ones(start.shape[1])
        bounded = not (mesh.cylindrical or mesh.symmetry_plane)
        lower = (mesh.origin[0], mesh.origin[1] if bounded else None)
        for axis in range(2):
            span = end[axis] - start[axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                if lower[axis] is not None:
                    out = end[axis] < lower[axis]
                    share[out] = np.minimum(
                        share[out], (lower[axis] - start[axis][out]) / span[out]
                    )
                out = end[axis] > mesh.upper[axis]
                share[out] = np.minimum(
                    share[out], (mesh.upper[axis] - start[axis][out]) / span[out]
                )
        return np.clip(share, 0.0, 1.0)

    def _new_charge(self) -> np.ndarray | list[np.ndarray]:
        """Zero node charges: ``(nx, ny)``, or one array per patch."""
        field = self.electric
        if isinstance(field, PatchedElectricField):
            return [np.zeros(patch.mesh.shape) for patch in field.patches]
        return np.zeros(self.mesh.shape)

    def _spacing(self, x: np.ndarray) -> np.ndarray | float:
        """The node spacing at Cartesian points: the finest patch's, or the mesh's."""
        field = self.electric
        if isinstance(field, PatchedElectricField):
            return field.spacing(*self._project(x))
        return self.mesh.spacing_at(x[0])

    @scope_profiler.profile("beamtracer.deposit", tags=PROFILE_TAGS)
    def _deposit(
        self, charge: np.ndarray | list[np.ndarray], points: np.ndarray, q: np.ndarray
    ) -> None:
        """Add charges ``q`` at ``points`` to the node charges.

        With an area-weighted linear shape, on the mesh ``(nx, ny)`` or, with patches, on
        the finest patch at each point.
        """
        if not len(q):
            return
        px, py = self._project(points)
        q = np.asarray(q, dtype=float)
        if isinstance(charge, list):
            field = self.electric
            assert isinstance(field, PatchedElectricField)
            which = field.patch_of(px, py)
            parts = [
                (patch.mesh, charge[k], which == k)
                for k, patch in enumerate(field.patches)
            ]
        else:
            parts = [(self.mesh, charge, slice(None))]
        for mesh, target, mine in parts:
            if isinstance(mine, np.ndarray) and not mine.any():
                continue
            # on a graded axis the kernel locates the points by their uniform coordinate
            deposit_trajectories_2d(
                np.ascontiguousarray(mesh.logical_x(px[mine])),
                np.ascontiguousarray(py[mine]),
                np.ascontiguousarray(q[mine]),
                *map(float, mesh.logical_origin),
                mesh.h,
                int(mesh.cylindrical),
                target,
            )

    def _deposit_base(
        self, target: np.ndarray, points: np.ndarray, q: np.ndarray
    ) -> None:
        """Add ``q`` at ``points`` to the node values ``target`` of the base mesh."""
        if not len(q):
            return
        px, py = self._project(points)
        mesh = self.mesh
        # on a graded axis the kernel locates the points by their uniform coordinate
        deposit_trajectories_2d(
            np.ascontiguousarray(mesh.logical_x(px)),
            np.ascontiguousarray(py),
            np.ascontiguousarray(q, dtype=float),
            *map(float, mesh.logical_origin),
            mesh.h,
            int(mesh.cylindrical),
            target,
        )

    def _state(self, velocity: np.ndarray) -> np.ndarray:
        """The traced state of particles with ``velocity``: the proper velocity with `relativistic`.

        A C-contiguous float copy.
        """
        state = np.array(velocity, dtype=float, order="C")
        if self.relativistic:
            state = np.ascontiguousarray(proper_velocity(state, self.speed_of_light))
        return state

    def _trace_numpy(self, particles: BeamParticles, save_every: int) -> TraceResult:
        """Trace with NumPy, all trajectories a step at a time; the charges per node."""
        mesh = self.mesh
        x0, y0 = mesh.origin
        x1, y1 = mesh.upper
        fragmentation = self.fragmentation
        stratum = np.zeros(0, dtype=np.int64)
        if fragmentation is not None:
            source, split, stratum = fragmentation.stratify(
                particles.species, particles.current
            )
            particles = BeamParticles(
                particles.position[:, source],
                particles.velocity[:, source],
                particles.charge[source],
                particles.mass[source],
                split,
                particles.species[source],
            )
        n = len(particles)
        charge = self._new_charge()
        axial_current = np.zeros(mesh.shape) if self.deposit_current else None
        status = np.full(n, MAX_STEPS, dtype=np.int8)
        electrode = np.full(n, -1, dtype=np.int32)
        planes = [PlaneHits(p) for p in self.planes]

        index = np.arange(n)
        x = particles.position.astype(float).copy()
        v = self._state(particles.velocity)
        end = x.copy()
        end_velocity = self._velocity(v).copy()
        qm = particles.charge / particles.mass
        current = particles.current.astype(float)
        # the space charge carries the particles' sign: currents are magnitudes
        signed_current = np.sign(particles.charge) * np.abs(current)
        changing = self.charge_changing
        analog = changing is not None and changing.analog
        fractions = final_fractions = tallies = None
        # used only with charge changes
        state_charges = particle_rate = mass = np.zeros(0)
        # used only with analog charge changes: every trajectory's state, the
        # optical depth left to its next event and its number of events
        state = depth = generation = np.zeros(0, dtype=np.int64)
        rng = np.random.default_rng()
        if changing is not None:
            # every trajectory carries fractions; its current is e times its particle rate
            fractions = changing.initial_fractions(particles.charge)
            final_fractions = fractions.copy()
            state_charges = changing.state_charges
            particle_rate = np.abs(current) / constants.e
            mass = particles.mass.astype(float)
            tallies = ChargeTallies(changing.states)
            if analog:
                rng = np.random.default_rng(
                    np.random.SeedSequence(changing.seed, spawn_key=(int(self.stream),))
                )
                state = changing.initial_states(particles.charge)
                depth = rng.exponential(size=n)
                generation = np.zeros(n, dtype=np.int64)
        species = particles.species.copy()
        # used only with fragmentation: the depth left to every trajectory's next decay,
        # its decays so far and the neutrals born
        particle_charge = particles.charge
        generation_f = np.zeros(n, dtype=np.int64)
        depth_f = (
            np.zeros(0)
            if fragmentation is None
            else fragmentation.depths(stratum, generation_f)
        )
        neutral_parts: list[NeutralFragments] = []
        saved_ids = np.arange(0, n, save_every) if save_every else np.zeros(0, int)
        saved = {int(k): [self._project(x[:, k : k + 1])[:, 0]] for k in saved_ids}

        # Particles starting inside an electrode never move (and deposit nothing).
        if mesh.electrodes and n:
            px, py = self._project(x)
            hit = mesh.inside_solid(px, py)
            dead = hit >= 0
            status[dead] = ELECTRODE
            electrode[dead] = hit[dead]
            index, x, v = index[~dead], x[:, ~dead], v[:, ~dead]
            if fractions is not None:
                fractions = fractions[:, ~dead]
            if analog:
                state, depth = state[~dead], depth[~dead]
                generation = generation[~dead]

        step = 0
        while index.size and step < self.max_steps:
            step += 1
            if fractions is not None:
                qm[index] = (state_charges @ fractions) / mass[index]
            a = self.acceleration(x, v, qm[index])
            velocity = self._velocity(v)
            speed = np.linalg.norm(velocity, axis=0)
            accel = np.linalg.norm(a, axis=0)
            spacing = self._spacing(x)
            with np.errstate(divide="ignore"):
                dt = np.minimum(spacing / speed, np.sqrt(2.0 * spacing / accel))
            dt = self.step_fraction * np.where(np.isfinite(dt), dt, spacing)
            advance = self._rk4 if self.integrator == "rk4" else self._boris
            x_new, v_new = advance(x, v, a, dt, qm[index])
            velocity_new = self._velocity(v_new)

            # Space charge: I dt at the (Hermite) midpoint of the step.
            mid = 0.5 * (x + x_new) + dt * (velocity - velocity_new) / 8.0
            fractions_new = None
            events = None
            if fractions is not None:
                assert changing is not None and tallies is not None
                # the path inside the mesh: a step that leaves it counts up to the face
                path = (
                    0.5
                    * dt
                    * (
                        np.linalg.norm(velocity, axis=0)
                        + np.linalg.norm(velocity_new, axis=0)
                    )
                    * self._inside(x, x_new)
                )
                lines = changing.line_densities(mid[0], path)
                if analog:
                    events = changing.sample(rng, state, depth, generation, lines)
                    tallies.add_events(events, particle_rate[index])
                    # the states after the step, split trajectories by their share
                    fractions_new = np.zeros_like(fractions)
                    np.add.at(
                        fractions_new, (events.state, events.parent), events.share
                    )
                else:
                    fractions_new = changing.advance(fractions, lines)
                middle = 0.5 * (fractions + fractions_new)
                tallies.add(changing, middle, particle_rate[index], path, lines)
                deposited = particle_rate[index] * (state_charges @ middle) * dt
            else:
                deposited = signed_current[index] * dt
            self._deposit(charge, mid, deposited)
            if axial_current is not None:
                # the axial current element: the step's charge times its mean axial velocity
                self._deposit_base(
                    axial_current, mid, deposited * (x_new[0] - x[0]) / dt
                )

            for hits in planes:
                self._cross(
                    hits, x, velocity, x_new, velocity_new, current[index], species[index],
                    fractions, fractions_new, None if events is None else events.at,
                )  # fmt: skip

            if analog:
                assert changing is not None and events is not None
                assert final_fractions is not None
                parent = events.parent
                extra = index[parent[index.size :]]  # split off these trajectories
                if extra.size:
                    new = np.arange(status.size, status.size + extra.size)
                    status = np.concatenate(
                        [status, np.full(extra.size, MAX_STEPS, np.int8)]
                    )
                    electrode = np.concatenate(
                        [electrode, np.full(extra.size, -1, np.int32)]
                    )
                    species = np.concatenate([species, species[extra]])
                    end = np.concatenate([end, end[:, extra]], axis=1)
                    end_velocity = np.concatenate(
                        [end_velocity, end_velocity[:, extra]], axis=1
                    )
                    qm = np.concatenate([qm, qm[extra]])
                    mass = np.concatenate([mass, mass[extra]])
                    current = np.concatenate([current, current[extra]])
                    particle_rate = np.concatenate(
                        [particle_rate, particle_rate[extra]]
                    )
                    final_fractions = np.concatenate(
                        [final_fractions, final_fractions[:, extra]], axis=1
                    )
                    index = np.concatenate([index, new])
                    x_new, v_new = x_new[:, parent], v_new[:, parent]
                current[index] *= events.share
                particle_rate[index] *= events.share
                state, depth, generation = events.state, events.depth, events.generation
                fractions_new = changing.one_hot(state)

            if fragmentation is not None:
                # the field strength at the step's start
                strength = np.linalg.norm(a, axis=0) / np.abs(qm[index])
                depth_f[index] -= fragmentation.rates(species[index], strength) * dt
                decayed = np.flatnonzero(depth_f[index] <= 0.0)
                if decayed.size:
                    ids = index[decayed]
                    channel = fragmentation.channel_of[species[ids]]
                    neutral_parts.append(
                        NeutralFragments(
                            position=x_new[:, decayed].copy(),
                            velocity=velocity_new[:, decayed].copy(),
                            rate=np.abs(current[ids]) / np.abs(particle_charge[ids]),
                            mass=fragmentation.neutral_mass[channel],
                            channel=channel.astype(np.int32),
                            species=species[ids].astype(np.int32),
                        )
                    )
                    species[ids] = fragmentation.product[channel]
                    qm[ids] = particle_charge[ids] / fragmentation.ion_mass[channel]
                    generation_f[ids] += 1
                    depth_f[ids] = fragmentation.depths(stratum[ids], generation_f[ids])

            # Finished trajectories.
            if self.mirror_faces:
                mirror_back(mesh, self.mirror_faces, x_new, v_new)
            px, py = self._project(x_new)
            done = np.full(index.size, -1, dtype=np.int8)
            done[px >= x1] = TRANSMITTED
            done[(done < 0) & (px < x0)] = BACKWARD
            if mesh.cylindrical or mesh.symmetry_plane:
                out_y = py > y1
            else:
                out_y = (py > y1) | (py < y0)
            done[(done < 0) & out_y] = WALL
            check = (done < 0) & self._near_electrode(px, py)
            hit = np.full(index.size, -1, dtype=np.int32)
            if mesh.electrodes and check.any():
                hit[check] = mesh.inside_solid(px[check], py[check])
                done[check & (hit >= 0)] = ELECTRODE

            if saved:
                for k in np.intersect1d(index, saved_ids, assume_unique=True):
                    row = np.searchsorted(index, k)
                    saved[int(k)].append(np.array([px[row], py[row]]))

            finished = done >= 0
            if fractions_new is not None:
                assert final_fractions is not None
                final_fractions[:, index] = fractions_new
            if finished.any():
                status[index[finished]] = done[finished]
                electrode[index[finished]] = hit[finished]
                end[:, index[finished]] = x_new[:, finished]
                end_velocity[:, index[finished]] = self._velocity(v_new[:, finished])
                keep = ~finished
                index, x_new, v_new = index[keep], x_new[:, keep], v_new[:, keep]
                if fractions_new is not None:
                    fractions_new = fractions_new[:, keep]
                if analog:
                    state, depth = state[keep], depth[keep]
                    generation = generation[keep]
            x, v = x_new, v_new
            if fractions is not None:
                fractions = fractions_new
        # the trajectories still flying after max_steps end where they are
        end[:, index] = x
        end_velocity[:, index] = self._velocity(v)

        neutrals = None
        if fragmentation is not None:
            neutrals = NeutralFragments.concatenate(
                [NeutralFragments(), *neutral_parts]
            )
            fly(neutrals, mesh, self._project, 0.25 * float(mesh.h))
        return TraceResult(
            charge_density=charge,
            status=status,
            electrode=electrode,
            planes=planes,
            trajectories=[np.array(saved[int(k)]) for k in saved_ids],
            trajectory_species=species[saved_ids],
            steps=step,
            fractions=final_fractions,
            tallies=tallies,
            current_density=axial_current,
            neutrals=neutrals,
            current=current,
            species=species,
            end=end,
            end_velocity=end_velocity,
        )

    def _mirror_bits(self) -> int:
        """The mirror faces as the compiled tracer's bits: 1 x_min, 2 y_min, 4 y_max."""
        bits = {"x_min": 1, "y_min": 2, "y_max": 4}
        return sum(bits[face] for face in set(self.mirror_faces))

    def _inv_c2(self) -> float:
        """``1 / c^2`` of the compiled tracers with `relativistic`, else 0 (``gamma = 1``)."""
        return 1.0 / self.speed_of_light**2 if self.relativistic else 0.0

    def _use_compiled(self) -> bool:
        """Whether this trace runs the compiled tracer, on the host or the GPU.

        It applies to the solved electric field alone: no magnetic or imposed electric
        field and no charge changes. A GPU trace also needs its own device's CUDA kernel
        and no MPI ranks (the exchanges of the Vlasov iteration are on the host).

        Raises:
            ValueError: If ``compiled=True`` or ``device="gpu"`` and it does not apply.
        """
        if self.compiled is False and self.device == "gpu":
            raise ValueError(
                "device='gpu' traces with the compiled tracer; compiled=False asks "
                "for the NumPy one"
            )
        if self.compiled is False:
            return False
        reasons = []
        if not isinstance(
            self.electric, (StaggeredElectricField, PatchedElectricField)
        ):
            reasons.append("the electric field is not a StaggeredElectricField")
        if self._magnetic() is not None:
            reasons.append("it has no magnetic field")
        if self.deposit_current:
            reasons.append("it deposits no current")
        if self.imposed_electric is not None:
            reasons.append("it has no imposed electric field")
        if self.charge_changing is not None:
            reasons.append("it has no charge changes")
        if self.fragmentation is not None:
            reasons.append("it has no fragmentation")
        if self.device == "gpu" and (
            self.reduce is not None or self.allgather is not None
        ):
            reasons.append("MPI ranks are not supported")
        if not self.compiled_available(self.device):
            reasons.append(f"the {self.device} kernel is not available")
        if reasons and (self.compiled or self.device == "gpu"):
            kind = "GPU" if self.device == "gpu" else "compiled"
            raise ValueError(f"the {kind} tracer does not apply: " + "; ".join(reasons))
        return not reasons

    def _subcells(self, ci: np.ndarray, cj: np.ndarray) -> np.ndarray:
        """The electrode of every sub-cell ``(len(ci), SUBCELLS, SUBCELLS)`` of cells ``(ci, cj)``.

        The electrode containing the sub-cell's corners and centre, -1 for none, or -2
        when they disagree (a surface cuts it).
        """
        mesh = self.mesh

        def sample(fraction: np.ndarray) -> np.ndarray:
            px = mesh.position_x(ci[:, None, None] + fraction[None, :, None])
            py = mesh.origin[1] + mesh.h * (cj[:, None, None] + fraction[None, None, :])
            px, py = np.broadcast_arrays(px, py)
            return mesh.inside_solid(px.ravel(), py.ravel()).reshape(px.shape)

        corner = sample(np.arange(SUBCELLS + 1) / SUBCELLS)
        centre = sample((np.arange(SUBCELLS) + 0.5) / SUBCELLS)
        same = (
            (corner[:, :-1, :-1] == centre)
            & (corner[:, 1:, :-1] == centre)
            & (corner[:, :-1, 1:] == centre)
            & (corner[:, 1:, 1:] == centre)
        )
        return np.where(same, centre, -2).astype(np.int64)

    def _electrode_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """The electrode at every sub-cell of the cells that touch an electrode.

        ``cells`` ``(nx - 1, ny - 1)`` numbers the touching cells (-1 for the others);
        ``subcells`` holds, for each, its ``SUBCELLS**2`` sub-cells (`_subcells`). Built
        once per mesh; with `allgather` every rank samples an equal share of the cells
        and the shares are gathered.
        """
        if self._lookup is None:
            cells = np.full(self._electrode_cells.shape, -1, dtype=np.int64)
            ci, cj = np.nonzero(self._electrode_cells)
            if not self.mesh.electrodes or not ci.size:
                self._lookup = (cells, np.full(1, -1, dtype=np.int64))
                return self._lookup
            cells[ci, cj] = np.arange(ci.size, dtype=np.int64)
            threads = self.threads if self.threads is not None else num_threads()

            def sample(*index: np.ndarray) -> np.ndarray:
                return map_chunks(self._subcells, index, threads)

            rank, size = self.ranks
            if size > 1 and self.allgather is not None:
                share = share_of(ci.size, rank, size)
                parts = self.allgather(sample(ci[share], cj[share]))
                subcells = np.concatenate(parts, axis=0)
            else:
                subcells = sample(ci, cj)
            self._lookup = (cells, subcells.ravel())
        return self._lookup

    def _patch_arrays(self) -> tuple:
        """The patches of the field for the compiled tracer, finest first.

        Their edge fields flattened one after the other, ``patch_int`` ``(P, 6)`` their
        node counts and the offsets of their ``fx``, ``fy`` and node charges (and the node
        count), ``patch_real`` ``(P, 7)`` their origin, spacing and node extent.
        """
        field = self.electric
        if isinstance(field, PatchedElectricField):
            fields = field.fields[::-1]
            meshes = [
                patch.field_mesh if patch.field_mesh is not None else patch.mesh
                for patch in field.patches
            ][::-1]
            boxes = [patch.bounds for patch in field.patches][::-1]
        else:
            assert isinstance(field, StaggeredElectricField)
            fields, meshes = [field], [self.mesh]
            (bx0, by0), (bx1, by1) = self.mesh.origin, self.mesh.upper
            boxes = [(bx0, by0, bx1, by1)]
        # the kernel works in the uniform coordinate along a graded x (`logical_x`)
        base = self.mesh
        boxes = [
            (float(base.logical_x(x0)), y0, float(base.logical_x(x1)), y1)
            for x0, y0, x1, y1 in boxes
        ]
        patch_int = np.zeros((len(fields), 6), dtype=np.int64)
        patch_real = np.zeros((len(fields), 7))
        fx_offset = fy_offset = node_offset = 0
        for k, (f, m, box) in enumerate(zip(fields, meshes, boxes, strict=True)):
            nxp, nyp = m.shape
            patch_int[k] = (nxp, nyp, fx_offset, fy_offset, nxp * nyp, node_offset)
            fx_offset += f.fx.size
            fy_offset += f.fy.size
            node_offset += nxp * nyp
            patch_real[k] = (*m.logical_origin, m.h, *box)
        fxs = np.concatenate(
            [np.ascontiguousarray(f.fx, dtype=float).ravel() for f in fields]
        )
        fys = np.concatenate(
            [np.ascontiguousarray(f.fy, dtype=float).ravel() for f in fields]
        )
        return fields, meshes, fxs, fys, patch_int, patch_real

    def _beam_start(self, particles: BeamParticles, xp: Any, single: bool) -> BeamStart:
        """The start of a compiled trace of ``particles``, in the arrays of ``xp``.

        Those starting in an electrode are found as the kernel finds the later ones.
        """
        mesh = self.mesh
        n = len(particles)
        host = to_numpy

        def device(array: Any, dtype: Any = None) -> Any:
            """``array`` as the device's contiguous array (no copy on the host)."""
            return xp.ascontiguousarray(xp.asarray(array), dtype=dtype)

        charges, current = device(particles.charge), device(particles.current, float)
        qm = charges / device(particles.mass)
        dq = xp.sign(charges) * xp.abs(current)
        units = TraceUnits()
        if single:
            # the radius is counted from the axis, not from the mesh's lower face
            y0 = 0.0 if mesh.cylindrical else mesh.logical_origin[1]
            origin = (mesh.logical_origin[0], y0, 0.0)
            units = TraceUnits.cells(mesh.h, origin, qm, dq)
        real = units.dtype

        x = device(particles.position, float)
        velocity = particles.velocity
        v = device(self._state(velocity) if self.relativistic else velocity, float)
        cells_host, subcells_host = self._electrode_lookup()
        cells, subcells = device(cells_host), device(subcells_host)
        status = xp.full(n, _ALIVE, dtype=xp.int64)
        electrode = xp.full(n, -1, dtype=xp.int64)
        if mesh.electrodes and n:
            px, py = self._project(x)
            index_x = (
                device(mesh.index_x(host(px)))
                if mesh.graded
                else (px - mesh.origin[0]) / mesh.h
            )
            index = (index_x, (py - mesh.origin[1]) / mesh.h)
            electrode, cut = start_electrodes(index, cells, subcells, SUBCELLS)
            if cut.size:
                hit = mesh.inside_solid(host(px[cut]), host(py[cut]))
                electrode[cut] = device(hit, xp.int64)
            status[electrode >= 0] = ELECTRODE
        start = xp.flatnonzero(status == _ALIVE).astype(xp.int64)
        return BeamStart(
            units=units,
            x=units.positions(x),
            v=v / units.speed if single else v,
            qm=device(qm * units.ratio if single else qm, real),
            dq=device(dq / units.current if single else dq, real),
            current=current,
            species=device(particles.species),
            status=status,
            electrode=electrode,
            active=start,
            cells=cells,
            subcells=subcells,
        )

    @scope_profiler.profile("beamtracer.trace_compiled", tags=PROFILE_TAGS)
    def _trace_compiled(self, particles: BeamParticles) -> TraceResult:
        """Trace with the compiled kernel, every trajectory from start to end.

        With ``device="cpu"`` the Pyccel kernel on the host arrays; with ``"gpu"`` its
        CUDA version, the arrays living on the device for the whole trace and only the
        results copied back. Those stopped in a sub-cell cut by an electrode surface are
        tested with the electrodes' own test, and the ones outside resume. A trace that
        records more crossings of a plane, or more points of a kept trajectory, than its
        buffers hold is repeated with larger ones, which the tracer keeps for the next
        traces.
        """
        mesh = self.mesh
        n = len(particles)
        xp = array_module(self.device)
        host = to_numpy
        on_gpu = self.device == "gpu"
        single = trace_precision(self.device, self.precision) == "float32"

        def device(array: Any, dtype: Any = None) -> Any:
            """``array`` as the device's contiguous array (no copy on the host)."""
            return xp.ascontiguousarray(xp.asarray(array), dtype=dtype)

        def make() -> BeamStart:
            return self._beam_start(particles, xp, single)

        if on_gpu:
            settings = (single, self.relativistic, self.speed_of_light)
            begin = self._kept.get(particles, settings, make)
        else:
            begin = make()
        units, real = begin.units, begin.units.dtype
        qm, dq, start = begin.qm, begin.dq, begin.active
        cells, subcells = begin.cells, begin.subcells
        species = particles.species
        save = self.save_trajectories
        saved_ids = np.arange(0, n, save) if save else np.zeros(0, int)
        # Pyccel takes no empty arrays: at least one path slot
        path_slot = xp.full(n, -1, dtype=xp.int64)
        path_slot[device(saved_ids)] = xp.arange(saved_ids.size)
        first = self._project(np.asarray(particles.position)[:, saved_ids])

        _, meshes, fxs, fys, patch_int, patch_real = self._patch_arrays()
        # the nodes of a graded x (Pyccel takes no empty arrays: two unused otherwise)
        x_nodes = np.ascontiguousarray(mesh.x if mesh.graded else np.zeros(2))
        # without planes one that is never crossed (NaN)
        planes = np.array(self.planes or (np.nan,), dtype=float)
        last_steps = self.last_steps
        if on_gpu:
            # one thread per trajectory: nothing to share out
            threads = 1
        else:
            # the Pyccel kernel takes one share of the trajectories per host thread
            threads = self.threads if self.threads is not None else num_threads()
            threads = max(1, min(threads, start.size))
            if last_steps is not None and last_steps.size != n:
                last_steps = None  # another beam
            start = trace_order(start, np.zeros(n, dtype=np.int64), last_steps, threads)
        slabs = SINGLE_SLABS if single else threads
        nodes = int(patch_int[:, 4].sum())

        fxs, fys = device(fxs, real), device(fys, real)
        patch_int_dev = device(patch_int)
        patch_real_dev = device(units.boxes(patch_real, 2), real)
        x_nodes = device(units.position(x_nodes, 0), real)
        planes_dev = device(units.position(planes, 0), real)
        lower = [units.position(c, a) for a, c in enumerate(mesh.logical_origin)]
        upper = [units.position(c, a) for a, c in enumerate(mesh.logical_upper)]
        inv_c2 = self._inv_c2() * units.speed**2
        x, v, status, electrode = begin.states()
        steps = xp.zeros(n, dtype=xp.int64)
        while True:
            capacity, path_capacity = self._capacity
            charge = xp.zeros((slabs, nodes), dtype=real)
            hits = xp.zeros((n, planes.size, capacity, 8), dtype=real)
            counts = xp.zeros((n, planes.size), dtype=xp.int64)
            paths = xp.zeros((max(saved_ids.size, 1), path_capacity, 2), dtype=real)
            path_count = xp.ones(max(saved_ids.size, 1), dtype=xp.int64)
            for axis in range(2):  # the start
                paths[: saved_ids.size, 0, axis] = device(
                    units.position(first[axis], axis), real
                )
            active = start
            while active.size:
                trace_trajectories_2d(
                    active, x, v, qm, dq, steps, status, electrode,
                    fxs, fys, patch_int_dev, patch_real_dev,
                    *map(float, lower), 1.0 if single else mesh.h,
                    *map(float, upper),
                    _geometry(mesh), INTEGRATORS.index(self.integrator),
                    self.step_fraction, self.max_steps,
                    cells, subcells, SUBCELLS, planes_dev, hits, counts,
                    path_slot, paths, path_count, threads, charge,
                    int(mesh.graded), x_nodes, inv_c2, self._mirror_bits(),
                )  # fmt: skip
                paused = active[status[active] == _PAUSED]
                if not paused.size:
                    break
                hit = mesh.inside_solid(
                    *self._project(host(units.points(x[:, paused])))
                )
                stopped = device(hit >= 0)
                status[paused] = xp.where(stopped, ELECTRODE, _ALIVE)
                electrode[paused] = device(hit, xp.int64)
                active = paused[~stopped]
                if not on_gpu:
                    active = trace_order(active, steps, last_steps, threads)
            most = int(counts.max()) if counts.size else 0
            longest = int(path_count.max())
            if most <= capacity and longest <= path_capacity:
                break
            self._capacity = (max(capacity, most), max(path_capacity, longest))
            x, v, status, electrode = begin.states()
            steps = xp.zeros(n, dtype=xp.int64)
        if single:
            charge = host(charge.sum(axis=0, dtype=float))
            charge *= units.current * units.time
        else:
            charge = host(add_slabs(charge))
        self.last_steps = None if on_gpu else steps
        # back from the flat slabs (finest first) to the patches (coarse first)
        per_patch = [
            charge[offset : offset + m.shape[0] * m.shape[1]].reshape(m.shape)
            for m, offset in zip(meshes, patch_int[:, 5], strict=True)
        ][::-1]
        layout = self._layout()
        if layout is not None:
            # the charges of the boxes, without the margins of their fields' meshes
            per_patch = [
                c[p.inner] for c, p in zip(per_patch, layout.patches, strict=True)
            ]
        charge = per_patch[0] if layout is None else layout.deposit_total(per_patch)

        hit_planes = []
        for p, position in enumerate(self.planes):
            records = plane_records(
                hits[:, p], counts[:, p], begin.current, begin.species, units
            )
            hit_planes.append(PlaneHits(position, *records))
        paths_host = host(paths).astype(float)
        if single:
            paths_host *= units.length
            paths_host += np.asarray(units.origin[: paths_host.shape[2]])
        path_count_host = host(path_count)
        return TraceResult(
            charge_density=charge,
            status=host(status.astype(np.int8)),
            electrode=host(electrode.astype(np.int32)),
            planes=hit_planes,
            trajectories=[
                paths_host[i, : path_count_host[i]].copy()
                for i in range(saved_ids.size)
            ],
            trajectory_species=species[saved_ids],
            steps=int(steps.max()) if n else 0,
        )

    # -- tracing ----------------------------------------------------------------------------

    @method(
        equations={
            "charge": r"\Delta Q = \operatorname{sign}(q)\, I\, \Delta t \quad \text{or, with charge changes,} \quad \Delta Q = N_k\, e \sum_s z_s \bar F_s\, \Delta t",
            "midpoint": r"\mathbf x_{1/2} = \tfrac12 (\mathbf x + \mathbf x') + \frac{\Delta t}{8} (\mathbf v - \mathbf v')",
            "weights": r"w_x = \frac{x - x_i}{h}, \qquad w_r = \frac{r^2 - r_j^2}{r_{j+1}^2 - r_j^2} \ \text{(cylindrical)}, \quad w_y = \frac{y - y_j}{h} \ \text{(planar)}",
            "volumes": r"\rho_{ij} = \frac{Q_{ij}}{V_j}, \qquad V_j = h^2 \ \text{(planar)}, \quad V_j = \pi h (r_{j+1/2}^2 - r_{j-1/2}^2) = 2\pi r_j h^2, \quad V_0 = \pi h^3",
            "path": r"\Delta s = \tfrac12 \Delta t\, (|\mathbf v| + |\mathbf v'|) \times \text{the share of the step inside the mesh}",
            "relativistic": r"\mathbf v = \mathbf u / \gamma \ \text{in the step, the midpoint, the path and the plane crossings (with `relativistic`)}",
        },
        assumptions=(
            r"a steady trajectory of current $I$ is a line charge $I / v$, so a step holds $I \Delta t$; currents are magnitudes, the sign is the charge's",
            r"$\mathbf x_{1/2}$ the cubic Hermite interpolant at the half step; charge outside the mesh goes to the boundary nodes, whose densities are doubled (half cells)",
            r"a trajectory ends transmitted ($x \ge x_\mathrm{max}$), backward ($x < x_\mathrm{min}$), on the wall, on an electrode (tested in the cells touching one) or after `max_steps`, tested at the end of each step",
            r"the compiled tracer (the solved $\mathbf E$ alone) takes the same steps; it looks the electrodes up in sub-cells of $h/8$ (sampled at their corners and centre) and runs the electrode's own test only in the sub-cells a surface cuts",
            r"$\bar F$ the mean of the fractions before and after the step; with MPI the node charges are summed over the ranks",
        ),
        components=(
            "beamtracer.solver.tracer.BeamTracer",
            "beamtracer.solver.charge_changing.ChargeChanging",
        ),
    )
    @scope_profiler.profile("beamtracer.trace", tags=PROFILE_TAGS)
    def trace(self, particles: BeamParticles) -> TraceResult:
        """Trace ``particles`` until they leave the mesh or hit an electrode."""
        if self._use_compiled():
            result = self._trace_compiled(particles)
        else:
            self.last_steps = None
            result = self._trace_numpy(particles, self.save_trajectories)
        if result.current is None:
            # the compiled tracer keeps the trajectories as they started
            result.current = np.asarray(particles.current, dtype=float).copy()
        if result.species is None:
            result.species = np.asarray(particles.species, dtype=np.int32).copy()
        charge = result.charge_density
        if isinstance(charge, list):
            layout = self._layout()
            assert layout is not None
            charge = layout.deposit_total(charge)
        if self.reduce is not None:
            charge = self.reduce(charge)
        result.charge_density = self._finalize(charge)
        if result.current_density is not None:
            current = result.current_density
            if self.reduce is not None:
                current = self.reduce(current)
            result.current_density = self._finalize_base(current)
        return result

    # -- the compiled tracer ----------------------------------------------------------------

    @staticmethod
    @functools.cache
    def compiled_available(device: str = "cpu") -> bool:
        """Whether the compiled tracer's kernel can run on ``device``.

        On the host the Pyccel ``trace_trajectories_2d`` kernel, built on the first
        call; a failed build means the NumPy tracer. On the GPU its CUDA version, which
        needs CuPy and a CUDA device.
        """
        if device == "gpu":
            return gpu_available() and trace_trajectories_2d.has_cuda
        try:
            if trace_trajectories_2d.selected() != "pyccel":
                return False
            trace_trajectories_2d.host_kernel.kernel.get("pyccel")  # pyright: ignore[reportFunctionMemberAccess]
        except (ImportError, LookupError, NotImplementedError, OSError, RuntimeError):
            return False
        return True
