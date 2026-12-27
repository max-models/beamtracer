"""A neutralizer: beam trajectories through the channel, coupled to the plasma they make.

The plasma the beam makes in a neutralizer channel is a global model of the channel
(`globalplasma.neutralizer.Neutralizer`, which also holds the channel, the
beam and its cross sections). Without magnetic cusps (``cusp=None``) the channel is a
gas neutralizer as in ITER's injectors, whose weak plasma hardly matters; with cusps
it is the beam-driven plasma neutralizer studied for DEMO, whose confined plasma
strips the beam too. Alone it treats the beam as a line integral along
the axis. `NeutralizerChannel` traces the beam instead: a
`beamtracer.model.BeamOptics` run on the channel's section in
``(x, y)`` (planar, per unit height), grounded walls at ``y = +-w/2``, every
trajectory carrying its charge-state fractions on the gas and the plasma of the
global model (`beamtracer.solver.charge_changing`), its space charge
reduced by the plasma's ``compensation``, a number or the one that follows from the
plasma's Debye length (`plasma_compensation`). From the trace the global model takes
its beam sources: the path-integrated fractions ``sum_k N_k int F_s ds / (N L)``
in place of the fractions averaged along the axis, so beam particles lost to
the walls early feed the plasma less. The two are iterated to a fixed point
(`NeutralizerChannel.solve`), starting from the global model alone.

The trace gives what the global model cannot: the transmission of each charge
state to the exit, the beam lost on the walls, and the divergence of the
neutrals. The beam starts as a uniform sheet, or as the `beamtracer.beamline.Markers`
that leave an accelerator (``incoming``): then the global model's beam has their
particle rate and mean energy, and markers beside the opening miss the channel.
`NeutralizerBank` sends the beam of a whole grid through several channels side by side,
each with its own plasma. The module needs ``globalplasma``::

    uv pip install "beamtracer[neutralizer]"

The module was ``picnic.neutralizer``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import convert_units, to_unit, unit_field, unit_metadata
from scipy import constants

from beamtracer.config import (
    BeamOpticsConfig,
    BeamSpecies,
    ChargeChangingParams,
    ParticleBeam,
    SpaceChargeCompensation,
)
from beamtracer.model import BeamOptics
from beamtracer.sections import FieldBCs, FieldBoundaryCondition, GridParams

if TYPE_CHECKING:
    from globalplasma import GlobalState
    from globalplasma.neutralizer import Neutralizer, NeutralizerResult

    from beamtracer.beamline import Markers

__all__ = [
    "NeutralizerBank",
    "NeutralizerChannel",
    "TracedBank",
    "TracedNeutralizer",
    "plasma_compensation",
]


def _globalplasma():
    try:
        import globalplasma.neutralizer
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "beamtracer.neutralizer needs globalplasma: uv pip install 'beamtracer[neutralizer]'"
        ) from error
    return globalplasma.neutralizer


def _entrance(markers: Markers) -> Markers:
    """The negative ions among ``markers`` that carry power, moved to the plane x = 0."""
    if not np.all(markers.power >= 0.0) or not np.all(np.isfinite(markers.power)):
        raise ValueError("the incoming markers need finite powers >= 0")
    markers = markers.subset(np.flatnonzero(markers.power > 0.0))
    names = {markers.states[index] for index in np.unique(markers.state)}
    if names - {"-"}:
        raise ValueError(
            f"the incoming markers must all be in the state '-', not {sorted(names)}: "
            "select them with Markers.subset"
        )
    if not np.all(np.isfinite(markers.position)) or not np.all(
        np.isfinite(markers.velocity)
    ):
        raise ValueError("the incoming markers need finite positions and velocities")
    if np.any(markers.velocity[0] <= 0.0):
        raise ValueError("the incoming markers must move along +x")
    markers = markers.drift_to(0.0)
    markers.position[0] = 0.0
    return markers


def _in_opening(markers: Markers, width: float, height: float) -> np.ndarray:
    """Which of the markers at the entrance are in the opening, its edges included."""
    _, y, z = np.abs(markers.position)
    return (y <= 0.5 * width) & (z <= 0.5 * height)


def _particle_rates(markers: Markers, mass: float) -> np.ndarray:
    """The particles per second of each marker: its power over its kinetic energy."""
    return markers.power / (0.5 * mass * np.sum(markers.velocity**2, axis=0))


@method(
    equations={
        "potential": r"\phi'' - \frac{\phi}{\lambda_D^2} = -\frac{\rho_b}{\varepsilon_0}\, \theta(a - |y|), \qquad \phi(\pm W) = 0, \qquad \lambda_D^2 = \frac{\varepsilon_0 T_e}{e\, n_e}",
        "screened": r"f_D = 1 - \frac{E(a)}{\rho_b a / \varepsilon_0} = 1 - \frac{\lambda_D}{a} \frac{\sinh(a / \lambda_D) \cosh((W - a) / \lambda_D)}{\cosh(W / \lambda_D)}",
        "compensation": r"f = \min(f_D,\, n_e / n_b)",
    },
    assumptions=(
        r"a uniform slab beam of half-width $a$ in the middle between grounded walls at $\pm W$; the plasma's electrons answer its potential linearly, the ions stay where they are",
        r"$f$ is the compensated share of the beam's charge, averaged over the beam: it gives the field at the beam's edge exactly, the field inside only on average",
        r"a beam of negative ions expels electrons, and no more than there are: $f \le n_e / n_b$",
        r"the plasma does not flow, and there is no magnetic field",
    ),
)
def plasma_compensation(
    beam_width: float,
    channel_width: float,
    *,
    electron_density: float,
    electron_temperature: float,
    beam_density: float = 0.0,
) -> float:
    """The share of a negative beam's space charge that a plasma compensates.

    A beam of ``beam_width`` in the middle of a channel of ``channel_width`` (m) expels
    electrons of ``electron_density`` (m^-3) and ``electron_temperature`` (eV) until the
    ions left behind screen it over a Debye length; ``beam_density`` (m^-3) limits the
    share to ``electron_density / beam_density``. All take Quantities or strings too.
    """
    beam_width = to_unit(beam_width, "m", "beam_width")
    channel_width = to_unit(channel_width, "m", "channel_width")
    n_e = to_unit(electron_density, "m-3", "electron_density")
    t_e = to_unit(electron_temperature, "eV", "electron_temperature")
    n_b = to_unit(beam_density, "m-3", "beam_density")
    if not 0.0 < beam_width <= channel_width < np.inf:
        raise ValueError(
            "the beam must fit in the channel: 0 < beam_width <= channel_width"
        )
    for name, value in (
        ("electron_density", n_e),
        ("electron_temperature", t_e),
        ("beam_density", n_b),
    ):
        if not 0.0 <= value < np.inf:
            raise ValueError(f"{name} must be finite and >= 0, got {value}")
    if n_e == 0.0:
        return 0.0
    limit = min(1.0, n_e / n_b) if n_b > 0.0 else 1.0
    debye = np.sqrt(constants.epsilon_0 * t_e / (constants.e * n_e))
    if debye == 0.0:
        return limit
    # sinh(a) cosh(b) / cosh(a + b) with the growing exponentials divided out
    a = 0.5 * beam_width / debye
    b = 0.5 * (channel_width - beam_width) / debye
    edge = -np.expm1(-2.0 * a) * (1.0 + np.exp(-2.0 * b))
    screened = 1.0 - edge / (2.0 * a * (1.0 + np.exp(-2.0 * (a + b))))
    return float(np.clip(screened, 0.0, limit))


@dataclass
class TracedNeutralizer:
    """The fixed point of the traced beam and the plasma.

    "Entering" are the particles in the channel's opening: all of a uniform sheet, and
    of ``incoming`` markers those that do not miss it.

    Attributes:
        exit_fractions: Particles reaching the exit in each state, per entering particle.
        transmission: Share of the entering particles reaching the exit.
        path_fractions: ``sum_k N_k int F_s ds / (N L)``, the fractions the plasma sees.
        neutral_divergence: rms angle (rad) of the neutrals at the exit, NaN if none
            gets there.
        plasma: The plasma's steady state.
        model: The last `beamtracer.model.BeamOptics` run.
        axis: The global model alone (the beam as a line integral along the axis).
        iterations: Fixed-point iterations.
        converged: Whether the fixed point converged.
        missed: Share of the incoming particles that miss the opening.
        compensation: The compensated share of the beam's space charge it was traced with.
    """

    exit_fractions: dict[str, float]
    transmission: float
    path_fractions: np.ndarray
    neutral_divergence: float
    plasma: GlobalState
    model: BeamOptics
    axis: NeutralizerResult
    iterations: int
    converged: bool
    missed: float = 0.0
    compensation: float = 1.0

    @property
    def neutral_fraction(self) -> float:
        """Neutrals reaching the exit per entering particle."""
        return self.exit_fractions["0"]


@dataclass
@method(
    equations={
        "beam": r"J = \frac{I}{w_b H}, \qquad T_\perp = 2 E \theta^2",
        "incoming": r"\dot N_k = \frac{P_k}{\frac12 m v_k^2}, \quad I_k = \frac{e \dot N_k}{H}, \qquad I = e \sum_k \dot N_k, \quad E = \frac{\sum_k P_k}{\sum_k \dot N_k}",
        "path_fractions": r"f_s = \frac{\sum_k N_k \int F_{s,k}\, ds}{\dot N L}, \qquad \dot N = \frac{I}{e H}",
        "relaxation": r"f \leftarrow (1 - \omega)\, f + \omega\, f_\mathrm{traced}, \qquad f \leftarrow f_\mathrm{traced} \text{ in the first iteration}",
        "convergence": r"\max_s |f_{\mathrm{traced}, s} - f_s| < \text{tolerance} \quad \text{and the plasma converged}",
        "compensation": r"\texttt{compensation='plasma'}: \quad f_c = f_c(w_b, w, n_e, T_e, n_b), \quad n_b = \frac{\dot N}{v_0 w_b H}, \quad |\Delta f_c| < \text{tolerance too}",
        "exit": r"F_s^\mathrm{exit} = \frac{I_s(x_\mathrm{exit})}{e \dot N}",
    },
    assumptions=(
        r"the channel's section in $(x, y)$, planar per metre of the height $H$; grounded walls at $y = \pm w/2$; the beam enters as negative ions",
        r"without `incoming`: a centred uniform sheet of width $w_b$",
        r"`incoming` markers: moved on straight lines to $x = 0$; those with $|y| > w/2$ or $|z| > H/2$ there miss the channel; the others are the trajectories, spread over the height (their $z$ is dropped, $v_z$ kept), and the channel's ends in $z$ take no particles",
        r"the sheet's rms divergence $\theta = \sigma_\perp / v_0$, hence $T_\perp = 2 E \theta^2$; the space charge reduced by the plasma's `compensation`, the same all along the channel; from the plasma it is that of `plasma_compensation`, with the width $w_b$ of markers that of the uniform sheet with their rms width $\sqrt{12}\, \sigma_y$, at most the channel's (a cell for markers at a single point)",
        r"the gas target at the plasma's gas target density, the plasma target at its electron density; the plasma model (globalplasma) takes the path fractions in place of fractions averaged along the axis",
        r"$\omega$ = `relaxation` (0.7); at most `max_iterations`, the last state returned with `converged=False` and no warning",
    ),
    references=(
        "[globalplasma](https://github.com/max-models/globalplasma) `neutralizer`",
    ),
    components=(
        "beamtracer.model.BeamOptics",
        "beamtracer.solver.charge_changing.ChargeChanging",
        "beamtracer.neutralizer.plasma_compensation",
    ),
)
class NeutralizerChannel:
    """One neutralizer channel traced in ``(x, y)``; see the module docstring.

    Attributes:
        neutralizer: The channel, the beam, its cross sections and the plasma model.
        beam_width: Width (m) of a uniform beam at the entrance, centred in the channel.
        incoming: Instead of ``beam_width``, the beam as negative-ion markers, e.g. of
            `beamtracer.beamline.ApertureGrid.markers`: ``x = 0`` is the entrance, ``y``
            (across the width) and ``z`` (along the height) count from the channel's
            axis. The markers give the beam's current and energy, ``neutralizer.beam``
            only its mass.
        divergence: rms angle (rad) of the uniform beam at the entrance.
        cell: Mesh spacing (m).
        num_particles: Trajectories of the uniform beam; every marker is one.
        compensation: Share of the beam's space charge the plasma compensates, or
            ``"plasma"``: the share that follows from the plasma's density and
            temperature (`plasma_compensation`).
        relaxation: Under-relaxation of the path fractions between iterations.
        tolerance: Convergence (largest change of a path fraction and of the compensation).
        max_iterations: Fixed-point iterations at most.
        step_fraction: Step of the tracer, a share of its estimate.
        mode: ``"fractions"`` (every trajectory carries the fractions of its
            states) or ``"analog"`` (one state per trajectory, changed at
            sampled events); see `beamtracer.solver.charge_changing`.
        splitting: In analog mode, the trajectories an event splits one into.
        seed: In analog mode, the seed of the random numbers.
        settings: Entries of the ``BeamOptics`` configuration to override.
        channel: The ``neutralizer`` with the beam that enters: the one it solves.
        entering: The ``incoming`` markers in the opening, at the entrance.
        missed: The share of the incoming particles beside it.

    ``beam_width``, ``divergence`` and ``cell`` take Quantities or strings too
    (``"10 mm"``, ``5 * u.mrad``).
    """

    neutralizer: Neutralizer
    beam_width: float | None = unit_field("m", None)
    divergence: float = unit_field("rad", 0.0)
    cell: float = unit_field("m", 5.0e-3)
    num_particles: int = 200
    compensation: float | str = 1.0
    relaxation: float = 0.7
    tolerance: float = 1.0e-5
    max_iterations: int = 50
    step_fraction: float = 0.5
    mode: str = "fractions"
    splitting: int = 1
    seed: int | None = 0
    settings: dict[str, Any] = field(default_factory=dict)
    incoming: Markers | None = None
    channel: Neutralizer = field(init=False, repr=False)
    entering: Markers | None = field(init=False, repr=False, default=None)
    missed: float = field(init=False, default=0.0)

    def _enter(self, incoming: Markers) -> None:
        """Take the markers in the opening as the beam, and give it to the global model."""
        if self.divergence != 0.0:
            raise ValueError("the incoming markers have their own divergence")
        n = self.neutralizer
        markers = _entrance(incoming)
        inside = _in_opening(markers, n.width, n.height)
        if not np.any(inside):
            raise ValueError("no incoming marker enters the channel")
        rates = _particle_rates(markers, n.beam.mass)
        self.entering = markers.subset(np.flatnonzero(inside))
        self.missed = float(rates[~inside].sum() / rates.sum())
        rate = rates[inside].sum()
        beam = replace(
            n.beam,
            energy=float(self.entering.power.sum() / rate / constants.e),
            current=float(rate * constants.e),
        )
        self.channel = replace(n, beam=beam)

    def __post_init__(self) -> None:
        """Convert the units and validate the beam against the channel."""
        convert_units(self)
        if (self.beam_width is None) == (self.incoming is None):
            raise ValueError("give the beam as either beam_width or incoming markers")
        if isinstance(self.compensation, str):
            if self.compensation != "plasma":
                raise ValueError("compensation is a number or 'plasma'")
        elif not 0.0 <= self.compensation <= 1.0:
            raise ValueError("compensation must be in [0, 1]")
        if set(self.neutralizer.beam.initial) != {"-"}:
            raise NotImplementedError("the traced beam enters as negative ions")
        self.channel = self.neutralizer
        if self.incoming is not None:
            self._enter(self.incoming)
        elif not 0.0 < self.beam_width <= self.neutralizer.width:  # type: ignore[operator]
            raise ValueError(
                "the beam must fit in the channel: 0 < beam_width <= width"
            )

    def _beam(self) -> BeamSpecies | ParticleBeam:
        """The traced beam, per metre of the channel's height."""
        n, beam = self.channel, self.channel.beam
        mass = beam.mass / constants.atomic_mass
        if self.entering is not None:
            position = self.entering.position.copy()
            position[2] = 0.0  # the section stands for the whole height
            rates = _particle_rates(self.entering, beam.mass)
            return ParticleBeam(
                "beam",
                position.T,  # type: ignore[arg-type]
                self.entering.velocity.T,  # type: ignore[arg-type]
                rates * constants.e / n.height,  # type: ignore[arg-type]
                charge=-1.0,
                mass=mass,
            )
        assert self.beam_width is not None
        return BeamSpecies(
            "beam",
            # the beam spans the channel's height: A/m^2 over its width
            beam.current / (self.beam_width * n.height),
            (0.0, -0.5 * self.beam_width),
            (0.0, 0.5 * self.beam_width),
            charge=-1.0,
            mass=mass,
            energy=beam.energy,
            parallel_temperature=0.0,
            # rms angle theta: transverse temperature 2 E theta^2
            transverse_temperature=2.0 * beam.energy * self.divergence**2,
            num_particles=self.num_particles,
        )

    @property
    def exit_plane(self) -> float:
        """The plane (m) where the exit is measured, half a cell before the end."""
        return self.channel.length - 0.5 * self.cell

    @property
    def width_at_entrance(self) -> float:
        """The width (m) of the beam that enters.

        That of ``incoming`` markers is the width of the uniform sheet with their rms
        width, at most the channel's width. Markers at a single point have none: they
        count as a cell wide, over which the mesh spreads their charge.
        """
        if self.entering is None:
            assert self.beam_width is not None
            return self.beam_width
        rates = _particle_rates(self.entering, self.channel.beam.mass)
        y = self.entering.position[1]
        variance = np.average((y - np.average(y, weights=rates)) ** 2, weights=rates)
        width = float(np.sqrt(12.0 * variance))
        if width < 1e-9 * self.channel.width:  # a point, up to round-off
            return self.cell
        return min(width, self.channel.width)

    def compensation_in(self, plasma: GlobalState) -> float:
        """The compensated share of the beam's space charge in the given plasma."""
        if not isinstance(self.compensation, str):
            return self.compensation
        n, beam, width = self.channel, self.channel.beam, self.width_at_entrance
        speed = np.sqrt(2.0 * beam.energy * constants.e / beam.mass)
        return plasma_compensation(
            width,
            n.width,
            electron_density=plasma.electron_density,
            electron_temperature=plasma.electron_temperature,
            beam_density=beam.particle_rate / (speed * width * n.height),
        )

    def beam_config(
        self,
        gas_density: float,
        plasma_density: float,
        compensation: float | None = None,
    ) -> BeamOpticsConfig:
        """The ``BeamOptics`` case of the channel at the given target densities (m^-3).

        The densities take Quantities or strings too. ``compensation`` is the channel's
        by default, and needed here when that is ``"plasma"``.
        """
        if compensation is None:
            if isinstance(self.compensation, str):
                raise ValueError("give the compensation: the channel's is 'plasma'")
            compensation = self.compensation
        gas_density = to_unit(gas_density, "m-3", "gas_density")
        plasma_density = to_unit(plasma_density, "m-3", "plasma_density")
        n = self.channel
        beam = n.beam
        cells_x = round(n.length / self.cell)
        cells_y = round(n.width / self.cell)
        if not np.isclose(cells_x * self.cell, n.length) or not np.isclose(
            cells_y * self.cell, n.width
        ):
            raise ValueError("cell must divide the channel's length and width")
        grounded = FieldBoundaryCondition.dirichlet(0.0)
        from globalplasma.neutralizer import BeamCrossSections

        data = (
            n.data.at(beam.energy) if isinstance(n.data, BeamCrossSections) else n.data
        )
        targets = data.transitions.cross_sections
        cross_sections: dict[str, dict[str, dict[str, float]]] = {}
        for target, table in targets.items():
            rows: dict[str, dict[str, float]] = {}
            for (start, end), sigma in table.items():
                rows.setdefault(start, {})[end] = sigma
            cross_sections[target] = rows
        densities = {"gas": gas_density}
        if "plasma" in targets:
            densities["plasma"] = plasma_density
        trajectories = (
            self.num_particles if self.entering is None else len(self.entering)
        )
        settings = {
            "grid": GridParams(
                ndim=2,
                num_gridpoints=(cells_x + 1, cells_y + 1),
                lower_bound=(0.0, -0.5 * n.width),
                upper_bound=(n.length, 0.5 * n.width),
                coordinates="cartesian",
            ),
            "bcs_field": FieldBCs(
                x_lower=grounded, x_upper=grounded, y_lower=grounded, y_upper=grounded
            ),
            "beams": [self._beam()],
            "charge_changing": ChargeChangingParams(
                cross_sections,
                densities,
                ionization={"gas": dict(data.gas_ionization)},
                mode=self.mode,
                splitting=self.splitting,
                seed=self.seed,
            ),
            "compensation": [SpaceChargeCompensation(0.0, n.length, compensation)],
            "iterations": 1 if compensation >= 1.0 else 10,
            "relaxation": 0.7,
            "step_fraction": self.step_fraction,
            "diagnostic_planes": [self.exit_plane],
            "save_trajectories": max(1, trajectories // 20),
        }
        return BeamOpticsConfig(**{**settings, **self.settings})

    def trace(
        self,
        gas_density: float,
        plasma_density: float,
        compensation: float | None = None,
    ) -> BeamOptics:
        """Run the beam through the channel; the arguments are those of `beam_config`."""
        config = self.beam_config(gas_density, plasma_density, compensation)
        return BeamOptics(config).run()

    def path_fractions(self, model: BeamOptics) -> np.ndarray:
        """``sum_k N_k int F_s ds / (N L)`` of a traced beam."""
        n = self.channel
        tallies = model.charge_tallies
        assert tallies is not None  # the beam changes charge
        # the tallies are per metre of height; the beam spans the height
        per_metre = n.beam.particle_rate / n.height
        return np.asarray(tallies.path) / (per_metre * n.length)

    def solve(self) -> TracedNeutralizer:
        """Iterate the traced beam and the plasma to a fixed point."""
        _globalplasma()
        n = self.channel
        axis = n.solve()
        state = axis.plasma
        mean: np.ndarray | None = None
        model: BeamOptics | None = None
        compensation = self.compensation_in(state)
        used = compensation
        converged = False
        iterations = 0
        for _ in range(self.max_iterations):
            iterations += 1
            model = self.trace(
                n.gas_target_density(state.densities),
                state.electron_density,
                compensation,
            )
            traced = self.path_fractions(model)
            change = np.inf if mean is None else float(np.max(np.abs(traced - mean)))
            mean = (
                traced
                if mean is None
                else (1.0 - self.relaxation) * mean + self.relaxation * traced
            )
            plasma_model = n.plasma_model(mean, state.gas_temperature)
            state = plasma_model.steady_state(state)
            used, compensation = compensation, self.compensation_in(state)
            change = max(change, abs(compensation - used))
            if change < self.tolerance and state.converged:
                converged = True
                break
        assert model is not None and mean is not None
        incoming = n.beam.particle_rate / n.height  # per metre of height
        exit_fractions = {}
        changing = getattr(model.tracer, "charge_changing", None)
        assert changing is not None
        for s in changing.states:
            moments = model.state_moments(self.exit_plane, s)
            exit_fractions[s] = moments.current / constants.e / incoming
        neutrals = model.state_moments(self.exit_plane, "0")
        return TracedNeutralizer(
            exit_fractions=exit_fractions,
            transmission=sum(exit_fractions.values()),
            path_fractions=mean,
            neutral_divergence=float(neutrals.rms_angle),
            plasma=state,
            model=model,
            axis=axis,
            iterations=iterations,
            converged=converged,
            missed=self.missed,
            compensation=used,
        )


@dataclass
class TracedBank:
    """The beam behind a neutralizer of several channels.

    Attributes:
        centres: ``(M,)`` the channels' centres in ``y`` (m).
        channels: The result of each channel, None for one that nothing enters.
        particles: ``(M,)`` the particles per second that enter each channel.
        power: ``(M,)`` their power (W).
        missed_particles: The particles per second that enter none.
        missed_power: Their power (W).
    """

    centres: np.ndarray
    channels: list[TracedNeutralizer | None]
    particles: np.ndarray
    power: np.ndarray
    missed_particles: float
    missed_power: float

    @property
    def missed(self) -> float:
        """Share of the incoming particles that enter no channel."""
        given = self.particles.sum() + self.missed_particles
        return float(self.missed_particles / given)

    @property
    def exit_fractions(self) -> dict[str, float]:
        """Particles leaving the channels in each state, per incoming particle.

        Unlike those of one channel they count the particles that miss the openings.
        """
        given = self.particles.sum() + self.missed_particles
        solved = [
            (rate, channel.exit_fractions)
            for rate, channel in zip(self.particles, self.channels, strict=True)
            if channel is not None
        ]
        return {
            state: float(sum(rate * fractions[state] for rate, fractions in solved))
            / float(given)
            for state in solved[0][1]
        }

    @property
    def transmission(self) -> float:
        """Share of the incoming particles that leave the channels."""
        return sum(self.exit_fractions.values())

    @property
    def neutral_fraction(self) -> float:
        """Neutrals leaving the channels per incoming particle."""
        return self.exit_fractions["0"]

    @property
    def converged(self) -> bool:
        """Whether every channel that was solved converged."""
        return all(c.converged for c in self.channels if c is not None)

    def to_dataset(self) -> xr.Dataset:
        """The channels' results over ``centre``, and what misses them.

        A channel that nothing enters has zero fractions, no plasma (NaN) and
        ``iterations`` 0; ``exit_fraction`` is per particle that enters the channel.
        """
        states = list(self.exit_fractions)
        solved = self.channels

        def values(name: str, empty: float = np.nan) -> list[float]:
            return [empty if c is None else getattr(c, name) for c in solved]

        def plasma(name: str) -> list[float]:
            return [np.nan if c is None else getattr(c.plasma, name) for c in solved]

        over = "channel"
        fractions = [
            [0.0 if c is None else c.exit_fractions[state] for state in states]
            for c in solved
        ]
        return xr.Dataset(
            {
                "exit_fraction": (
                    (over, "state"),
                    fractions,
                    {"long_name": "particles at the exit per entering particle"},
                ),
                "particles": (
                    over,
                    self.particles,
                    {"units": "1/s", "long_name": "entering particles"},
                ),
                "power": (
                    over,
                    self.power,
                    {"units": "W", "long_name": "entering power"},
                ),
                "neutral_divergence": (
                    over,
                    values("neutral_divergence"),
                    {"units": "rad", "long_name": "rms angle of the neutrals"},
                ),
                "compensation": (over, values("compensation")),
                "electron_density": (
                    over,
                    plasma("electron_density"),
                    {"units": "m^-3"},
                ),
                "electron_temperature": (
                    over,
                    plasma("electron_temperature"),
                    {"units": "eV"},
                ),
                "iterations": (over, np.array(values("iterations", 0), dtype=np.int32)),
                "converged": (over, np.array(values("converged", 1), dtype=np.int8)),
                "missed_particles": (
                    (),
                    self.missed_particles,
                    {"units": "1/s", "long_name": "particles beside the openings"},
                ),
                "missed_power": (
                    (),
                    self.missed_power,
                    {"units": "W", "long_name": "power beside the openings"},
                ),
            },
            coords={
                "centre": (over, self.centres, {"units": "m"}),
                "state": states,
            },
        )


@dataclass
@method(
    equations={
        "channels": r"\text{channel } c: \quad |y_k - y_c| \le \frac{w}{2}, \quad |z_k| \le \frac{H}{2} \quad \text{at } x = 0",
        "exit": r"F_s = \frac{\sum_c \dot N_c F_{s,c}}{\sum_c \dot N_c + \dot N_\mathrm{missed}}",
    },
    assumptions=(
        r"equal, parallel channels side by side in $y$, each with the whole of the neutralizer's gas inflow and a plasma of its own: no gas, plasma or beam goes from one to the next",
        r"a marker on the edge of two touching channels enters the first of them",
        r"a channel that nothing enters is not solved",
    ),
    components=("beamtracer.neutralizer.NeutralizerChannel",),
)
class NeutralizerBank:
    """Several neutralizer channels side by side, for the beam of a whole grid.

    Attributes:
        neutralizer: One channel, as for `NeutralizerChannel`: its gas inflow is that of
            one channel, its beam counts for the mass only.
        centres: ``(M,)`` the channels' centres in ``y`` (m, or a Quantity), in any order.
        settings: Settings of the `NeutralizerChannel` of each, e.g. ``{"cell": 0.01,
            "compensation": "plasma"}``.
    """

    neutralizer: Neutralizer
    centres: np.ndarray = field(metadata=unit_metadata("m", array=True))
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Convert the units and check that the channels fit side by side."""
        convert_units(self)
        self.centres = np.asarray(self.centres, dtype=float).ravel()
        if self.centres.size == 0 or not np.all(np.isfinite(self.centres)):
            raise ValueError("the bank needs the finite centres of its channels")
        gaps = np.diff(np.sort(self.centres))
        width = self.neutralizer.width
        if np.any(gaps < width * (1.0 - 1e-9)):
            raise ValueError(
                f"the channels overlap: centres {gaps.min():g} m apart, {width:g} m wide"
            )

    def solve(self, markers: Markers) -> TracedBank:
        """Trace the beam of ``markers`` through the channels.

        The markers are those of `NeutralizerChannel.incoming`, with ``y`` from the
        axis of the bank.
        """
        n = self.neutralizer
        beam = _entrance(markers)
        rates = _particle_rates(beam, n.beam.mass)
        left = np.ones(len(beam), dtype=bool)
        channels: list[TracedNeutralizer | None] = []
        particles = np.zeros(self.centres.size)
        power = np.zeros(self.centres.size)
        for index, centre in enumerate(self.centres):
            y = beam.position[1] - centre
            # the subtraction must not push a marker on the edge out of the channel
            on_edge = np.isclose(np.abs(y), 0.5 * n.width, rtol=1e-9, atol=0.0)
            position = beam.position.copy()
            position[1] = np.where(on_edge, np.copysign(0.5 * n.width, y), y)
            shifted = replace(beam, position=position)
            inside = left & _in_opening(shifted, n.width, n.height)
            left &= ~inside
            particles[index] = rates[inside].sum()
            power[index] = beam.power[inside].sum()
            if not np.any(inside):
                channels.append(None)
                continue
            incoming = shifted.subset(np.flatnonzero(inside))
            channel = NeutralizerChannel(n, incoming=incoming, **self.settings)
            channels.append(channel.solve())
        if not np.any(particles):
            raise ValueError("no incoming marker enters a channel")
        return TracedBank(
            self.centres.copy(),
            channels,
            particles,
            power,
            float(rates[left].sum()),
            float(beam.power[left].sum()),
        )
