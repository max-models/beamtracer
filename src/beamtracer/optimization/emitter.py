r"""An electrospray emitter: a design problem of `beamtracer.optimization`.

The tip and extractor of `beamtracer.electrospray.emitter_and_extractor` in cylindrical
``(x, r)`` geometry, emitting ionic-liquid ions from the apex (`apex_emission` through
`ApexEmissionParams`): a given current, or the current of an emission law such as
`FieldEvaporation` at the apex field the beam leaves. The clusters may fragment in flight
(`FragmentationParams`). The parameters are the tip's ``apex_radius`` and ``half_angle``,
the ``gap`` to the extractor, the extractor's ``aperture`` radius and the emitter
``voltage``.

The objectives (`beamtracer.electrospray.emitter_performance` at a plane near the end):
``divergence``, the half-angle of 95% of the ion current through it, and
``impingement``, the share of the emitted propellant (ions and neutral fragments, by mass)
that lands on the extractor: the build-up that limits an emitter's lifetime. Either can be
the objective and the other a constraint, below ``max_impingement`` or ``max_divergence``;
``thrust`` keeps the design above ``min_thrust``.

`Emitter` holds the fixed settings and makes the `Design` and `Problem` of any of the
parameters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from methodcard import method
from plasma_params.units import convert_units, unit_field

from beamtracer.config import BeamOpticsConfig, FragmentationParams
from beamtracer.model import BeamOptics
from beamtracer.optimization.design import Design, Evaluation, Parameter, Problem

#: The design parameters of the emitter and their units.
PARAMETERS = {
    "apex_radius": "m",
    "half_angle": "deg",
    "gap": "m",
    "aperture": "m",
    "voltage": "V",
}

#: The objectives an evaluation returns.
OBJECTIVES = ("divergence", "impingement")


def _ionic_liquid() -> tuple[Any, ...]:
    """EMI-BF4's monomers, dimers and trimers, half, 40% and 10% of the current."""
    from plasmacoll import EMI_BF4

    from beamtracer.electrospray import EmittedSpecies

    return tuple(
        EmittedSpecies(EMI_BF4.cluster(n), fraction, EMI_BF4.cluster_mass(n))
        for n, fraction in ((0, 0.5), (1, 0.4), (2, 0.1))
    )


@dataclass(frozen=True)
@method(
    equations={
        "objectives": r"\text{divergence} = \theta_{95}, \qquad \text{impingement} = \frac{\dot m_\mathrm{extractor}}{\dot m}",
        "constraints": r"\text{impingement} - \text{max\_impingement}, \qquad \frac{\theta_{95}}{\text{max\_divergence}} - 1, \qquad 1 - \frac{F}{\text{min\_thrust}}",
    },
    assumptions=(
        r"the steady beam of the tip and its extractor with its space charge (`BeamOptics`, cylindrical); $\theta_{95}$ the half-angle of 95% of the ion current through a plane near the end, $\dot m_\mathrm{extractor}$ the ions' and neutral fragments' mass flow onto the extractor, $\dot m$ the emitted one, $F$ the thrust",
        r"the emission's start cap stands for the unresolved Taylor cone and stays fixed as the design changes",
        r"a design that does not fit (the apex beyond the mesh, a cap beyond the tip's flank) is a failed evaluation",
    ),
    components=("beamtracer.electrospray.emitter_performance",),
)
class Emitter:
    """The fixed settings of an electrospray emitter, and its problems.

    The ions: ``species`` (`beamtracer.electrospray.EmittedSpecies`, default EMI-BF4's
    monomers, dimers and trimers at 50/40/10%), ``current`` [A] or, with ``law`` (e.g.
    `beamtracer.electrospray.FieldEvaporation`), the current of the apex field, started
    within ``cap_angle`` [deg] as ``num_particles`` rings per species; ``fragmentation``
    the decay channels (`plasmacoll.Decay`) with ``strata`` copies of each decaying
    trajectory. The geometry: ``apex_radius`` [m], ``half_angle`` [deg], ``gap`` [m],
    ``aperture`` [m] and ``voltage`` [V] are the values of the parameters not being
    optimized; ``height``, ``thickness`` and ``drift`` [m], ``cells`` and ``levels`` are
    those of `beamtracer.electrospray.emitter_and_extractor`. ``max_impingement``,
    ``max_divergence`` [deg] and ``min_thrust`` [N] set the constraints;
    ``iterations`` and ``tolerance`` [V] the Vlasov iteration.

    A frozen dataclass, so it pickles: its `config` and `evaluate` are the build and
    evaluation functions of its problems, also in a process pool.
    """

    species: Sequence[Any] = ()
    current: float = unit_field("A", 300e-9)
    law: Any = None
    cap_angle: float = 30.0
    num_particles: int = 50
    fragmentation: Sequence[Any] = ()
    strata: int = 16
    apex_radius: float = unit_field("m", 15e-6)
    half_angle: float = unit_field("deg", 20.0)
    gap: float = unit_field("m", 300e-6)
    aperture: float = unit_field("m", 150e-6)
    voltage: float = unit_field("V", 1800.0)
    height: float = unit_field("m", 150e-6)
    thickness: float = unit_field("m", 100e-6)
    drift: float = unit_field("m", 300e-6)
    cells: int = 40
    levels: int = 5
    max_impingement: float = 0.01
    max_divergence: float = 30.0
    min_thrust: float = unit_field("N", 0.0)
    iterations: int = 60
    tolerance: float = unit_field("V", 1e-2)

    def __post_init__(self) -> None:
        """Convert the units and fill in the default species."""
        convert_units(self)
        species = tuple(self.species) or _ionic_liquid()
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "fragmentation", tuple(self.fragmentation))

    # -- the configuration ----------------------------------------------------------------

    def values(self, values: Mapping[str, float] | None = None) -> dict[str, float]:
        """Return all the parameters: ``values``, the defaults for the others."""
        given: dict[str, float] = dict(values or {})
        unknown = set(given) - set(PARAMETERS)
        if unknown:
            raise KeyError(
                f"unknown parameters {sorted(unknown)}; known {list(PARAMETERS)}"
            )
        return {
            name: float(given[name] if name in given else getattr(self, name))
            for name in PARAMETERS
        }

    @property
    def plane(self) -> float:
        """Return the ``x`` [m] of the plane the beam is measured at, near the end."""
        return self.height + self.thickness + self.drift - 5e-6

    def config(self, values: Mapping[str, float] | None = None) -> BeamOpticsConfig:
        """Return the `beamtracer.BeamOpticsConfig` of the emitter with ``values``.

        The domain keeps its length: a longer gap shortens the drift beyond the
        extractor.
        """
        from beamtracer.electrospray import ApexEmissionParams, emitter_and_extractor

        v = self.values(values)
        drift = self.drift + self.gap - v["gap"]
        if drift <= 0.0:
            raise ValueError(
                f"a gap of {v['gap']} m leaves no drift beyond the extractor"
            )
        config = emitter_and_extractor(
            v["apex_radius"],
            v["half_angle"],
            v["gap"],
            v["voltage"],
            height=self.height,
            aperture_radius=v["aperture"],
            thickness=self.thickness,
            drift=drift,
            radius=2.0 * max(self.aperture, v["aperture"]),
            cells=self.cells,
            levels=self.levels,
        )
        return config.replace(
            emission=ApexEmissionParams(
                self.species,
                current=None if self.law is not None else self.current,
                law=self.law,
                cap_angle=self.cap_angle,
                num_particles=self.num_particles,
            ),
            fragmentation=(
                FragmentationParams(self.fragmentation, strata=self.strata)
                if self.fragmentation
                else None
            ),
            diagnostic_planes=[self.plane],
            iterations=self.iterations,
            tolerance=self.tolerance,
        )

    def solve(self, values: Mapping[str, float] | None = None) -> BeamOptics:
        """Return the solved `beamtracer.BeamOptics` of the emitter."""
        return BeamOptics(self.config(values)).run()

    # -- the evaluation -------------------------------------------------------------------

    def measure(self, model: BeamOptics) -> Evaluation:
        """Return the `beamtracer.optimization.Evaluation` of a solved emitter.

        The objectives are ``divergence`` [deg] and ``impingement``; the constraints
        ``impingement`` (over ``max_impingement``), ``divergence`` (over
        ``max_divergence``, relative) and ``thrust`` (under ``min_thrust``, relative; -1
        without one). The diagnostics hold the emitted current [A], the thrust [N], the
        specific impulse [s], the efficiency, the ion current on the extractor [A], the
        apex field [V/m] and the Vlasov iterations.
        """
        from beamtracer.electrospray import emitter_performance

        performance = emitter_performance(model, self.plane)
        divergence = float(performance.half_angle_95)
        landed = float(performance.electrode_mass_flow.sel(electrode="extractor"))
        impingement = landed / float(performance.mass_flow)
        thrust = float(performance.thrust)
        stats = model.stats
        return Evaluation(
            objectives={"divergence": divergence, "impingement": impingement},
            constraints={
                "impingement": impingement - self.max_impingement,
                "divergence": divergence / self.max_divergence - 1.0,
                "thrust": 1.0 - thrust / self.min_thrust
                if self.min_thrust > 0.0
                else -1.0,
            },
            converged=bool(stats["converged"]),
            diagnostics={
                "current": float(performance.emitted_current),
                "thrust": thrust,
                "specific_impulse": float(performance.specific_impulse),
                "efficiency": float(performance.efficiency),
                "extractor_current": float(
                    performance.electrode_current.sel(electrode="extractor")
                ),
                "apex_field": model.surface_fields()["tip"],
                "iterations": stats["iterations"],
            },
        )

    def evaluate(self, config: BeamOpticsConfig) -> Evaluation:
        """Solve the emitter of a configuration and return its `measure`."""
        return self.measure(BeamOptics(config).run())

    def design(self, bounds: Mapping[str, tuple[float, float]]) -> Design:
        """Return the design of the parameters in ``bounds`` (``{name: (lower, upper)}``)."""
        return Design(
            tuple(
                Parameter(name, lower, upper, PARAMETERS[name])
                for name, (lower, upper) in bounds.items()
            ),
            build=self.config,
        )

    def problem(
        self,
        bounds: Mapping[str, tuple[float, float]],
        objective: str = "divergence",
        constraints: tuple[str, ...] = ("impingement",),
    ) -> Problem:
        """Return the problem of minimizing ``objective`` over the parameters in ``bounds``.

        ``objective`` is ``"divergence"`` or ``"impingement"``; ``constraints`` are some
        of ``"impingement"``, ``"divergence"`` and ``"thrust"``.
        """
        if objective not in OBJECTIVES:
            raise ValueError(
                f"objective must be one of {OBJECTIVES}, got {objective!r}"
            )
        others = tuple(name for name in OBJECTIVES if name != objective)
        return Problem(
            self.design(bounds),
            self.evaluate,
            objectives=(objective, *others),
            constraints=constraints,
        )
