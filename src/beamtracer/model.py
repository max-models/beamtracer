"""Steady ion beams in a self-consistent field.

The model solves the beam once: a Vlasov iteration of field solve (with Boltzmann plasma
electrons for positive-ion extraction, Boltzmann plasma ions for negative-ion
extraction), trajectory tracing through the electric and solenoid fields, and
space-charge deposition, until the potential stops changing. See
`beamtracer.solver` for the numerics.

Run it with `BeamOptics.run`::

    model = BeamOptics(config).run()
    model.beam_moments(x_exit)
"""

from __future__ import annotations

import dataclasses
import json
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from maybempi import MPI
from methodcard import method
from patchwork import Field
from plasma_data import FieldMap, RunOutput, provenance
from scipy import constants
from simgeometry.solid_records import solid_records

from beamtracer._profiling import PROFILE_TAGS
from beamtracer.config import (
    BeamOpticsConfig,
    BeamSpecies,
    BeamSpecies3D,
    NegativeExtractionPlasma,
    ParticleBeam,
)
from beamtracer.sections import ObjectParams
from beamtracer.solver import (
    STATUS_NAMES,
    AxisymmetricMagneticField,
    BeamMoments,
    BeamParticles,
    BeamTracer,
    Compensation,
    Electrode,
    FaceCondition,
    IonOpticsMesh,
    NegativeIonPlasmaModel,
    PlaneHits,
    PlasmaModel,
    VlasovState,
    beam_with_energy,
    plane_moments,
    solenoid_on_axis,
    surface_field,
    vlasov_iterate,
)
from beamtracer.solver.adaptive import AdaptiveRefinement
from beamtracer.solver.fragmentation import NeutralFragments
from beamtracer.solver.mesh3d import FACES_3D, Electrode3D, IonOpticsMesh3D
from beamtracer.solver.parallel import deal_by_cost, deal_shuffled, num_threads
from beamtracer.solver.refinement import PatchedElectricField, Refinement
from beamtracer.solver.tracer import ELECTRODE
from beamtracer.solver.tracer3d import BeamTracer3D, beam_on_surface

_FACES = {
    "x_min": ("x", "min"),
    "x_max": ("x", "max"),
    "y_min": ("y", "min"),
    "y_max": ("y", "max"),
}


def _electrode(name: str, params: ObjectParams) -> Electrode:
    """Return the `Electrode` of an object with a Dirichlet potential."""
    if params.bc_type != "dirichlet" or params.bc_value is None:
        raise ValueError("BeamOptics electrodes need a Dirichlet potential")
    # built on the host too: a shape may keep arrays of the backend it is built on
    with xp.use_backend("numpy"):
        obj = params.build()

    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # the mesh is classified on the host, whatever the active backend
        with xp.use_backend("numpy"):
            return np.asarray(obj.contains_points(np.stack([x, y], axis=0)), dtype=bool)

    return Electrode(inside, float(params.bc_value), name)


def _electrode_3d(name: str, params: ObjectParams) -> Electrode3D:
    """Return the `Electrode3D` of a 3D object with a Dirichlet potential."""
    if params.bc_type != "dirichlet" or params.bc_value is None:
        raise ValueError("BeamOptics electrodes need a Dirichlet potential")
    # built on the host too: a shape may keep arrays of the backend it is built on
    # (simgeometry's Aperture3D its centre)
    with xp.use_backend("numpy"):
        obj = params.build()

    def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        with xp.use_backend("numpy"):
            points = np.stack([x, y, z], axis=0)
            return np.asarray(obj.contains_points(points), dtype=bool)

    records = solid_records(obj)
    rows = () if records is None else tuple(map(tuple, records.tolist()))
    return Electrode3D(inside, float(params.bc_value), name, rows)


def _trajectories(beam: ParticleBeam, number: int) -> BeamParticles:
    """Return the trajectories of a `ParticleBeam` as species ``number``."""
    n = len(beam)
    # the configuration lists one trajectory per row; the tracer wants the components
    # first
    return BeamParticles(
        position=np.ascontiguousarray(
            np.asarray(beam.position, dtype=float).reshape(n, 3).T
        ),
        velocity=np.ascontiguousarray(
            np.asarray(beam.velocity, dtype=float).reshape(n, 3).T
        ),
        charge=np.full(n, beam.charge * constants.e),
        mass=np.full(n, beam.mass * constants.atomic_mass),
        current=np.asarray(beam.current, dtype=float),
        species=np.full(n, number, dtype=np.int32),
    )


def _check_mirror(bc: Any, what: str) -> None:
    """Raise unless the face condition ``bc`` is a zero normal derivative."""
    samples = np.linspace(0.0, 1.0, 5)
    derivative = bc.evaluate(x=samples, y=samples, z=0.0 * samples, t=0.0)
    if bc.bc_type != "neumann" or np.any(np.asarray(derivative) != 0.0):
        raise ValueError(f"{what} needs a zero normal derivative")


def _check_mirrored_field(b: np.ndarray, symmetry_planes: Sequence[str]) -> None:
    """Refuse a field ``(3, nx, ny, nz)`` of a map that a symmetry plane does not mirror.

    ``B`` is an axial vector: on a mirror plane ``y = const`` its ``B_x`` and ``B_z``
    vanish, on ``z = const`` its ``B_x`` and ``B_y``. To 0.1 % of the largest field.
    """
    largest = np.max(np.abs(b), initial=0.0)
    planes = {"y_min": (b[:, :, 0, :], (0, 2)), "z_min": (b[:, :, :, 0], (0, 1))}
    for plane in symmetry_planes:
        on_plane, odd = planes[plane]
        if np.max(np.abs(on_plane[list(odd)])) > 1e-3 * largest:
            raise ValueError(
                f"the field map's B breaks the symmetry plane {plane!r}: model the "
                "whole cell"
            )


@method(
    equations={
        "poisson": r"\nabla^2 \phi = -\frac{\rho_b + \rho_p}{\varepsilon_0}",
        "plasma": r"\rho_p = s\, \rho_0\, e^{-s (\phi - U_p) / T}, \qquad \rho_0 = \sum_\mathrm{beams} \frac{J}{v_0}",
        "motion": r"\frac{d\mathbf x}{dt} = \mathbf v, \qquad \frac{d\mathbf v}{dt} = \frac{q}{m}\left(\mathbf E + \mathbf v \times \mathbf B\right), \qquad \mathbf E = -\nabla\phi",
        "space_charge": r"\rho_b = \frac{1}{V_\mathrm{node}} \sum_\text{steps} \operatorname{sign}(q)\, I\, \Delta t \times (1 - f)",
    },
    assumptions=(
        r"steady: the beam is the fixed point of field solve, trace and deposit (`time` is always 0)",
        r"planar $(x, y)$ per unit depth or cylindrically symmetric $(x, r)$; the solenoids and a measured axial profile only in cylindrical geometry",
        r"an imposed static $\mathbf E$ and/or $\mathbf B$ from a field map (`plasma_data.field_map`) in the frame of the grid, added to the solved field and the solenoids",
        r"a Boltzmann plasma species: electrons ($s = -1$) for positive-ion extraction, positive ions ($s = +1$) for negative-ion extraction; the extracted species are traced beams",
        r"configuration in e, u and eV, converted to C, kg and J; with MPI the trajectories are shared between the ranks and every rank solves the field",
    ),
    components=(
        "beamtracer.solver.mesh.IonOpticsMesh",
        "beamtracer.solver.vlasov.vlasov_iterate",
        "beamtracer.solver.tracer.beam_with_energy",
        "beamtracer.solver.fields.AxisymmetricMagneticField",
        "beamtracer.solver.fields.solenoid_on_axis",
        "plasma_data.field_map.FieldMap",
        "beamtracer.solver.diagnostics.plane_moments",
    ),
)
class BeamOptics(RunOutput):
    """Steady ion beams in planar or cylindrical geometry.

    Extraction of positive or negative ions from a plasma, transport through electrodes
    and solenoids.

    `run` is the self-consistent beam solve. With MPI the trajectories are shared
    between the ranks, and every rank solves the field. The solved fields are also a
    steady run output in plasma-data's format (`keys`, `evaluate`, `dataset`,
    `to_netcdf`).
    """

    name = "BeamOptics"
    Config = BeamOpticsConfig

    # -- setup ------------------------------------------------------------------------------

    def _faces(self) -> dict[str, FaceCondition]:
        """Return the mesh face conditions from the field walls."""
        faces = {}
        cylindrical = self.config.grid.coordinates == "cylindrical"
        walls = self.config.bcs_field
        assert walls is not None  # filled in by the configuration
        for face, (direction, side) in _FACES.items():
            if cylindrical and face == "y_min":
                continue  # the symmetry axis
            bc = walls.get_bc(dir=direction, side=side)
            if bc.bc_type == "periodic":
                raise ValueError("BeamOptics does not support periodic walls")
            if self.config.symmetry_plane and face == "y_min":
                _check_mirror(bc, "with symmetry_plane the y lower face")
                continue  # the symmetry plane: the mesh's default face
            if face in self.config.mirror_faces:
                _check_mirror(bc, f"the mirror face {face}")

            def value(x, y, bc=bc):
                return np.asarray(bc.evaluate(x=x, y=y, z=0.0 * x, t=0.0), dtype=float)

            faces[face] = FaceCondition(bc.bc_type, value)
        return faces

    def _magnetic_field(self) -> AxisymmetricMagneticField | None:
        """Return the axisymmetric magnetic field of the solenoids and the axial field."""
        config = self.config
        if not config.solenoids and config.axial_field is None:
            return None
        if config.axial_field is not None:
            z0, dz = config.axial_field.z0, config.axial_field.dz
            bz = np.asarray(config.axial_field.bz, dtype=float)
            z = z0 + dz * np.arange(bz.size)
        else:
            dz = 0.5 * self.mesh.h
            lo, hi = self.mesh.origin[0], self.mesh.upper[0]
            z = np.arange(lo - 8 * dz, hi + 8.5 * dz, dz)
            z0 = float(z[0])
            bz = np.zeros(z.size)
        for solenoid in config.solenoids:
            bz = bz + solenoid_on_axis(
                z, solenoid.centre, solenoid.length, solenoid.radius, solenoid.peak
            )
        return AxisymmetricMagneticField(z0, dz, bz, order=config.field_order)

    def _field_map(self) -> FieldMap | None:
        """Read the field map of the configuration and check it fits the grid."""
        params = self.config.field_map
        if params is None:
            return None
        field_map = params.read()
        frame = "cylindrical" if self.mesh.cylindrical else "cartesian"
        if field_map.frame != frame:
            raise ValueError(
                f"the field map {params.file or '(in memory)'} is in the {field_map.frame!r} frame; "
                f"this grid needs {frame!r}"
            )
        three = self.config.grid.ndim == 3
        if ("z" in field_map.dims) != three and not (three and len(field_map.dims) < 3):
            raise ValueError(
                f"the field map {params.file or '(in memory)'} is on {field_map.dims}; "
                f"this grid needs one on {'(x, y, z)' if three else '(x[, y])'}"
            )
        if three and field_map.components("electric"):
            raise ValueError("an imposed electric field is not available in 3D yet")
        return field_map

    def _imposed_fields(self) -> tuple[Callable | None, Callable | None]:
        """The imposed E of the field map and the B of the solenoids and the map.

        As the tracer takes them: functions of ``(x, y)`` or ``(x, r)``.
        """
        field_map = self.field_map
        axial = self.axial_magnetic_field
        if field_map is None:
            return None, axial
        electric = (
            field_map.plane_function("electric")
            if field_map.components("electric")
            else None
        )
        if not field_map.components("magnetic"):
            return electric, axial
        mapped = field_map.plane_function("magnetic")
        if axial is None:
            return electric, mapped

        def magnetic(x: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, ...]:
            bx, br, btheta = mapped(x, r)
            sx, sr = axial(x, r)
            return bx + sx, br + sr, btheta

        return electric, magnetic

    def _faces_3d(self) -> dict[str, FaceCondition]:
        """Return the 3D mesh's face conditions from the field walls.

        The symmetry planes keep the mesh's default (a zero normal derivative), after
        checking the walls give that.
        """
        faces = {}
        walls = self.config.bcs_field
        assert walls is not None  # filled in by the configuration
        for face in FACES_3D:
            direction, side = face.split("_")
            bc = walls.get_bc(dir=direction, side=side)
            if bc.bc_type == "periodic":
                if direction == "x":
                    raise ValueError("the x axis of BeamOptics cannot be periodic")
                if face in self.config.symmetry_planes:
                    raise ValueError(f"the symmetry plane {face} cannot be periodic")
                continue

            def value(x, y, z, bc=bc):
                return np.asarray(bc.evaluate(x=x, y=y, z=z, t=0.0 * x), dtype=float)

            if face in self.config.symmetry_planes:
                samples = np.linspace(0.0, 1.0, 5)
                if bc.bc_type != "neumann" or np.any(value(samples, samples, samples)):
                    raise ValueError(
                        f"the symmetry plane {face} needs a zero normal derivative"
                    )
                continue
            faces[face] = FaceCondition(bc.bc_type, value)
        return faces

    def _magnetic_nodes(self) -> np.ndarray | None:
        """B [T] on the 3D mesh's nodes ``(3, nx, ny, nz)``: solenoids and a field map.

        The solenoids and the axial profile are axisymmetric about the ``x`` axis.
        """
        mesh = self.mesh
        axial = self.axial_magnetic_field
        field_map = self.field_map
        uniform = [box for box in self.config.uniform_fields if any(box.magnetic)]
        if (
            axial is None
            and (field_map is None or not field_map.components("magnetic"))
            and not uniform
        ):
            return None
        assert isinstance(mesh, IonOpticsMesh3D)
        x, y, z = mesh.nodes()
        for axis, values in ((1, y), (2, z)):
            if mesh.periodic[axis]:
                lo, hi = mesh.origin[axis], mesh.upper[axis]
                wrapped = lo + np.mod(values - lo, hi - lo)
                if axis == 1:
                    y = wrapped
                else:
                    z = wrapped
        b = np.zeros((3, *mesh.shape))
        if axial is not None:
            r = np.hypot(y, z)
            bx, br = axial(x.ravel(), r.ravel())
            safe = np.where(r > 0.0, r, 1.0)
            b[0] += bx.reshape(mesh.shape)
            b[1] += (br.reshape(mesh.shape) * y / safe) * (r > 0.0)
            b[2] += (br.reshape(mesh.shape) * z / safe) * (r > 0.0)
        if field_map is not None and field_map.components("magnetic"):
            mapped = np.moveaxis(field_map.evaluate((x, y, z), "magnetic"), -1, 0)
            _check_mirrored_field(mapped, mesh.symmetry_planes)
            b += mapped
        for box in uniform:
            b += np.multiply.outer(box.magnetic, box.share((x, y, z), mesh.h))
        return b

    def _imposed_edges(self, mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The uniform fields' E on the edges of ``mesh``, as `StaggeredElectricField3D` holds it.

        ``E_x`` on the edges along ``x`` at ``x_0 + (i - 1/2) h``, ``(nx + 1, ny, nz)``, and
        alike for ``E_y`` and ``E_z``.
        """
        h = float(mesh.h)
        shape = tuple(int(n) for n in mesh.shape)
        edges = []
        for axis in range(3):
            axes = []
            for a in range(3):
                if a == axis:
                    axes.append(mesh.origin[a] + h * (np.arange(shape[a] + 1) - 0.5))
                else:
                    axes.append(mesh.origin[a] + h * np.arange(shape[a]))
            points = np.meshgrid(*axes, indexing="ij")
            edge = np.zeros(points[0].shape)
            for box in self.config.uniform_fields:
                if box.electric[axis]:
                    edge += box.electric[axis] * box.share(points, h)
            edges.append(edge)
        return edges[0], edges[1], edges[2]

    def __init__(
        self,
        config: BeamOpticsConfig | None = None,
        /,
        *,
        comm: MPI.Comm | None = None,
        verbose: bool = False,
        **settings: object,
    ) -> None:
        """Build the mesh, the imposed fields (solenoids, a field map) and the tracer.

        ``settings`` are fields of `BeamOpticsConfig`: without ``config`` they
        build it, with it they replace its fields. ``comm`` defaults to
        ``MPI.COMM_WORLD``.
        """
        if config is None:
            config = BeamOpticsConfig(**settings)  # type: ignore[arg-type]
        else:
            if type(config) is not BeamOpticsConfig:
                raise TypeError(
                    f"BeamOptics needs a BeamOpticsConfig, got {type(config).__name__}"
                )
            if settings:
                config = config.replace(**settings)
        self.config = config
        self.comm = MPI.COMM_WORLD if comm is None else comm
        self.rank = 0 if self.comm is None else self.comm.Get_rank()
        self.verbose = verbose
        grid = config.grid
        self.species_names = [beam.name for beam in config.beams]
        self.species_mass = np.array(
            [beam.mass * constants.atomic_mass for beam in config.beams]
        )
        #: The charge of every species [e].
        self.species_charge = np.array([float(beam.charge) for beam in config.beams])
        emission = config.emission
        if emission is not None:
            # the emitted species after the beams
            self.species_names += [s.name for s in emission.species]
            self.species_mass = np.concatenate(
                [
                    self.species_mass,
                    [s.mass * constants.atomic_mass for s in emission.species],
                ]
            )
            self.species_charge = np.concatenate(
                [self.species_charge, [float(s.charge) for s in emission.species]]
            )
        #: The current [A] emitted from the tip (with an emission law: of the last
        #: iteration, mixed as the emission's ``relaxation`` says).
        self.emission_current: float | None = (
            None if emission is None else emission.current
        )
        #: Per iteration with an emission law: the apex field [V/m], the law's current
        #: [A] there, the mixed current [A] emitted and the weight of the new value in
        #: the mixing (halved whenever the current overshoots without settling).
        self.emission_history: list[dict[str, float]] = []
        self._emission_weight = 1.0 if emission is None else emission.relaxation
        self._emission_residual: float | None = None
        fragmentation = (
            None
            if config.fragmentation is None
            else config.fragmentation.build(self.species_names)
        )
        if fragmentation is not None:
            # the products keep the charge of their parent
            charges = dict(zip(self.species_names, self.species_charge, strict=True))
            for decay in fragmentation.channels:
                charges.setdefault(decay.ion, charges.get(decay.parent, 1.0))
            self.species_charge = np.concatenate(
                [
                    self.species_charge,
                    [charges.get(c.parent, 1.0) for c in fragmentation.channels],
                ]
            )
            # the product ions are species of their own, after the beams
            self.species_names = list(fragmentation.names)
            self.species_mass = np.concatenate(
                [self.species_mass, fragmentation.ion_mass]
            )
        self._state: VlasovState | None = None
        #: The beams' trajectories and ``sum J / v``, once seeded (without an emission).
        self._seeded: tuple[BeamParticles, float] | None = None
        #: With MPI the number of trajectories and the ones this rank traces.
        self._dealt: tuple[int, np.ndarray] | None = None
        self._is_finished = False
        self._fields: dict[tuple[str, bool], Field] = {}
        self._provenance: dict[str, str] | None = None
        if grid.ndim == 3:
            bcs = config.bcs_field
            assert bcs is not None
            self.mesh: IonOpticsMesh | IonOpticsMesh3D = IonOpticsMesh3D(
                shape=grid.num_gridpoints,
                origin=grid.lower_bound,
                h=grid.deltas[0],
                electrodes=[
                    _electrode_3d(name, obj) for name, obj in config.objects.items()
                ],
                faces=self._faces_3d(),
                symmetry_planes=tuple(config.symmetry_planes),
                periodic=(
                    False,
                    bcs.get_bc("y", "min").bc_type == "periodic",
                    bcs.get_bc("z", "min").bc_type == "periodic",
                ),
            )
            self.axial_magnetic_field = self._magnetic_field()
            self.field_map = self._field_map()
            self.tracer: BeamTracer | BeamTracer3D = BeamTracer3D(
                self.mesh,
                None,
                self._magnetic_nodes(),
                step_fraction=config.step_fraction,
                integrator=config.integrator,
                relativistic=config.relativistic,
                max_steps=config.max_steps,
                planes=config.diagnostic_planes,
                save_trajectories=config.save_trajectories,
                device=config.tracer_device,
                precision=config.tracer_precision,
            )
            if any(any(box.electric) for box in config.uniform_fields):
                self.tracer.imposed_electric = self._imposed_edges
            return
        self.mesh = IonOpticsMesh(
            shape=grid.num_gridpoints,
            origin=grid.lower_bound,
            # along a graded x the spacing of y (the nodes along x are given)
            h=grid.deltas[1] if grid.graded else grid.deltas[0],
            x_nodes=grid.x_nodes,
            geometry="cylindrical" if grid.coordinates == "cylindrical" else "planar",
            electrodes=[_electrode(name, obj) for name, obj in config.objects.items()],
            faces=self._faces(),
            symmetry_plane=config.symmetry_plane,
        )
        self.axial_magnetic_field = self._magnetic_field()
        self.field_map = self._field_map()
        imposed_electric, magnetic = self._imposed_fields()
        self.tracer = BeamTracer(
            self.mesh,
            None,
            magnetic,
            imposed_electric=imposed_electric,
            step_fraction=config.step_fraction,
            integrator=config.integrator,
            relativistic=config.relativistic,
            max_steps=config.max_steps,
            planes=config.diagnostic_planes,
            save_trajectories=config.save_trajectories,
            charge_changing=(
                None
                if config.charge_changing is None
                else config.charge_changing.build()
            ),
            fragmentation=fragmentation,
            device=config.tracer_device,
            precision=config.tracer_precision,
            mirror_faces=config.mirror_faces,
        )
        self.tracer.stream = self.rank  # every rank its own analog charge changes

    def _inside_box(self, patch: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the nodes are inside a refined box.

        Off its edges, but on the faces of the domain it shares.
        """
        grid = self.config.grid
        tol = 1.0e-6 * float(patch.mesh.h)
        inside = np.ones(np.shape(x), dtype=bool)
        x0, y0, x1, y1 = patch.bounds
        for values, lo, hi, (dlo, dhi) in (
            (x, x0, x1, (grid.lower_bound[0], grid.upper_bound[0])),
            (y, y0, y1, (grid.lower_bound[1], grid.upper_bound[1])),
        ):
            low = lo - tol if abs(lo - dlo) < tol else lo + tol
            high = hi + tol if abs(hi - dhi) < tol else hi - tol
            inside &= (values > low) & (values < high)
        return inside

    def _surface_fields(self, electric: Any) -> dict[str, float]:
        """Return the largest surface ``|E|`` [V/m] of every electrode in ``electric``."""
        assert isinstance(self.mesh, IonOpticsMesh)
        if not isinstance(electric, PatchedElectricField):
            pieces = [surface_field(self.mesh, electric)]
        else:
            # every patch's surface nodes inside it and not inside a finer patch:
            # a box's edge nodes see the interpolated coarser potential beyond it
            pieces = []
            patches = electric.patches
            for number, (patch, field) in enumerate(
                zip(patches, electric.fields, strict=True)
            ):
                mesh = patch.mesh if patch.field_mesh is None else patch.field_mesh
                magnitude, electrode = surface_field(mesh, field)
                magnitude, electrode = magnitude[patch.inner], electrode[patch.inner]
                x, y = patch.mesh.nodes()
                keep = (
                    np.ones(x.shape, dtype=bool)
                    if number == 0
                    else self._inside_box(patch, x, y)
                )
                for finer in patches[number + 1 :]:
                    keep &= ~self._inside_box(finer, x, y)
                electrode[~keep] = -1
                pieces.append((magnitude, electrode))
        fields = {}
        for number, name in enumerate(self.config.objects):
            values = [m[e == number] for m, e in pieces]
            largest = [float(np.max(v)) for v in values if v.size]
            fields[name] = max(largest, default=0.0)
        return fields

    def _emitted(self, update: bool) -> list[ParticleBeam]:
        """Return the beams of the emission, updating its current from the apex field."""
        from beamtracer.electrospray import apex_emission

        emission = self.config.emission
        law = emission.law
        if law is not None and (update or self.emission_current is None):
            apex = self._surface_fields(self.tracer.electric)[emission.electrode]
            new = float(law.current(apex))
            old = self.emission_current
            weight = self._emission_weight
            if old is None or old <= 0.0 or new <= 0.0:
                current = new
                self._emission_residual = None
            else:
                # mixed in the logarithm: the current is exponential in the field
                residual = float(np.log(new / old))
                last = self._emission_residual
                if (
                    last is not None
                    and residual * last < 0.0
                    and abs(residual) > 0.5 * abs(last)
                ):
                    # it overshoots without settling: mix in less of the new value
                    weight *= 0.5
                self._emission_residual = residual
                current = float(old * np.exp(weight * residual))
            self._emission_weight = weight
            self.emission_current = current
            self.emission_history.append(
                {
                    "apex_field": apex,
                    "law_current": new,
                    "current": current,
                    "weight": weight,
                }
            )
        current = self.emission_current
        assert current is not None
        if current <= 0.0:
            return []
        return apex_emission(
            self.config.objects[emission.electrode],
            current,
            emission.species,
            cap_angle=emission.cap_angle,
            energy=emission.energy,
            offset=emission.offset,
            num_particles=emission.num_particles,
            planar=not self.mesh.cylindrical,
        )

    def _share(self, n: int, update: bool) -> np.ndarray:
        """Return the trajectories of the ``n`` of the beams that this rank traces.

        At first dealt out at random (`deal_shuffled`); with ``update`` (collective) dealt
        out again by the steps every trajectory took in the last trace, if all ranks
        know them, so the ranks finish together.
        """
        size = self.comm.Get_size()
        dealt = self._dealt
        if dealt is None or dealt[0] != n:
            # as every rank does: the number of trajectories is the same on all of them
            share = deal_shuffled(n, size)[self.rank :: size]
        else:
            share = dealt[1]
            if update:
                steps = self.tracer.last_steps
                known = steps is not None and steps.size == share.size
                parts = self.comm.allgather((share, steps if known else None))
                if all(part[1] is not None for part in parts):
                    cost = np.zeros(n, dtype=np.int64)
                    for owned, taken in parts:
                        cost[owned] = taken
                    # in launch order, so every n-th kept trajectory is still spread over the beam
                    share = np.sort(deal_by_cost(cost, size)[self.rank :: size])
                    # the steps of the new share, for its threads
                    self.tracer.last_steps = cost[share]
        self._dealt = (n, share)
        return share

    def _beam(self, update: bool) -> tuple[BeamParticles, float]:
        """Return all trajectories of the beams and the total ``sum J / v``.

        Without an emission every call gives the same beam: it is seeded once.
        """
        if self._seeded is not None:
            return self._seeded
        parts = []
        j_over_v = 0.0
        cylindrical = self.mesh.cylindrical
        for number, beam in enumerate(self.config.beams):
            if isinstance(beam, BeamSpecies3D):
                particles, jv = beam_on_surface(
                    beam.num_particles,
                    beam.current_density,
                    beam.charge,
                    beam.mass,
                    beam.energy,
                    beam.parallel_temperature,
                    beam.transverse_temperature,
                    beam.centre,
                    beam.size,
                    beam.shape,
                    species=number,
                    relativistic=self.config.relativistic,
                )
                j_over_v += jv
            elif isinstance(beam, BeamSpecies):
                particles, jv = beam_with_energy(
                    beam.num_particles,
                    beam.current_density,
                    beam.charge,
                    beam.mass,
                    beam.energy,
                    beam.parallel_temperature,
                    beam.transverse_temperature,
                    beam.start,
                    beam.end,
                    cylindrical=cylindrical,
                    species=number,
                    relativistic=self.config.relativistic,
                )
                j_over_v += jv
            else:
                particles = _trajectories(beam, number)
            parts.append(particles)
        if self.config.emission is not None:
            first = len(self.config.beams)
            parts += [
                _trajectories(beam, first + k)
                for k, beam in enumerate(self._emitted(update))
            ]
        if not parts:
            # no beams: the vacuum field of the electrodes
            parts.append(BeamParticles.empty())
        particles = BeamParticles.concatenate(parts)
        if self.config.emission is None:
            for name in (
                "position",
                "velocity",
                "charge",
                "mass",
                "current",
                "species",
            ):
                getattr(particles, name).setflags(write=False)
            self._seeded = (particles, j_over_v)
        return particles, j_over_v

    @property
    def _parallel(self) -> bool:
        return self.comm is not None and self.comm.Get_size() > 1

    def _particles(self, update: bool = True) -> tuple[BeamParticles, float]:
        """Return this rank's share of the beams and the total ``sum J / v``.

        With an emission law and ``update``, the emitted current follows the field the
        tracer has now; otherwise it is the last one. With MPI ``update`` is collective
        (`_share`); without it the share is that of the last trace.
        """
        particles, j_over_v = self._beam(update)
        if self._parallel:
            particles = particles.subset(self._share(len(particles), update))
        return particles, j_over_v

    def _allreduce(self, array: np.ndarray) -> np.ndarray:
        """Sum a float array over the ranks (a buffer ``Allreduce``, not pickled)."""
        array = np.ascontiguousarray(array, dtype=float)
        total = np.empty_like(array)
        self.comm.Allreduce(array, total, op=MPI.SUM)
        return total

    def _gather_results(self) -> None:
        """Give every rank the plane crossings, statuses and saved trajectories."""
        trace = self.state.trace
        for k, hits in enumerate(trace.planes):
            parts = self.comm.allgather(
                (
                    hits.point,
                    hits.velocity,
                    hits.current,
                    hits.species,
                    hits.direction,
                    hits.fractions,
                )
            )
            merged = PlaneHits(hits.position_x)
            for part in parts:
                merged.append(*part)
            trace.planes[k] = merged
        if trace.tallies is not None:
            tallies = self.comm.allgather(trace.tallies)
            merged_tallies = tallies[0]
            for other in tallies[1:]:
                merged_tallies.merge(other)
            trace.tallies = merged_tallies
            trace.fractions = np.concatenate(
                self.comm.allgather(trace.fractions), axis=1
            )
        if trace.neutrals is not None:
            trace.neutrals = NeutralFragments.concatenate(
                self.comm.allgather(trace.neutrals)
            )
        if trace.current is not None:
            trace.current = np.concatenate(self.comm.allgather(trace.current))
        if trace.species is not None:
            trace.species = np.concatenate(self.comm.allgather(trace.species))
        if trace.end is not None:
            trace.end = np.concatenate(self.comm.allgather(trace.end), axis=1)
            trace.end_velocity = np.concatenate(
                self.comm.allgather(trace.end_velocity), axis=1
            )
        trace.status = np.concatenate(self.comm.allgather(trace.status))
        trace.electrode = np.concatenate(self.comm.allgather(trace.electrode))
        trace.trajectories = [
            t for part in self.comm.allgather(trace.trajectories) for t in part
        ]
        trace.trajectory_species = np.concatenate(
            self.comm.allgather(trace.trajectory_species)
        )

    # -- running ----------------------------------------------------------------------------

    @sp.profile("beamtracer.run", tags=PROFILE_TAGS)
    def run(
        self, callback: Callable[[int, VlasovState], None] | None = None
    ) -> BeamOptics:
        """Run the Vlasov iteration to convergence (once); return the model.

        ``callback(iteration, state)`` is called after every iteration with its
        `beamtracer.solver.VlasovState` (with MPI, this rank's share of the
        trajectories), e.g. to follow a beam moment from iteration to iteration.
        """
        if self._is_finished:
            return self
        config = self.config
        plasma = None
        if isinstance(config.plasma, NegativeExtractionPlasma):
            plasma = NegativeIonPlasmaModel(
                config.plasma.ion_temperature,
                config.plasma.plasma_potential,
                config.plasma.initial_plasma_x,
                config.plasma.rho_p,
            )
        elif config.plasma is not None:
            plasma = PlasmaModel(
                config.plasma.electron_temperature,
                config.plasma.plasma_potential,
                config.plasma.initial_plasma_x,
                config.plasma.rho_e,
            )
        compensation = [
            Compensation(c.x_min, c.x_max, c.fraction) for c in config.compensation
        ]
        self.tracer.threads = num_threads(self.comm)
        self.tracer.reduce = self._allreduce if self._parallel else None
        if self._parallel:
            self.tracer.ranks = (self.rank, self.comm.Get_size())
            self.tracer.allgather = self.comm.allgather
        self._state = vlasov_iterate(
            self.mesh,
            self._particles,
            self.tracer,
            iterations=config.iterations,
            plasma=plasma,
            compensation=compensation,
            tolerance=config.tolerance,
            relaxation=config.relaxation,
            mixing=config.mixing,
            anderson_depth=config.anderson_depth,
            coarse_particles=config.coarse_particles,
            coarse_tolerance=config.coarse_tolerance,
            field_backend=config.field_backend,
            refinement=[
                Refinement(r.level, r.lower, r.upper) for r in config.refinement
            ],
            adaptive=(
                None
                if config.adaptive_refinement is None
                else AdaptiveRefinement(
                    **dataclasses.asdict(config.adaptive_refinement)
                )
            ),
            comm=self.comm if self._parallel else None,
            self_magnetic=config.self_magnetic_field,
            callback=callback,
        )
        if self._parallel:
            self._gather_results()
        self._fields = {}
        self._is_finished = True
        return self

    # -- results ----------------------------------------------------------------------------

    @property
    def state(self) -> VlasovState:
        """Return the converged state (after the run)."""
        if self._state is None:
            raise RuntimeError("BeamOptics has not run yet")
        return self._state

    @property
    def potential(self) -> np.ndarray:
        """Return the potential [V] at the nodes, shape ``(nx, ny)``."""
        return self.state.potential

    def electric_field_at(
        self, x: np.ndarray, y: np.ndarray, *z: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """Return ``(E_x, E_y)`` [V/m] at the points ``(x, y)``, ``(E_x, E_y, E_z)`` in 3D.

        ``y`` is ``r`` in cylindrical geometry; a 3D grid takes ``(x, y, z)``.
        """
        return self.state.electric(x, y, *z)  # pyright: ignore[reportCallIssue]

    def vacuum_field_map(self, spacing: float | None = None) -> FieldMap:
        """Return the electrodes' field without the beam as a `plasma_data.FieldMap`.

        For a particle code that computes the space charge itself. The grid, walls,
        electrodes and refinement boxes are solved again without beams, so the model
        need not have run; with MPI the call is collective. ``spacing`` [m] is the
        largest node spacing of the map (default: half the grid's). With the default
        and no refinement the map is the field the tracer integrates, to round-off,
        next to the electrodes too: the nodes inside them hold the solver's own edge
        fields. With refinement boxes give at most half the finest cell; the tracer's
        field jumps at their faces, which the map smooths over one spacing.

        The map has ``e_field_x``, ``e_field_y`` and ``e_field_z`` on ``(x, y, z)``,
        over the grid and, beyond its symmetry planes, the mirrored half. Its attributes
        ``electrodes`` (JSON, name to potential [V]) and ``extent`` (``x``, ``y``, ``z``
        lower and upper [m]) say what it holds.

        Only for 3D grids, without a plasma, periodic walls, adaptive refinement,
        solenoids, an axial field, a field map or uniform fields.
        """
        config = self.config
        mesh = self.mesh
        if not isinstance(mesh, IonOpticsMesh3D):
            raise ValueError(
                "vacuum_field_map needs a 3D grid: the map is Cartesian (x, y, z)"
            )
        if any(mesh.periodic):
            raise ValueError(
                "vacuum_field_map does not take periodic walls: a FieldMap does not wrap"
            )
        refused = {
            "plasma": (config.plasma, "the field with a plasma is not a vacuum field"),
            "adaptive_refinement": (
                config.adaptive_refinement,
                "its boxes follow the beam; give fixed refinement boxes",
            ),
            **{
                name: (
                    getattr(config, name),
                    "the map holds the electrodes' field only; give other fields to the "
                    "code that reads it",
                )
                for name in ("solenoids", "axial_field", "field_map", "uniform_fields")
            },
        }
        for name, (value, reason) in refused.items():
            if value:
                raise ValueError(f"vacuum_field_map does not take {name}: {reason}")
        spacing = 0.5 * mesh.h if spacing is None else float(spacing)
        if not spacing > 0.0:
            raise ValueError(f"spacing must be positive, got {spacing}")

        vacuum = BeamOptics(
            config.replace(
                beams=[],
                compensation=[],
                self_magnetic_field=False,
                diagnostic_planes=[],
                save_trajectories=0,
                iterations=1,
                coarse_particles=1.0,
                tracer_device="cpu",
                tracer_precision=None,
            ),
            comm=self.comm,
        ).run()

        axes, folded, signs = [], [], []
        for axis, plane in enumerate((None, "y_min", "z_min")):
            lower, upper = mesh.origin[axis], mesh.upper[axis]
            intervals = max(1, int(np.ceil((upper - lower) / spacing - 1.0e-9)))
            nodes = np.linspace(lower, upper, intervals + 1)
            if plane in mesh.symmetry_planes:
                nodes = np.concatenate([2.0 * lower - nodes[:0:-1], nodes])
                folded.append(lower + np.abs(nodes - lower))
                signs.append(np.where(nodes < lower, -1.0, 1.0))
            else:
                folded.append(nodes)
                signs.append(np.ones(nodes.size))
            axes.append(nodes)
        shape = tuple(a.size for a in axes)
        points = np.meshgrid(*folded, indexing="ij")
        field = vacuum.electric_field_at(*(p.ravel() for p in points))
        components = {}
        for axis, (name, values) in enumerate(zip("xyz", field, strict=True)):
            sign = signs[axis].reshape([-1 if a == axis else 1 for a in range(3)])
            components[f"e_field_{name}"] = values.reshape(shape) * sign
        field_map = FieldMap.from_arrays(
            dict(zip("xyz", axes, strict=True)),
            components,
            source="beamtracer BeamOptics.vacuum_field_map",
        )
        field_map.dataset.attrs["electrodes"] = json.dumps(
            {electrode.name: electrode.potential for electrode in mesh.electrodes}
        )
        field_map.dataset.attrs["extent"] = np.array(
            [bound for a in axes for bound in (a[0], a[-1])]
        )
        return field_map

    def surface_fields(self) -> dict[str, float]:
        """Return the largest ``|E|`` [V/m] on the surface of every electrode, by name (2D).

        From the solved potential at the free nodes next to each electrode (see
        `beamtracer.solver.surface_field`); for voltage holding, e.g. a limit of
        some kV/mm. With refinement boxes every node takes the finest patch it is in, so
        refining around a sharp tip resolves its field. The field at a sharp corner is singular and grows as the mesh is
        refined: round the edges whose field matters.
        """
        if isinstance(self.mesh, IonOpticsMesh3D):
            raise NotImplementedError("surface_fields is not available in 3D yet")
        return self._surface_fields(self.state.electric)

    def _field(self, name: str, data: np.ndarray) -> Field:
        key = (name, self._state is not None)
        if key not in self._fields:
            grid = self.config.grid
            self._fields[key] = Field.from_array(
                data, grid.lower_bound, grid.upper_bound
            )
        return self._fields[key]

    @property
    def potential_field(self) -> Field:
        """Return the potential [V] as a `patchwork.Field` on the nodes.

        It is zero before the run.
        """
        data = np.zeros(self.mesh.shape) if self._state is None else self.potential
        return self._field("potential", data)

    @property
    def charge_density(self) -> Field:
        """Return the beam's (compensated) charge density [C/m^3].

        A `patchwork.Field` on the nodes, zero before the run.
        """
        data = (
            np.zeros(self.mesh.shape)
            if self._state is None
            else self.state.charge_density
        )
        return self._field("charge_density", data)

    @property
    def trajectories(self) -> list[np.ndarray]:
        """Return the saved trajectories, each ``(n, 2)`` points ``(x, y)`` or ``(x, r)``."""
        return self.state.trace.trajectories

    @property
    def trajectory_species(self) -> np.ndarray:
        """Return the beam index of every saved trajectory."""
        return self.state.trace.trajectory_species

    @property
    def convergence_history(self) -> list[dict[str, float]]:
        """Return, per iteration, the largest potential change [V] and solver counts."""
        return self.state.history

    @property
    def stats(self) -> dict[str, int]:
        """Return the number of trajectories per final status, and the iteration count."""
        status = self.state.trace.status
        stats = {name: int(np.sum(status == k)) for k, name in enumerate(STATUS_NAMES)}
        stats["launched"] = int(status.size)
        stats["iterations"] = len(self.state.history)
        stats["converged"] = int(
            self.state.history[-1]["max_potential_change"] < self.config.tolerance
        )
        return stats

    @property
    def charge_tallies(self):
        """Return what the beam did to its targets with charge changes, else ``None``.

        See `beamtracer.solver.charge_changing.ChargeTallies`.
        """
        return self.state.trace.tallies

    @property
    def final_fractions(self) -> np.ndarray | None:
        """With charge changes, every trajectory's charge-state fractions where it ended."""
        return self.state.trace.fractions

    def _electrode_power(self, electrode: int, wanted: np.ndarray) -> float:
        """The power on an electrode, by its number, of the species ``wanted`` is true for."""
        trace = self.state.trace
        # the 3D tracer records all three
        assert trace.current is not None and trace.species is not None
        assert trace.end_velocity is not None
        hit = (trace.status == ELECTRODE) & (trace.electrode == electrode)
        hit &= wanted[trace.species]
        kind = trace.species[hit]
        velocity = trace.end_velocity[:, hit]
        speed2 = np.sum(velocity**2, axis=0)
        mass = self.species_mass[kind]
        if self.config.relativistic:
            # (gamma - 1) m c^2, without the cancellation at small speeds
            gamma = 1.0 / np.sqrt(1.0 - speed2 / constants.c**2)
            energy = mass * gamma**2 * speed2 / (gamma + 1.0)
        else:
            energy = 0.5 * mass * speed2
        rate = np.abs(trace.current[hit]) / (
            np.abs(self.species_charge[kind]) * constants.e
        )
        return float(np.sum(rate * energy))

    def electrode_power(self, name: str, species: str | None = None) -> float:
        """Return the kinetic power [W] the beam puts on the electrode ``name`` (3D).

        The sum over the trajectories that end on it of their particle rate
        ``|I| / (|q| e)`` times their kinetic energy where they end, the first point
        of their last step inside the electrode. Of one species (by name) or of all.
        With symmetry planes it is the power of the modelled part. Secondary and
        reflected particles are not followed.
        """
        if not isinstance(self.mesh, IonOpticsMesh3D):
            raise ValueError("electrode_power needs a 3D grid")
        electrodes = list(self.config.objects)
        if name not in electrodes:
            raise KeyError(f"no electrode {name!r}; known: {electrodes}")
        wanted = np.ones(len(self.species_names), dtype=bool)
        if species is not None:
            wanted = np.arange(wanted.size) == self.species_names.index(species)
        return self._electrode_power(electrodes.index(name), wanted)

    def electron_powers(self, mirror: Sequence[str] = ()) -> dict[str, float]:
        """Return the power [W] the electrons put on every electrode, by name (3D).

        The `electrode_power` of all beams that are electrons (their charge and mass);
        zero on an electrode they miss, and on all of them in a run without electrons.
        ``mirror`` are the axes (``"y"``, ``"z"``) with a symmetry plane, as in
        `beamtracer.beamline.beamlet_markers_3d`: each doubles the power of the modelled
        part, so the result is that of the whole aperture.
        """
        if not set(mirror) <= {"y", "z"}:
            raise ValueError(f"mirror planes are 'y' and 'z', got {tuple(mirror)}")
        if not isinstance(self.mesh, IonOpticsMesh3D):
            raise ValueError("electron_powers needs a 3D grid")
        electrons = (self.species_charge == -1.0) & np.isclose(
            self.species_mass, constants.m_e, rtol=1e-3, atol=0.0
        )
        return {
            name: 2 ** len(set(mirror)) * self._electrode_power(number, electrons)
            for number, name in enumerate(self.config.objects)
        }

    def state_moments(self, x: float, state: str) -> BeamMoments:
        """Return the moments at the plane ``x`` of the particles in one charge state.

        The trajectories are weighted by their fraction in it. Where none in this state
        crosses the plane, the current is 0 and the other moments are NaN.
        """
        changing = getattr(self.tracer, "charge_changing", None)
        if changing is None:
            raise ValueError("the beam has no charge changes")
        hits = self.plane(x)
        weighted = PlaneHits(hits.position_x)
        if hits.fractions is None:  # nothing reached the plane
            share = np.zeros(hits.current.size)
        else:
            share = hits.fractions[changing.states.index(state)]
        weighted.append(
            hits.point,
            hits.velocity,
            hits.current * share,
            hits.species,
            hits.direction,
        )
        return plane_moments(
            weighted, cylindrical=self.mesh.cylindrical, mass=self.species_mass
        )

    def plane(self, x: float) -> PlaneHits:
        """Return the crossings of the diagnostic plane at ``x``."""
        for hits in self.state.trace.planes:
            if np.isclose(hits.position_x, x):
                return hits
        raise KeyError(f"no diagnostic plane at x = {x}")

    def beam_moments(
        self, x: float, species: str | None = None, axis: str = "y"
    ) -> BeamMoments:
        """Return the current, emittance and Twiss parameters at the plane ``x``.

        Of one beam (by name) or of all; in the ``y``-``y'`` plane, or with ``axis="z"``
        (3D) in ``z``-``z'``.
        """
        index = None if species is None else self.species_names.index(species)
        return plane_moments(
            self.plane(x),
            cylindrical=self.mesh.cylindrical,
            mass=self.species_mass,
            species=index,
            axis=axis,
        )

    def keys(self) -> tuple[str, ...]:
        """Return the names of the solved fields, sorted.

        The products of the steady run: ``charge_density`` and ``potential``.
        """
        return ("charge_density", "potential")

    def _read(self, name: str) -> Any:
        """Return one solved field as an `xarray.DataArray` on the nodes.

        Coordinates ``x``, ``y`` (the radius in cylindrical geometry) and, in 3D,
        ``z`` [m]; the variables carry ``units`` and a ``long_name`` for the plots.
        """
        import xarray as xr

        mesh = self.mesh
        if isinstance(mesh, IonOpticsMesh3D):
            axes = {"x": mesh.x, "y": mesh.y, "z": mesh.z}
            labels = {"x": "x", "y": "y", "z": "z"}
        else:
            axes = {"x": mesh.x, "y": mesh.y}
            labels = {"x": "x", "y": "r" if mesh.cylindrical else "y"}
        fields = {
            "potential": (
                self.potential,
                {"units": "V", "long_name": r"$\phi$"},
            ),
            "charge_density": (
                self.state.charge_density,
                {"units": "C/m^3", "long_name": r"$\rho_b$"},
            ),
        }
        if name not in fields:
            raise KeyError(f"no product {name!r}; available: {list(self.keys())}")
        data, attrs = fields[name]
        dims = tuple(axes)
        coords = {
            dim: (dim, values, {"units": "m", "long_name": f"${labels[dim]}$"})
            for dim, values in axes.items()
        }
        return xr.DataArray(data, dims=dims, coords=coords, name=name, attrs=attrs)

    @property
    def attrs(self) -> dict[str, Any]:
        """Return the shared output format's attributes: frame and provenance."""
        if self._provenance is None:
            parameters = json.dumps(self.config.to_dict(), indent=2)
            self._provenance = provenance("beamtracer", parameters=parameters)
        frame = "cylindrical" if self.mesh.cylindrical else "cartesian"
        return {"frame": frame, **self._provenance}

    def write_files(self, path: Path) -> None:
        """Write the fields, the trajectories and the plane crossings as a pickle."""
        with open(Path(path) / "beam_optics.pkl", "wb") as file:
            pickle.dump(
                {
                    "x": self.mesh.x,
                    "y": self.mesh.y,
                    **(
                        {"z": self.mesh.z}
                        if isinstance(self.mesh, IonOpticsMesh3D)
                        else {}
                    ),
                    "potential": self.potential,
                    "charge_density": self.state.charge_density,
                    "trajectories": self.trajectories,
                    "trajectory_species": self.trajectory_species,
                    "planes": self.state.trace.planes,
                    "species": self.species_names,
                    "stats": self.stats,
                    "convergence_history": self.convergence_history,
                },
                file,
            )

    @property
    def is_finished(self) -> bool:
        """Return whether the beam has been solved."""
        return self._is_finished

    @property
    def time(self) -> float:
        """Return the simulation time (always 0: the beam is steady)."""
        return 0.0

    @property
    def iteration(self) -> int:
        """Return 1 once the beam is solved, else 0."""
        return int(self._is_finished)
