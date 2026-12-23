"""The 3D beam tracer: trajectories through the fields of an `IonOpticsMesh3D`.

The 3D counterpart of `BeamTracer`, built on the ``trace_trajectories_3d`` kernel (compiled
with Pyccel, with a CUDA version; without Pyccel its source runs as Python). Every
trajectory is traced from start to end: Runge--Kutta or Boris steps through the staggered
electric field and a magnetic field on the nodes, the space charge deposited at each step's
Hermite midpoint, the crossings of the diagnostic planes ``x = const`` recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scope_profiler
from cunumpy.xp import to_numpy
from methodcard import method
from mpiparticles import lorentz_factor, proper_velocity
from scipy import constants

from beamtracer._profiling import PROFILE_TAGS
from beamtracer.kernels.trace_trajectories_3d import kernel as trace_trajectories_3d
from beamtracer.solver.device import DEVICES, array_module, gpu_available
from beamtracer.solver.fields3d import StaggeredElectricField3D
from beamtracer.solver.mesh3d import IonOpticsMesh3D
from beamtracer.solver.parallel import (
    add_slabs,
    map_chunks,
    num_threads,
    share_of,
    trace_order,
)
from beamtracer.solver.refinement3d import PatchedElectricField3D
from beamtracer.solver.tracer import (
    _ALIVE,
    _PAUSED,
    ELECTRODE,
    INTEGRATORS,
    BeamParticles,
    PlaneHits,
    TraceResult,
    _beam_speeds,
    _gaussian_samples,
)

#: Sub-cells per cell edge of the 3D electrode lookup (``SUBCELLS**3`` per cell).
SUBCELLS_3D = 4


@method(
    equations={
        "rectangle": r"(y, z) = \mathbf c + \left(\left(i + \tfrac12\right) \frac{a}{n_y} - \frac a2,\ \left(j + \tfrac12\right) \frac{b}{n_z} - \frac b2\right), \qquad n_y \approx \sqrt{N a / b},\ n_z \approx N / n_y",
        "disc": r"r_k = R \sqrt{\frac{k + 1/2}{N}}, \qquad \theta_k = k\, \pi (3 - \sqrt 5)",
        "velocity": r"\mathbf v = (v_0 + \sigma_\parallel g_2,\ \sigma_\perp g_1,\ \sigma_\perp g_3), \qquad v_0 = \sqrt{\frac{2 E e}{m}}, \quad \sigma = \sqrt{\frac{T e}{m}}",
        "relativistic": r"\mathbf u = (u_0 + \sigma_\parallel g_2,\ \sigma_\perp g_1,\ \sigma_\perp g_3), \quad u_0 = c\sqrt{\gamma_0^2 - 1}, \quad \gamma_0 = 1 + \frac{E e}{m c^2}, \qquad \mathbf v = \frac{\mathbf u}{\sqrt{1 + u^2 / c^2}}",
        "current": r"I_k = \frac{J A}{N}",
    },
    assumptions=(
        r"the emitting surface is perpendicular to $x$; every trajectory stands for an equal share of its area",
        r"$g_{1,2,3}$ an unscrambled 3D Sobol sequence through the inverse normal: the same beam on every call",
    ),
)
def beam_on_surface(
    num_particles: int,
    current_density: float,
    charge: float,
    mass: float,
    energy: float,
    parallel_temperature: float,
    transverse_temperature: float,
    centre: Sequence[float],
    size: Sequence[float],
    shape: str = "rectangle",
    *,
    species: int = 0,
    relativistic: bool = False,
) -> tuple[BeamParticles, float]:
    """Seed a beam emitted from a surface perpendicular to ``x``; return it and ``J / v``.

    ``shape`` ``"rectangle"`` of side lengths ``size`` ``(along y, along z)`` [m], the
    trajectories at the centres of a grid of about ``num_particles`` equal cells, or
    ``"disc"`` of radius ``size[0]``, the trajectories on a sunflower pattern of equal
    areas, centred at ``centre`` ``(x, y, z)`` [m]. They move along ``+x`` at ``energy``
    [eV] with Gaussian spreads [eV]; ``current_density`` [A/m^2], ``charge`` [e], ``mass``
    [u]. Every trajectory carries ``J A / N``. With ``relativistic`` the speed and spreads
    are those of the proper velocity (as `beamtracer.solver.beam_with_energy`), and the
    particles get the velocities ``u / gamma``.
    """
    q = charge * constants.e
    m = mass * constants.atomic_mass
    v, dvp, dvt = _beam_speeds(
        energy, parallel_temperature, transverse_temperature, m, relativistic
    )
    cx, cy, cz = (float(c) for c in centre)
    if shape == "rectangle":
        a, b = (float(s) for s in size)
        ny = max(1, round(np.sqrt(num_particles * a / b)))
        nz = max(1, round(num_particles / ny))
        j, k = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
        py = cy - 0.5 * a + (j.ravel() + 0.5) * a / ny
        pz = cz - 0.5 * b + (k.ravel() + 0.5) * b / nz
        area = a * b
    elif shape == "disc":
        radius = float(size[0])
        k = np.arange(num_particles)
        r = radius * np.sqrt((k + 0.5) / num_particles)
        theta = k * np.pi * (3.0 - np.sqrt(5.0))
        py, pz = cy + r * np.cos(theta), cz + r * np.sin(theta)
        area = np.pi * radius**2
    else:
        raise ValueError(f"shape must be 'rectangle' or 'disc', got {shape!r}")
    n = py.size
    g = _gaussian_samples(n, "sobol")
    velocity = np.stack([v + dvp * g[:, 1], dvt * g[:, 0], dvt * g[:, 2]])
    if relativistic:  # the proper velocities u to velocities u / gamma
        velocity = velocity / lorentz_factor(velocity, constants.c)
        v = v / float(np.sqrt(1.0 + (v / constants.c) ** 2))
    particles = BeamParticles(
        position=np.stack([np.full(n, cx), py, pz]),
        velocity=velocity,
        charge=np.full(n, q),
        mass=np.full(n, m),
        current=np.full(n, current_density * area / n),
        species=np.full(n, species, dtype=np.int32),
    )
    return particles, current_density / v


@method(
    equations={
        "motion": r"\frac{d\mathbf x}{dt} = \mathbf v, \qquad \frac{d\mathbf v}{dt} = \frac{q}{m}\left(\mathbf E + \mathbf v \times \mathbf B\right)",
        "relativistic": r"\frac{d\mathbf x}{dt} = \frac{\mathbf u}{\gamma}, \qquad \frac{d\mathbf u}{dt} = \frac{q}{m}\left(\mathbf E + \frac{\mathbf u}{\gamma} \times \mathbf B\right), \qquad \gamma = \sqrt{1 + \frac{u^2}{c^2}}",
        "step": r"\Delta t = f \min\left(\frac{h}{|\mathbf v|}, \sqrt{\frac{2h}{|\mathbf a|}}\right)",
        "boris": r"\mathbf v^{\pm} = \mathbf v \pm \tfrac{q}{m} \mathbf E \tfrac{\tau}{2}, \quad \mathbf t = \tfrac{q}{m} \mathbf B \tfrac{\tau}{2}, \quad \mathbf v' = \mathbf v^- + \mathbf v^- \times \mathbf t, \quad \mathbf v^+ = \mathbf v^- + \frac{2\, \mathbf v' \times \mathbf t}{1 + t^2}, \qquad \tau = \Delta t / 2",
        "midpoint": r"\mathbf x_{1/2} = \tfrac12 (\mathbf x + \mathbf x') + \frac{\Delta t}{8} (\mathbf v - \mathbf v'), \qquad \Delta Q = \operatorname{sign}(q)\, I\, \Delta t",
        "density": r"\rho_{ijk} = \frac{Q_{ijk}}{h^3} \times 2 \text{ per face the node lies on (half cells)}",
        "mirror": r"\tilde y = y_0 + |y - y_0|: \quad E_y \to s E_y, \ (B_x, B_z) \to s (B_x, B_z), \qquad s = \operatorname{sign}(y - y_0) \text{ (and alike for } z)",
    },
    assumptions=(
        r"classical, or relativistic with `relativistic` (the state is the proper velocity $\mathbf u = \gamma \mathbf v$; in the step estimate, the midpoint and the plane crossings $\mathbf v = \mathbf u / \gamma$); $\mathbf E$ the staggered field interpolated trilinearly, $\mathbf B$ given on the nodes, interpolated trilinearly",
        r"Boris: two half steps of $\tau = \Delta t/2$, each a kick, a rotation and a kick (mpiparticles' Boris block, relativistic with $\mathbf t / \gamma^-$), around the drift $\mathbf x' = \mathbf x + \Delta t\, \mathbf u_{1/2} / \gamma_{1/2}$ (one field evaluation a step)",
        r"a trajectory ends transmitted ($x \ge x_\mathrm{max}$), backward, on the wall, on an electrode (looked up in sub-cells of $h/4$ sampled at their corners and centre, the electrode's own test where a surface cuts one) or after `max_steps`",
        r"a symmetry plane mirrors the field and the deposit; trajectories crossing it continue",
    ),
)
class BeamTracer3D:
    """Trace beam particles through the fields of a 3D mesh.

    ``electric`` is a `StaggeredElectricField3D`, or a `PatchedElectricField3D` with
    refined boxes (set by the Vlasov iteration: the charge density is then over the
    composite nodes, divided by their control volumes),
    ``magnetic`` an optional ``(3, nx, ny, nz)`` array of ``B`` [T] on the mesh's nodes.
    ``planes`` are the diagnostic planes ``x = const`` [m]; ``save_trajectories`` keeps every
    n-th trajectory (0: none); ``integrator`` is ``"rk4"`` or ``"boris"``. With
    ``relativistic`` the tracer advances the proper velocities ``u = gamma v`` (made from the
    particles' velocities; the plane crossings record ``u / gamma``) by the relativistic
    equations of motion, ``speed_of_light`` [m/s] being ``c``.
    """

    def __init__(
        self,
        mesh: IonOpticsMesh3D,
        electric: StaggeredElectricField3D | PatchedElectricField3D | None = None,
        magnetic: np.ndarray | None = None,
        *,
        step_fraction: float = 0.5,
        max_steps: int = 100_000,
        planes: Sequence[float] = (),
        save_trajectories: int = 0,
        integrator: str = "rk4",
        relativistic: bool = False,
        speed_of_light: float = constants.c,
        device: str = "cpu",
    ) -> None:
        """Set up the tracer.

        ``device`` is ``"cpu"`` (the Pyccel kernel on the host, in OpenMP threads) or
        ``"gpu"`` (its CUDA version on a GPU through CuPy, one thread per trajectory;
        the arrays stay on the device for a whole Vlasov iteration).
        """
        if not 0.0 < step_fraction <= 1.0:
            raise ValueError(f"step_fraction must be in (0, 1], got {step_fraction}")
        if integrator not in INTEGRATORS:
            raise ValueError(
                f"integrator must be one of {INTEGRATORS}, got {integrator!r}"
            )
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        if magnetic is not None and np.shape(magnetic) != (3, *mesh.shape):
            raise ValueError(
                f"magnetic must be (3, *mesh.shape) = {(3, *mesh.shape)}, "
                f"got {np.shape(magnetic)}"
            )
        self.mesh = mesh
        self.electric = electric
        self.magnetic = None if magnetic is None else np.ascontiguousarray(magnetic)
        #: The device of the compiled tracer: the host CPU or a CUDA GPU.
        self.device = device
        self.step_fraction = float(step_fraction)
        self.max_steps = int(max_steps)
        self.planes = tuple(float(p) for p in planes)
        self.save_trajectories = int(save_trajectories)
        self.integrator = integrator
        #: Whether the motion is relativistic, and the speed of light [m/s].
        self.relativistic = bool(relativistic)
        self.speed_of_light = float(speed_of_light)
        #: The beam's own magnetic field ``(3, nx, ny, nz)`` [T] on the nodes, added to
        #: ``magnetic`` (set by the Vlasov iteration, `beamtracer.solver.self_field`).
        self.self_magnetic: np.ndarray | None = None
        #: Whether a trace also deposits the current density (`TraceResult.current_density`).
        self.deposit_current = False
        #: An imposed electric field added to the solved one: a function of a mesh (the
        #: base mesh or a refined box's) giving ``(E_x, E_y, E_z)`` on its edges, shaped as
        #: `StaggeredElectricField3D`'s (set from `beamtracer.config.UniformField`).
        self.imposed_electric: Callable[[Any], tuple[np.ndarray, ...]] | None = None
        self._lookup: tuple[np.ndarray, np.ndarray] | None = None
        #: Buffer sizes: crossings per plane and trajectory, points per kept trajectory;
        #: grown when a trace needs more.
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
        touch = (mesh.solid >= 0) | mesh.near_solid
        cells = np.zeros(tuple(n - 1 for n in mesh.shape), dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    cells |= touch[
                        di : di + cells.shape[0],
                        dj : dj + cells.shape[1],
                        dk : dk + cells.shape[2],
                    ]
        # cells with an electrode node or a node next to one: the electrodes are tested there
        self._electrode_cells = cells

    # -- geometry ---------------------------------------------------------------------------

    def _mesh_points(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The mesh coordinates of Cartesian points: mirrored or wrapped to the domain."""
        mesh = self.mesh
        px, py, pz = (np.asarray(x[a], dtype=float) for a in range(3))
        if "y_min" in mesh.symmetry_planes:
            py = mesh.origin[1] + np.abs(py - mesh.origin[1])
        if "z_min" in mesh.symmetry_planes:
            pz = mesh.origin[2] + np.abs(pz - mesh.origin[2])
        if mesh.periodic[1]:
            py = mesh.origin[1] + np.mod(
                py - mesh.origin[1], mesh.upper[1] - mesh.origin[1]
            )
        if mesh.periodic[2]:
            pz = mesh.origin[2] + np.mod(
                pz - mesh.origin[2], mesh.upper[2] - mesh.origin[2]
            )
        return px, py, pz

    def _subcells(self, ci: np.ndarray, cj: np.ndarray, ck: np.ndarray) -> np.ndarray:
        """The electrode of every sub-cell of cells ``(ci, cj, ck)``: ``(len(ci), S, S, S)``.

        The electrode containing the sub-cell's corners and centre, -1 for none, or -2
        when they disagree (a surface cuts it).
        """
        mesh, n = self.mesh, SUBCELLS_3D

        def sample(fraction: np.ndarray) -> np.ndarray:
            m = fraction.size
            px = mesh.origin[0] + mesh.h * (
                ci[:, None, None, None] + fraction[None, :, None, None]
            )
            py = mesh.origin[1] + mesh.h * (
                cj[:, None, None, None] + fraction[None, None, :, None]
            )
            pz = mesh.origin[2] + mesh.h * (
                ck[:, None, None, None] + fraction[None, None, None, :]
            )
            px, py, pz = np.broadcast_arrays(px, py, pz)
            return mesh.inside_solid(px.ravel(), py.ravel(), pz.ravel()).reshape(
                (ci.size, m, m, m)
            )  # fmt: skip

        corner = sample(np.arange(n + 1) / n)
        centre = sample((np.arange(n) + 0.5) / n)
        same = np.ones(centre.shape, dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    same &= corner[:, di : di + n, dj : dj + n, dk : dk + n] == centre
        return np.where(same, centre, -2).astype(np.int64)

    def _electrode_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """The electrode at every sub-cell of the cells that touch an electrode.

        ``cells`` numbers the touching cells (-1 for the others); ``subcells`` holds, for
        each, its ``SUBCELLS_3D**3`` sub-cells. Built once; with `allgather` every rank
        samples an equal share of the cells and the shares are gathered.
        """
        if self._lookup is None:
            cells = np.full(self._electrode_cells.shape, -1, dtype=np.int64)
            ci, cj, ck = np.nonzero(self._electrode_cells)
            if not self.mesh.electrodes or not ci.size:
                self._lookup = (cells, np.full(1, -1, dtype=np.int64))
                return self._lookup
            cells[ci, cj, ck] = np.arange(ci.size, dtype=np.int64)
            threads = self.threads if self.threads is not None else num_threads()

            def sample(*index: np.ndarray) -> np.ndarray:
                return map_chunks(self._subcells, index, threads)

            rank, size = self.ranks
            if size > 1 and self.allgather is not None:
                share = share_of(ci.size, rank, size)
                parts = self.allgather(sample(ci[share], cj[share], ck[share]))
                subcells = np.concatenate(parts, axis=0)
            else:
                subcells = sample(ci, cj, ck)
            self._lookup = (cells, subcells.ravel())
        return self._lookup

    def _patch_arrays(self) -> tuple:
        """The patches of the field for the kernel, finest first.

        Their edge fields flattened one after the other, ``patch_int`` ``(P, 8)`` their node
        counts, the offsets of their three edge fields, their node count and the offset of
        their nodes in the charge, ``patch_real`` ``(P, 10)`` their origin, spacing and node
        extent (the box's, not the field mesh's margin).
        """
        field = self.electric
        if isinstance(field, PatchedElectricField3D):
            fields = field.fields[::-1]
            meshes = field.meshes[::-1]
            boxes = [patch.bounds for patch in field.patches][::-1]
        else:
            assert isinstance(field, StaggeredElectricField3D)
            fields, meshes = [field], [self.mesh]
            boxes = [(*self.mesh.origin, *self.mesh.upper)]
        patch_int = np.zeros((len(fields), 8), dtype=np.int64)
        patch_real = np.zeros((len(fields), 10))
        offsets = [0, 0, 0, 0]
        for k, (f, m, box) in enumerate(zip(fields, meshes, boxes, strict=True)):
            patch_int[k] = (*m.shape, *offsets[:3], int(np.prod(m.shape)), offsets[3])
            offsets = [
                offsets[0] + f.fx.size, offsets[1] + f.fy.size, offsets[2] + f.fz.size,
                offsets[3] + int(np.prod(m.shape)),
            ]  # fmt: skip
            patch_real[k] = (*m.origin, m.h, *box)
        edges = [(f.fx, f.fy, f.fz) for f in fields]
        if self.imposed_electric is not None:
            edges = [
                tuple(e + i for e, i in zip(own, self.imposed_electric(m), strict=True))
                for own, m in zip(edges, meshes, strict=True)
            ]
        flat = [
            np.concatenate([np.ascontiguousarray(e[k]).ravel() for e in edges])
            for k in range(3)
        ]
        return meshes, flat, patch_int, patch_real

    def _finalize(self, charge: np.ndarray) -> np.ndarray:
        """Divide the node charges by the node volumes: ``h^3``, halved on bounded faces.

        On a periodic axis the array's last node repeats the first: its deposited
        charge is added into the first node, which is then copied to the last, so the
        returned density is periodic and the unique nodes carry the whole charge.
        """
        density = charge / self.mesh.h**3
        for axis in range(3):
            index: list[Any] = [slice(None)] * 3
            if self.mesh.periodic[axis]:
                first: list[Any] = [slice(None)] * 3
                last: list[Any] = [slice(None)] * 3
                first[axis] = 0
                last[axis] = -1
                density[tuple(first)] = density[tuple(first)] + density[tuple(last)]
                density[tuple(last)] = density[tuple(first)]
                continue
            for end in (0, -1):
                index[axis] = end
                density[tuple(index)] *= 2.0
        return density

    # -- tracing ----------------------------------------------------------------------------

    @scope_profiler.profile("beamtracer.trace", tags=PROFILE_TAGS)
    def trace(self, particles: BeamParticles) -> TraceResult:
        """Trace ``particles`` until they leave the mesh or hit an electrode.

        With ``device="gpu"`` the arrays live on the device for the whole trace and only
        the results are copied back. Those stopped in a sub-cell cut by an electrode
        surface are tested with the electrodes' own test, and the ones outside resume. A
        trace that records more crossings of a plane, or more points of a kept
        trajectory, than its buffers hold is repeated with larger ones.
        """
        field = self.electric
        if field is None:
            raise RuntimeError("the tracer has no electric field yet")
        if self.device == "gpu":
            if self.reduce is not None or self.allgather is not None:
                raise ValueError("the GPU tracer does not take MPI ranks")
            if not gpu_available() or not trace_trajectories_3d.has_cuda:
                raise ValueError(
                    "the GPU tracer does not apply: the gpu kernel is not available"
                )
        mesh = self.mesh
        n = len(particles)
        xp = array_module(self.device)
        host = to_numpy
        on_gpu = self.device == "gpu"
        x_host = np.array(particles.position, dtype=float, order="C")
        v_host = np.array(particles.velocity, dtype=float, order="C")
        inv_c2 = 0.0
        if self.relativistic:  # the kernel advances the proper velocities
            v_host = np.ascontiguousarray(proper_velocity(v_host, self.speed_of_light))
            inv_c2 = 1.0 / self.speed_of_light**2
        qm_host = np.ascontiguousarray(particles.charge / particles.mass, dtype=float)
        current = particles.current.astype(float)
        dq_host = np.ascontiguousarray(np.sign(particles.charge) * np.abs(current))
        species = particles.species
        status_host = np.full(n, _ALIVE, dtype=np.int64)
        electrode_host = np.full(n, -1, dtype=np.int64)
        if mesh.electrodes and n:
            hit = mesh.inside_solid(*self._mesh_points(x_host))
            dead = hit >= 0
            status_host[dead] = ELECTRODE
            electrode_host[dead] = hit[dead]
        start_host = np.flatnonzero(status_host == _ALIVE).astype(np.int64)
        save = self.save_trajectories
        saved_ids = np.arange(0, n, save) if save else np.zeros(0, int)
        path_slot_host = np.full(n, -1, dtype=np.int64)
        path_slot_host[saved_ids] = np.arange(saved_ids.size)
        first = np.stack(self._mesh_points(x_host[:, saved_ids]))
        cells, subcells = self._electrode_lookup()
        meshes, (fxs, fys, fzs), patch_int, patch_real = self._patch_arrays()
        magnetic = self.magnetic
        if self.self_magnetic is not None:
            magnetic = (
                self.self_magnetic
                if magnetic is None
                else magnetic + self.self_magnetic
            )
            magnetic = np.ascontiguousarray(magnetic, dtype=float)
        has_b = int(magnetic is not None)
        if magnetic is None:
            magnetic = np.zeros((3, 2, 2, 2))
        has_j = int(self.deposit_current)
        planes = np.array(self.planes or (np.nan,), dtype=float)
        # the CUDA kernel takes one thread per trajectory, the Pyccel one per host thread
        threads = self.threads if self.threads is not None else num_threads()
        threads = 1 if on_gpu else max(1, min(threads, start_host.size))
        last_steps = self.last_steps
        if last_steps is not None and last_steps.size != n:
            last_steps = None  # another beam
        start_host = trace_order(
            start_host, np.zeros(n, dtype=np.int64), last_steps, threads
        )
        mirror_y = int("y_min" in mesh.symmetry_planes)
        mirror_z = int("z_min" in mesh.symmetry_planes)
        periodic_y = int(mesh.periodic[1])
        periodic_z = int(mesh.periodic[2])
        nodes = int(patch_int[:, 6].sum())
        initial = (
            x_host.copy(),
            v_host.copy(),
            status_host.copy(),
            electrode_host.copy(),
        )

        def device(array: Any) -> Any:
            """``array`` as the device's contiguous array (no copy on the host)."""
            return xp.ascontiguousarray(xp.asarray(array))

        x, v, qm, dq = (device(a) for a in (x_host, v_host, qm_host, dq_host))
        status, electrode = device(status_host), device(electrode_host)
        start, path_slot = device(start_host), device(path_slot_host)
        fxs, fys, fzs = device(fxs), device(fys), device(fzs)
        patch_int_dev, patch_real_dev = device(patch_int), device(patch_real)
        cells, subcells = device(cells), device(subcells)
        planes_dev = device(planes)
        magnetic_dev = device(magnetic)
        steps = xp.zeros(n, dtype=xp.int64)
        while True:
            capacity, path_capacity = self._capacity
            charge = xp.zeros((threads, nodes))
            current_nodes = xp.zeros(
                (threads, 3 * int(np.prod(mesh.shape))) if has_j else (1, 1)
            )
            hits = xp.zeros((n, planes.size, capacity, 8))
            counts = xp.zeros((n, planes.size), dtype=xp.int64)
            paths = xp.zeros((max(saved_ids.size, 1), path_capacity, 3))
            path_count = xp.ones(max(saved_ids.size, 1), dtype=xp.int64)
            paths[: saved_ids.size, 0] = device(first.T)  # the start
            active = start
            while active.size:
                trace_trajectories_3d(
                    active, x, v, qm, dq, steps, status, electrode,
                    fxs, fys, fzs, patch_int_dev, patch_real_dev, magnetic_dev, has_b,
                    *map(float, mesh.origin), mesh.h, *map(float, mesh.upper),
                    mirror_y, mirror_z, INTEGRATORS.index(self.integrator),
                    self.step_fraction, self.max_steps,
                    cells, subcells, SUBCELLS_3D, planes_dev, hits, counts,
                    path_slot, paths, path_count, threads, charge,
                    has_j, current_nodes, inv_c2, periodic_y, periodic_z,
                )  # fmt: skip
                active_host = host(active)
                stat = host(status)
                paused = active_host[stat[active_host] == _PAUSED]
                if not paused.size:
                    break
                hit = mesh.inside_solid(*self._mesh_points(host(x[:, device(paused)])))
                inside = hit >= 0
                stat[paused[inside]] = ELECTRODE
                el = host(electrode)
                el[paused[inside]] = hit[inside]
                active_host = paused[~inside]
                stat[active_host] = _ALIVE
                active_host = trace_order(active_host, host(steps), last_steps, threads)
                status, electrode = device(stat), device(el)
                active = device(active_host)
            most = int(host(counts).max()) if counts.size else 0
            longest = int(host(path_count).max())
            if most <= capacity and longest <= path_capacity:
                break
            self._capacity = (max(capacity, most), max(path_capacity, longest))
            x, v, status, electrode = (device(a) for a in initial)
            steps = xp.zeros(n, dtype=xp.int64)
        charge = host(add_slabs(charge))
        steps_host = host(steps)
        self.last_steps = steps_host
        # back from the flat slabs (finest first) to the patches (coarse first)
        per_patch = [
            charge[offset : offset + int(np.prod(m.shape))].reshape(m.shape)
            for m, offset in zip(meshes, patch_int[:, 7], strict=True)
        ][::-1]
        layout = field.layout if isinstance(field, PatchedElectricField3D) else None
        if layout is None:
            node_charge: Any = per_patch[0]
        else:  # the boxes' charges without their fields' margins, on the composite nodes
            node_charge = layout.deposit_total(
                [c[p.inner] for c, p in zip(per_patch, layout.patches, strict=True)]
            )
        current_density = None
        if has_j:
            current_density = host(add_slabs(current_nodes)).reshape(3, *mesh.shape)
        if self.reduce is not None:
            node_charge = self.reduce(node_charge)
            if current_density is not None:
                current_density = self.reduce(current_density)
        if current_density is not None:
            current_density = np.stack([self._finalize(c) for c in current_density])
        hit_planes = []
        counts_host = host(counts)
        slots = np.arange(capacity)
        for p, position in enumerate(self.planes):
            k, c = np.nonzero(slots[None, :] < counts_host[:, p, None])
            record = (
                hits[k, p, c] if not on_gpu else host(hits[device(k), p, device(c)])
            )
            order = np.lexsort((k, record[:, 7]))  # in the order of the steps
            k, record = k[order], record[order]
            plane = PlaneHits(position)
            plane.append(
                record[:, 0:3].T.copy(),
                record[:, 3:6].T.copy(),
                current[k],
                species[k],
                record[:, 6].astype(np.int8),
            )
            hit_planes.append(plane)
        paths_host = host(paths) if saved_ids.size else paths
        path_count_host = host(path_count)
        return TraceResult(
            charge_density=(
                self._finalize(node_charge)
                if layout is None
                else node_charge / layout.volumes
            ),
            status=host(status).astype(np.int8),
            electrode=host(electrode).astype(np.int32),
            planes=hit_planes,
            trajectories=[
                paths_host[i, : path_count_host[i]].copy()
                for i in range(saved_ids.size)
            ],
            trajectory_species=species[saved_ids],
            steps=int(steps_host.max()) if n else 0,
            current=np.asarray(particles.current, dtype=float).copy(),
            species=np.asarray(particles.species, dtype=np.int32).copy(),
            current_density=current_density,
        )
