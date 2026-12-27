# CODEMAP: beamtracer

beamtracer computes steady ion beams in a self-consistent field: extraction of positive or
negative ions from a plasma, acceleration through electrodes, transport through solenoids
and field maps, and charge changes of a fast beam in a gas or plasma. It works on 2D planar
`(x, y)` or cylindrical `(x, r)` grids, and on 3D `(x, y, z)` grids with fewer features.
It builds on patchwork (the field solve and the `Field` outputs), cunumpy (the kernels),
mpiparticles (the Boris step), maybempi, plasmacoll (cross sections, decays, units),
simgeometry (electrode shapes), plasma-data (field maps), methodcard and scope-profiler. fluidplasma
is optional, for `beamtracer.neutralizer`. picnic uses beamtracer through its `beamtracer`
extra, in tests and examples that compare its PIC results with `BeamOptics`.

## Layout

```
src/beamtracer/
  __init__.py          public API: BeamOptics, BeamOpticsConfig and the config sections
  model.py             BeamOptics: builds mesh, fields and tracer from the config, runs, results
                       (and `vacuum_field_map`, the 3D electrodes' field without the beam)
  config.py            BeamOpticsConfig and its sections (beams, plasma, solenoids, ...)
  sections.py          grid, field walls, electrodes (shared config-file form with picnic)
  beamline.py          after the accelerator: Markers, ApertureGrid, Duct, FieldRegion, Calorimeter
  particles.py         single particles drawn from Markers, and Markers from particles crossing a plane
  apertures.py         the whole grid: SourceMap (the state of every aperture), BeamletLibrary
  steering.py          steering_response, SteeringResponse: a beamlet's centroid kick per perturbation
  magnets.py           the grids' magnets: field map, its integrals along the beamlets, the rows' kicks
  neighbours.py        neighbour_kernel, NeighbourKernel, aperture_plate: the push of neighbouring beamlets
  assembly.py          whole_grid, GridBeam: the beam of a whole grid from the models of one aperture
  spectroscopy.py      Doppler spectra of the beam's light: LineOfSight, beam_spectra, line_spectrum
  neutralizer.py       NeutralizerChannel: BeamOptics coupled to globalplasma's neutralizer global model
  electrospray.py      emitter tips: exact hyperboloid field, apex emission, emitter diagnostics
  _profiling.py        the scope-profiler tag "beamtracer"
  solver/
    mesh.py, mesh3d.py           node grid, node types (solid, Dirichlet, near solid, free)
    poisson.py                   IonOpticsPoisson: Poisson + Boltzmann species, Newton, patchwork
    fields.py, fields3d.py       staggered E, axisymmetric B of solenoids, surface fields
    refinement.py, refinement3d.py   refined boxes: patches, composite layout, patched E
    adaptive.py                  places refined boxes where the field changes fastest
    device.py                    the device of a compiled trace: the host (Pyccel) or a GPU (CuPy)
    parallel.py                  the shares of OpenMP threads and MPI ranks, thread counts
    tracer.py                    BeamTracer (2D): beams, NumPy and compiled tracing, deposit
    tracer3d.py                  BeamTracer3D: 3D tracing (kernel only)
    vlasov.py                    vlasov_iterate: solve, trace, deposit, mix, repeat
    charge_changing.py           ChargeChanging ("fractions" or "analog"), AxialProfile
    fragmentation.py             ions decaying in flight into an ion and a neutral
    self_field.py                the beam's own magnetic field (Ampere's law)
    diagnostics.py               BeamMoments at a plane: current, emittance, Twiss, mismatch
  kernels/
    catalog.py                   KERNELS, the list of kernels
    staggered_field_2d/          E at points (Pyccel, NumPy, CUDA)
    deposit_trajectories_2d/     space-charge deposit (Pyccel, NumPy, CUDA)
    trace_trajectories_2d/       whole 2D trace in one call (Pyccel, CUDA)
    trace_trajectories_3d/       whole 3D trace in one call (Pyccel, CUDA)
    sum_slabs/                   the threads' charge grids added up (Pyccel, NumPy, CUDA)
  optimization/
    design.py                    Parameter, Design, Evaluation, Problem
    search.py                    optimize (differential evolution), scan, recheck, Result
    pool.py                      WorkerPool: crash-, hang- and orphan-safe worker processes
    record.py                    Record (JSON lines, resumable), load_record
    einzel.py, beamlet.py, emitter.py   three design problems
  examples/                      python -m beamtracer.examples.<name> (three full examples)
  tests/unit/                    pytest suite (flat, one file per topic)
examples/              example scripts rendered as docs pages (docs/tools/examples.py)
tutorials/             Jupyter notebooks of the docs; tutorials/data holds search records
benchmarks/            IBSimu comparisons: cases/, run.py, common.py, common3d.py
docs/                  Astro/Starlight site; docs/tools (compile kernels, example pages)
scripts/check_pypi_dependencies.py   CI check that main uses PyPI dependencies only
```

## Main objects

| Object | File | What it does |
|---|---|---|
| `BeamOpticsConfig` | `config.py` | Dataclass of a run: `grid`, `objects`, `bcs_field`, `beams`, `plasma`, `solenoids`, `field_map`, `charge_changing`, `fragmentation`, `emission`, solver settings (`iterations`, `tolerance`, `integrator`, `mixing`, `field_backend`, `refinement`, ...). `to_dict`/`from_dict`, `replace`. |
| `GridParams`, `FieldBCs`, `FieldBoundaryCondition`, `ObjectParams`, `ShapeParams` | `sections.py` | Grid (2D/3D, cartesian/cylindrical, graded x via `x_spacing`), face conditions (Dirichlet/Neumann, expressions via `SymbolicSpaceFunction` or tabulated `FaceProfile`), electrodes as simgeometry shapes at a potential. |
| `BeamSpecies`, `BeamSpecies3D`, `ParticleBeam` | `config.py` | A beam emitted from a line (2D), from a surface (3D), or given trajectory by trajectory. |
| `ExtractionPlasma`, `NegativeExtractionPlasma` | `config.py` | Boltzmann electrons (positive-ion extraction) or Boltzmann positive ions (negative-ion extraction). |
| `BeamOptics` | `model.py` | The model. `__init__` builds the mesh, imposed fields and tracer; `run()` calls `vlasov_iterate`; results: `potential`, `state`, `beam_moments(x)`, `state_moments(x, state)`, `plane(x)`, `surface_fields`, `electric_field_at`, `vacuum_field_map`, `trajectories`, `dataset()`, `write_files()`, `charge_tallies`. |
| `IonOpticsMesh`, `IonOpticsMesh3D` | `solver/mesh.py`, `mesh3d.py` | Node grid of spacing `h`, electrode classification, wall distances (16 bisection steps, units of `h/65535`, fractions at least `1e-3`), graded x mapping (`logical_x`, `index_x`). |
| `IonOpticsPoisson` | `solver/poisson.py` | `solve(rho, plasma=..., initial=..., fixed_region=...)`; Newton for the Boltzmann term; backends `lu`, `petsc`, `amg`, `multigrid`, `auto` through patchwork's `NodalPoisson`. |
| `StaggeredElectricField`, `PatchedElectricField(3D)` | `solver/fields.py`, `refinement*.py` | E on edges between nodes, interpolated at points; the patched one picks the finest patch. |
| `AxisymmetricMagneticField`, `solenoid_on_axis` | `solver/fields.py` | B off the axis from an on-axis profile, to `field_order`. |
| `BeamTracer` | `solver/tracer.py` | 2D tracing in 3D Cartesian coordinates. `trace(particles)` -> `TraceResult`; chooses `_trace_compiled` or `_trace_numpy` (`_use_compiled`). |
| `BeamTracer3D`, `beam_on_surface` | `solver/tracer3d.py` | 3D tracing through the `trace_trajectories_3d` kernel. |
| `BeamParticles`, `TraceResult`, `PlaneHits` | `solver/tracer.py` | Start states `(3, N)`; result of a trace (charge density, statuses, plane crossings, saved trajectories, tallies). |
| `vlasov_iterate`, `VlasovState`, `AndersonMixer` | `solver/vlasov.py` | The self-consistent loop and its last state. |
| `ChargeChanging`, `ChargeTallies`, `AxialProfile`, `conductance_profile` | `solver/charge_changing.py` | Charge-state changes along trajectories from `plasmacoll.ChargeStateTransitions`; gas profiles along x. |
| `Fragmentation`, `NeutralFragments`, `fly` | `solver/fragmentation.py` | Decay in flight with stratified (noise-free) sampling; neutrals flown straight after the trace. |
| `UniformField` | `config.py` | A uniform E and/or B in a box of a 3D grid, weighted by each cell's share of the box; E added to the staggered edges of every patch (`BeamTracer3D.imposed_electric`, `BeamOptics._imposed_edges`), B to the magnetic nodes. |
| `steering_response`, `SteeringResponse`, `plane_centroid` | `steering.py` | The derivatives of a beamlet's exit centroid by named perturbations, by central differences of `BeamOptics` runs. |
| `neighbour_kernel`, `NeighbourKernel`, `aperture_plate`, `aperture_beamlets` | `neighbours.py` | The kick of a beamlet per ampere of a neighbour (and per closed aperture) from the runs of a small array; summed over a grid. |
| `whole_grid`, `GridBeam` | `assembly.py` | Every aperture's beamlet from the library and its kicks (neighbours, plate, perturbations) as its aim; per-aperture dataset; the offsets that cancel the kicks. |
| `SourceMap` | `apertures.py` | The state of every aperture of an `ApertureGrid` from fields over the grid (cell averages), and its current. |
| `BeamletLibrary`, `beamlet_moments` | `apertures.py` | Beamlets traced on a tensor grid of states, interpolated: moments multilinearly, the nearest point's markers mapped onto them; the electrons' power on each electrode (`electrode_power`, from `BeamOptics.electron_powers`); `to_dataset`/`from_dataset`. |
| `BeamMoments`, `plane_moments`, `mismatch` | `solver/diagnostics.py` | Current-weighted moments at a plane. |
| `NeutralizerChannel`, `TracedNeutralizer` | `neutralizer.py` | Fixed-point iteration between a traced channel (a uniform sheet, or `incoming` markers of the beamline) and globalplasma's `Neutralizer` (`solve()`). |
| `NeutralizerBank`, `TracedBank` | `neutralizer.py` | Several channels side by side for the markers of a grid (`solve(markers)`, `to_dataset()`). |
| `Markers`, `ApertureGrid`, `Duct`, `FieldRegion`, `Calorimeter`, `beamline_summary` | `beamline.py` | 3D markers after the accelerator; straight-line duct with reionization; Boris push in static fields (residual-ion dump, stray field); calorimeter power maps and fits. |
| `draw_particles`, `TimedParticles` | `particles.py` | Single particles at times from the steady streams of `Markers` (Poisson), straight-line crossing of a plane, and back (`to_markers`). |
| `HyperboloidField`, `tip_facing_plane`, `emitter_and_extractor`, `ApexEmissionParams`, `FieldEvaporation`, `emitter_performance`, `secondary_electrons` | `electrospray.py` | Electrospray emitters: geometry, emission, diagnostics. |
| `Design`, `Problem`, `Evaluation`, `optimize`, `scan`, `recheck`, `Record` | `optimization/` | Model-agnostic design search; `EinzelLens`, `NegativeIonBeamlet`, `Emitter` are the problems. |

## How it fits together

1. **Configuration.** `BeamOpticsConfig.__post_init__` (`config.py`) converts every unit
   (`plasma_params.units.convert_units`), reads the sections (`sections.py`) and checks that
   the beams, objects and settings fit the grid's dimension (`_check_dimension`).
2. **Setup.** `BeamOptics.__init__` (`model.py`) turns the objects into `Electrode`s
   (`_electrode`, using `ObjectParams.build()` -> simgeometry), builds the face conditions
   (`_faces`), the `IonOpticsMesh` (or `IonOpticsMesh3D`), the solenoid/axial B
   (`_magnetic_field`), the field map (`_field_map`, `plasma_data.FieldMap`), and the
   `BeamTracer` (or `BeamTracer3D`) with the charge changes (`ChargeChangingParams.build`)
   and the fragmentation (`FragmentationParams.build`). Product species of fragmentation and
   emitted species are added after the configured beams.
3. **Run.** `BeamOptics.run` makes the plasma model (`PlasmaModel` or
   `NegativeIonPlasmaModel`, `solver/vlasov.py`), the compensation regions, and calls
   `vlasov_iterate` with `self._particles` as the beam factory.
4. **Vlasov iteration** (`solver/vlasov.py: vlasov_iterate`), per iteration:
   - optionally re-place refined boxes (`solver/adaptive.py: adapted_boxes`, `sample`);
   - solve the field with `IonOpticsPoisson.solve` (`solver/poisson.py`). Iteration 0
     fixes the potential of the initial plasma region (`x < initial_plasma_x`) to the
     plasma potential; later iterations use a Boltzmann species whose density is the
     plasma's or the beams' `sum J / v` at their start;
   - `layout.field(potential)` gives the `StaggeredElectricField` (or patched field), which
     is set as `tracer.electric`;
   - `make_particles()` (`BeamOptics._particles`) samples the beams again
     (`beam_with_energy`, `beam_on_surface`, Sobol samples), thinned with `coarse_particles`;
   - `tracer.trace(particles)` traces every trajectory to its end and deposits the charge;
   - the deposit is reduced by `compensate`, mixed (linear `relaxation` or `AndersonMixer`),
     and the loop stops when the largest potential change is below `tolerance`.
5. **Results.** `VlasovState` holds the potential, the charge density, the field, the last
   `TraceResult` and the history. `BeamOptics.beam_moments` calls
   `solver/diagnostics.py: plane_moments` on the `PlaneHits` of a diagnostic plane.

**Tracer paths (2D).** `BeamTracer.trace` runs `_trace_compiled` (the Pyccel
`trace_trajectories_2d` kernel, every trajectory from start to end, OpenMP threads) only when
the field is the solved E alone: no magnetic field, imposed E, charge changes,
fragmentation or current deposit (`_use_compiled` lists the reasons). Otherwise it runs
`_trace_numpy`, a vectorised loop over steps that calls `fields()` (the
`staggered_field_2d` kernel inside `StaggeredElectricField`), `_rk4` or `_boris` (the Boris
kick is mpiparticles' `boris_velocity`), the charge changes and the deposit
(`deposit_trajectories_2d` kernel). With `device="gpu"` (`tracer_device` in the config)
`_trace_compiled` keeps its arrays on the device (`solver/device.py`) and the kernel runs its
CUDA version: the same steps in the same double precision, the node charges, statuses and
plane crossings copied back at the end. In 3D, `BeamTracer3D.trace` always calls the
`trace_trajectories_3d` kernel, on the host or (with the device) on the GPU (its Pyccel
source runs as Python without Pyccel).

**Kernels.** Each folder in `kernels/` holds one kernel; its `__init__.py` does
`kernel = KERNEL_PACKAGE.from_folder(__name__)` (`cunumpy.kernels.KernelPackage("beamtracer")`
in `kernels/__init__.py`). A call runs CUDA for CuPy arrays and the Pyccel (or NumPy) version
for NumPy arrays. The solver passes NumPy arrays, so a normal run uses the host versions;
the CUDA versions are checked against them in `tests/unit/test_kernels.py`. The
Pyccel kernels import mpiparticles' Pyccel Boris blocks.

**MPI.** `BeamOptics` uses `maybempi.MPI.COMM_WORLD`. Each rank traces a share of
the trajectories (`_share`): dealt at random first (`solver/parallel.py: deal_shuffled`), then
by the steps each took in the last trace (`deal_by_cost`), so the ranks finish together; the
threads of a rank share its trajectories the same way (`trace_order`). The charge (and current) densities are summed with `Allreduce`
(`tracer.reduce = self._allreduce`), and every rank solves the whole field, except with
`field_backend="petsc"` where the ranks share it. After the run `_gather_results` gives
every rank all plane crossings, statuses and trajectories. No GPU path in the solver.

**Beamline and neutralizer.** `neutralizer.py` builds a planar `BeamOpticsConfig` of the
channel (`NeutralizerChannel.beam_config`), traces it with charge-state fractions, feeds the
path-integrated fractions to globalplasma's global model, and iterates (`solve`). `beamline.py`
starts where tracing ends: `beamlet_markers` turns a 2D beamlet into 3D `Markers`,
`ApertureGrid.markers` copies it to every aperture (or places a beamlet and a power of its
own at each: `ApertureGrid.beamlets`), `FieldRegion.trace` and `Duct.trace`
move them on, `Calorimeter.measure` records the power map.

**Optimisation.** `Problem.evaluate` (`optimization/design.py`) builds a configuration from
the parameter values and calls the user's evaluation, never raising. `optimize` and `scan`
(`optimization/search.py`) evaluate batches through `_Evaluator`, which takes recorded
designs from the `Record` and the others serially or in a `WorkerPool`.

## Where to look for ...

- A new config setting of a run -> `config.py: BeamOpticsConfig` (field, docstring,
  `_check_dimension`, `to_dict`/`from_dict`), then pass it on in `model.py: BeamOptics.__init__` or `run`.
- A new electrode shape or face condition -> `sections.py: ShapeParams`, `ObjectParams`,
  `FieldBoundaryCondition`; 3D shape names in `OBJECT_TYPES_3D`.
- The Poisson discretisation, Newton loop or backends -> `solver/poisson.py`
  (`_Field`, `_Field3D`, `IonOpticsPoisson.solve`, `_patchwork_backend`).
- Node classification and distances to electrodes -> `solver/mesh.py`, `solver/mesh3d.py`.
- Field interpolation at points -> `solver/fields.py: StaggeredElectricField`,
  `kernels/staggered_field_2d/`; with refinement `solver/refinement.py: PatchedElectricField`.
- Solenoids and axial B -> `solver/fields.py: solenoid_on_axis`, `AxisymmetricMagneticField`;
  `model.py: _magnetic_field`, `_imposed_fields`.
- Imposed field maps -> `config.py: FieldMapParams`, `model.py: _field_map`, `_imposed_fields`.
- The equations of motion, integrators, relativistic motion -> `solver/tracer.py:
  acceleration`, `_rk4`, `_boris`, `_kick`; compiled: `kernels/trace_trajectories_2d/trace_trajectories_2d_pyccel.py`.
- Why a run is not using the compiled tracer -> `solver/tracer.py: BeamTracer._use_compiled`.
- Why a trace is on the GPU, or not -> `solver/device.py: gpu_available`, `tracer.device`.
- The sharing of the work, the threads per rank, BLAS threads -> `solver/parallel.py`;
  measured with `benchmarks/scaling.py`.
- Space-charge deposit -> `solver/tracer.py: _deposit`, `kernels/deposit_trajectories_2d/`.
- Beam sampling at the emitter -> `solver/tracer.py: beam_with_energy`, `_gaussian_samples`;
  3D `solver/tracer3d.py: beam_on_surface`; `model.py: _particles`.
- Convergence, mixing, coarse particles -> `solver/vlasov.py: vlasov_iterate`, `AndersonMixer`.
- Mesh refinement -> `config.py: RefinementParams`, `AdaptiveRefinementParams`;
  `solver/refinement.py`, `solver/adaptive.py`.
- Charge changes along trajectories -> `solver/charge_changing.py: ChargeChanging.advance`
  (fractions), `ChargeChanging.sample` (analog); config in `config.py: ChargeChangingParams`.
- Fragmentation in flight -> `solver/fragmentation.py`, `config.py: FragmentationParams`.
- Beam moments, emittance, Twiss -> `solver/diagnostics.py: plane_moments`.
- Negative-ion extraction -> `config.py: NegativeExtractionPlasma`, `solver/poisson.py:
  BoltzmannIons`, `optimization/beamlet.py`, `examples/negative_ion_extraction_optics.py`.
- Neutralizer coupling -> `neutralizer.py: NeutralizerChannel.solve`, `path_fractions`; its space charge -> `plasma_compensation`.
- Beam emission spectra -> `spectroscopy.py: beam_spectra`, `line_spectrum`, `peak_moments`.
- Duct reionization, residual-ion dump, calorimeter -> `beamline.py: Duct.trace`,
  `FieldRegion.trace`, `Calorimeter.measure`, `fit_footprint`.
- Electrospray emitters -> `electrospray.py`, `optimization/emitter.py`.
- A new design problem -> copy the shape of `optimization/einzel.py: EinzelLens`
  (`config`, `measure`, `evaluate`, `design`, `problem`).
- MPI behaviour -> `model.py: _particles`, `_allreduce`, `_gather_results`; test `tests/unit/test_mpi.py`.
- Profiling regions -> `beamtracer.run`, `beamtracer.vlasov_iterate`, `beamtracer.field_solve`,
  `beamtracer.trace`, `beamtracer.trace_compiled`, `beamtracer.deposit` (`grep sp.profile`).

## Tests, examples and docs

- `src/beamtracer/tests/unit/`: one flat pytest suite (`make test`), files named after the
  topic (`test_beam_optics*.py`, `test_tracer3d.py`, `test_compiled_tracer.py`,
  `test_kernels.py`, `test_refinement*.py`, `test_beamline*.py`, `test_electrospray*.py`,
  `test_neutralizer.py`, `test_optimization.py`, ...). `test_method_cards.py` runs
  methodcard's suite over every `@method` card in the package (rules and observed orders of
  the `ConvergenceProblem`s defined next to the code). `test_mpi.py` starts `mpirun` with two
  ranks and is skipped without it. Some tests reuse the set-ups of IBSimu examples (`test_compiled_tracer.py`).
- `src/beamtracer/examples/`: three full examples run as modules (`beam_optics_extraction_2d`,
  `negative_ion_extraction_optics`, `neutralizer_channel_2d`, the last needs globalplasma).
- `examples/`: scripts made into docs pages by `docs/tools/examples.py`
  (`einzel_lens_design_map.py` reads `examples/data/*.jsonl`).
- `tutorials/`: the docs notebooks (`index.ipynb` lists them by section); the optimisation
  notebooks read recorded searches from `tutorials/data/*.jsonl` and
  `tutorials/data/negative_ion_beamlet.py`.
- `benchmarks/`: IBSimu comparisons, 2D and 3D cases in `benchmarks/cases/`, run with
  `python benchmarks/run.py` (needs IBSimu's Python bindings); see `benchmarks/README.md`.
- `docs/`: Starlight site; section pages in `docs/src/content/docs/<section>/index.mdx`
  (beam-optics, beamline, charge-changes, optimisation), the browser demo in
  `docs/src/components/beamtracer_demo.py` (Pyodide, checked by `.github/workflows/pyodide.yml`),
  `docs/tools/compile_kernels.py` fails the docs build if a kernel does not compile with Pyccel.
  Make targets: `docs-notebooks`, `docs-examples`, `docs-build`.

## Conventions and gotchas

- Units: settings are SI except charges in e, masses in u, energies and temperatures in eV;
  each also takes an astropy Quantity or a string ("5 mm"), converted at construction.
  Inside the solver `BeamParticles` holds charge in C and mass in kg.
- Planar runs are per unit depth: currents in A/m, current densities in A/m^2.
- In cylindrical geometry the second coordinate is `r` (axis at `r = 0`, the y lower face is
  the axis and takes no condition); patchwork's axes are `(r, x)` there (`solver/refinement.py`).
- Particles always move in 3D Cartesian `(x, y, z)`, vectors as `(3, N)` arrays; in
  cylindrical geometry a trajectory is a ring of charge and may cross the axis.
- Node arrays are `(nx, ny)` (or `(nx, ny, nz)`), indexed `[i, j]` with x first
  (`meshgrid(..., indexing="ij")`). The beam moves along `+x`; diagnostic planes are `x = const`.
- Node spacing must be equal on all axes, except a graded x axis (`GridParams.x_spacing`);
  kernels locate points by the uniform logical coordinate (`IonOpticsMesh.logical_x`).
- 3D grids do not take charge changes, fragmentation, emission or `symmetry_plane`
  (use `symmetry_planes=["y_min", "z_min"]`), nor an imposed electric field map (a
  uniform E in boxes they do take: `uniform_fields`); their y and z faces may be
  `FieldBoundaryCondition.periodic()` (a one-aperture cell; refinement and the GPU
  tracer do not combine with periodic walls yet); `surface_fields` is 2D only.
- `FieldMapParams` and `BeamOpticsConfig.field_map` take an in-memory
  `plasma_data.FieldMap` as well as a file path (the configuration-file form needs a
  file).
- The compiled 2D tracer applies only to the solved E alone; anything else silently uses the
  slower NumPy tracer unless `compiled=True` is forced (then it raises).
- `self_magnetic_field` in 2D needs the NumPy tracer (current deposit).
- `tracer_device="gpu"` needs CuPy and a CUDA GPU, and the compiled tracer's conditions (the
  solved E alone); it traces in double precision, the field solve and the MPI exchanges stay
  on the host, so it is several times the Pyccel tracer on all cores but about two orders of
  magnitude the NumPy one (`benchmarks/tracer_speed.py` times the three).
- Kernels compile on first host call into `BEAMTRACER_KERNEL_CACHE` (default
  `~/.cache/beamtracer/kernels`); `BEAMTRACER_OPENMP=0` builds serial; `OMP_NUM_THREADS`
  sets the threads of the compiled tracer and the multigrid cycle of each rank (default: the
  cores, divided among the ranks of a node).
- Charge changes and fragmentation do not combine (`BeamTracer.__init__` raises).
- Searches with `workers > 1` pickle the problem: its build and evaluation functions must be
  importable module-level functions, not defined in a notebook or `__main__`.
- `sections.py` reads and writes the same configuration-file sections as picnic, so a picnic
  `BeamOptics` configuration file is a beamtracer one.
- `opencr` is in the `neutralizer` extra but not imported by the package; globalplasma is
  imported lazily inside `neutralizer.py`.
