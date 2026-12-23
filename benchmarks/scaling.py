"""Strong scaling of a whole run and its parts over OpenMP threads and MPI ranks.

Every count runs in a process of its own, so its thread pools start afresh; the parts are
beamtracer's scope-profiler regions, of the slowest rank. The efficiency is the time on one
worker over ``workers`` times the time on ``workers``.

Usage::

    python benchmarks/scaling.py plasma2d                       # threads 1, 2, 4
    python benchmarks/scaling.py extraction3d --mode ranks --workers 1 2 4 8
    python benchmarks/scaling.py vlasov2d --particles 200000 --scale 2

Do not run anything else on the machine meanwhile, and keep the workers on physical cores.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: The parts of a run, by their region.
PARTS = {"trace": "beamtracer.trace", "field solve": "beamtracer.field_solve"}


def config_of(name: str, scale: int, particles: int | None, iterations: int | None):
    """Return the `BeamOpticsConfig` of a benchmark case, 2D or 3D."""
    import common
    import common3d

    case: Any = importlib.import_module(f"cases.{name}").CASE
    nodes, h = case.mesh(scale)
    count = case.particles if particles is None else particles
    if isinstance(case, common3d.Case3D):
        config = common3d.beamtracer_config(case, nodes, h, count, "rk4")
        config = config.replace(field_backend="multigrid")
    else:
        plane = (nodes[0] - 1) * h * (1.0 - 1e-9)
        config = common.beamtracer_config(
            case, nodes, h, count, "rk4", diagnostic_planes=[plane]
        )
    return config if iterations is None else config.replace(iterations=iterations)


def child(args: argparse.Namespace) -> None:
    """Run the case ``repeats`` times and write the fastest run's times (rank 0)."""
    import scope_profiler as sp
    from maybempi import MPI

    from beamtracer import BeamOptics

    comm = MPI.COMM_WORLD
    config = config_of(args.case, args.scale, args.particles, args.iterations)
    BeamOptics(config.replace(iterations=1)).run()  # builds and loads the kernels
    best: dict[str, float] = {}
    for _ in range(args.repeats):
        with sp.session(
            enable_tags=["beamtracer"], output=None, verbose=False, return_results=True
        ) as session:
            comm.Barrier()
            start = time.perf_counter()
            BeamOptics(config).run()
            total = comm.allreduce(time.perf_counter() - start, op=MPI.MAX)
        times = {"run": total}
        if comm.Get_rank() == 0 and (not best or total < best["run"]):
            for part, region in PARTS.items():
                ranks = session.results.get_region(region)
                times[part] = max(ranks[r].total_duration for r in range(comm.size))
            best = times
    if comm.Get_rank() == 0:
        Path(args.child).write_text(json.dumps(best))


def measure(args: argparse.Namespace, workers: int) -> dict[str, float]:
    """Return the times [s] of the run and its parts on ``workers`` threads or ranks."""
    ranks = args.mode == "ranks"
    env = {**os.environ, "OMP_NUM_THREADS": "1" if ranks else str(workers)}
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "times.json"
        command = [sys.executable, __file__, args.case, "--child", str(out)]
        for name in ("scale", "repeats", "particles", "iterations"):
            if getattr(args, name) is not None:
                command += [f"--{name}", str(getattr(args, name))]
        if ranks and workers > 1:
            command = ["mpirun", "-n", str(workers), *command]
        subprocess.run(command, check=True, env=env)
        return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    """Measure one case on every number of workers and print the efficiencies."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", help="a case of benchmarks/cases")
    parser.add_argument("--mode", choices=("threads", "ranks"), default="threads")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--scale", type=int, default=1, help="divide the cells by this")
    parser.add_argument("--particles", type=int, default=None, help="trajectories")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3, help="runs, the fastest kept")
    parser.add_argument("--out", type=Path, default=None, help="a JSON file to write")
    parser.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child is not None:
        child(args)
        return 0
    rows = []
    print(
        f"{args.mode:>8s}"
        + "".join(f"{p + ' [s]':>18s}{'eff.':>7s}" for p in ("run", *PARTS))
    )
    for workers in args.workers:
        times = measure(args, workers)
        rows.append({"workers": workers, "seconds": times})
        first = rows[0]
        line = f"{workers:8d}"
        for part, seconds in times.items():
            base = first["seconds"][part] * first["workers"]
            line += f"{seconds:18.3f}{base / (workers * seconds):7.2f}"
        print(line, flush=True)
    if args.out is not None:
        record = {
            "case": args.case,
            "mode": args.mode,
            "scale": args.scale,
            "rows": rows,
        }
        args.out.write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
