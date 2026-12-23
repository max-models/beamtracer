"""Time the tracer paths on the IBSimu cases: NumPy, compiled CPU and CUDA GPU.

The NumPy tracer is the reference of a run with a magnetic or imposed field, charge
changes, fragmentation or the current deposit; the compiled tracer (Pyccel with OpenMP
threads, or its CUDA version, in float64 and float32) takes the solved field alone.

Usage::

    python benchmarks/tracer_speed.py                     # all 2D cases, both devices
    python benchmarks/tracer_speed.py vlasov2d lens_cyl
    python benchmarks/tracer_speed.py --particles 1000000 --repeats 3
    python benchmarks/tracer_speed.py vlasov2d --particles 1000000 --skip-numpy

Each case is solved once; then the same particles are traced by every path, the
fastest of ``--repeats`` traces reported (the GPU needs a warm-up, so the first trace of
each path is not timed). The table goes to stdout and to ``<out>/tracer_speed.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import beamtracer_config  # noqa: E402

CASES = (
    "vlasov2d",
    "lens_2d",
    "lens_cyl",
    "two_stage",
    "iter_nbi",
    "plasma2d",
    "plasmacyl",
)


def load(name: str, scale: int, particles: int | None) -> Any:
    """Return case ``name`` with its mesh scaled and its particle count replaced."""
    case = importlib.import_module(f"cases.{name}").CASE
    nodes, h = case.mesh(scale)
    if particles is not None:
        case = dataclasses.replace(case, particles=particles)
    return case, nodes, h


def timed(tracer: Any, particles: Any, repeats: int) -> float:
    """Return the fastest of ``repeats`` traces [s], after a warm-up trace."""
    tracer.trace(particles)
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        tracer.trace(particles)
        best = min(best, time.perf_counter() - start)
    return best


def measure(
    name: str, scale: int, particles: int | None, repeats: int, numpy: bool = True
) -> dict:
    """Solve a case once and time its tracer paths on the same particles."""
    from beamtracer import BeamOptics

    case, nodes, h = load(name, scale, particles)
    plane = (nodes[0] - 1) * h * (1.0 - 1e-9)
    config = beamtracer_config(
        case, nodes, h, case.particles, "rk4", diagnostic_planes=[plane]
    )
    model = BeamOptics(config)
    model.run()
    beam, _ = model._particles(update=False)
    count = len(beam)

    def trace(device: str, compiled: bool, precision: str = "float64") -> float:
        model.tracer.compiled = compiled
        model.tracer.device = device
        model.tracer.precision = precision
        return timed(model.tracer, beam, repeats)

    times = {
        "numpy": trace("cpu", False) if numpy else float("nan"),
        "cpu": trace("cpu", True),
        "gpu64": trace("gpu", True),
        "gpu32": trace("gpu", True, "float32"),
    }
    model.tracer.compiled = None
    model.tracer.device = "cpu"
    model.tracer.precision = None
    row = {"case": name, "particles": count, "nodes": list(nodes), "seconds": times}
    print(
        f"{name:12s} {count:>9d} {times['numpy']:>12.3f} {times['cpu']:>10.3f} "
        f"{times['gpu64']:>10.4f} {times['gpu32']:>10.4f} "
        f"{times['gpu64'] / times['gpu32']:>8.1f}x {times['cpu'] / times['gpu32']:>7.1f}x"
    )
    return row


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark: the cases, both devices, a table and a JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", default=list(CASES), choices=CASES)
    parser.add_argument(
        "--scale", type=int, default=1, help="divide the cells by this factor"
    )
    parser.add_argument("--particles", type=int, default=None, help="trajectories")
    parser.add_argument(
        "--skip-numpy", action="store_true", help="leave out the slow NumPy tracer"
    )
    parser.add_argument("--repeats", type=int, default=3, help="traces to time")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark_results"),
        help="where the JSON goes",
    )
    args = parser.parse_args(argv)
    if not args.cases:
        args.cases = list(CASES)
    print(
        f"{'case':12s} {'trajectories':>9s} {'NumPy [s]':>12s} {'CPU [s]':>10s} "
        f"{'GPU64 [s]':>10s} {'GPU32 [s]':>10s} {'64/32':>9s} {'CPU/32':>8s}"
    )
    rows = [
        measure(case, args.scale, args.particles, args.repeats, not args.skip_numpy)
        for case in args.cases
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    record = {
        "scale": args.scale,
        "repeats": args.repeats,
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "rows": rows,
    }
    (args.out / "tracer_speed.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
