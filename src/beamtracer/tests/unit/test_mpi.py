"""BeamOptics under MPI: two ranks give the serial beam, in 2D and 3D (skipped without mpirun and mpi4py).

With ``field_backend="multigrid"`` or ``"petsc"`` the ranks share the field solve (the latter
skipped without petsc4py).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

from beamtracer import BeamOptics
from beamtracer.tests.unit.test_beam_optics import _extraction
from beamtracer.tests.unit.test_beam_optics_3d import _quadrupole
from beamtracer.tests.unit.test_compiled_tracer import _planar

pytestmark = pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
PETSC = pytest.mark.skipif(
    importlib.util.find_spec("petsc4py") is None, reason="needs petsc4py"
)

SCRIPT = """
import json, sys
from maybempi import MPI
from beamtracer import BeamOptics
from beamtracer.tests.unit.test_beam_optics import _extraction
from beamtracer.tests.unit.test_compiled_tracer import _planar
from beamtracer.tests.unit.test_beam_optics_3d import _quadrupole
case, backend, plane = sys.argv[1], sys.argv[2], float(sys.argv[3])
configs = {"planar": _planar, "extraction": lambda: _extraction(1.0),
           "quadrupole3d": lambda: _quadrupole(quarter=False)}
config = configs[case]().replace(field_backend=backend)
model = BeamOptics(config).run()
m = model.beam_moments(plane)
if MPI.COMM_WORLD.Get_rank() == 0:
    print(json.dumps({"current": m.current, "rms_size": m.rms_size,
                      "stats": model.stats,
                      "lookup": -1 if model.tracer._lookup is None else int(model.tracer._lookup[1].size),
                      "potential": float(abs(model.potential).max())}))
"""

CASES = {
    "planar": (_planar, 0.115),
    "extraction": (lambda: _extraction(1.0), 7.5e-3),
    "quadrupole3d": (lambda: _quadrupole(quarter=False), 0.095),
}


def _ranks(case: str, backend: str) -> dict:
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    }
    plane = str(CASES[case][1])
    done = subprocess.run(
        ["mpirun", "--oversubscribe", "-n", "2", sys.executable, "-c", SCRIPT, case, backend, plane],
        capture_output=True, text=True, env=env, timeout=900, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    ("case", "backend", "tolerance"),
    [
        ("planar", "lu", 1e-12),
        ("quadrupole3d", "lu", 1e-12),
        ("planar", "multigrid", 1e-6),
        ("quadrupole3d", "multigrid", 1e-6),
        ("extraction", "multigrid", 1e-6),
        pytest.param("planar", "petsc", 1e-6, marks=PETSC),
        pytest.param("quadrupole3d", "petsc", 1e-6, marks=PETSC),
        pytest.param("extraction", "petsc", 1e-6, marks=PETSC),
    ],
)
def test_two_ranks_give_the_serial_beam(case, backend, tolerance) -> None:
    config, plane = CASES[case]
    serial = BeamOptics(config()).run()
    result = _ranks(case, backend)
    expected = serial.beam_moments(plane)
    assert result["current"] == pytest.approx(expected.current, rel=tolerance)
    assert result["rms_size"] == pytest.approx(expected.rms_size, rel=tolerance)
    assert result["potential"] == pytest.approx(abs(serial.potential).max(), rel=1e-6)
    if tolerance < 1e-9:
        assert result["stats"] == serial.stats
        lookup = serial.tracer._lookup
        assert result["lookup"] == (-1 if lookup is None else lookup[1].size)


SHARES = """
import json, os
import numpy as np
from maybempi import MPI
from beamtracer import BeamOptics
from beamtracer.solver.parallel import num_threads, usable_cores
from beamtracer.tests.unit.test_beam_optics import _extraction

comm = MPI.COMM_WORLD
model = BeamOptics(_extraction(1.0).replace(iterations=4))
first = []

def note(iteration, state):
    first.append(model._dealt[1].copy())

model.run(callback=note)
beam, _ = model._beam(False)
owned = comm.allgather(model._dealt[1])
steps = comm.allgather(int(model.tracer.last_steps.sum()))
os.environ.pop("OMP_NUM_THREADS")
threads = comm.allgather(num_threads(comm))
cores = usable_cores()
if comm.Get_rank() == 0:
    print(json.dumps({"owned": sorted(int(k) for o in owned for k in o),
                      "n": len(beam), "steps": steps, "threads": threads, "cores": cores,
                      "redealt": not np.array_equal(first[0], first[-1])}))
"""


def test_the_ranks_share_the_steps_and_the_cores() -> None:
    """Dealt out again by the last trace's steps; unbound ranks divide the cores."""
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    }
    done = subprocess.run(
        ["mpirun", "--oversubscribe", "--bind-to", "none", "-n", "2", sys.executable, "-c", SHARES],
        capture_output=True, text=True, env=env, timeout=900, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["owned"] == list(range(result["n"]))
    assert result["redealt"]
    assert max(result["steps"]) < 1.03 * sum(result["steps"]) / 2
    assert result["threads"] == [max(1, result["cores"] // 2)] * 2
