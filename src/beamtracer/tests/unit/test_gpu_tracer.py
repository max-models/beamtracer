"""The GPU tracer (``device="gpu"``, the CUDA kernels through CuPy) against the host one.

Both take the same steps: the same statuses, electrode hits, plane crossings and node
charges, in double precision; `test_single_precision.py` has the float32 trace. The cases are the compiled tracer's (the planar extraction
of IBSimu's ``vlasov2d``) and a quarter of a 3D quadrupole. Everything here is skipped
without CuPy and a CUDA GPU; the configuration's own checks run on any machine
(`test_beam_optics.py`).
"""

from __future__ import annotations

import numpy as np
import pytest

from beamtracer import BeamOptics, BeamOpticsConfig
from beamtracer.solver.device import gpu_available
from beamtracer.tests.unit.test_beam_optics_3d import _quadrupole
from beamtracer.tests.unit.test_compiled_tracer import _assert_same, _planar

pytestmark = pytest.mark.skipif(
    not gpu_available(), reason="CuPy and a CUDA GPU are needed"
)


def _run(config: BeamOpticsConfig, device: str) -> BeamOptics:
    precision = "float64"
    config = config.replace(tracer_device=device, tracer_precision=precision)
    return BeamOptics(config).run()


def test_planar_extraction_agrees_with_the_host_tracer() -> None:
    host, gpu = _run(_planar(), "cpu"), _run(_planar(), "gpu")
    _assert_same(host, gpu)
    stats = gpu.stats
    assert stats["electrode"] > 0 and stats["transmitted"] > 0


def test_kept_trajectories_agree_with_the_host_tracer() -> None:
    """The GPU keeps the trajectories of every n-th particle, grown buffers and all."""
    config = _planar(save_trajectories=7)
    model = BeamOptics(config.replace(tracer_device="gpu", tracer_precision="float64"))
    model.tracer._capacity = (1, 8)  # forces the repeat with larger buffers
    gpu = model.run()
    host = _run(config, "cpu")
    _assert_same(host, gpu)
    assert model.tracer._capacity[1] > 8
    assert len(gpu.trajectories) == len(host.trajectories) > 0
    for a, b in zip(gpu.trajectories, host.trajectories, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)


def test_a_gpu_trace_of_a_3d_quadrupole_agrees_with_the_host_tracer() -> None:
    host, gpu = (
        _run(_quadrupole(quarter=True), "cpu"),
        _run(_quadrupole(quarter=True), "gpu"),
    )
    _assert_same(host, gpu)


def test_a_gpu_trace_needs_the_compiled_tracer() -> None:
    """The beam's own B field is the NumPy tracer's, so a GPU run names the reason."""
    config = _planar(self_magnetic_field=True)
    with pytest.raises(ValueError, match="GPU tracer does not apply"):
        BeamOptics(config.replace(tracer_device="gpu")).run()
