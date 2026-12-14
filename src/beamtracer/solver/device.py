"""The device a trace runs on: the host (NumPy) or a CUDA GPU (CuPy).

The compiled kernels run their CUDA versions on CuPy arrays, so a tracer with
``device="gpu"`` keeps the positions, velocities, fields and buffers of a trace on the
device and copies back only the results (the node charges, the statuses, the plane
crossings). The field solve, the mesh and the post-processing stay on the host.

Nothing of CuPy is imported until a GPU trace is asked for, so the package runs without
it; a GPU trace without it raises a ``ValueError`` that names the missing kernel.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any

import numpy as np

__all__ = ["DEVICES", "array_module", "gpu_available"]

#: The devices a tracer takes: the host CPU, or a CUDA GPU through CuPy.
DEVICES = ("cpu", "gpu")


@functools.cache
def gpu_available() -> bool:
    """Whether CuPy finds a CUDA device (a GPU trace needs it).

    False with cunumpy's fake CuPy (``CUNUMPY_FAKE_CUPY``): it stands in for the arrays
    of the CuPy code paths on the host and cannot compile a CUDA kernel.

    Examples:
        >>> isinstance(gpu_available(), bool)
        True
    """
    try:
        cupy = importlib.import_module("cupy")
    except ImportError:
        return False
    if getattr(cupy, "__cunumpy_fake__", False):
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except (cupy.cuda.runtime.CUDARuntimeError, OSError, RuntimeError):
        return False


def array_module(device: str) -> Any:
    """Return the array module of ``device``: NumPy, or CuPy for ``"gpu"``.

    Raises:
        ValueError: If the device is not one of `DEVICES`.
        ImportError: If ``"gpu"`` is asked for without CuPy.
    """
    if device == "cpu":
        return np
    if device == "gpu":
        return importlib.import_module("cupy")
    raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
