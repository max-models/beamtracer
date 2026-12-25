"""The beam tracer's compiled kernels: one folder per kernel.

Every kernel ``<name>`` lives in its own folder::

    beamtracer/kernels/<name>/__init__.py        kernel = KERNEL_PACKAGE.from_folder(__name__)
    beamtracer/kernels/<name>/<name>_pyccel.py   def <name>(...)    CPU, compiled with Pyccel
    beamtracer/kernels/<name>/<name>_cuda.cu     __global__ void <name>(...)    GPU (NVRTC)
    beamtracer/kernels/<name>/<name>_numpy.py    def <name>(...)    CPU, without Pyccel

All versions take the same arguments: a call runs the CUDA version on CuPy arrays and
the compiled Pyccel version on NumPy arrays (the NumPy version if Pyccel is
unavailable; ``cunumpy.kernels.set_host_kernel_implementation`` chooses).
"""

from __future__ import annotations

import importlib

import cunumpy as xp

__all__ = ["KERNELS", "KERNEL_NAMES"]

#: The kernels, by name: the staggered electric field at points, the space-charge
#: deposit along the trajectories, the whole trace of the trajectories and the sum of the
#: threads' charge grids
#: (`beamtracer.solver`).
KERNEL_NAMES = (
    "staggered_field_2d",
    "deposit_trajectories_2d",
    "trace_trajectories_2d",
    "trace_trajectories_3d",
    "sum_slabs",
)

_PACKAGE = __name__.rpartition(".")[0]

#: Every kernel of the beam tracer, by name.
KERNELS = xp.kernels.KernelCatalog(
    {
        name: importlib.import_module(f"{_PACKAGE}.{name}").kernel
        for name in KERNEL_NAMES
    }
)
