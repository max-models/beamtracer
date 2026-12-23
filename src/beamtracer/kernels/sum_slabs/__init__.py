"""The sum_slabs kernel of the tracer.

Pyccel, NumPy and CUDA versions with the same arguments.

The charge grids of the threads added up. Summed by one thread the cost grows with the
number of threads; shared among them it stays that of one grid per thread.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from beamtracer.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
