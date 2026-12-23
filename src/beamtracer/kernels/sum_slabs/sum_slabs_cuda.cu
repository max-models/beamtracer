// The CUDA version (GPU) of the sum_slabs kernel; sum_slabs_pyccel.py next to this file is
// the Pyccel version (CPU), with the same arguments.  Launch with n_threads=slabs.shape[1]:
// one thread per entry of the sum (num_threads is the number of host threads and is ignored).

#include "cunumpy/array_view.cuh"

extern "C" __global__
void sum_slabs(
    Array2D<double> slabs,
    long long num_threads,
    Array1D<double> total
) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= slabs.shape[1]) return;
    double sum = 0.0;
    for (long long s = 0; s < slabs.shape[0]; ++s) {
        sum += slabs(s, i);
    }
    total(i) = sum;
}
