// The CUDA version (GPU) of the staggered_field_2d kernel; staggered_field_2d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Launch with
// n_threads=number of points: one thread per point.

#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/linear_cell.cuh"

// f at the fractional index (s, t); beyond an end the field of the end cell is continued.
__device__ __forceinline__ double beamtracer_bilinear(const Array2D<double>& f, double s, double t) {
    int i, j;
    double u, w;
    patchwork_open_cell(s, (int)f.shape[0], &i, &u);
    patchwork_open_cell(t, (int)f.shape[1], &j, &w);
    const double low = f(i, j) + w * (f(i, j + 1) - f(i, j));
    const double high = f(i + 1, j) + w * (f(i + 1, j + 1) - f(i + 1, j));
    return low + u * (high - low);
}

extern "C" __global__
void staggered_field_2d(
    Array1D<double> px,
    Array1D<double> py,
    Array2D<double> fx,
    Array2D<double> fy,
    double origin_x,
    double origin_y,
    double h,
    Array1D<double> ex,
    Array1D<double> ey
) {
    const long long k = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (k >= px.shape[0]) return;
    const double sx = (px(k) - origin_x) / h;
    const double sy = (py(k) - origin_y) / h;
    ex(k) = beamtracer_bilinear(fx, sx + 0.5, sy);
    ey(k) = beamtracer_bilinear(fy, sx, sy + 0.5);
}
