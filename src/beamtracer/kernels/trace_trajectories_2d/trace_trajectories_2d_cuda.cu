// The CUDA version (GPU) of the trace_trajectories_2d kernel; trace_trajectories_2d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Launch with
// n_threads=number of active trajectories: one thread per trajectory, depositing atomically
// into the slabs of charge (num_threads is the number of host threads and is ignored here).
// With inv_c2 = 1 / c^2 > 0 the motion is relativistic: v holds the proper velocity
// u = gamma v and the positions move with u / gamma (mpiparticles_lorentz_factor).
//
// A template over Real, the type of the arithmetic, the field and the charge (float or double,
// deduced from the arrays); x and v stay double. The float instance needs its arguments in cell
// units (beamtracer.solver.device.TraceUnits): SI values can overflow it. No double operation
// may be left in its steps: float64 runs at 1/64 of the float32 rate on consumer GPUs. The
// threads share out the slabs charge(s, :), which keeps the float sums short.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "mpiparticles/kernels/boris.cuh"
#include "patchwork/kernels/linear_cell.cuh"

// x + d of a step. The float one is a compensated sum: low carries what the rounding of the
// position drops into the next step, so that hundreds of steps do not add up their
// roundings; the double one is the plain sum.
__device__ static inline double advance(double x, double d, double& low) {
    return x + d;
}

__device__ static inline float advance(float x, float d, float& low) {
    const float t = d + low;
    const float y = x + t;
    const float moved = y - x;
    low = (x - (y - moved)) + (t - moved);
    return y;
}

// The distance from the axis. In cell units the float squares neither overflow nor
// underflow, so the float one is the plain root.
__device__ static inline double radius(double x1, double x2) { return hypot(x1, x2); }
__device__ static inline float radius(float x1, float x2) { return sqrtf(x1 * x1 + x2 * x2); }

// The finest patch containing (px, py): patches finest first, the whole mesh last.
template <typename Real>
__device__ static int patch_of(
    Real px, Real py, const Array2D<Real>& patch_real, int n_patches
) {
    for (int q = 0; q < n_patches - 1; ++q) {
        if (px >= patch_real(q, 3) && px <= patch_real(q, 5) &&
            py >= patch_real(q, 4) && py <= patch_real(q, 6)) {
            return q;
        }
    }
    return n_patches - 1;
}

// The field on the edges at (px, py), linear in the cell of each component. A point beyond the mesh
// (a stage of a step that leaves it) gets the field of the end cell continued.
template <typename Real>
__device__ static void edge_field_2d(
    Real px, Real py, const Array1D<Real>& fxs, const Array1D<Real>& fys,
    const Array2D<long long>& patch_int, const Array2D<Real>& patch_real,
    int n_patches, Real* ex, Real* ey
) {
    const int pp = patch_of(px, py, patch_real, n_patches);
    const int nx = (int)patch_int(pp, 0);
    const int ny = (int)patch_int(pp, 1);
    const Real sx = (px - patch_real(pp, 0)) / patch_real(pp, 2);
    const Real sy = (py - patch_real(pp, 1)) / patch_real(pp, 2);
    int i, j;
    Real u, w;
    patchwork_open_cell(sx + Real(0.5), nx + 1, &i, &u);
    patchwork_open_cell(sy, ny, &j, &w);
    long long c = patch_int(pp, 2) + i * ny + j;  // fx (nx + 1, ny)
    Real low = fxs(c) + w * (fxs(c + 1) - fxs(c));
    Real high = fxs(c + ny) + w * (fxs(c + ny + 1) - fxs(c + ny));
    *ex = low + u * (high - low);
    patchwork_open_cell(sx, nx, &i, &u);
    patchwork_open_cell(sy + Real(0.5), ny + 1, &j, &w);
    c = patch_int(pp, 3) + i * (ny + 1) + j;  // fy (nx, ny + 1)
    low = fys(c) + w * (fys(c + 1) - fys(c));
    high = fys(c + ny + 1) + w * (fys(c + ny + 2) - fys(c + ny + 1));
    *ey = low + u * (high - low);
}

// The mesh coordinate of (x1, x2) across the axis: y (planar), r (cylindrical) or y
// mirrored onto the mesh side of the symmetry plane at plane_y (planar, geometry 2).
template <typename Real>
__device__ static Real mesh_y(Real x1, Real x2, long long cylindrical, Real plane_y) {
    if (cylindrical == 1) {
        return radius(x1, x2);
    }
    if (cylindrical == 2) {
        return plane_y + fabs(x1 - plane_y);
    }
    return x1;
}

// the edge [nodes(c), nodes(c + 1)] of the sorted nodes that holds x (the ends' beyond)
template <typename Real>
__device__ static int node_cell(Real x, const Array1D<Real>& nodes) {
    const int n = (int)nodes.shape[0];
    int lo = 0, hi = n - 1;
    if (x >= nodes(n - 1)) {
        lo = n - 2;
    } else if (x > nodes(0)) {
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (nodes(mid) <= x) lo = mid; else hi = mid;
        }
    }
    return lo;
}

// the uniform coordinate x0 + h * index of x on the graded axis of the nodes
template <typename Real>
__device__ static Real uniform_x(Real x, long long graded, const Array1D<Real>& nodes,
                                   Real x0, Real h) {
    if (graded == 0) return x;
    const int c = node_cell(x, nodes);
    return x0 + h * (c + (x - nodes(c)) / (nodes(c + 1) - nodes(c)));
}

template <typename Real>
__device__ static void acceleration_2d(
    Real x0, Real x1, Real x2, Real qm, const Array1D<Real>& fxs,
    const Array1D<Real>& fys, const Array2D<long long>& patch_int,
    const Array2D<Real>& patch_real, int n_patches,
    long long cylindrical, Real plane_y, long long graded,
    const Array1D<Real>& x_nodes, Real origin_x, Real h,
    Real* a0, Real* a1, Real* a2
) {
    Real ex, ey;
    x0 = uniform_x(x0, graded, x_nodes, origin_x, h);
    if (cylindrical != 1) {
        // planar; below a symmetry plane the field is mirrored: E_y changes sign
        const Real sign = (cylindrical == 2 && x1 < plane_y) ? -Real(1.0) : Real(1.0);
        edge_field_2d(x0, mesh_y(x1, x2, cylindrical, plane_y), fxs, fys, patch_int,
                      patch_real, n_patches, &ex, &ey);
        *a0 = qm * ex;
        *a1 = qm * (sign * ey);
        *a2 = qm * Real(0.0);
        return;
    }
    const Real r = radius(x1, x2);
    Real cy = Real(0.0), cz = Real(0.0);
    if (r > Real(0.0)) {
        cy = x1 / r;
        cz = x2 / r;
    }
    edge_field_2d(x0, r, fxs, fys, patch_int, patch_real, n_patches, &ex, &ey);
    *a0 = qm * ex;
    *a1 = qm * (ey * cy);
    *a2 = qm * (ey * cz);
}

template <typename Real>
__device__ static void deposit_point_2d(
    Real x, Real y, Real value, const Array2D<long long>& patch_int,
    const Array2D<Real>& patch_real, int n_patches, long long cylindrical,
    long long slab, Array2D<Real>& charge
) {
    const int pp = patch_of(x, y, patch_real, n_patches);
    const int nx = (int)patch_int(pp, 0);
    const int ny = (int)patch_int(pp, 1);
    const Real origin_x = patch_real(pp, 0);
    const Real origin_y = patch_real(pp, 1);
    const Real h = patch_real(pp, 2);
    int i = (int)floor((x - origin_x) / h);
    int j = (int)floor((y - origin_y) / h);
    Real a = (x - (origin_x + h * i)) / h;
    Real b;
    if (cylindrical == 1) {
        // (y^2 - r1^2) / (r2^2 - r1^2) of the ring r1 = origin_y + h j, r2 = r1 + h,
        // without the difference of two squares
        const Real c1 = origin_y / h + j;
        const Real f = y / h - c1;
        b = f * (Real(2.0) * c1 + f) / (Real(2.0) * c1 + Real(1.0));
    } else {
        b = (y - (origin_y + h * j)) / h;
    }
    if (i < 0) {
        a = Real(0.0);
        i = 0;
    } else if (i >= nx - 1) {
        a = Real(1.0);
        i = nx - 2;
    }
    if (j < 0) {
        b = Real(0.0);
        j = 0;
    } else if (j >= ny - 1) {
        b = Real(1.0);
        j = ny - 2;
    }
    const long long c = patch_int(pp, 5) + i * ny + j;
    cunumpy_atomic_add(&charge(slab, c), (Real(1.0) - a) * (Real(1.0) - b) * value);
    cunumpy_atomic_add(&charge(slab, c + 1), (Real(1.0) - a) * b * value);
    cunumpy_atomic_add(&charge(slab, c + ny), a * (Real(1.0) - b) * value);
    cunumpy_atomic_add(&charge(slab, c + ny + 1), a * b * value);
}

template <typename Real>
__global__
void trace_trajectories_2d(
    Array1D<long long> active,
    Array2D<double> x,
    Array2D<double> v,
    Array1D<Real> qm,
    Array1D<Real> dq,
    Array1D<long long> steps,
    Array1D<long long> status,
    Array1D<long long> electrode,
    Array1D<Real> fxs,
    Array1D<Real> fys,
    Array2D<long long> patch_int,
    Array2D<Real> patch_real,
    Real origin_x,
    Real origin_y,
    Real h,
    Real upper_x,
    Real upper_y,
    long long cylindrical,
    long long integrator,
    Real step_fraction,
    long long max_steps,
    Array2D<long long> cells,
    Array1D<long long> subcells,
    long long refine,
    Array1D<Real> planes,
    Array4D<Real> hits,
    Array2D<long long> counts,
    Array1D<long long> path_slot,
    Array3D<Real> paths,
    Array1D<long long> path_count,
    long long num_threads,
    Array2D<Real> charge,
    long long graded,
    Array1D<Real> x_nodes,
    Real inv_c2,
    long long mirror
) {
    const long long m = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (m >= active.shape[0]) return;
    const int n_patches = (int)patch_int.shape[0];
    const int nx = (int)patch_int(n_patches - 1, 0);
    const int ny = (int)patch_int(n_patches - 1, 1);
    const long long n_planes = planes.shape[0];
    const long long capacity = hits.shape[2];
    const long long k = active(m);
    const long long slab = m % charge.shape[0];
    const long long slot = path_slot(k);
    const long long path_capacity = paths.shape[1];
    Real x0 = Real(x(0, k)), x1 = Real(x(1, k)), x2 = Real(x(2, k));
    // what the positions lose to rounding (float only, see advance)
    Real l0 = Real(x(0, k) - x0), l1 = Real(x(1, k) - x1), l2 = Real(x(2, k) - x2);
    Real v0 = Real(v(0, k)), v1 = Real(v(1, k)), v2 = Real(v(2, k));
    const Real qmk = qm(k);
    const Real dqk = dq(k);
    long long ns = steps(k);
    long long st = -1;
    bool have = false;  // Boris: the acceleration at the start is the last step's end's
    Real a0 = Real(0.0), a1 = Real(0.0), a2 = Real(0.0);
    while (ns < max_steps) {
        // the spacing of the finest patch at the step's start
        Real hloc = patch_real(
            patch_of(uniform_x(x0, graded, x_nodes, origin_x, h),
                     mesh_y(x1, x2, cylindrical, origin_y), patch_real, n_patches), 2);
        if (graded != 0) {
            // the patch's cells are shorter along x where the base edge is
            const int cg = node_cell(x0, x_nodes);
            const Real ratio = (x_nodes(cg + 1) - x_nodes(cg)) / h;
            if (ratio < Real(1.0)) hloc = hloc * ratio;
        }
        if (!have) {
            acceleration_2d(x0, x1, x2, qmk, fxs, fys, patch_int, patch_real, n_patches, cylindrical, origin_y, graded, x_nodes, origin_x, h, &a0, &a1, &a2);
        }
        const Real gv = Real(1.0) / mpiparticles_lorentz_factor(v0, v1, v2, inv_c2);
        const Real speed = gv * sqrt(v0 * v0 + v1 * v1 + v2 * v2);
        const Real accel = sqrt(a0 * a0 + a1 * a1 + a2 * a2);
        Real dt = -Real(1.0);
        if (speed > Real(0.0)) dt = hloc / speed;
        if (accel > Real(0.0)) {
            const Real d2 = sqrt(Real(2.0) * hloc / accel);
            if (dt < Real(0.0) || d2 < dt) dt = d2;
        }
        if (dt < Real(0.0)) dt = hloc;
        dt = step_fraction * dt;
        Real y0, y1, y2, w0, w1, w2;
        if (integrator != 0) {
            // Boris's kick--drift--kick, as BeamTracer._boris without a magnetic field
            const Real hdt = Real(0.5) * dt;
            const Real kx0 = v0 + hdt * a0;
            const Real kx1 = v1 + hdt * a1;
            const Real kx2 = v2 + hdt * a2;
            const Real gk = Real(1.0) / mpiparticles_lorentz_factor(kx0, kx1, kx2, inv_c2);
            y0 = advance(x0, dt * gk * kx0, l0);
            y1 = advance(x1, dt * gk * kx1, l1);
            y2 = advance(x2, dt * gk * kx2, l2);
            Real g0, g1, g2;
            acceleration_2d(y0, y1, y2, qmk, fxs, fys, patch_int, patch_real, n_patches, cylindrical, origin_y, graded, x_nodes, origin_x, h, &g0, &g1, &g2);
            w0 = kx0 + hdt * g0;
            w1 = kx1 + hdt * g1;
            w2 = kx2 + hdt * g2;
            a0 = g0; a1 = g1; a2 = g2;
            have = true;
        } else {
        const Real k2x0 = v0 + Real(0.5) * dt * a0;
        const Real k2x1 = v1 + Real(0.5) * dt * a1;
        const Real k2x2 = v2 + Real(0.5) * dt * a2;
        Real k2v0, k2v1, k2v2;
        const Real g2 = Real(1.0) / mpiparticles_lorentz_factor(k2x0, k2x1, k2x2, inv_c2);
        acceleration_2d(x0 + Real(0.5) * dt * gv * v0, x1 + Real(0.5) * dt * gv * v1, x2 + Real(0.5) * dt * gv * v2, qmk, fxs, fys, patch_int, patch_real, n_patches,
                        cylindrical, origin_y, graded, x_nodes, origin_x, h, &k2v0, &k2v1, &k2v2);
        const Real k3x0 = v0 + Real(0.5) * dt * k2v0;
        const Real k3x1 = v1 + Real(0.5) * dt * k2v1;
        const Real k3x2 = v2 + Real(0.5) * dt * k2v2;
        Real k3v0, k3v1, k3v2;
        const Real g3 = Real(1.0) / mpiparticles_lorentz_factor(k3x0, k3x1, k3x2, inv_c2);
        acceleration_2d(x0 + Real(0.5) * dt * g2 * k2x0, x1 + Real(0.5) * dt * g2 * k2x1, x2 + Real(0.5) * dt * g2 * k2x2, qmk, fxs, fys, patch_int, patch_real, n_patches,
                        cylindrical, origin_y, graded, x_nodes, origin_x, h, &k3v0, &k3v1, &k3v2);
        const Real k4x0 = v0 + dt * k3v0;
        const Real k4x1 = v1 + dt * k3v1;
        const Real k4x2 = v2 + dt * k3v2;
        Real k4v0, k4v1, k4v2;
        const Real g4 = Real(1.0) / mpiparticles_lorentz_factor(k4x0, k4x1, k4x2, inv_c2);
        acceleration_2d(x0 + dt * g3 * k3x0, x1 + dt * g3 * k3x1, x2 + dt * g3 * k3x2, qmk, fxs, fys, patch_int, patch_real, n_patches,
                        cylindrical, origin_y, graded, x_nodes, origin_x, h, &k4v0, &k4v1, &k4v2);
        y0 = advance(x0, dt / Real(6.0) * (gv * v0 + Real(2.0) * g2 * k2x0 + Real(2.0) * g3 * k3x0 + g4 * k4x0), l0);
        y1 = advance(x1, dt / Real(6.0) * (gv * v1 + Real(2.0) * g2 * k2x1 + Real(2.0) * g3 * k3x1 + g4 * k4x1), l1);
        y2 = advance(x2, dt / Real(6.0) * (gv * v2 + Real(2.0) * g2 * k2x2 + Real(2.0) * g3 * k3x2 + g4 * k4x2), l2);
        w0 = v0 + dt / Real(6.0) * (a0 + Real(2.0) * k2v0 + Real(2.0) * k3v0 + k4v0);
        w1 = v1 + dt / Real(6.0) * (a1 + Real(2.0) * k2v1 + Real(2.0) * k3v1 + k4v1);
        w2 = v2 + dt / Real(6.0) * (a2 + Real(2.0) * k2v2 + Real(2.0) * k3v2 + k4v2);
        }
        const Real gw = Real(1.0) / mpiparticles_lorentz_factor(w0, w1, w2, inv_c2);
        const Real m0 = Real(0.5) * (x0 + y0) + dt * (gv * v0 - gw * w0) / Real(8.0);
        const Real m1 = Real(0.5) * (x1 + y1) + dt * (gv * v1 - gw * w1) / Real(8.0);
        const Real m2 = Real(0.5) * (x2 + y2) + dt * (gv * v2 - gw * w2) / Real(8.0);
        const Real my = mesh_y(m1, m2, cylindrical, origin_y);
        deposit_point_2d(uniform_x(m0, graded, x_nodes, origin_x, h), my, dqk * dt, patch_int, patch_real, n_patches, cylindrical, slab, charge);
        ns = ns + 1;
        for (long long p = 0; p < n_planes; ++p) {
            const Real xp = planes(p);
            const Real before = x0 - xp;
            const Real after = y0 - xp;
            if ((before < Real(0.0)) != (after < Real(0.0))) {
                const Real s = before / (before - after);
                const long long c = counts(k, p);
                if (c < capacity) {
                    hits(k, p, c, 0) = xp;
                    hits(k, p, c, 1) = x1 + s * (y1 - x1);
                    hits(k, p, c, 2) = x2 + s * (y2 - x2);
                    hits(k, p, c, 3) = gv * v0 + s * (gw * w0 - gv * v0);
                    hits(k, p, c, 4) = gv * v1 + s * (gw * w1 - gv * v1);
                    hits(k, p, c, 5) = gv * v2 + s * (gw * w2 - gv * v2);
                    hits(k, p, c, 6) = after >= Real(0.0) ? Real(1.0) : -Real(1.0);
                    hits(k, p, c, 7) = Real(ns);
                }
                counts(k, p) = c + 1;
            }
        }
        x0 = y0; x1 = y1; x2 = y2;
        v0 = w0; v1 = w1; v2 = w2;
        // across a symmetry plane (bits of mirror: 1 x lower, 2 y lower, 4 y upper or
        // the radius): mirrored back; Boris then evaluates the field afresh
        if (mirror != 0) {
            const Real xlow = graded != 0 ? x_nodes(0) : origin_x;
            if ((mirror & 1) != 0 && x0 < xlow) {
                x0 = Real(2.0) * xlow - x0;
                l0 = -l0;
                v0 = -v0;
                have = false;
            }
            if (cylindrical == 1) {
                const Real mr = radius(x1, x2);
                if ((mirror & 4) != 0 && mr > upper_y) {
                    const Real e1 = x1 / mr, e2 = x2 / mr;
                    const Real vr = v1 * e1 + v2 * e2;
                    v1 -= Real(2.0) * vr * e1;
                    v2 -= Real(2.0) * vr * e2;
                    const Real scale = (Real(2.0) * upper_y - mr) / mr;
                    x1 *= scale;
                    x2 *= scale;
                    l1 *= scale;
                    l2 *= scale;
                    have = false;
                }
            } else {
                if ((mirror & 2) != 0 && cylindrical == 0 && x1 < origin_y) {
                    x1 = Real(2.0) * origin_y - x1;
                    l1 = -l1;
                    v1 = -v1;
                    have = false;
                }
                if ((mirror & 4) != 0 && x1 > upper_y) {
                    x1 = Real(2.0) * upper_y - x1;
                    l1 = -l1;
                    v1 = -v1;
                    have = false;
                }
            }
        }
        const Real px = x0;
        const Real py = mesh_y(x1, x2, cylindrical, origin_y);
        if (slot >= 0) {
            const long long c = path_count(slot);
            if (c < path_capacity) {
                paths(slot, c, 0) = px;
                paths(slot, c, 1) = py;
            }
            path_count(slot) = c + 1;
        }
        const Real lpx = uniform_x(px, graded, x_nodes, origin_x, h);
        if (lpx >= upper_x) {
            st = 0;
        } else if (lpx < origin_x) {
            st = 1;
        } else if (py > upper_y || (cylindrical == 0 && py < origin_y)) {
            st = 2;
        } else {
            const int i = min(max((int)((lpx - origin_x) / h), 0), nx - 2);
            const int j = min(max((int)((py - origin_y) / h), 0), ny - 2);
            const long long cell = cells(i, j);
            if (cell >= 0) {
                const int parts = (int)refine;
                const int si = min(max((int)(((lpx - origin_x) / h - i) * parts), 0), parts - 1);
                const int sj = min(max((int)(((py - origin_y) / h - j) * parts), 0), parts - 1);
                const long long e = subcells((cell * refine + si) * refine + sj);
                if (e >= 0) {
                    st = 3;
                    electrode(k) = e;
                } else if (e == -2) {
                    st = -2;
                }
            }
        }
        if (st != -1) break;
    }
    if (st == -1) st = 4;
    x(0, k) = (double)x0 + l0; x(1, k) = (double)x1 + l1; x(2, k) = (double)x2 + l2;
    v(0, k) = v0; v(1, k) = v1; v(2, k) = v2;
    steps(k) = ns;
    status(k) = st;
}
