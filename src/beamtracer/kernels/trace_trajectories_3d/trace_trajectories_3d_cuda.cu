// The CUDA version (GPU) of the trace_trajectories_3d kernel; trace_trajectories_3d_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments.  Launch with
// n_threads=number of active trajectories: one thread per trajectory, depositing atomically
// into the slabs of charge (and with has_j the current elements into those of current) (num_threads is the number of host threads and is ignored here).
// With inv_c2 = 1 / c^2 > 0 the motion is relativistic: v holds the proper velocity
// u = gamma v, the force is q/m (E + u x B / gamma) and the positions move with u / gamma;
// the Boris half steps are mpiparticles_relativistic_boris (mpiparticles/kernels/boris.cuh).
//
// With n_solids > 0 the rows of solids are the records of the electrodes
// (simgeometry/kernels/solid_records.cuh), row r of electrode solid_electrode(r): they decide
// the end points in sub-cells cut by a surface, and no trajectory returns with status -2.
//
// A template over Real, the type of the arithmetic, the field and the charge (float or double,
// deduced from the arrays); x and v stay double. The float instance needs its arguments in cell
// units (beamtracer.solver.device.TraceUnits): SI values can overflow it. No double operation
// may be left in its steps: float64 runs at 1/64 of the float32 rate on consumer GPUs. The
// threads share out the slabs charge(s, :), which keeps the float sums short.

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "mpiparticles/kernels/boris.cuh"
#include "simgeometry/kernels/solid_records.cuh"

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

__device__ static int clamp_index(int i, int high) {
    return i < 0 ? 0 : (i > high ? high : i);
}

// Trilinear interpolation of the (n0, n1, n2) array flattened at f(offset + ...) at the
// fractional index (s, t, u), the cell clamped to [0, n - 2] on each axis.
template <typename Real>
__device__ static Real trilinear(const Array1D<Real>& f, long long offset, long long n0,
                                   long long n1, long long n2, Real s, Real t, Real u) {
    const int i = clamp_index((int)floor(s), (int)n0 - 2);
    const int j = clamp_index((int)floor(t), (int)n1 - 2);
    const int l = clamp_index((int)floor(u), (int)n2 - 2);
    const Real a = s - i, b = t - j, c = u - l;
    const long long dj = n2, di = n1 * n2;
    const long long q = offset + i * di + j * dj + l;
    return (Real(1.0) - a) * ((Real(1.0) - b) * ((Real(1.0) - c) * f(q) + c * f(q + 1))
                        + b * ((Real(1.0) - c) * f(q + dj) + c * f(q + dj + 1)))
         + a * ((Real(1.0) - b) * ((Real(1.0) - c) * f(q + di) + c * f(q + di + 1))
                + b * ((Real(1.0) - c) * f(q + di + dj) + c * f(q + di + dj + 1)));
}

// The finest patch containing (px, py, pz): patches finest first, the whole mesh last.
template <typename Real>
__device__ static int patch_of(Real px, Real py, Real pz,
                                     const Array2D<Real>& patch_real, int n_patches) {
    for (int q = 0; q < n_patches - 1; ++q) {
        if (px >= patch_real(q, 4) && px <= patch_real(q, 7) && py >= patch_real(q, 5) &&
            py <= patch_real(q, 8) && pz >= patch_real(q, 6) && pz <= patch_real(q, 9)) {
            return q;
        }
    }
    return n_patches - 1;
}

// B component n0 on the nodes (3, nx, ny, nz) at the fractional index (s, t, u).
template <typename Real>
__device__ static Real node_field(const Array4D<Real>& bn, long long n0, Real s,
                                    Real t, Real u) {
    const int i = clamp_index((int)floor(s), (int)(bn.shape[1]) - 2);
    const int j = clamp_index((int)floor(t), (int)(bn.shape[2]) - 2);
    const int l = clamp_index((int)floor(u), (int)(bn.shape[3]) - 2);
    const Real a = s - i, b = t - j, c = u - l;
    return (Real(1.0) - a) * ((Real(1.0) - b) * ((Real(1.0) - c) * bn(n0, i, j, l) + c * bn(n0, i, j, l + 1))
                        + b * ((Real(1.0) - c) * bn(n0, i, j + 1, l) + c * bn(n0, i, j + 1, l + 1)))
         + a * ((Real(1.0) - b) * ((Real(1.0) - c) * bn(n0, i + 1, j, l) + c * bn(n0, i + 1, j, l + 1))
                + b * ((Real(1.0) - c) * bn(n0, i + 1, j + 1, l) + c * bn(n0, i + 1, j + 1, l + 1)));
}

// E and B at (q0, q1, q2): E of the finest patch containing the point, B of the base
// mesh's nodes; below a symmetry plane those of the mirror image, E_y (E_z) and the
// other two components of B changing sign.
template <typename Real>
__device__ static void fields_3d(
    Real q0, Real q1, Real q2, const Array1D<Real>& fxs, const Array1D<Real>& fys,
    const Array1D<Real>& fzs, const Array2D<long long>& patch_int,
    const Array2D<Real>& patch_real, int n_patches, const Array4D<Real>& bn,
    long long has_b, Real origin_x, Real origin_y, Real origin_z, Real h,
    Real upper_y, Real upper_z, long long mirror_y, long long mirror_z,
    long long periodic_y, long long periodic_z, Real* e, Real* b
) {
    Real s1 = Real(1.0), s2 = Real(1.0);
    if (mirror_y != 0 && q1 < origin_y) {
        q1 = Real(2.0) * origin_y - q1;
        s1 = -Real(1.0);
    }
    if (mirror_z != 0 && q2 < origin_z) {
        q2 = Real(2.0) * origin_z - q2;
        s2 = -Real(1.0);
    }
    if (periodic_y != 0) {
        const Real period = upper_y - origin_y;
        while (q1 >= upper_y) q1 -= period;
        while (q1 < origin_y) q1 += period;
    }
    if (periodic_z != 0) {
        const Real period = upper_z - origin_z;
        while (q2 >= upper_z) q2 -= period;
        while (q2 < origin_z) q2 += period;
    }
    const int pp = patch_of(q0, q1, q2, patch_real, n_patches);
    const long long nx = patch_int(pp, 0), ny = patch_int(pp, 1), nz = patch_int(pp, 2);
    const Real hp = patch_real(pp, 3);
    const Real sx = (q0 - patch_real(pp, 0)) / hp, sy = (q1 - patch_real(pp, 1)) / hp,
                 sz = (q2 - patch_real(pp, 2)) / hp;
    e[0] = trilinear(fxs, patch_int(pp, 3), nx + 1, ny, nz, sx + Real(0.5), sy, sz);
    e[1] = s1 * trilinear(fys, patch_int(pp, 4), nx, ny + 1, nz, sx, sy + Real(0.5), sz);
    e[2] = s2 * trilinear(fzs, patch_int(pp, 5), nx, ny, nz + 1, sx, sy, sz + Real(0.5));
    b[0] = b[1] = b[2] = Real(0.0);
    if (has_b != 0) {
        const Real bx = (q0 - origin_x) / h, by = (q1 - origin_y) / h, bz = (q2 - origin_z) / h;
        b[0] = s1 * s2 * node_field(bn, 0, bx, by, bz);
        b[1] = s2 * node_field(bn, 1, bx, by, bz);
        b[2] = s1 * node_field(bn, 2, bx, by, bz);
    }
}

// Boris's kick--rotate--kick over a half step (tau = qm dt / 4), relativistic with
// inv_c2 > 0: mpiparticles' block on the proper velocity.
template <typename Real>
__device__ static void boris_half(const Real* u_in, const Real* e, const Real* b,
                                  Real tau, Real inv_c2, Real* u_out) {
    Real u0 = u_in[0], u1 = u_in[1], u2 = u_in[2];
    mpiparticles_relativistic_boris(u0, u1, u2, tau * e[0], tau * e[1], tau * e[2],
                                    tau * b[0], tau * b[1], tau * b[2], inv_c2);
    u_out[0] = u0;
    u_out[1] = u1;
    u_out[2] = u2;
}

// The inverse Lorentz factor of the proper velocity u (1 for inv_c2 = 0).
template <typename Real>
__device__ static Real inverse_gamma(const Real* u, Real inv_c2) {
    return Real(1.0) / mpiparticles_lorentz_factor(u[0], u[1], u[2], inv_c2);
}

// The acceleration du/dt = qm (E + u x B / gamma) of the proper velocity u.
template <typename Real>
__device__ static void lorentz(Real qm, const Real* e, const Real* b, const Real* u,
                               Real inv_c2, Real* g) {
    const Real gi = inverse_gamma(u, inv_c2);
    g[0] = qm * (e[0] + gi * u[1] * b[2] - gi * u[2] * b[1]);
    g[1] = qm * (e[1] + gi * u[2] * b[0] - gi * u[0] * b[2]);
    g[2] = qm * (e[2] + gi * u[0] * b[1] - gi * u[1] * b[0]);
}

template <typename Real>
__global__
void trace_trajectories_3d(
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
    Array1D<Real> fzs,
    Array2D<long long> patch_int,
    Array2D<Real> patch_real,
    Array4D<Real> bn,
    long long has_b,
    Real origin_x,
    Real origin_y,
    Real origin_z,
    Real h,
    Real upper_x,
    Real upper_y,
    Real upper_z,
    long long mirror_y,
    long long mirror_z,
    long long integrator,
    Real step_fraction,
    long long max_steps,
    Array3D<long long> cells,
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
    long long has_j,
    Array2D<Real> current,
    Real inv_c2,
    long long periodic_y,
    long long periodic_z,
    Array2D<Real> solids,
    Array1D<long long> solid_electrode,
    long long n_solids
) {
    const long long m = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (m >= active.shape[0]) return;
    const int n_patches = (int)patch_int.shape[0];
    const long long nx = patch_int(n_patches - 1, 0), ny = patch_int(n_patches - 1, 1),
                    nz = patch_int(n_patches - 1, 2);
    const long long n_planes = planes.shape[0];
    const long long capacity = hits.shape[2];
    const Real period_y = upper_y - origin_y;
    const Real period_z = upper_z - origin_z;
    const long long k = active(m);
    const long long slab = m % charge.shape[0];
    const long long slot = path_slot(k);
    const long long path_capacity = paths.shape[1];
    Real xs[3] = {Real(x(0, k)), Real(x(1, k)), Real(x(2, k))};
    Real vs[3] = {Real(v(0, k)), Real(v(1, k)), Real(v(2, k))};
    // what the positions lose to rounding (float only, see advance)
    Real low[3];
    for (int d = 0; d < 3; ++d) low[d] = Real(x(d, k) - xs[d]);
    const Real qmk = qm(k);
    const Real dqk = dq(k);
    long long ns = steps(k);
    long long st = -1;
    bool have = false;  // Boris: the fields at the start are the last step's end's
    Real e[3], b[3];
    while (ns < max_steps) {
        if (!have) {
            fields_3d(xs[0], xs[1], xs[2], fxs, fys, fzs, patch_int, patch_real, n_patches, bn, has_b, origin_x, origin_y,
                      origin_z, h, upper_y, upper_z, mirror_y, mirror_z, periodic_y, periodic_z, e, b);
        }
        Real a[3];
        lorentz(qmk, e, b, vs, inv_c2, a);
        const Real gv = inverse_gamma(vs, inv_c2);
        const Real speed = gv * sqrt(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2]);
        const Real accel = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        // the spacing of the finest patch at the step's start
        Real fy0 = xs[1], fz0 = xs[2];
        if (mirror_y != 0 && fy0 < origin_y) fy0 = Real(2.0) * origin_y - fy0;
        if (mirror_z != 0 && fz0 < origin_z) fz0 = Real(2.0) * origin_z - fz0;
        if (periodic_y != 0) {
            while (fy0 >= upper_y) fy0 -= period_y;
            while (fy0 < origin_y) fy0 += period_y;
        }
        if (periodic_z != 0) {
            while (fz0 >= upper_z) fz0 -= period_z;
            while (fz0 < origin_z) fz0 += period_z;
        }
        const Real hloc = patch_real(patch_of(xs[0], fy0, fz0, patch_real, n_patches), 3);
        Real dt = -Real(1.0);
        if (speed > Real(0.0)) dt = hloc / speed;
        if (accel > Real(0.0)) {
            const Real d2 = sqrt(Real(2.0) * hloc / accel);
            if (dt < Real(0.0) || d2 < dt) dt = d2;
        }
        if (dt < Real(0.0)) dt = hloc;
        dt *= step_fraction;
        const Real hdt = Real(0.5) * dt;
        Real y[3], w[3];
        if (integrator != 0) {
            const Real tau = Real(0.5) * hdt * qmk;
            Real half[3];
            boris_half(vs, e, b, tau, inv_c2, half);
            const Real gh = inverse_gamma(half, inv_c2);
            for (int d = 0; d < 3; ++d) y[d] = advance(xs[d], dt * gh * half[d], low[d]);
            fields_3d(y[0], y[1], y[2], fxs, fys, fzs, patch_int, patch_real, n_patches, bn, has_b, origin_x, origin_y, origin_z,
                      h, upper_y, upper_z, mirror_y, mirror_z, periodic_y, periodic_z, e, b);
            boris_half(half, e, b, tau, inv_c2, w);
            have = true;
        } else {
            Real q[3], ku[3], g[3], sx[3], sv[3], ee[3], bb[3];
            for (int d = 0; d < 3; ++d) {
                sx[d] = gv * vs[d];
                sv[d] = a[d];
                q[d] = xs[d] + hdt * gv * vs[d];
                ku[d] = vs[d] + hdt * a[d];
            }
            for (int stage = 1; stage < 4; ++stage) {
                fields_3d(q[0], q[1], q[2], fxs, fys, fzs, patch_int, patch_real, n_patches, bn, has_b, origin_x, origin_y,
                          origin_z, h, upper_y, upper_z, mirror_y, mirror_z, periodic_y, periodic_z, ee, bb);
                lorentz(qmk, ee, bb, ku, inv_c2, g);
                const Real gk = inverse_gamma(ku, inv_c2);
                const Real weight = stage < 3 ? Real(2.0) : Real(1.0);
                const Real step = stage == 1 ? hdt : dt;
                for (int d = 0; d < 3; ++d) {
                    sx[d] += weight * gk * ku[d];
                    sv[d] += weight * g[d];
                }
                if (stage < 3) {
                    for (int d = 0; d < 3; ++d) {
                        q[d] = xs[d] + step * gk * ku[d];
                        ku[d] = vs[d] + step * g[d];
                    }
                }
            }
            for (int d = 0; d < 3; ++d) {
                y[d] = advance(xs[d], dt / Real(6.0) * sx[d], low[d]);
                w[d] = vs[d] + dt / Real(6.0) * sv[d];
            }
        }

        // space charge: dq dt at the Hermite midpoint, trilinear
        Real mid[3];
        const Real gw = inverse_gamma(w, inv_c2);
        for (int d = 0; d < 3; ++d) mid[d] = Real(0.5) * (xs[d] + y[d]) + dt * (gv * vs[d] - gw * w[d]) / Real(8.0);
        if (mirror_y != 0 && mid[1] < origin_y) mid[1] = Real(2.0) * origin_y - mid[1];
        if (mirror_z != 0 && mid[2] < origin_z) mid[2] = Real(2.0) * origin_z - mid[2];
        if (periodic_y != 0) {
            while (mid[1] >= upper_y) mid[1] -= period_y;
            while (mid[1] < origin_y) mid[1] += period_y;
        }
        if (periodic_z != 0) {
            while (mid[2] >= upper_z) mid[2] -= period_z;
            while (mid[2] < origin_z) mid[2] += period_z;
        }
        const int pp = patch_of(mid[0], mid[1], mid[2], patch_real, n_patches);
        const int n[3] = {(int)patch_int(pp, 0), (int)patch_int(pp, 1), (int)patch_int(pp, 2)};
        const Real origin[3] = {patch_real(pp, 0), patch_real(pp, 1), patch_real(pp, 2)};
        const Real hp = patch_real(pp, 3);
        int idx[3];
        Real frac[3];
        for (int d = 0; d < 3; ++d) {
            const Real s = (mid[d] - origin[d]) / hp;
            idx[d] = (int)floor(s);
            frac[d] = s - idx[d];
            if (idx[d] < 0) {
                frac[d] = Real(0.0);
                idx[d] = 0;
            } else if (idx[d] >= n[d] - 1) {
                frac[d] = Real(1.0);
                idx[d] = n[d] - 2;
            }
        }
        const Real deposit = dqk * dt;
        const long long c = patch_int(pp, 7) + ((long long)idx[0] * n[1] + idx[1]) * n[2] + idx[2];
        for (int di = 0; di < 2; ++di) {
            const Real wi = di ? frac[0] : Real(1.0) - frac[0];
            for (int dj = 0; dj < 2; ++dj) {
                const Real wj = dj ? frac[1] : Real(1.0) - frac[1];
                for (int dk = 0; dk < 2; ++dk) {
                    const Real wk = dk ? frac[2] : Real(1.0) - frac[2];
                    cunumpy_atomic_add(&charge(slab, c + (long long)di * n[1] * n[2] + dj * n[2] + dk),
                                       wi * wj * wk * deposit);
                }
            }
        }
        if (has_j != 0) {
            // the current element dq (x' - x), on the base mesh
            Real jd[3];
            for (int d = 0; d < 3; ++d) jd[d] = dqk * (y[d] - xs[d]);
            if (mirror_y != 0 && Real(0.5) * (xs[1] + y[1]) < origin_y) jd[1] = -jd[1];
            if (mirror_z != 0 && Real(0.5) * (xs[2] + y[2]) < origin_z) jd[2] = -jd[2];
            const int nb[3] = {(int)nx, (int)ny, (int)nz};
            const Real ob[3] = {origin_x, origin_y, origin_z};
            int bidx[3];
            Real bfrac[3];
            for (int d = 0; d < 3; ++d) {
                const Real s = (mid[d] - ob[d]) / h;
                bidx[d] = (int)floor(s);
                bfrac[d] = s - bidx[d];
                if (bidx[d] < 0) {
                    bfrac[d] = Real(0.0);
                    bidx[d] = 0;
                } else if (bidx[d] >= nb[d] - 1) {
                    bfrac[d] = Real(1.0);
                    bidx[d] = nb[d] - 2;
                }
            }
            const long long nodes = nx * ny * nz;
            const long long cb = (bidx[0] * ny + bidx[1]) * nz + bidx[2];
            for (int comp = 0; comp < 3; ++comp) {
                for (int di = 0; di < 2; ++di) {
                    const Real wi = di ? bfrac[0] : Real(1.0) - bfrac[0];
                    for (int dj = 0; dj < 2; ++dj) {
                        const Real wj = dj ? bfrac[1] : Real(1.0) - bfrac[1];
                        for (int dk = 0; dk < 2; ++dk) {
                            const Real wk = dk ? bfrac[2] : Real(1.0) - bfrac[2];
                            cunumpy_atomic_add(&current(m % current.shape[0], comp * nodes + cb + di * ny * nz + dj * nz + dk),
                                               wi * wj * wk * jd[comp]);
                        }
                    }
                }
            }
        }
        ns += 1;

        for (long long p = 0; p < n_planes; ++p) {
            const Real xp = planes(p);
            const Real before = xs[0] - xp, after = y[0] - xp;
            if ((before < Real(0.0)) != (after < Real(0.0))) {
                const Real s = before / (before - after);
                const long long cc = counts(k, p);
                if (cc < capacity) {
                    Real hy = xs[1] + s * (y[1] - xs[1]);
                    Real hz = xs[2] + s * (y[2] - xs[2]);
                    if (periodic_y != 0) {
                        while (hy >= upper_y) hy -= period_y;
                        while (hy < origin_y) hy += period_y;
                    }
                    if (periodic_z != 0) {
                        while (hz >= upper_z) hz -= period_z;
                        while (hz < origin_z) hz += period_z;
                    }
                    hits(k, p, cc, 0) = xp;
                    hits(k, p, cc, 1) = hy;
                    hits(k, p, cc, 2) = hz;
                    hits(k, p, cc, 3) = gv * vs[0] + s * (gw * w[0] - gv * vs[0]);
                    hits(k, p, cc, 4) = gv * vs[1] + s * (gw * w[1] - gv * vs[1]);
                    hits(k, p, cc, 5) = gv * vs[2] + s * (gw * w[2] - gv * vs[2]);
                    hits(k, p, cc, 6) = after >= Real(0.0) ? Real(1.0) : -Real(1.0);
                    hits(k, p, cc, 7) = Real(ns);
                }
                counts(k, p) = cc + 1;
            }
        }
        if (periodic_y != 0) {
            while (y[1] >= upper_y) y[1] -= period_y;
            while (y[1] < origin_y) y[1] += period_y;
        }
        if (periodic_z != 0) {
            while (y[2] >= upper_z) y[2] -= period_z;
            while (y[2] < origin_z) y[2] += period_z;
        }
        for (int d = 0; d < 3; ++d) {
            xs[d] = y[d];
            vs[d] = w[d];
        }

        // the end of the step: off the mesh or in an electrode
        const Real px = xs[0];
        Real py = xs[1], pz = xs[2];
        if (mirror_y != 0 && py < origin_y) py = Real(2.0) * origin_y - py;
        if (mirror_z != 0 && pz < origin_z) pz = Real(2.0) * origin_z - pz;
        if (slot >= 0) {
            const long long cc = path_count(slot);
            if (cc < path_capacity) {
                paths(slot, cc, 0) = px;
                paths(slot, cc, 1) = py;
                paths(slot, cc, 2) = pz;
            }
            path_count(slot) = cc + 1;
        }
        if (px >= upper_x) {
            st = 0;
        } else if (px < origin_x) {
            st = 1;
        } else if ((periodic_y == 0 && (py > upper_y || py < origin_y)) ||
                   (periodic_z == 0 && (pz > upper_z || pz < origin_z))) {
            st = 2;
        } else {
            const int i = min((int)((px - origin_x) / h), (int)nx - 2);
            const int j = min((int)((py - origin_y) / h), (int)ny - 2);
            const int l = min((int)((pz - origin_z) / h), (int)nz - 2);
            const long long cell = cells(i, j, l);
            if (cell >= 0) {
                const int parts = (int)refine;
                const int si = clamp_index((int)(((px - origin_x) / h - i) * parts), parts - 1);
                const int sj = clamp_index((int)(((py - origin_y) / h - j) * parts), parts - 1);
                const int sk = clamp_index((int)(((pz - origin_z) / h - l) * parts), parts - 1);
                const long long en = subcells(((cell * refine + si) * refine + sj) * refine + sk);
                if (en >= 0) {
                    st = 3;
                    electrode(k) = en;
                } else if (en == -2 && n_solids == 0) {
                    st = -2;
                } else if (en == -2) {
                    const long long row = simgeometry_containing_record(solids, n_solids, px, py, pz);
                    if (row >= 0) {
                        st = 3;
                        electrode(k) = solid_electrode(row);
                    }
                }
            }
        }
        if (st != -1) break;
    }
    if (st == -1) st = 4;
    x(0, k) = (double)xs[0] + low[0];
    x(1, k) = (double)xs[1] + low[1];
    x(2, k) = (double)xs[2] + low[2];
    v(0, k) = vs[0];
    v(1, k) = vs[1];
    v(2, k) = vs[2];
    steps(k) = ns;
    status(k) = st;
}
