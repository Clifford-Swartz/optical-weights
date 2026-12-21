// fast_optics_gfx1100.cu — Fused Bare-Metal RDNA3 (gfx1100) Narrow-Edge Quadrature (Forward + Deterministic Backward)
//
// Replaces 8.4M-element 6-D intermediate tensor allocations and 8 autograd slice-add clones per plate
// with register-resident 8-point 1-D + 8x8-point 2-D Gauss-Legendre integration and a zero-atomic,
// bitwise-deterministic 3x3 reflected-neighborhood adjoint gather.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#define FO_GLOBAL __attribute__((address_space(1)))
#else
#define FO_GLOBAL
#endif

template<typename T>
__device__ __forceinline__ const FO_GLOBAL T* as_gptr(const T* p) {
    return (const FO_GLOBAL T*)p;
}

__device__ __forceinline__ int refl_idx(int i, int p) {
    return (i < 0) ? 1 : ((i >= p) ? (p - 2) : i);
}

__device__ __forceinline__ void fast_sincos(float x, float* s, float* c) {
    __sincosf(x, s, c);
}

__device__ __forceinline__ void fast_sincos(double x, double* s, double* c) {
    sincos(x, s, c);
}

template<typename T, int MAX_Q = 16>
__global__ void __launch_bounds__(256) k_narrow_edges_fwd(
    const T* __restrict__ pix_in,
    const T* __restrict__ u_in,
    const T* __restrict__ w_in,
    T* __restrict__ out_c2, // interleaved (re, im) of shape [B, p*os, p*os, 2]
    T scale_e,
    int B,
    int p,
    int os,
    int quad
) {
    const FO_GLOBAL T* pix = as_gptr(pix_in);
    int px = (int)(blockIdx.x * 16 + threadIdx.x);
    int py = (int)(blockIdx.y * 16 + threadIdx.y);
    int b  = (int)blockIdx.z;
    if (b >= B || py >= p || px >= p) return;

    T u[MAX_Q], w[MAX_Q];
    for (int q = 0; q < quad; ++q) {
        u[q] = u_in[q];
        w[q] = w_in[q];
    }

    const FO_GLOBAL T* pb = pix + (size_t)b * p * p;
    int ym = refl_idx(py - 1, p), yp = refl_idx(py + 1, p);
    int xm = refl_idx(px - 1, p), xp = refl_idx(px + 1, p);

    T a     = pb[py * p + px];
    T nb[4] = { pb[py * p + xm], pb[py * p + xp], pb[ym * p + px], pb[yp * p + px] };
    T dc[4] = { pb[ym * p + xm], pb[ym * p + xp], pb[yp * p + xm], pb[yp * p + xp] };

    T base_r, base_i;
    fast_sincos(a, &base_i, &base_r);

    T ev_r[4][MAX_Q], ev_i[4][MAX_Q];
    T eint_r[4] = {0, 0, 0, 0};
    T eint_i[4] = {0, 0, 0, 0};

    for (int e = 0; e < 4; ++e) {
        T diff = nb[e] - a;
        for (int q = 0; q < quad; ++q) {
            T sr, si;
            fast_sincos(a + diff * u[q], &si, &sr);
            ev_r[e][q] = sr;
            ev_i[e][q] = si;
            eint_r[e] += (sr - base_r) * w[q];
            eint_i[e] += (si - base_i) * w[q];
        }
        eint_r[e] *= scale_e;
        eint_i[e] *= scale_e;
    }

    const int cx_idx[4] = {0, 1, 0, 1};
    const int cy_idx[4] = {2, 2, 3, 3};
    T scale_c = scale_e * scale_e;
    T cint_r[4] = {0, 0, 0, 0};
    T cint_i[4] = {0, 0, 0, 0};

    for (int c = 0; c < 4; ++c) {
        int ex = cx_idx[c], ey = cy_idx[c];
        T b_nb = nb[ex], c_nb = nb[ey], d_nb = dc[c];
        T dba = b_nb - a, dca = c_nb - a, dd = d_nb - b_nb - c_nb + a;
        T acc_r = 0, acc_i = 0;
        for (int i = 0; i < quad; ++i) {
            T ui = u[i], wi = w[i];
            T p_i = a + dba * ui;
            T s_i = dca + dd * ui;
            T ex_r = ev_r[ex][i], ex_i = ev_i[ex][i];
            for (int j = 0; j < quad; ++j) {
                T sr, si;
                fast_sincos(p_i + s_i * u[j], &si, &sr);
                T vr = sr - ex_r - ev_r[ey][j] + base_r;
                T vi = si - ex_i - ev_i[ey][j] + base_i;
                T wij = wi * w[j];
                acc_r += vr * wij;
                acc_i += vi * wij;
            }
        }
        cint_r[c] = acc_r * scale_c;
        cint_i[c] = acc_i * scale_c;
    }

    int pos = p * os;
    size_t out_base = (size_t)b * pos * pos;
    int y0 = py * os, x0 = px * os;
    for (int cy = 0; cy < os; ++cy) {
        for (int cx = 0; cx < os; ++cx) {
            T vr = base_r, vi = base_i;
            if (cx == 0)      { vr += eint_r[0]; vi += eint_i[0]; }
            if (cx == os - 1) { vr += eint_r[1]; vi += eint_i[1]; }
            if (cy == 0)      { vr += eint_r[2]; vi += eint_i[2]; }
            if (cy == os - 1) { vr += eint_r[3]; vi += eint_i[3]; }
            if (cy == 0      && cx == 0)      { vr += cint_r[0]; vi += cint_i[0]; }
            if (cy == 0      && cx == os - 1) { vr += cint_r[1]; vi += cint_i[1]; }
            if (cy == os - 1 && cx == 0)      { vr += cint_r[2]; vi += cint_i[2]; }
            if (cy == os - 1 && cx == os - 1) { vr += cint_r[3]; vi += cint_i[3]; }
            size_t idx2 = (out_base + (size_t)(y0 + cy) * pos + (x0 + cx)) * 2;
            out_c2[idx2 + 0] = vr;
            out_c2[idx2 + 1] = vi;
        }
    }
}

template<typename T, int MAX_Q = 16>
__global__ void __launch_bounds__(256) k_narrow_edges_bwd_local(
    const T* __restrict__ pix_in,
    const T* __restrict__ gout_c2_in, // [B, p*os, p*os, 2]
    const T* __restrict__ u_in,
    const T* __restrict__ w_in,
    T* __restrict__ local_g9,         // [B, p, p, 9] ordered (dy+1)*3 + (dx+1)
    T scale_e,
    int B,
    int p,
    int os,
    int quad
) {
    const FO_GLOBAL T* pix = as_gptr(pix_in);
    const FO_GLOBAL T* gout = as_gptr(gout_c2_in);
    int px = (int)(blockIdx.x * 16 + threadIdx.x);
    int py = (int)(blockIdx.y * 16 + threadIdx.y);
    int b  = (int)blockIdx.z;
    if (b >= B || py >= p || px >= p) return;

    T u[MAX_Q], w[MAX_Q];
    T w_sum = 0;
    for (int q = 0; q < quad; ++q) {
        u[q] = u_in[q];
        w[q] = w_in[q];
        w_sum += w[q];
    }

    int pos = p * os;
    const FO_GLOBAL T* gb = gout + ((size_t)b * pos * pos) * 2;
    int y0 = py * os, x0 = px * os;

    T sum_all_r = 0, sum_all_i = 0;
    T col_l_r = 0, col_l_i = 0, col_r_r = 0, col_r_i = 0;
    T row_u_r = 0, row_u_i = 0, row_d_r = 0, row_d_i = 0;
    T gc_r[4] = {0, 0, 0, 0}, gc_i[4] = {0, 0, 0, 0};

    for (int cy = 0; cy < os; ++cy) {
        for (int cx = 0; cx < os; ++cx) {
            size_t idx2 = ((size_t)(y0 + cy) * pos + (x0 + cx)) * 2;
            T gr = gb[idx2 + 0], gi = gb[idx2 + 1];
            sum_all_r += gr; sum_all_i += gi;
            if (cx == 0)      { col_l_r += gr; col_l_i += gi; }
            if (cx == os - 1) { col_r_r += gr; col_r_i += gi; }
            if (cy == 0)      { row_u_r += gr; row_u_i += gi; }
            if (cy == os - 1) { row_d_r += gr; row_d_i += gi; }
            if (cy == 0      && cx == 0)      { gc_r[0] += gr; gc_i[0] += gi; }
            if (cy == 0      && cx == os - 1) { gc_r[1] += gr; gc_i[1] += gi; }
            if (cy == os - 1 && cx == 0)      { gc_r[2] += gr; gc_i[2] += gi; }
            if (cy == os - 1 && cx == os - 1) { gc_r[3] += gr; gc_i[3] += gi; }
        }
    }

    const FO_GLOBAL T* pb = pix + (size_t)b * p * p;
    int ym = refl_idx(py - 1, p), yp = refl_idx(py + 1, p);
    int xm = refl_idx(px - 1, p), xp = refl_idx(px + 1, p);

    T a     = pb[py * p + px];
    T nb[4] = { pb[py * p + xm], pb[py * p + xp], pb[ym * p + px], pb[yp * p + px] };
    T dc[4] = { pb[ym * p + xm], pb[ym * p + xp], pb[yp * p + xm], pb[yp * p + xp] };

    // 9 slots: 0:(-1,-1), 1:(-1,0), 2:(-1,+1), 3:(0,-1), 4:(0,0), 5:(0,+1), 6:(+1,-1), 7:(+1,0), 8:(+1,+1)
    T g9[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    T scale_c = scale_e * scale_e;

    T base_r, base_i;
    fast_sincos(a, &base_i, &base_r);
    T c_sum_r = gc_r[0] + gc_r[1] + gc_r[2] + gc_r[3];
    T c_sum_i = gc_i[0] + gc_i[1] + gc_i[2] + gc_i[3];
    T e_sum_r = col_l_r + col_r_r + row_u_r + row_d_r;
    T e_sum_i = col_l_i + col_r_i + row_u_i + row_d_i;
    T gb_r = sum_all_r - (scale_e * w_sum) * e_sum_r + (scale_c * w_sum * w_sum) * c_sum_r;
    T gb_i = sum_all_i - (scale_e * w_sum) * e_sum_i + (scale_c * w_sum * w_sum) * c_sum_i;
    g9[4] += -gb_r * base_i + gb_i * base_r;

    // 4 edges: 0 -> slot 3 (0,-1), 1 -> slot 5 (0,+1), 2 -> slot 1 (-1,0), 3 -> slot 7 (+1,0)
    const int e_slot[4] = {3, 5, 1, 7};
    const T strip_r[4]  = {col_l_r, col_r_r, row_u_r, row_d_r};
    const T strip_i[4]  = {col_l_i, col_r_i, row_u_i, row_d_i};
    const T ecorn_r[4]  = {gc_r[0] + gc_r[2], gc_r[1] + gc_r[3], gc_r[0] + gc_r[1], gc_r[2] + gc_r[3]};
    const T ecorn_i[4]  = {gc_i[0] + gc_i[2], gc_i[1] + gc_i[3], gc_i[0] + gc_i[1], gc_i[2] + gc_i[3]};

    for (int e = 0; e < 4; ++e) {
        T ge_r = scale_e * strip_r[e] - (scale_c * w_sum) * ecorn_r[e];
        T ge_i = scale_e * strip_i[e] - (scale_c * w_sum) * ecorn_i[e];
        T diff = nb[e] - a;
        T acc_a = 0, acc_nb = 0;
        for (int q = 0; q < quad; ++q) {
            T uq = u[q], wq = w[q];
            T sr, si;
            fast_sincos(a + diff * uq, &si, &sr);
            T dph = (-ge_r * si + ge_i * sr) * wq;
            acc_a  += (T(1) - uq) * dph;
            acc_nb += uq * dph;
        }
        g9[4]         += acc_a;
        g9[e_slot[e]] += acc_nb;
    }

    // 4 corners: 0 -> (-1,-1) [x:3, y:1, xy:0], 1 -> (-1,+1) [x:5, y:1, xy:2],
    //            2 -> (+1,-1) [x:3, y:7, xy:6], 3 -> (+1,+1) [x:5, y:7, xy:8]
    const int cx_idx[4]  = {0, 1, 0, 1};
    const int cy_idx[4]  = {2, 2, 3, 3};
    const int sx_slot[4] = {3, 5, 3, 5};
    const int sy_slot[4] = {1, 1, 7, 7};
    const int sc_slot[4] = {0, 2, 6, 8};

    for (int c = 0; c < 4; ++c) {
        T gr = gc_r[c] * scale_c, gi = gc_i[c] * scale_c;
        if (gr == T(0) && gi == T(0)) continue;
        T b_nb = nb[cx_idx[c]], c_nb = nb[cy_idx[c]], d_nb = dc[c];
        T dba = b_nb - a, dca = c_nb - a, dd = d_nb - b_nb - c_nb + a;
        T da = 0, db = 0, dc_acc = 0, dd_acc = 0;
        for (int i = 0; i < quad; ++i) {
            T ui = u[i], om_ui = T(1) - ui, wi = w[i];
            T p_i = a + dba * ui;
            T s_i = dca + dd * ui;
            for (int j = 0; j < quad; ++j) {
                T uj = u[j], om_uj = T(1) - uj;
                T sr, si;
                fast_sincos(p_i + s_i * uj, &si, &sr);
                T dph = (-gr * si + gi * sr) * (wi * w[j]);
                da     += (om_ui * om_uj) * dph;
                db     += (ui * om_uj) * dph;
                dc_acc += (om_ui * uj) * dph;
                dd_acc += (ui * uj) * dph;
            }
        }
        g9[4]          += da;
        g9[sx_slot[c]] += db;
        g9[sy_slot[c]] += dc_acc;
        g9[sc_slot[c]] += dd_acc;
    }

    size_t g_base = ((size_t)b * p * p + (size_t)py * p + px) * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        local_g9[g_base + k] = g9[k];
    }
}

template<typename T>
__global__ void __launch_bounds__(256) k_narrow_edges_bwd_gather(
    const T* __restrict__ local_g9_in,
    T* __restrict__ gpix_out,
    int B,
    int p
) {
    const FO_GLOBAL T* local_g9 = as_gptr(local_g9_in);
    int x = (int)(blockIdx.x * 16 + threadIdx.x);
    int y = (int)(blockIdx.y * 16 + threadIdx.y);
    int b = (int)blockIdx.z;
    if (b >= B || y >= p || x >= p) return;

    int py_lo = (y > 0) ? (y - 1) : 0;
    int py_hi = (y + 1 < p) ? (y + 1) : (p - 1);
    int px_lo = (x > 0) ? (x - 1) : 0;
    int px_hi = (x + 1 < p) ? (x + 1) : (p - 1);

    T acc = 0;
    const FO_GLOBAL T* gb = local_g9 + (size_t)b * p * p * 9;
    for (int py = py_lo; py <= py_hi; ++py) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (refl_idx(py + dy, p) != y) continue;
            for (int px = px_lo; px <= px_hi; ++px) {
                const FO_GLOBAL T* cell = gb + ((size_t)py * p + px) * 9;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (refl_idx(px + dx, p) == x) {
                        acc += cell[(dy + 1) * 3 + (dx + 1)];
                    }
                }
            }
        }
    }
    gpix_out[(size_t)b * p * p + (size_t)y * p + x] = acc;
}

extern "C" {

int fast_narrow_edges_fwd_f32(
    const float* pix, const float* u, const float* w, float* out_c2,
    float scale_e, int B, int p, int os, int quad, void* stream_ptr
) {
    if (quad < 1 || quad > 16 || p < 2 || os < 1 || B < 1) return 1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    dim3 grid((p + 15) / 16, (p + 15) / 16, B);
    k_narrow_edges_fwd<float, 16><<<grid, dim3(16, 16), 0, stream>>>(pix, u, w, out_c2, scale_e, B, p, os, quad);
    return (hipGetLastError() == hipSuccess) ? 0 : 2;
}

int fast_narrow_edges_bwd_f32(
    const float* pix, const float* gout_c2, const float* u, const float* w,
    float* local_g9, float* gpix,
    float scale_e, int B, int p, int os, int quad, void* stream_ptr
) {
    if (quad < 1 || quad > 16 || p < 2 || os < 1 || B < 1) return 1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    dim3 grid((p + 15) / 16, (p + 15) / 16, B);
    k_narrow_edges_bwd_local<float, 16><<<grid, dim3(16, 16), 0, stream>>>(pix, gout_c2, u, w, local_g9, scale_e, B, p, os, quad);
    k_narrow_edges_bwd_gather<float><<<grid, dim3(16, 16), 0, stream>>>(local_g9, gpix, B, p);
    return (hipGetLastError() == hipSuccess) ? 0 : 2;
}

int fast_narrow_edges_fwd_f64(
    const double* pix, const double* u, const double* w, double* out_c2,
    double scale_e, int B, int p, int os, int quad, void* stream_ptr
) {
    if (quad < 1 || quad > 16 || p < 2 || os < 1 || B < 1) return 1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    dim3 grid((p + 15) / 16, (p + 15) / 16, B);
    k_narrow_edges_fwd<double, 16><<<grid, dim3(16, 16), 0, stream>>>(pix, u, w, out_c2, scale_e, B, p, os, quad);
    return (hipGetLastError() == hipSuccess) ? 0 : 2;
}

int fast_narrow_edges_bwd_f64(
    const double* pix, const double* gout_c2, const double* u, const double* w,
    double* local_g9, double* gpix,
    double scale_e, int B, int p, int os, int quad, void* stream_ptr
) {
    if (quad < 1 || quad > 16 || p < 2 || os < 1 || B < 1) return 1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    dim3 grid((p + 15) / 16, (p + 15) / 16, B);
    k_narrow_edges_bwd_local<double, 16><<<grid, dim3(16, 16), 0, stream>>>(pix, gout_c2, u, w, local_g9, scale_e, B, p, os, quad);
    k_narrow_edges_bwd_gather<double><<<grid, dim3(16, 16), 0, stream>>>(local_g9, gpix, B, p);
    return (hipGetLastError() == hipSuccess) ? 0 : 2;
}

} // extern "C"
