// ozaki2_gfx1100.cu — Bare-Metal RDNA3 (gfx1100) Wave32 INT8-WMMA Ozaki-II DGEMM & Caday-2M ZGEMM
//
// Architecture (RX 7900 XTX, 96 CUs, Wave32, 96 MB Infinity Cache, ROCm 7.14 LLVM 23):
//   - Real FP64 DGEMM: S = 15 pairwise-coprime odd moduli (255..193, log2(P) = 116.76 bits).
//   - Complex128 ZGEMM: Caday-2M Gaussian-integer scheme (S = 15 moduli with all prime factors = 1 mod 4:
//     241..101, log2(P) = 111.08 bits), admitting r_s^2 = -1 (mod p_s) so complex multiply reduces from
//     4S = 60 to 2S = 30 real INT8 WMMA GEMMs with zero floating-point cancellation.
//   - Parallel-Modulus 1-Byte Residue Decoupling: blockIdx.y = 0..14 executes all 15 moduli concurrently
//     with zero 128-bit CRT VGPR pressure inside the WMMA loop (0 spills, 4 blocks/CU = 32 waves/CU active),
//     emitting normalized 1-byte (DGEMM) or 2-byte uchar2 (ZGEMM) CRT residues hot in the 96 MB Infinity Cache,
//     followed by a single 128-bit sticky-bit RNE IEEE-754 FP64 CRT reconstruction kernel.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if defined(__HIP_DEVICE_COMPILE__)
#define OZ_GLOBAL __attribute__((address_space(1)))
#else
#define OZ_GLOBAL
#endif

template<typename T>
__device__ __forceinline__ const OZ_GLOBAL T* as_gptr(const T* p) {
    return (const OZ_GLOBAL T*)p;
}

using v4i32_amd = int32_t __attribute__((ext_vector_type(4)));
using v8i32_amd = int32_t __attribute__((ext_vector_type(8)));
using uint128_t = unsigned __int128;

struct dcomplex {
    double re;
    double im;
};

struct ModTableHost {
    uint32_t p[16];
    uint32_t root[16];
    uint64_t p_barrett40[16];
    uint32_t w_lo[16];
    uint32_t w_hi[16];
    uint32_t neg64[16];
    uint32_t k_re[16];
    uint32_t k_im[16];
    uint32_t M_words[16][4];
    uint32_t P_words[4];
    uint32_t P_half_words[4];
    uint32_t K32_quot;
    uint32_t top_shift;
    uint32_t mulhi_rshift;
    double   half_log2_P;
};

__constant__ ModTableHost c_tab_real;
__constant__ ModTableHost c_tab_cplx;

static constexpr int OZ_NUM_MOD = 15;
static constexpr int OZ_MAX_K   = 131072; // Safe bound for exact INT32 WMMA accumulation (127^2 * K < 2^31 - 1)

enum OzStatus : int {
    OZ_OK              = 0,
    OZ_ERR_INVALID_ARG = 1,
    OZ_ERR_K_TOO_LARGE = 2,
    OZ_ERR_WORKSPACE   = 3,
    OZ_ERR_HIP         = 4,
};

static uint32_t mod_inv_u32(uint32_t a, uint32_t m) {
    int64_t t = 0, newt = 1, r = m, newr = a % m;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (t < 0) t += m;
    return (uint32_t)t;
}

static ModTableHost build_table(const uint32_t mods[16], bool is_complex) {
    ModTableHost t{};
    uint128_t P = 1;
    for (int s = 0; s < 16; ++s) { t.p[s] = mods[s]; P *= (uint128_t)mods[s]; }
    for (int w = 0; w < 4; ++w) {
        t.P_words[w] = (uint32_t)(P >> (32 * w));
        t.P_half_words[w] = (uint32_t)(((P + 1) >> 1) >> (32 * w));
    }
    int p_bits = 0;
    { uint128_t tmp = P; while (tmp > 0) { ++p_bits; tmp >>= 1; } }
    uint32_t ts = (uint32_t)(p_bits - 28);
    auto div_pow2_by_P = [&](uint32_t exp2) -> uint64_t {
        uint128_t rem = 0; uint64_t q = 0;
        for (int b = (int)exp2; b >= 0; --b) {
            rem <<= 1;
            if (b == (int)exp2) rem |= 1;
            if (rem >= P) { rem -= P; if (b < 64) q |= (1ULL << b); }
        }
        return q;
    };
    uint32_t rsh = 27;
    uint64_t k_cand = div_pow2_by_P(ts + 32 + rsh);
    if (k_cand >= (1ULL << 32)) { rsh = 26; k_cand = div_pow2_by_P(ts + 32 + rsh); }
    t.top_shift = ts; t.mulhi_rshift = rsh; t.K32_quot = (uint32_t)k_cand;
    t.half_log2_P = 0.5 * (std::log2((double)P) - 1.0) - 1.5;

    for (int s = 0; s < 16; ++s) {
        uint32_t p = mods[s];
        t.p_barrett40[s] = (1ULL << 40) / p;
        uint32_t r[9]; r[0] = 1U % p;
        for (int i = 1; i <= 8; ++i) r[i] = (r[i - 1] << 8) % p;
        t.w_lo[s] = r[0] | (r[1] << 8) | (r[2] << 16) | (r[3] << 24);
        t.w_hi[s] = r[4] | (r[5] << 8) | (r[6] << 16) | (r[7] << 24);
        t.neg64[s] = (p - r[8]) % p;

        uint128_t Ms = P / p;
        for (int w = 0; w < 4; ++w) t.M_words[s][w] = (uint32_t)(Ms >> (32 * w));
        uint32_t inv_ms = mod_inv_u32((uint32_t)(Ms % p), p);

        if (!is_complex) {
            t.root[s] = 0; t.k_re[s] = inv_ms; t.k_im[s] = 0;
        } else {
            uint32_t rt = 0;
            for (uint32_t c = 1; c <= p / 2; ++c) if ((c * c + 1) % p == 0) { rt = c; break; }
            t.root[s] = rt;
            uint32_t inv2 = (p + 1) / 2;
            t.k_re[s] = (inv2 * inv_ms) % p;
            t.k_im[s] = (((inv2 * mod_inv_u32(rt, p)) % p) * inv_ms) % p;
        }
    }
    return t;
}

__device__ __forceinline__ uint32_t barrett_mod_u24(uint32_t u, uint32_t p, uint64_t b40) {
    uint32_t q = (uint32_t)((uint64_t(u) * b40) >> 40);
    uint32_t r = u - q * p;
    return (r >= p) ? (r - p) : r;
}

__device__ __forceinline__ uint32_t mod_i64_udot4(int64_t x, uint32_t p, uint64_t b40,
                                                  uint32_t w_lo, uint32_t w_hi, uint32_t neg64) {
    uint64_t ux = (uint64_t)x;
    uint32_t acc = (x < 0) ? neg64 : 0U;
    acc = __builtin_amdgcn_udot4((uint32_t)ux, w_lo, acc, false);
    acc = __builtin_amdgcn_udot4((uint32_t)(ux >> 32), w_hi, acc, false);
    return barrett_mod_u24(acc, p, b40);
}

__device__ __forceinline__ uint32_t mod_i32_signed(int32_t x, uint32_t p, uint64_t b40, uint32_t w_lo, uint32_t neg32) {
    uint32_t acc = (x < 0) ? neg32 : 0U;
    acc = __builtin_amdgcn_udot4((uint32_t)x, w_lo, acc, false);
    return barrett_mod_u24(acc, p, b40);
}

__device__ __forceinline__ void acc_u128_mul_u8(uint32_t acc[4], uint32_t u8, const uint32_t Mw[4]) {
    uint64_t t0 = uint64_t(acc[0]) + uint64_t(u8) * Mw[0]; acc[0] = (uint32_t)t0;
    uint64_t t1 = uint64_t(acc[1]) + uint64_t(u8) * Mw[1] + (t0 >> 32); acc[1] = (uint32_t)t1;
    uint64_t t2 = uint64_t(acc[2]) + uint64_t(u8) * Mw[2] + (t1 >> 32); acc[2] = (uint32_t)t2;
    acc[3] = acc[3] + u8 * Mw[3] + (uint32_t)(t2 >> 32);
}

__device__ __forceinline__ double finalize_crt_u128(const uint32_t acc[4], const ModTableHost& tab, int total_sft) {
    uint128_t Sigma = (uint128_t(acc[0])) | (uint128_t(acc[1]) << 32) |
                      (uint128_t(acc[2]) << 64) | (uint128_t(acc[3]) << 96);
    uint128_t P  = (uint128_t(tab.P_words[0])) | (uint128_t(tab.P_words[1]) << 32) |
                   (uint128_t(tab.P_words[2]) << 64) | (uint128_t(tab.P_words[3]) << 96);
    uint128_t Ph = (uint128_t(tab.P_half_words[0])) | (uint128_t(tab.P_half_words[1]) << 32) |
                   (uint128_t(tab.P_half_words[2]) << 64) | (uint128_t(tab.P_half_words[3]) << 96);

    uint32_t s_top = (uint32_t)(Sigma >> tab.top_shift);
    uint32_t q = __umulhi(s_top, tab.K32_quot) >> tab.mulhi_rshift;
    Sigma -= uint128_t(q) * P;
    if (Sigma >= P) Sigma -= P;

    bool neg = (Sigma >= Ph);
    uint128_t mag = neg ? (P - Sigma) : Sigma;
    uint64_t lo = (uint64_t)mag, hi = (uint64_t)(mag >> 64);
    double val;
    if (hi == 0ULL) {
        val = (double)lo;
    } else {
        int lz = __clzll(hi);
        int sh = 64 - lz;
        uint64_t top64 = (hi << lz) | (lo >> sh);
        uint64_t sticky = ((lo << lz) != 0ULL) ? 1ULL : 0ULL;
        val = scalbn((double)(top64 | sticky), sh);
    }
    return scalbn(neg ? -val : val, -total_sft);
}

__device__ __forceinline__ int16_t clamp_sft_from_norm(double half_log2_P, int e_scale, double sum2) {
    if (!(sum2 > 0.0) || !isfinite(sum2)) return 0;
    double log2_nrm = (double)e_scale + 0.5 * log2(sum2);
    int sft = (int)floor(half_log2_P - log2_nrm);
    if (sft > 2000) sft = 2000;
    if (sft < -2000) sft = -2000;
    return (int16_t)sft;
}

// ============================================================================
// Dynamic-Range-Safe Row/Col Scaling & Modular Tile Packing
// ============================================================================
__global__ void __launch_bounds__(256) k_oz2_row_sft_d(
    const double* __restrict__ A_in, int M, int K, int16_t* __restrict__ sftA
) {
    const OZ_GLOBAL double* A = as_gptr(A_in);
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = (size_t)row * K;
    double sum2 = 0.0, amax = 0.0;
    for (int k = threadIdx.x; k < K; k += 256) {
        double v = A[base + k];
        amax = fmax(amax, fabs(v));
        sum2 += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor(sum2, off, 32);
        amax = fmax(amax, __shfl_xor(amax, off, 32));
    }
    __shared__ double s_red[8];
    __shared__ double s_max[8];
    __shared__ int s_exp;
    if ((threadIdx.x & 31) == 0) {
        s_red[threadIdx.x >> 5] = sum2;
        s_max[threadIdx.x >> 5] = amax;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        double m = s_max[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmax(m, __shfl_xor(m, off, 32));
        if (threadIdx.x == 0) {
            int e = 0;
            if (m > 0.0 && isfinite(m) && (m < 1e-140 || m > 1e140)) frexp(m, &e);
            s_exp = e;
        }
    }
    __syncthreads();
    int e_scale = s_exp;
    if (e_scale != 0) {
        double s2 = 0.0;
        for (int k = threadIdx.x; k < K; k += 256) {
            double v = scalbn(A[base + k], -e_scale);
            s2 += v * v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor(s2, off, 32);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = s2;
        __syncthreads();
    }
    if (threadIdx.x < 8) {
        double v = s_red[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (threadIdx.x == 0) sftA[row] = clamp_sft_from_norm(c_tab_real.half_log2_P, e_scale, v);
    }
}

__global__ void __launch_bounds__(256) k_oz2_col_sft_d(
    const double* __restrict__ B_in, int K, int N, int16_t* __restrict__ sftB
) {
    const OZ_GLOBAL double* B = as_gptr(B_in);
    __shared__ double s_sum[16][17];
    __shared__ double s_max[16][17];
    __shared__ int s_exp[16];
    int col_base = blockIdx.x * 16, c_loc = threadIdx.x & 15, r_grp = threadIdx.x >> 4;
    int col = col_base + c_loc;
    double sum2 = 0.0, amax = 0.0;
    if (col < N) {
        for (int k = r_grp; k < K; k += 16) {
            double v = B[(size_t)k * N + col];
            amax = fmax(amax, fabs(v));
            sum2 += v * v;
        }
    }
    s_sum[c_loc][r_grp] = sum2;
    s_max[c_loc][r_grp] = amax;
    __syncthreads();
    if (threadIdx.x < 16) {
        int c = threadIdx.x;
        double m = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = fmax(m, s_max[c][i]);
        int e = 0;
        if (m > 0.0 && isfinite(m) && (m < 1e-140 || m > 1e140)) frexp(m, &e);
        s_exp[c] = e;
    }
    __syncthreads();
    int e_scale = s_exp[c_loc];
    if (e_scale != 0) {
        double s2 = 0.0;
        if (col < N) {
            for (int k = r_grp; k < K; k += 16) {
                double v = scalbn(B[(size_t)k * N + col], -e_scale);
                s2 += v * v;
            }
        }
        s_sum[c_loc][r_grp] = s2;
    }
    __syncthreads();
    if (threadIdx.x < 16 && (col_base + threadIdx.x) < N) {
        int c = threadIdx.x;
        double tot = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[c][i];
        sftB[col_base + c] = clamp_sft_from_norm(c_tab_real.half_log2_P, s_exp[c], tot);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_pack_A_d(
    const double* __restrict__ A_in, const int16_t* __restrict__ sftA_in,
    int8_t* __restrict__ A_tiles, int M, int K, int M16, int K16
) {
    const OZ_GLOBAL double* A = as_gptr(A_in);
    const OZ_GLOBAL int16_t* sftA = as_gptr(sftA_in);
    int tm = blockIdx.y, tk = blockIdx.x, lm = threadIdx.x >> 4, lk = threadIdx.x & 15;
    int gm = tm * 16 + lm, gk = tk * 16 + lk;
    int64_t a_i64 = (gm < M && gk < K) ? llround(scalbn(A[(size_t)gm * K + gk], (int)sftA[gm])) : 0;
    size_t tile_stride = (size_t)M16 * K16 * 256;
    size_t base_off = ((size_t)tm * K16 + tk) * 256 + threadIdx.x;
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uint32_t p = c_tab_real.p[s];
        uint32_t r = mod_i64_udot4(a_i64, p, c_tab_real.p_barrett40[s], c_tab_real.w_lo[s], c_tab_real.w_hi[s], c_tab_real.neg64[s]);
        A_tiles[(size_t)s * tile_stride + base_off] = (int8_t)((r > (p >> 1)) ? ((int32_t)r - (int32_t)p) : (int32_t)r);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_pack_B_d(
    const double* __restrict__ B_in, const int16_t* __restrict__ sftB_in,
    int8_t* __restrict__ B_tiles, int K, int N, int N16, int K16
) {
    const OZ_GLOBAL double* B = as_gptr(B_in);
    const OZ_GLOBAL int16_t* sftB = as_gptr(sftB_in);
    __shared__ int64_t s_bi[16][17];
    int tn = blockIdx.y, tk = blockIdx.x, r_k = threadIdx.x >> 4, c_n = threadIdx.x & 15;
    int gk = tk * 16 + r_k, gn = tn * 16 + c_n;
    s_bi[c_n][r_k] = (gk < K && gn < N) ? llround(scalbn(B[(size_t)gk * N + gn], (int)sftB[gn])) : 0;
    __syncthreads();
    int64_t val = s_bi[threadIdx.x >> 4][threadIdx.x & 15];
    size_t tile_stride = (size_t)N16 * K16 * 256;
    size_t base_off = ((size_t)tn * K16 + tk) * 256 + threadIdx.x;
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uint32_t p = c_tab_real.p[s];
        uint32_t r = mod_i64_udot4(val, p, c_tab_real.p_barrett40[s], c_tab_real.w_lo[s], c_tab_real.w_hi[s], c_tab_real.neg64[s]);
        B_tiles[(size_t)s * tile_stride + base_off] = (int8_t)((r > (p >> 1)) ? ((int32_t)r - (int32_t)p) : (int32_t)r);
    }
}

__global__ void __launch_bounds__(256) k_oz2_row_sft_z(
    const dcomplex* __restrict__ A_in, int M, int K, int16_t* __restrict__ sftA
) {
    const OZ_GLOBAL dcomplex* A = as_gptr(A_in);
    int row = blockIdx.x;
    if (row >= M) return;
    size_t base = (size_t)row * K;
    double sum2 = 0.0, amax = 0.0;
    for (int k = threadIdx.x; k < K; k += 256) {
        double re = A[base + k].re, im = A[base + k].im;
        amax = fmax(amax, fmax(fabs(re), fabs(im)));
        sum2 += re * re + im * im;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_xor(sum2, off, 32);
        amax = fmax(amax, __shfl_xor(amax, off, 32));
    }
    __shared__ double s_red[8];
    __shared__ double s_max[8];
    __shared__ int s_exp;
    if ((threadIdx.x & 31) == 0) {
        s_red[threadIdx.x >> 5] = sum2;
        s_max[threadIdx.x >> 5] = amax;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        double m = s_max[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmax(m, __shfl_xor(m, off, 32));
        if (threadIdx.x == 0) {
            int e = 0;
            if (m > 0.0 && isfinite(m) && (m < 1e-140 || m > 1e140)) frexp(m, &e);
            s_exp = e;
        }
    }
    __syncthreads();
    int e_scale = s_exp;
    if (e_scale != 0) {
        double s2 = 0.0;
        for (int k = threadIdx.x; k < K; k += 256) {
            double re = scalbn(A[base + k].re, -e_scale);
            double im = scalbn(A[base + k].im, -e_scale);
            s2 += re * re + im * im;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor(s2, off, 32);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = s2;
        __syncthreads();
    }
    if (threadIdx.x < 8) {
        double v = s_red[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (threadIdx.x == 0) sftA[row] = clamp_sft_from_norm(c_tab_cplx.half_log2_P, e_scale, v);
    }
}

__global__ void __launch_bounds__(256) k_oz2_col_sft_z(
    const dcomplex* __restrict__ B_in, int K, int N, int16_t* __restrict__ sftB
) {
    const OZ_GLOBAL dcomplex* B = as_gptr(B_in);
    __shared__ double s_sum[16][17];
    __shared__ double s_max[16][17];
    __shared__ int s_exp[16];
    int col_base = blockIdx.x * 16, c_loc = threadIdx.x & 15, r_grp = threadIdx.x >> 4;
    int col = col_base + c_loc;
    double sum2 = 0.0, amax = 0.0;
    if (col < N) {
        for (int k = r_grp; k < K; k += 16) {
            double re = B[(size_t)k * N + col].re, im = B[(size_t)k * N + col].im;
            amax = fmax(amax, fmax(fabs(re), fabs(im)));
            sum2 += re * re + im * im;
        }
    }
    s_sum[c_loc][r_grp] = sum2;
    s_max[c_loc][r_grp] = amax;
    __syncthreads();
    if (threadIdx.x < 16) {
        int c = threadIdx.x;
        double m = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = fmax(m, s_max[c][i]);
        int e = 0;
        if (m > 0.0 && isfinite(m) && (m < 1e-140 || m > 1e140)) frexp(m, &e);
        s_exp[c] = e;
    }
    __syncthreads();
    int e_scale = s_exp[c_loc];
    if (e_scale != 0) {
        double s2 = 0.0;
        if (col < N) {
            for (int k = r_grp; k < K; k += 16) {
                double re = scalbn(B[(size_t)k * N + col].re, -e_scale);
                double im = scalbn(B[(size_t)k * N + col].im, -e_scale);
                s2 += re * re + im * im;
            }
        }
        s_sum[c_loc][r_grp] = s2;
    }
    __syncthreads();
    if (threadIdx.x < 16 && (col_base + threadIdx.x) < N) {
        int c = threadIdx.x;
        double tot = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[c][i];
        sftB[col_base + c] = clamp_sft_from_norm(c_tab_cplx.half_log2_P, s_exp[c], tot);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_pack_A_z(
    const dcomplex* __restrict__ A_in, const int16_t* __restrict__ sftA_in,
    int8_t* __restrict__ A_tiles, int M, int K, int M16, int K16
) {
    const OZ_GLOBAL dcomplex* A = as_gptr(A_in);
    const OZ_GLOBAL int16_t* sftA = as_gptr(sftA_in);
    int tm = blockIdx.y, tk = blockIdx.x, lm = threadIdx.x >> 4, lk = threadIdx.x & 15;
    int gm = tm * 16 + lm, gk = tk * 16 + lk;
    int64_t ar_i64 = 0, ai_i64 = 0;
    if (gm < M && gk < K) {
        int sa = (int)sftA[gm];
        ar_i64 = llround(scalbn(A[(size_t)gm * K + gk].re, sa));
        ai_i64 = llround(scalbn(A[(size_t)gm * K + gk].im, sa));
    }
    size_t plane_stride = (size_t)M16 * K16 * 256;
    size_t base_off = ((size_t)tm * K16 + tk) * 256 + threadIdx.x;
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uint32_t p = c_tab_cplx.p[s]; uint64_t b40 = c_tab_cplx.p_barrett40[s];
        uint32_t wlo = c_tab_cplx.w_lo[s], whi = c_tab_cplx.w_hi[s], n64 = c_tab_cplx.neg64[s];
        uint32_t ar = mod_i64_udot4(ar_i64, p, b40, wlo, whi, n64);
        uint32_t ai = mod_i64_udot4(ai_i64, p, b40, wlo, whi, n64);
        uint32_t rsi = barrett_mod_u24(c_tab_cplx.root[s] * ai, p, b40);
        uint32_t ap = ar + rsi; if (ap >= p) ap -= p;
        uint32_t am = (ar >= rsi) ? (ar - rsi) : (ar + p - rsi);
        A_tiles[(size_t)(2 * s + 0) * plane_stride + base_off] = (int8_t)((ap > (p >> 1)) ? ((int32_t)ap - (int32_t)p) : (int32_t)ap);
        A_tiles[(size_t)(2 * s + 1) * plane_stride + base_off] = (int8_t)((am > (p >> 1)) ? ((int32_t)am - (int32_t)p) : (int32_t)am);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_pack_B_z(
    const dcomplex* __restrict__ B_in, const int16_t* __restrict__ sftB_in,
    int8_t* __restrict__ B_tiles, int K, int N, int N16, int K16
) {
    const OZ_GLOBAL dcomplex* B = as_gptr(B_in);
    const OZ_GLOBAL int16_t* sftB = as_gptr(sftB_in);
    __shared__ int64_t s_br[16][17];
    __shared__ int64_t s_bi[16][17];
    int tn = blockIdx.y, tk = blockIdx.x, r_k = threadIdx.x >> 4, c_n = threadIdx.x & 15;
    int gk = tk * 16 + r_k, gn = tn * 16 + c_n;
    int64_t br_i64 = 0, bi_i64 = 0;
    if (gk < K && gn < N) {
        int sb = (int)sftB[gn];
        br_i64 = llround(scalbn(B[(size_t)gk * N + gn].re, sb));
        bi_i64 = llround(scalbn(B[(size_t)gk * N + gn].im, sb));
    }
    s_br[c_n][r_k] = br_i64; s_bi[c_n][r_k] = bi_i64;
    __syncthreads();
    int64_t vr = s_br[threadIdx.x >> 4][threadIdx.x & 15];
    int64_t vi = s_bi[threadIdx.x >> 4][threadIdx.x & 15];
    size_t plane_stride = (size_t)N16 * K16 * 256;
    size_t base_off = ((size_t)tn * K16 + tk) * 256 + threadIdx.x;
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uint32_t p = c_tab_cplx.p[s]; uint64_t b40 = c_tab_cplx.p_barrett40[s];
        uint32_t wlo = c_tab_cplx.w_lo[s], whi = c_tab_cplx.w_hi[s], n64 = c_tab_cplx.neg64[s];
        uint32_t br = mod_i64_udot4(vr, p, b40, wlo, whi, n64);
        uint32_t bi = mod_i64_udot4(vi, p, b40, wlo, whi, n64);
        uint32_t rsi = barrett_mod_u24(c_tab_cplx.root[s] * bi, p, b40);
        uint32_t bp = br + rsi; if (bp >= p) bp -= p;
        uint32_t bm = (br >= rsi) ? (br - rsi) : (br + p - rsi);
        B_tiles[(size_t)(2 * s + 0) * plane_stride + base_off] = (int8_t)((bp > (p >> 1)) ? ((int32_t)bp - (int32_t)p) : (int32_t)bp);
        B_tiles[(size_t)(2 * s + 1) * plane_stride + base_off] = (int8_t)((bm > (p >> 1)) ? ((int32_t)bm - (int32_t)p) : (int32_t)bm);
    }
}

// ============================================================================
// Parallel-Modulus 128 x 64 Wave32 INT8-WMMA DGEMM (4 blocks/CU, 0 spills)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_oz2_dgemm_par_128x64(
    const v4i32_amd* __restrict__ A_tiles_in,
    const v4i32_amd* __restrict__ B_tiles_in,
    uint8_t* __restrict__ U_out,
    int M, int N, int M16, int N16, int K16
) {
    const OZ_GLOBAL v4i32_amd* A_tiles = as_gptr(A_tiles_in);
    const OZ_GLOBAL v4i32_amd* B_tiles = as_gptr(B_tiles_in);

    int s = blockIdx.y;
    int num_pid_m = (M16 + 7) >> 3;
    int num_pid_n = (N16 + 3) >> 2;
    int pid = blockIdx.x;
    constexpr int GROUP_M = 4;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int pid_m = first_pid_m + (pid % group_size_m);
    int pid_n = (pid % num_pid_in_group) / group_size_m;

    int m16_base = pid_m * 8;
    int n16_base = pid_n * 4;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int l16 = lane & 15, half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;

    __shared__ v4i32_amd sA[8][4][17];
    __shared__ v4i32_amd sB[4][4][17];

    const v8i32_amd z8 = {0,0,0,0,0,0,0,0};
    const v4i32_amd z4 = {0,0,0,0};
    const OZ_GLOBAL v4i32_amd* As = A_tiles + (size_t)s * M16 * K16 * 16;
    const OZ_GLOBAL v4i32_amd* Bs = B_tiles + (size_t)s * N16 * K16 * 16;

    int ld_tile = tid >> 6, ld_k = (tid >> 4) & 3, ld_l16 = tid & 15;
    int gm0 = m16_base + ld_tile, gm1 = gm0 + 4, gn0 = n16_base + ld_tile;

    v8i32_amd acc00 = z8, acc01 = z8, acc10 = z8, acc11 = z8;

    v4i32_amd preA0 = (gm0 < M16 && ld_k < K16) ? As[((size_t)gm0 * K16 + ld_k) * 16 + ld_l16] : z4;
    v4i32_amd preA1 = (gm1 < M16 && ld_k < K16) ? As[((size_t)gm1 * K16 + ld_k) * 16 + ld_l16] : z4;
    v4i32_amd preB0 = (gn0 < N16 && ld_k < K16) ? Bs[((size_t)gn0 * K16 + ld_k) * 16 + ld_l16] : z4;

    #pragma unroll 1
    for (int k0 = 0; k0 < K16; k0 += 4) {
        sA[ld_tile    ][ld_k][ld_l16] = preA0;
        sA[ld_tile + 4][ld_k][ld_l16] = preA1;
        sB[ld_tile    ][ld_k][ld_l16] = preB0;
        __syncthreads();

        int nk = k0 + 4 + ld_k;
        if (k0 + 4 < K16) {
            preA0 = (gm0 < M16 && nk < K16) ? As[((size_t)gm0 * K16 + nk) * 16 + ld_l16] : z4;
            preA1 = (gm1 < M16 && nk < K16) ? As[((size_t)gm1 * K16 + nk) * 16 + ld_l16] : z4;
            preB0 = (gn0 < N16 && nk < K16) ? Bs[((size_t)gn0 * K16 + nk) * 16 + ld_l16] : z4;
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v4i32_amd a0 = sA[wm * 2 + 0][ks][l16];
            v4i32_amd a1 = sA[wm * 2 + 1][ks][l16];
            v4i32_amd b0 = sB[wn * 2 + 0][ks][l16];
            v4i32_amd b1 = sB[wn * 2 + 1][ks][l16];
            acc00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a0, acc00, false);
            acc01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a0, acc01, false);
            acc10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a1, acc10, false);
            acc11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a1, acc11, false);
        }
        if (k0 + 4 < K16) __syncthreads();
    }

    uint32_t p     = c_tab_real.p[s];
    uint64_t b40   = c_tab_real.p_barrett40[s];
    uint32_t w_lo  = c_tab_real.w_lo[s];
    uint32_t r32   = c_tab_real.w_hi[s] & 0xFFU;
    uint32_t neg32 = (r32 == 0U) ? 0U : (p - r32);
    uint32_t kre   = c_tab_real.k_re[s];
    uint8_t* Us    = U_out + (size_t)s * M * N;

    int r0 = (m16_base + wm * 2 + 0) * 16 + l16;
    int r1 = r0 + 16;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int c0 = (n16_base + wn * 2 + 0) * 16 + 2 * e + half;
        int c1 = c0 + 16;
        if (r0 < M && c0 < N) Us[(size_t)r0 * N + c0] = (uint8_t)barrett_mod_u24(mod_i32_signed(acc00[e], p, b40, w_lo, neg32) * kre, p, b40);
        if (r0 < M && c1 < N) Us[(size_t)r0 * N + c1] = (uint8_t)barrett_mod_u24(mod_i32_signed(acc01[e], p, b40, w_lo, neg32) * kre, p, b40);
        if (r1 < M && c0 < N) Us[(size_t)r1 * N + c0] = (uint8_t)barrett_mod_u24(mod_i32_signed(acc10[e], p, b40, w_lo, neg32) * kre, p, b40);
        if (r1 < M && c1 < N) Us[(size_t)r1 * N + c1] = (uint8_t)barrett_mod_u24(mod_i32_signed(acc11[e], p, b40, w_lo, neg32) * kre, p, b40);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_crt_finalize_d(
    const uint8_t* __restrict__ U_in,
    const int16_t* __restrict__ sftA_in,
    const int16_t* __restrict__ sftB_in,
    double* __restrict__ C,
    int M, int N
) {
    const OZ_GLOBAL uint8_t* U = as_gptr(U_in);
    const OZ_GLOBAL int16_t* sftA = as_gptr(sftA_in);
    const OZ_GLOBAL int16_t* sftB = as_gptr(sftB_in);
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;

    uint32_t acc[4] = {0U, 0U, 0U, 0U};
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uint32_t u = U[(size_t)s * total + idx];
        uint32_t Mw[4] = {c_tab_real.M_words[s][0], c_tab_real.M_words[s][1],
                          c_tab_real.M_words[s][2], c_tab_real.M_words[s][3]};
        acc_u128_mul_u8(acc, u, Mw);
    }
    int row = (int)(idx / (size_t)N);
    int col = (int)(idx % (size_t)N);
    C[idx] = finalize_crt_u128(acc, c_tab_real, (int)sftA[row] + (int)sftB[col]);
}

// ============================================================================
// Parallel-Modulus 128 x 64 BK=32 Wave32 INT8-WMMA Caday-2M ZGEMM
//   - 155 VGPRs, 13,056 B LDS, 0 spills, 4 blocks/CU (32 waves/CU active)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_oz2_zgemm_2m_par_128x64_bk32(
    const v4i32_amd* __restrict__ A_tiles_in,
    const v4i32_amd* __restrict__ B_tiles_in,
    uchar2* __restrict__ U_out,
    int M, int N, int M16, int N16, int K16
) {
    const OZ_GLOBAL v4i32_amd* A_tiles = as_gptr(A_tiles_in);
    const OZ_GLOBAL v4i32_amd* B_tiles = as_gptr(B_tiles_in);

    int s = blockIdx.y;
    int num_pid_m = (M16 + 7) >> 3;
    int num_pid_n = (N16 + 3) >> 2;
    int pid = blockIdx.x;
    constexpr int GROUP_M = 4;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int pid_m = first_pid_m + (pid % group_size_m);
    int pid_n = (pid % num_pid_in_group) / group_size_m;

    int m16_base = pid_m * 8;
    int n16_base = pid_n * 4;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int l16 = lane & 15, half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;

    __shared__ v4i32_amd sA[2][8][2][17];
    __shared__ v4i32_amd sB[2][4][2][17];

    const v8i32_amd z8 = {0,0,0,0,0,0,0,0};
    const v4i32_amd z4 = {0,0,0,0};
    size_t planeA = (size_t)M16 * K16 * 16;
    size_t planeB = (size_t)N16 * K16 * 16;
    const OZ_GLOBAL v4i32_amd* Ap = A_tiles + (size_t)(2 * s + 0) * planeA;
    const OZ_GLOBAL v4i32_amd* Am = A_tiles + (size_t)(2 * s + 1) * planeA;
    int b_plane = tid >> 7;
    const OZ_GLOBAL v4i32_amd* Bpm = B_tiles + (size_t)(2 * s + b_plane) * planeB;

    int a_tile = tid >> 5;
    int b_tile = (tid >> 5) & 3;
    int ld_k   = (tid >> 4) & 1;
    int ld_l16 = tid & 15;

    int gm = m16_base + a_tile;
    int gn = n16_base + b_tile;

    v8i32_amd p00 = z8, p01 = z8, p10 = z8, p11 = z8;
    v8i32_amd m00 = z8, m01 = z8, m10 = z8, m11 = z8;

    bool okA = (gm < M16 && ld_k < K16);
    bool okB = (gn < N16 && ld_k < K16);
    size_t oA = ((size_t)gm * K16 + ld_k) * 16 + ld_l16;
    size_t oB = ((size_t)gn * K16 + ld_k) * 16 + ld_l16;

    v4i32_amd preAp = okA ? Ap[oA] : z4;
    v4i32_amd preAm = okA ? Am[oA] : z4;
    v4i32_amd preB  = okB ? Bpm[oB] : z4;

    #pragma unroll 1
    for (int k0 = 0; k0 < K16; k0 += 2) {
        sA[0][a_tile][ld_k][ld_l16] = preAp;
        sA[1][a_tile][ld_k][ld_l16] = preAm;
        sB[b_plane][b_tile][ld_k][ld_l16] = preB;
        __syncthreads();

        int nk = k0 + 2 + ld_k;
        if (k0 + 2 < K16) {
            bool nA = (gm < M16 && nk < K16);
            bool nB = (gn < N16 && nk < K16);
            size_t noA = ((size_t)gm * K16 + nk) * 16 + ld_l16;
            size_t noB = ((size_t)gn * K16 + nk) * 16 + ld_l16;
            preAp = nA ? Ap[noA] : z4;
            preAm = nA ? Am[noA] : z4;
            preB  = nB ? Bpm[noB] : z4;
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            v4i32_amd ap0 = sA[0][wm * 2 + 0][ks][l16], ap1 = sA[0][wm * 2 + 1][ks][l16];
            v4i32_amd bp0 = sB[0][wn * 2 + 0][ks][l16], bp1 = sB[0][wn * 2 + 1][ks][l16];
            p00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bp0, true, ap0, p00, false);
            p01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bp1, true, ap0, p01, false);
            p10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bp0, true, ap1, p10, false);
            p11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bp1, true, ap1, p11, false);

            v4i32_amd am0 = sA[1][wm * 2 + 0][ks][l16], am1 = sA[1][wm * 2 + 1][ks][l16];
            v4i32_amd bm0 = sB[1][wn * 2 + 0][ks][l16], bm1 = sB[1][wn * 2 + 1][ks][l16];
            m00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bm0, true, am0, m00, false);
            m01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bm1, true, am0, m01, false);
            m10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bm0, true, am1, m10, false);
            m11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, bm1, true, am1, m11, false);
        }
        if (k0 + 2 < K16) __syncthreads();
    }

    uint32_t p     = c_tab_cplx.p[s];
    uint64_t b40   = c_tab_cplx.p_barrett40[s];
    uint32_t w_lo  = c_tab_cplx.w_lo[s];
    uint32_t r32   = c_tab_cplx.w_hi[s] & 0xFFU;
    uint32_t neg32 = (r32 == 0U) ? 0U : (p - r32);
    uint32_t kre   = c_tab_cplx.k_re[s];
    uint32_t kim   = c_tab_cplx.k_im[s];
    uchar2* Us     = U_out + (size_t)s * M * N;

    auto make_u2 = [&](int32_t vp, int32_t vm) -> uchar2 {
        uint32_t cp = mod_i32_signed(vp, p, b40, w_lo, neg32);
        uint32_t cm = mod_i32_signed(vm, p, b40, w_lo, neg32);
        uint8_t ur = (uint8_t)barrett_mod_u24((cp + cm) * kre, p, b40);
        uint8_t ui = (uint8_t)barrett_mod_u24(((cp >= cm) ? (cp - cm) : (cp + p - cm)) * kim, p, b40);
        return uchar2{ur, ui};
    };

    int r0 = (m16_base + wm * 2 + 0) * 16 + l16;
    int r1 = r0 + 16;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int c0 = (n16_base + wn * 2 + 0) * 16 + 2 * e + half;
        int c1 = c0 + 16;
        if (r0 < M && c0 < N) Us[(size_t)r0 * N + c0] = make_u2(p00[e], m00[e]);
        if (r0 < M && c1 < N) Us[(size_t)r0 * N + c1] = make_u2(p01[e], m01[e]);
        if (r1 < M && c0 < N) Us[(size_t)r1 * N + c0] = make_u2(p10[e], m10[e]);
        if (r1 < M && c1 < N) Us[(size_t)r1 * N + c1] = make_u2(p11[e], m11[e]);
    }
}

template<int NUM_MOD>
__global__ void __launch_bounds__(256) k_oz2_crt_finalize_z(
    const uchar2* __restrict__ U_in,
    const int16_t* __restrict__ sftA_in,
    const int16_t* __restrict__ sftB_in,
    dcomplex* __restrict__ C,
    int M, int N
) {
    const OZ_GLOBAL uchar2* U = as_gptr(U_in);
    const OZ_GLOBAL int16_t* sftA = as_gptr(sftA_in);
    const OZ_GLOBAL int16_t* sftB = as_gptr(sftB_in);
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;

    uint32_t acc_r[4] = {0U, 0U, 0U, 0U};
    uint32_t acc_i[4] = {0U, 0U, 0U, 0U};
    #pragma unroll
    for (int s = 0; s < NUM_MOD; ++s) {
        uchar2 u = U[(size_t)s * total + idx];
        uint32_t Mw[4] = {c_tab_cplx.M_words[s][0], c_tab_cplx.M_words[s][1],
                          c_tab_cplx.M_words[s][2], c_tab_cplx.M_words[s][3]};
        acc_u128_mul_u8(acc_r, u.x, Mw);
        acc_u128_mul_u8(acc_i, u.y, Mw);
    }
    int row = (int)(idx / (size_t)N);
    int col = (int)(idx % (size_t)N);
    int sft = (int)sftA[row] + (int)sftB[col];
    C[idx] = {finalize_crt_u128(acc_r, c_tab_cplx, sft), finalize_crt_u128(acc_i, c_tab_cplx, sft)};
}

// ============================================================================
// C ABI Entrypoints (stream-aware, zero hidden allocations)
// ============================================================================
static std::once_flag g_oz_init_once;
static int g_oz_init_rc = OZ_OK;

static void init_tables_impl() {
    const uint32_t real_mods[16] = {255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 1};
    const uint32_t cplx_mods[16] = {241, 233, 229, 221, 205, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 1};
    ModTableHost h_real = build_table(real_mods, false);
    ModTableHost h_cplx = build_table(cplx_mods, true);
    if (hipMemcpyToSymbol(HIP_SYMBOL(c_tab_real), &h_real, sizeof(ModTableHost)) != hipSuccess ||
        hipMemcpyToSymbol(HIP_SYMBOL(c_tab_cplx), &h_cplx, sizeof(ModTableHost)) != hipSuccess) {
        g_oz_init_rc = OZ_ERR_HIP;
    }
}

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

extern "C" {

int ozaki2_init() {
    std::call_once(g_oz_init_once, init_tables_impl);
    return g_oz_init_rc;
}

size_t ozaki2_workspace_bytes_d(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    size_t M16 = (size_t)((M + 15) >> 4);
    size_t N16 = (size_t)((N + 15) >> 4);
    size_t K16 = (size_t)((K + 15) >> 4);
    return align256((size_t)M * sizeof(int16_t)) +
           align256((size_t)N * sizeof(int16_t)) +
           align256((size_t)OZ_NUM_MOD * M16 * K16 * 256ULL) +
           align256((size_t)OZ_NUM_MOD * N16 * K16 * 256ULL) +
           align256((size_t)OZ_NUM_MOD * (size_t)M * (size_t)N);
}

size_t ozaki2_workspace_bytes_z(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    size_t M16 = (size_t)((M + 15) >> 4);
    size_t N16 = (size_t)((N + 15) >> 4);
    size_t K16 = (size_t)((K + 15) >> 4);
    return align256((size_t)M * sizeof(int16_t)) +
           align256((size_t)N * sizeof(int16_t)) +
           align256((size_t)(2 * OZ_NUM_MOD) * M16 * K16 * 256ULL) +
           align256((size_t)(2 * OZ_NUM_MOD) * N16 * K16 * 256ULL) +
           align256((size_t)OZ_NUM_MOD * (size_t)M * (size_t)N * sizeof(uchar2));
}

int ozaki2_slice_a_d(const double* A, int M, int K, int16_t* sftA, int8_t* tilesA, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (M <= 0 || K <= 0 || !A || !sftA || !tilesA) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int M16 = (M + 15) >> 4, K16 = (K + 15) >> 4;
    k_oz2_row_sft_d<<<M, 256, 0, stream>>>(A, M, K, sftA);
    k_oz2_pack_A_d<OZ_NUM_MOD><<<dim3(K16, M16), 256, 0, stream>>>(A, sftA, tilesA, M, K, M16, K16);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_slice_b_d(const double* B, int K, int N, int16_t* sftB, int8_t* tilesB, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (K <= 0 || N <= 0 || !B || !sftB || !tilesB) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int N16 = (N + 15) >> 4, K16 = (K + 15) >> 4;
    k_oz2_col_sft_d<<<(N + 15) / 16, 256, 0, stream>>>(B, K, N, sftB);
    k_oz2_pack_B_d<OZ_NUM_MOD><<<dim3(K16, N16), 256, 0, stream>>>(B, sftB, tilesB, K, N, N16, K16);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_gemm_sliced_d(const int16_t* sftA, const int8_t* tilesA,
                         const int16_t* sftB, const int8_t* tilesB,
                         uint8_t* U_ws, double* C,
                         int M, int N, int K, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (M <= 0 || N <= 0 || K <= 0 || !sftA || !tilesA || !sftB || !tilesB || !U_ws || !C) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int M16 = (M + 15) >> 4, N16 = (N + 15) >> 4, K16 = (K + 15) >> 4;
    int grid_par = ((M16 + 7) / 8) * ((N16 + 3) / 4);
    int grid_crt = (int)((((size_t)M * (size_t)N) + 255ULL) / 256ULL);
    k_oz2_dgemm_par_128x64<<<dim3(grid_par, OZ_NUM_MOD), 256, 0, stream>>>(
        reinterpret_cast<const v4i32_amd*>(tilesA),
        reinterpret_cast<const v4i32_amd*>(tilesB),
        U_ws, M, N, M16, N16, K16);
    k_oz2_crt_finalize_d<OZ_NUM_MOD><<<grid_crt, 256, 0, stream>>>(U_ws, sftA, sftB, C, M, N);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_dgemm(const double* A, const double* B, double* C,
                 int M, int N, int K, void* ws_ptr, size_t ws_bytes, void* stream_ptr) {
    size_t need = ozaki2_workspace_bytes_d(M, N, K);
    if (ws_bytes < need || !ws_ptr) return OZ_ERR_WORKSPACE;
    size_t M16 = (size_t)((M + 15) >> 4), N16 = (size_t)((N + 15) >> 4), K16 = (size_t)((K + 15) >> 4);
    uint8_t* p = reinterpret_cast<uint8_t*>(ws_ptr);
    int16_t* sftA = reinterpret_cast<int16_t*>(p); p += align256((size_t)M * sizeof(int16_t));
    int16_t* sftB = reinterpret_cast<int16_t*>(p); p += align256((size_t)N * sizeof(int16_t));
    int8_t* tilesA = reinterpret_cast<int8_t*>(p); p += align256((size_t)OZ_NUM_MOD * M16 * K16 * 256ULL);
    int8_t* tilesB = reinterpret_cast<int8_t*>(p); p += align256((size_t)OZ_NUM_MOD * N16 * K16 * 256ULL);
    uint8_t* U_ws = p;
    int rc = ozaki2_slice_a_d(A, M, K, sftA, tilesA, stream_ptr);
    if (rc != OZ_OK) return rc;
    rc = ozaki2_slice_b_d(B, K, N, sftB, tilesB, stream_ptr);
    if (rc != OZ_OK) return rc;
    return ozaki2_gemm_sliced_d(sftA, tilesA, sftB, tilesB, U_ws, C, M, N, K, stream_ptr);
}

int ozaki2_slice_a_z(const void* A, int M, int K, int16_t* sftA, int8_t* tilesA, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (M <= 0 || K <= 0 || !A || !sftA || !tilesA) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int M16 = (M + 15) >> 4, K16 = (K + 15) >> 4;
    const dcomplex* Az = reinterpret_cast<const dcomplex*>(A);
    k_oz2_row_sft_z<<<M, 256, 0, stream>>>(Az, M, K, sftA);
    k_oz2_pack_A_z<OZ_NUM_MOD><<<dim3(K16, M16), 256, 0, stream>>>(Az, sftA, tilesA, M, K, M16, K16);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_slice_b_z(const void* B, int K, int N, int16_t* sftB, int8_t* tilesB, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (K <= 0 || N <= 0 || !B || !sftB || !tilesB) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int N16 = (N + 15) >> 4, K16 = (K + 15) >> 4;
    const dcomplex* Bz = reinterpret_cast<const dcomplex*>(B);
    k_oz2_col_sft_z<<<(N + 15) / 16, 256, 0, stream>>>(Bz, K, N, sftB);
    k_oz2_pack_B_z<OZ_NUM_MOD><<<dim3(K16, N16), 256, 0, stream>>>(Bz, sftB, tilesB, K, N, N16, K16);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_gemm_sliced_z(const int16_t* sftA, const int8_t* tilesA,
                         const int16_t* sftB, const int8_t* tilesB,
                         void* U_ws_ptr, void* C_ptr,
                         int M, int N, int K, void* stream_ptr) {
    int rc = ozaki2_init();
    if (rc != OZ_OK) return rc;
    if (M <= 0 || N <= 0 || K <= 0 || !sftA || !tilesA || !sftB || !tilesB || !U_ws_ptr || !C_ptr) return OZ_ERR_INVALID_ARG;
    if (K > OZ_MAX_K) return OZ_ERR_K_TOO_LARGE;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int M16 = (M + 15) >> 4, N16 = (N + 15) >> 4, K16 = (K + 15) >> 4;
    int grid_par = ((M16 + 7) / 8) * ((N16 + 3) / 4);
    int grid_crt = (int)((((size_t)M * (size_t)N) + 255ULL) / 256ULL);
    uchar2* U_ws = reinterpret_cast<uchar2*>(U_ws_ptr);
    dcomplex* C = reinterpret_cast<dcomplex*>(C_ptr);
    k_oz2_zgemm_2m_par_128x64_bk32<<<dim3(grid_par, OZ_NUM_MOD), 256, 0, stream>>>(
        reinterpret_cast<const v4i32_amd*>(tilesA),
        reinterpret_cast<const v4i32_amd*>(tilesB),
        U_ws, M, N, M16, N16, K16);
    k_oz2_crt_finalize_z<OZ_NUM_MOD><<<grid_crt, 256, 0, stream>>>(U_ws, sftA, sftB, C, M, N);
    return (hipGetLastError() == hipSuccess) ? OZ_OK : OZ_ERR_HIP;
}

int ozaki2_zgemm(const void* A, const void* B, void* C,
                 int M, int N, int K, void* ws_ptr, size_t ws_bytes, void* stream_ptr) {
    size_t need = ozaki2_workspace_bytes_z(M, N, K);
    if (ws_bytes < need || !ws_ptr) return OZ_ERR_WORKSPACE;
    size_t M16 = (size_t)((M + 15) >> 4), N16 = (size_t)((N + 15) >> 4), K16 = (size_t)((K + 15) >> 4);
    uint8_t* p = reinterpret_cast<uint8_t*>(ws_ptr);
    int16_t* sftA = reinterpret_cast<int16_t*>(p); p += align256((size_t)M * sizeof(int16_t));
    int16_t* sftB = reinterpret_cast<int16_t*>(p); p += align256((size_t)N * sizeof(int16_t));
    int8_t* tilesA = reinterpret_cast<int8_t*>(p); p += align256((size_t)(2 * OZ_NUM_MOD) * M16 * K16 * 256ULL);
    int8_t* tilesB = reinterpret_cast<int8_t*>(p); p += align256((size_t)(2 * OZ_NUM_MOD) * N16 * K16 * 256ULL);
    void* U_ws = p;
    int rc = ozaki2_slice_a_z(A, M, K, sftA, tilesA, stream_ptr);
    if (rc != OZ_OK) return rc;
    rc = ozaki2_slice_b_z(B, K, N, sftB, tilesB, stream_ptr);
    if (rc != OZ_OK) return rc;
    return ozaki2_gemm_sliced_z(sftA, tilesA, sftB, tilesB, U_ws, C, M, N, K, stream_ptr);
}

} // extern "C"
