// ramp_e017_gpu_bench.cu — vldb27_ramp_interval_e017
// Lockstep SIMT GPU Execution of Four-Ramp Moment Decomposition on NVIDIA A100-SXM4-40GB.
// Benchmarks (100% per-query parity verified across all arms):
//   - GPU_RampInterval: 4 warp-uniform branchless binary searches + 106-bit Dekker/Knuth
//     double-double (dd) suffix moments + origin-shifted narrow-bit CUB DeviceRadixSort.
//   - GPU_TL_Coal (Q1 only): Fubini-dual coalesced merged timeline (+w/-w) with 2 branchless
//     binary searches + dd linear interpolation (cannot evaluate Q4).
//   - GPU_ForwardScan: Start-sorted GPU sweep with prefix max-end pruning + O(k) scan
//     (includes Cold PCIe E2E CUB DeviceRadixSort + DeviceScan::InclusiveMax).
//   - GPU_SS_HINT_PreAgg: Authentic 4-case pre-aggregated CSR SS-HINT^m on A100 HBM2e
//     (for P=1 and moderate-partition tables).
// Supports BOTH single-partition (P=1) AND segmented multi-partition CSR (P>=1) real traces!
//
// Compile: nvcc -O3 -arch=sm_80 -std=c++17 ramp_e017_gpu_bench.cu -o ramp_e017_gpu

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::ostringstream _oss; \
        _oss << "CUDA error " << cudaGetErrorString(_e) << " at " << __FILE__ << ":" << __LINE__; \
        throw std::runtime_error(_oss.str()); \
    } \
} while (0)

namespace {

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static double med_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ============================================================================
// Error-Free Double-Double (106-bit significand) on Host & Device (A100 FP64 FMA)
// ============================================================================
struct dd {
    double hi;
    double lo;
};

__host__ __device__ static inline dd dd_make(double a) { return dd{a, 0.0}; }

__host__ __device__ static inline dd dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return dd{s, e};
}

__host__ __device__ static inline dd dd_add(dd a, dd b) {
    dd s = dd_two_sum(a.hi, b.hi);
    dd t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_two_sum(s.hi, s.lo);
}

__host__ __device__ static inline dd dd_sub(dd a, dd b) {
    return dd_add(a, dd{-b.hi, -b.lo});
}

__host__ __device__ static inline dd dd_two_prod(double a, double b) {
    double p = a * b;
#ifdef __CUDA_ARCH__
    double e = __fma_rn(a, b, -p);
#else
    double e = std::fma(a, b, -p);
#endif
    return dd{p, e};
}

__host__ __device__ static inline dd dd_from_i64(int64_t v) {
    double hi = static_cast<double>(v);
    int64_t rem = v - static_cast<int64_t>(hi);
    return dd_two_sum(hi, static_cast<double>(rem));
}

__host__ __device__ static inline dd dd_mul(dd a, dd b) {
    dd p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_two_sum(p.hi, p.lo);
}

__host__ __device__ static inline dd dd_mul_d(dd a, double b) {
    dd p = dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return dd_two_sum(p.hi, p.lo);
}

struct DDAddOp {
    __host__ __device__ __forceinline__ dd operator()(const dd& a, const dd& b) const { return dd_add(a, b); }
};

struct I64MaxOp {
    __host__ __device__ __forceinline__ int64_t operator()(const int64_t& a, const int64_t& b) const { return (a > b) ? a : b; }
};

// ============================================================================
// Branchless Binary Search (100% Warp-Uniform Trip Count — ZERO Divergence!)
// ============================================================================
__device__ static inline uint32_t branchless_upper_bound(const int64_t* __restrict__ arr, uint32_t n, int64_t key) {
    if (n == 0) return 0U;
    uint32_t base = 0U;
    uint32_t len = n;
    while (len > 1U) {
        uint32_t half = len >> 1;
        base += (arr[base + half] <= key) ? half : 0U;
        len -= half;
    }
    return base + ((arr[base] <= key) ? 1U : 0U);
}

__device__ static inline uint32_t branchless_lower_bound(const int64_t* __restrict__ arr, uint32_t n, int64_t key) {
    if (n == 0) return 0U;
    uint32_t base = 0U;
    uint32_t len = n;
    while (len > 1U) {
        uint32_t half = len >> 1;
        base += (arr[base + half] < key) ? half : 0U;
        len -= half;
    }
    return base + ((arr[base] < key) ? 1U : 0U);
}

// ============================================================================
// Segmented CSR Device Kernels (handle BOTH P=1 and P>1 uniformly!)
// ============================================================================
__global__ void kernel_ramp_probe_q123_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau,
    const int64_t* __restrict__ p_orig,
    const uint32_t* __restrict__ p_ox, const uint32_t* __restrict__ p_oy,
    const uint32_t* __restrict__ p_mx, const uint32_t* __restrict__ p_my,
    const int64_t* __restrict__ xc, const dd* __restrict__ sw_x, const dd* __restrict__ swz_x,
    const int64_t* __restrict__ yc, const dd* __restrict__ sw_y, const dd* __restrict__ swz_y,
    double* __restrict__ qout
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int32_t p = r_pid[tid];
    int64_t rs = r_st[tid], re = r_en[tid];
    if (p < 0 || (re - rs <= eff_tau)) { qout[tid] = 0.0; return; }
    uint32_t ox = p_ox[p], lx = p_ox[p + 1] - ox, mx = p_mx[p];
    uint32_t oy = p_oy[p], ly = p_oy[p + 1] - oy, my = p_my[p];
    if (lx == 0 || ly == 0) { qout[tid] = 0.0; return; }

    int64_t t_origin = p_orig[p];
    int64_t A = rs - t_origin;
    int64_t Bp = (re - eff_tau) - t_origin;
    uint32_t iyA = branchless_upper_bound(yc + oy, ly, A);
    uint32_t ixA = branchless_upper_bound(xc + ox, lx, A);
    uint32_t iyB = branchless_upper_bound(yc + oy, ly, Bp);
    uint32_t ixB = branchless_upper_bound(xc + ox, lx, Bp);

    dd dA = dd_from_i64(A);
    dd dB = dd_from_i64(Bp);
    dd t_yA = dd_sub(swz_y[my + iyA], dd_mul(sw_y[my + iyA], dA));
    dd t_xA = dd_sub(swz_x[mx + ixA], dd_mul(sw_x[mx + ixA], dA));
    dd t_yB = dd_sub(swz_y[my + iyB], dd_mul(sw_y[my + iyB], dB));
    dd t_xB = dd_sub(swz_x[mx + ixB], dd_mul(sw_x[mx + ixB], dB));
    dd res = dd_sub(dd_sub(t_yA, t_xA), dd_sub(t_yB, t_xB));
    qout[tid] = res.hi + res.lo;
}

__global__ void kernel_ramp_probe_q4_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int strict_gt,
    const int64_t* __restrict__ p_orig,
    const uint32_t* __restrict__ p_ox, const uint32_t* __restrict__ p_oy,
    const uint32_t* __restrict__ p_mx, const uint32_t* __restrict__ p_my,
    const int64_t* __restrict__ xc, const dd* __restrict__ sw_x, const uint32_t* __restrict__ cnt_x,
    const int64_t* __restrict__ yc, const dd* __restrict__ sw_y, const uint32_t* __restrict__ cnt_y,
    double* __restrict__ qout, uint32_t* __restrict__ qcnt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int32_t p = r_pid[tid];
    int64_t rs = r_st[tid], re = r_en[tid];
    if (p < 0 || (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau))) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    uint32_t ox = p_ox[p], lx = p_ox[p + 1] - ox, mx = p_mx[p];
    uint32_t oy = p_oy[p], ly = p_oy[p + 1] - oy, my = p_my[p];
    if (lx == 0 || ly == 0) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }

    int64_t t_origin = p_orig[p];
    int64_t A = rs - t_origin;
    int64_t Bp = (re - eff_tau) - t_origin;
    uint32_t iyA = strict_gt ? branchless_upper_bound(yc + oy, ly, A) : branchless_lower_bound(yc + oy, ly, A);
    uint32_t ixB = strict_gt ? branchless_lower_bound(xc + ox, lx, Bp) : branchless_upper_bound(xc + ox, lx, Bp);
    dd res = dd_sub(sw_y[my + iyA], sw_x[mx + ixB]);
    qout[tid] = res.hi + res.lo;
    qcnt[tid] = cnt_y[my + iyA] - cnt_x[mx + ixB];
}

// Fast P=1 direct kernels for Cold PCIe build benchmarking
__global__ void kernel_ramp_probe_q123_p1(
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int64_t t_origin,
    const int64_t* __restrict__ xc, uint32_t lx, const dd* __restrict__ sw_x, const dd* __restrict__ swz_x,
    const int64_t* __restrict__ yc, uint32_t ly, const dd* __restrict__ sw_y, const dd* __restrict__ swz_y,
    double* __restrict__ qout
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int64_t rs = r_st[tid], re = r_en[tid];
    if (re - rs <= eff_tau) { qout[tid] = 0.0; return; }
    int64_t A = rs - t_origin;
    int64_t Bp = (re - eff_tau) - t_origin;
    uint32_t iyA = branchless_upper_bound(yc, ly, A);
    uint32_t ixA = branchless_upper_bound(xc, lx, A);
    uint32_t iyB = branchless_upper_bound(yc, ly, Bp);
    uint32_t ixB = branchless_upper_bound(xc, lx, Bp);

    dd dA = dd_from_i64(A);
    dd dB = dd_from_i64(Bp);
    dd t_yA = dd_sub(swz_y[iyA], dd_mul(sw_y[iyA], dA));
    dd t_xA = dd_sub(swz_x[ixA], dd_mul(sw_x[ixA], dA));
    dd t_yB = dd_sub(swz_y[iyB], dd_mul(sw_y[iyB], dB));
    dd t_xB = dd_sub(swz_x[ixB], dd_mul(sw_x[ixB], dB));
    dd res = dd_sub(dd_sub(t_yA, t_xA), dd_sub(t_yB, t_xB));
    qout[tid] = res.hi + res.lo;
}

__global__ void kernel_ramp_probe_q4_p1(
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int64_t t_origin, int strict_gt,
    const int64_t* __restrict__ xc, uint32_t lx, const dd* __restrict__ sw_x, const uint32_t* __restrict__ cnt_x,
    const int64_t* __restrict__ yc, uint32_t ly, const dd* __restrict__ sw_y, const uint32_t* __restrict__ cnt_y,
    double* __restrict__ qout, uint32_t* __restrict__ qcnt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int64_t rs = r_st[tid], re = r_en[tid];
    if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    int64_t A = rs - t_origin;
    int64_t Bp = (re - eff_tau) - t_origin;
    uint32_t iyA = strict_gt ? branchless_upper_bound(yc, ly, A) : branchless_lower_bound(yc, ly, A);
    uint32_t ixB = strict_gt ? branchless_lower_bound(xc, lx, Bp) : branchless_upper_bound(xc, lx, Bp);
    dd res = dd_sub(sw_y[iyA], sw_x[ixB]);
    qout[tid] = res.hi + res.lo;
    qcnt[tid] = cnt_y[iyA] - cnt_x[ixB];
}

// ============================================================================
// GPU Kernel: Fubini-Dual Coalesced Timeline (GPU_TL_Coal, Q1 only!)
// ============================================================================
__global__ void kernel_tl_probe_q123_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau,
    const int64_t* __restrict__ p_orig,
    const uint32_t* __restrict__ p_otl,
    const int64_t* __restrict__ tl_u, const dd* __restrict__ tl_C, const dd* __restrict__ tl_I,
    double* __restrict__ qout
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int32_t p = r_pid[tid];
    int64_t rs = r_st[tid], re = r_en[tid];
    if (p < 0 || (re - rs <= eff_tau)) { qout[tid] = 0.0; return; }
    uint32_t ot = p_otl[p], L = p_otl[p + 1] - ot;
    if (L == 0) { qout[tid] = 0.0; return; }
    int64_t t_origin = p_orig[p];
    int64_t A = rs - t_origin;
    int64_t Bp = (re - eff_tau) - t_origin;

    uint32_t iA = branchless_upper_bound(tl_u + ot, L, A);
    uint32_t iB = branchless_upper_bound(tl_u + ot, L, Bp);

    dd valA{0.0, 0.0};
    if (iA >= L) valA = tl_I[ot + L - 1U];
    else if (iA > 0U) {
        uint32_t k = ot + iA - 1U;
        valA = dd_add(tl_I[k], dd_mul(tl_C[k], dd_from_i64(A - tl_u[k])));
    }
    dd valB{0.0, 0.0};
    if (iB >= L) valB = tl_I[ot + L - 1U];
    else if (iB > 0U) {
        uint32_t k = ot + iB - 1U;
        valB = dd_add(tl_I[k], dd_mul(tl_C[k], dd_from_i64(Bp - tl_u[k])));
    }
    dd res = dd_sub(valB, valA);
    qout[tid] = res.hi + res.lo;
}

// ============================================================================
// GPU Cold Build Kernels (Origin-Shifted Narrow-Bit CUB Radix Sort + dd Scan)
// ============================================================================
__global__ void kernel_prepare_eroded_nb(
    const int64_t* __restrict__ s_st, const int64_t* __restrict__ s_en, const double* __restrict__ s_w, uint32_t nS,
    int64_t eff_tau, int strict_gt, int64_t t_origin, uint64_t sentinel,
    uint64_t* __restrict__ x_keys, double* __restrict__ x_vals,
    uint64_t* __restrict__ y_keys, double* __restrict__ y_vals
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nS) return;
    int64_t ss = s_st[i], se = s_en[i], sl = se - ss;
    bool ok = strict_gt ? (sl > eff_tau) : (sl >= eff_tau);
    if (!ok) {
        x_keys[i] = sentinel; x_vals[i] = 0.0;
        y_keys[i] = sentinel; y_vals[i] = 0.0;
    } else {
        x_keys[i] = static_cast<uint64_t>(ss - t_origin);
        x_vals[i] = s_w[i];
        y_keys[i] = static_cast<uint64_t>((se - eff_tau) - t_origin);
        y_vals[i] = s_w[i];
    }
}

__global__ void kernel_prepare_fs_cold(
    const int64_t* __restrict__ s_st, const int64_t* __restrict__ s_en, uint32_t nS,
    int64_t eff_tau, int strict_gt, int64_t t_origin, uint64_t sentinel,
    uint64_t* __restrict__ x_keys, uint32_t* __restrict__ idx_in
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nS) return;
    int64_t ss = s_st[i], se = s_en[i], sl = se - ss;
    bool ok = strict_gt ? (sl > eff_tau) : (sl >= eff_tau);
    x_keys[i] = ok ? static_cast<uint64_t>(ss - t_origin) : sentinel;
    idx_in[i] = i;
}

__global__ void kernel_gather_fs_cold(
    const uint64_t* __restrict__ sorted_x, const uint32_t* __restrict__ sorted_idx,
    const int64_t* __restrict__ s_en, const double* __restrict__ s_w, uint32_t nS,
    int64_t eff_tau, int64_t t_origin, uint64_t sentinel,
    int64_t* __restrict__ fs_x, int64_t* __restrict__ fs_y, double* __restrict__ fs_w
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nS) return;
    uint64_t kx = sorted_x[i];
    if (kx == sentinel) {
        fs_x[i] = INT64_MAX;
        fs_y[i] = INT64_MIN;
        fs_w[i] = 0.0;
    } else {
        uint32_t oi = sorted_idx[i];
        fs_x[i] = static_cast<int64_t>(kx) + t_origin;
        fs_y[i] = s_en[oi] - eff_tau;
        fs_w[i] = s_w[oi];
    }
}

__global__ void kernel_fill_dd_rev_nb(
    const uint64_t* __restrict__ keys, const double* __restrict__ vals, uint32_t m, uint64_t sentinel,
    dd* __restrict__ rev_w, dd* __restrict__ rev_wz, uint32_t* __restrict__ rev_c
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    uint32_t src = m - 1U - i;
    uint64_t k = keys[src];
    if (k == sentinel) {
        rev_w[i] = dd{0.0, 0.0};
        rev_wz[i] = dd{0.0, 0.0};
        rev_c[i] = 0U;
    } else {
        dd w = dd_make(vals[src]);
        rev_w[i] = w;
        rev_wz[i] = dd_mul(w, dd_from_i64(static_cast<int64_t>(k)));
        rev_c[i] = 1U;
    }
}

__global__ void kernel_unreverse_dd_nb(
    const uint64_t* __restrict__ keys, const dd* __restrict__ rev_w, const dd* __restrict__ rev_wz,
    const uint32_t* __restrict__ rev_c, uint32_t m, uint64_t sentinel,
    int64_t* __restrict__ coord, dd* __restrict__ sw, dd* __restrict__ swz, uint32_t* __restrict__ cnt
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        if (i == m) {
            sw[m] = dd{0.0, 0.0}; swz[m] = dd{0.0, 0.0}; cnt[m] = 0U;
        } else {
            uint64_t k = keys[i];
            coord[i] = (k == sentinel) ? INT64_MAX : static_cast<int64_t>(k);
            uint32_t ridx = m - 1U - i;
            sw[i] = rev_w[ridx];
            swz[i] = rev_wz[ridx];
            cnt[i] = rev_c[ridx];
        }
    }
}

// ============================================================================
// GPU Kernel: GPU_ForwardScan (Segmented CSR + Direct P=1)
// ============================================================================
__global__ void kernel_gpu_forward_scan_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int is_q4, int strict_gt,
    const uint32_t* __restrict__ p_ofs,
    const int64_t* __restrict__ s_x, const int64_t* __restrict__ s_y,
    const double* __restrict__ s_w, const int64_t* __restrict__ s_max_y,
    double* __restrict__ qout, uint32_t* __restrict__ qcnt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int32_t p = r_pid[tid];
    int64_t rs = r_st[tid], re = r_en[tid];
    if (p < 0 || (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau))) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    uint32_t ob = p_ofs[p], m = p_ofs[p + 1] - ob;
    if (m == 0) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    int64_t A = rs, Bp = re - eff_tau;
    uint32_t start = strict_gt ? branchless_upper_bound(s_max_y + ob, m, A) : branchless_lower_bound(s_max_y + ob, m, A);
    dd acc{0.0, 0.0};
    uint32_t cnt = 0U;
    for (uint32_t i = start; i < m; ++i) {
        int64_t sx = s_x[ob + i];
        if (strict_gt ? (sx >= Bp) : (sx > Bp)) break;
        int64_t sy = s_y[ob + i];
        int64_t hi = (Bp < sy) ? Bp : sy;
        int64_t lo = (A > sx) ? A : sx;
        if (is_q4) {
            if (strict_gt ? (hi > lo) : (hi >= lo)) { acc = dd_add(acc, dd_make(s_w[ob + i])); cnt++; }
        } else {
            int64_t ov = hi - lo;
            if (ov > 0) acc = dd_add(acc, dd_mul_d(dd_from_i64(ov), s_w[ob + i]));
        }
    }
    qout[tid] = acc.hi + acc.lo;
    qcnt[tid] = cnt;
}

// ============================================================================
// GPU Kernel: Authentic 4-Case Pre-Aggregated SS-HINT^m (Multi-Partition CSR)
// ============================================================================
struct GPUHMeta {
    uint32_t cnt;
    int64_t mn_x, mx_x, mn_y, mx_y;
    dd sum_w, sum_wx, sum_wy, sum_wlen;
};
struct GPUHItem { int64_t x, y; double w; };
struct GPUHDivView { uint32_t n_pids; uint32_t pid_off; uint32_t item_off; };
struct GPUHPartInfo { int m_bits; uint32_t div_off; int64_t dmin, dmax, span; };

__device__ static inline uint32_t gpu_hint_map(int64_t v, int64_t dmin, int64_t dmax, int64_t span, int m_bits) {
    uint32_t U = 1U << m_bits;
    if (v <= dmin) return 0U;
    if (v >= dmax) return U - 1U;
    double frac = static_cast<double>(v - dmin) / static_cast<double>(span);
    uint32_t r = static_cast<uint32_t>(frac * static_cast<double>(U - 1U));
    return (r >= U) ? (U - 1U) : r;
}

__device__ static inline uint32_t lb_u32(const uint32_t* __restrict__ arr, uint32_t n, uint32_t key) {
    uint32_t lo = 0U, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1U; else hi = mid;
    }
    return lo;
}

__global__ void kernel_gpu_ss_hpa_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int is_q4, int strict_gt,
    const GPUHPartInfo* __restrict__ pinfo,
    const GPUHDivView* __restrict__ divs,
    const uint32_t* __restrict__ all_pids,
    const uint32_t* __restrict__ all_offs,
    const GPUHMeta* __restrict__ all_meta,
    const GPUHItem* __restrict__ all_items,
    double* __restrict__ qout, uint32_t* __restrict__ qcnt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nR) return;
    int32_t p = r_pid[tid];
    int64_t rs = r_st[tid], re = r_en[tid];
    if (p < 0 || (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau))) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    const GPUHPartInfo pi = pinfo[p];
    if (pi.m_bits < 0) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    int64_t A = rs, Bp = re - eff_tau;
    if (strict_gt ? (Bp <= pi.dmin || A >= pi.dmax) : (Bp < pi.dmin || A > pi.dmax)) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }

    uint32_t qa = gpu_hint_map(A, pi.dmin, pi.dmax, pi.span, pi.m_bits);
    uint32_t qb = gpu_hint_map(Bp, pi.dmin, pi.dmax, pi.span, pi.m_bits);
    dd acc{0.0, 0.0};
    uint32_t cnt = 0U;

    for (int l = pi.m_bits; l >= 0; --l) {
        uint32_t sh = static_cast<uint32_t>(pi.m_bits - l);
        uint32_t f = qa >> sh, lst = qb >> sh;
        for (int d = 0; d < 4; ++d) {
            const GPUHDivView dv = divs[pi.div_off + l * 4 + d];
            if (dv.n_pids == 0) continue;
            const uint32_t* pids = all_pids + dv.pid_off;
            uint32_t k = lb_u32(pids, dv.n_pids, f);
            uint32_t kend = (d >= 2) ? ((k < dv.n_pids && pids[k] == f) ? (k + 1U) : k) : dv.n_pids;
            for (; k < kend && pids[k] <= lst; ++k) {
                uint32_t gidx = dv.pid_off + k;
                const GPUHMeta mt = all_meta[gidx];
                bool pre = false;
                if (is_q4) {
                    if (strict_gt ? (mt.mn_y > A && mt.mx_x < Bp) : (mt.mn_y >= A && mt.mx_x <= Bp)) {
                        acc = dd_add(acc, mt.sum_w); cnt += mt.cnt; pre = true;
                    }
                } else {
                    if (A <= mt.mn_x && mt.mx_y <= Bp) { acc = dd_add(acc, mt.sum_wlen); pre = true; }
                    else if (mt.mx_x <= A && Bp <= mt.mn_y) { acc = dd_add(acc, dd_mul(mt.sum_w, dd_from_i64(Bp - A))); pre = true; }
                    else if (mt.mx_x <= A && A <= mt.mn_y && mt.mx_y <= Bp) { acc = dd_add(acc, dd_sub(mt.sum_wy, dd_mul(mt.sum_w, dd_from_i64(A)))); pre = true; }
                    else if (A <= mt.mn_x && mt.mx_x <= Bp && Bp <= mt.mn_y) { acc = dd_add(acc, dd_sub(dd_mul(mt.sum_w, dd_from_i64(Bp)), mt.sum_wx)); pre = true; }
                }
                if (pre) continue;
                uint32_t ibeg = dv.item_off + all_offs[gidx];
                uint32_t iend = dv.item_off + all_offs[gidx + 1U];
                for (uint32_t u = ibeg; u < iend; ++u) {
                    GPUHItem it = all_items[u];
                    if ((d == 0 || d == 1) && (strict_gt ? (it.x >= Bp) : (it.x > Bp))) break;
                    if (d == 2 && (strict_gt ? (it.y <= A) : (it.y < A))) break;
                    int64_t hi = (Bp < it.y) ? Bp : it.y;
                    int64_t lo = (A > it.x) ? A : it.x;
                    if (is_q4) {
                        if (strict_gt ? (hi > lo) : (hi >= lo)) { acc = dd_add(acc, dd_make(it.w)); cnt++; }
                    } else {
                        int64_t ov = hi - lo;
                        if (ov > 0) acc = dd_add(acc, dd_mul_d(dd_from_i64(ov), it.w));
                    }
                }
            }
        }
    }
    qout[tid] = acc.hi + acc.lo;
    qcnt[tid] = cnt;
}

// ============================================================================
// Host Data Structures, Loaders, and CSR Builders
// ============================================================================
struct IntervalTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

static IntervalTable load_binary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    IntervalTable tbl;
    tbl.ns = static_cast<size_t>(ns); tbl.nr = static_cast<size_t>(nr);
    tbl.s_key.resize(ns); tbl.s_st.resize(ns); tbl.s_en.resize(ns); tbl.s_w.resize(ns);
    tbl.r_key.resize(nr); tbl.r_st.resize(nr); tbl.r_en.resize(nr);
    ifs.read(reinterpret_cast<char*>(tbl.s_key.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_st.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_en.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_w.data()), ns * sizeof(double));
    ifs.read(reinterpret_cast<char*>(tbl.r_key.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_st.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_en.data()), nr * sizeof(int64_t));
    if (!ifs) throw std::runtime_error("Short read on " + path);
    return tbl;
}

static void apply_qbin(IntervalTable& tbl, const std::string& qbin_path) {
    std::ifstream ifs(qbin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open qbin " + qbin_path);
    uint64_t nr = 0;
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    tbl.nr = static_cast<size_t>(nr);
    tbl.r_key.resize(nr); tbl.r_st.resize(nr); tbl.r_en.resize(nr);
    ifs.read(reinterpret_cast<char*>(tbl.r_key.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_st.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_en.data()), nr * sizeof(int64_t));
}

static IntervalTable gen_p1_k(size_t nS, size_t nR, double target_k, bool skewed, uint64_t seed) {
    IntervalTable tbl;
    tbl.ns = nS; tbl.nr = nR;
    tbl.s_key.assign(nS, 0); tbl.s_st.resize(nS); tbl.s_en.resize(nS); tbl.s_w.resize(nS);
    tbl.r_key.assign(nR, 0); tbl.r_st.resize(nR); tbl.r_en.resize(nR);
    const int64_t L = 10000;
    const int64_t span = std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * static_cast<double>(nS) / std::max(1.0, target_k)));
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st;
        if (skewed && (h1 & 3ULL) == 0ULL) {
            st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(std::max<int64_t>(100, span / 100)));
        } else {
            st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        }
        tbl.s_st[i] = st;
        tbl.s_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        tbl.s_w[i] = 1.0 + static_cast<double>(h1 & 63ULL);
    }
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h2 = splitmix64((seed + 55) ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.r_st[i] = st;
        tbl.r_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
    }
    return tbl;
}

static IntervalTable gen_multipart(size_t nS, size_t nR, int64_t parts, double target_k, uint64_t seed) {
    IntervalTable tbl;
    tbl.ns = nS; tbl.nr = nR;
    tbl.s_key.resize(nS); tbl.s_st.resize(nS); tbl.s_en.resize(nS); tbl.s_w.resize(nS);
    tbl.r_key.resize(nR); tbl.r_st.resize(nR); tbl.r_en.resize(nR);
    const int64_t L = 10000;
    const double per_p = static_cast<double>(nS) / static_cast<double>(parts);
    const int64_t span = std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * per_p / std::max(1.0, target_k)));
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.s_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.s_st[i] = st;
        tbl.s_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        tbl.s_w[i] = 1.0 + static_cast<double>(h1 & 63ULL);
    }
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 55) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 55) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.r_st[i] = st;
        tbl.r_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
    }
    return tbl;
}

struct HostCSRBundle {
    uint32_t P = 0;
    uint64_t max_shifted_p1 = 0;
    std::vector<int32_t> r_pid;
    // Ramp CSR
    std::vector<int64_t> p_orig;
    std::vector<uint32_t> p_ox, p_oy, p_mx, p_my;
    std::vector<int64_t> xc, yc;
    std::vector<dd> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;
    // ForwardScan CSR
    std::vector<uint32_t> p_ofs;
    std::vector<int64_t> fs_x, fs_y, fs_max_y;
    std::vector<double> fs_w;
    // TL_Coal CSR (built only when !is_q4)
    std::vector<uint32_t> p_otl;
    std::vector<int64_t> tl_u;
    std::vector<dd> tl_C, tl_I;
    // SS-HINT-PreAgg CSR (built only when build_hint)
    bool has_hint = false;
    std::vector<GPUHPartInfo> h_pinfo;
    std::vector<GPUHDivView> h_divs;
    std::vector<uint32_t> h_pids, h_offs;
    std::vector<GPUHMeta> h_meta;
    std::vector<GPUHItem> h_items;

    double ramp_mb(bool is_q4) const {
        size_t b = p_orig.size() * 8 + (p_ox.size() + p_oy.size() + p_mx.size() + p_my.size()) * 4
                 + (xc.size() + yc.size()) * 8;
        if (is_q4) b += (sw_x.size() + sw_y.size()) * sizeof(dd) + (cnt_x.size() + cnt_y.size()) * 4;
        else b += (sw_x.size() + swz_x.size() + sw_y.size() + swz_y.size()) * sizeof(dd);
        return static_cast<double>(b) / (1024.0 * 1024.0);
    }
    double tl_mb() const {
        size_t b = p_orig.size() * 8 + p_otl.size() * 4 + tl_u.size() * 8 + (tl_C.size() + tl_I.size()) * sizeof(dd);
        return static_cast<double>(b) / (1024.0 * 1024.0);
    }
    double hint_mb() const {
        size_t b = h_pinfo.size() * sizeof(GPUHPartInfo) + h_divs.size() * sizeof(GPUHDivView)
                 + (h_pids.size() + h_offs.size()) * 4 + h_meta.size() * sizeof(GPUHMeta) + h_items.size() * sizeof(GPUHItem);
        return static_cast<double>(b) / (1024.0 * 1024.0);
    }
};

static HostCSRBundle build_host_csr(const IntervalTable& tbl, bool is_q4, int64_t tau, bool build_hint) {
    const bool strict = (!is_q4) || (tau == 0);
    struct KRec { int64_t k, x, y; double w; };
    std::vector<KRec> s_all;
    s_all.reserve(tbl.ns);
    for (size_t i = 0; i < tbl.ns; ++i) {
        int64_t sl = tbl.s_en[i] - tbl.s_st[i];
        if (strict ? (sl <= tau) : (sl < tau)) continue;
        s_all.push_back(KRec{tbl.s_key[i], tbl.s_st[i], tbl.s_en[i] - tau, tbl.s_w[i]});
    }
    std::sort(s_all.begin(), s_all.end(), [](const KRec& a, const KRec& b) {
        if (a.k != b.k) return a.k < b.k;
        return a.x < b.x;
    });

    HostCSRBundle bd;
    std::unordered_map<int64_t, int32_t> kmap;
    kmap.reserve(1024);

    // Reserve CSR headers
    bd.p_ox.push_back(0U); bd.p_oy.push_back(0U);
    bd.p_mx.push_back(0U); bd.p_my.push_back(0U);
    bd.p_ofs.push_back(0U); bd.p_otl.push_back(0U);
    bd.has_hint = build_hint;

    struct Pt { int64_t z; double w; };
    size_t i = 0;
    while (i < s_all.size()) {
        int64_t key = s_all[i].k;
        size_t j = i;
        while (j < s_all.size() && s_all[j].k == key) ++j;
        size_t m = j - i;
        int32_t pid = static_cast<int32_t>(bd.P++);
        kmap[key] = pid;

        int64_t t_orig = s_all[i].x; // sorted by x ascending!
        bd.p_orig.push_back(t_orig);

        // ForwardScan slice
        int64_t cur_my = std::numeric_limits<int64_t>::min();
        uint64_t max_sh = 0ULL;
        for (size_t u = i; u < j; ++u) {
            bd.fs_x.push_back(s_all[u].x);
            bd.fs_y.push_back(s_all[u].y);
            bd.fs_w.push_back(s_all[u].w);
            if (s_all[u].y > cur_my) cur_my = s_all[u].y;
            bd.fs_max_y.push_back(cur_my);
            uint64_t sx = static_cast<uint64_t>(s_all[u].x - t_orig);
            uint64_t sy = static_cast<uint64_t>(s_all[u].y - t_orig);
            if (sx > max_sh) max_sh = sx;
            if (sy > max_sh) max_sh = sy;
        }
        if (pid == 0) bd.max_shifted_p1 = max_sh;
        bd.p_ofs.push_back(static_cast<uint32_t>(bd.fs_x.size()));

        // Ramp X & Y coalesced
        std::vector<Pt> xp(m), yp(m);
        for (size_t u = 0; u < m; ++u) {
            xp[u] = Pt{s_all[i + u].x - t_orig, s_all[i + u].w};
            yp[u] = Pt{s_all[i + u].y - t_orig, s_all[i + u].w};
        }
        std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });

        auto append_side = [](const std::vector<Pt>& pts, std::vector<int64_t>& coord,
                              std::vector<dd>& sw, std::vector<dd>& swz, std::vector<uint32_t>& cnt) {
            std::vector<int64_t> lc; std::vector<dd> gw; std::vector<uint32_t> gc;
            size_t a = 0, n = pts.size();
            while (a < n) {
                int64_t z = pts[a].z; dd s{0.0, 0.0}; uint32_t c = 0U;
                while (a < n && pts[a].z == z) { s = dd_add(s, dd_make(pts[a].w)); c++; ++a; }
                lc.push_back(z); gw.push_back(s); gc.push_back(c);
            }
            size_t L = lc.size();
            size_t base_m = sw.size();
            sw.resize(base_m + L + 1); swz.resize(base_m + L + 1); cnt.resize(base_m + L + 1);
            sw[base_m + L] = dd{0.0, 0.0}; swz[base_m + L] = dd{0.0, 0.0}; cnt[base_m + L] = 0U;
            for (size_t k = L; k-- > 0;) {
                sw[base_m + k] = dd_add(sw[base_m + k + 1], gw[k]);
                swz[base_m + k] = dd_add(swz[base_m + k + 1], dd_mul(gw[k], dd_from_i64(lc[k])));
                cnt[base_m + k] = cnt[base_m + k + 1] + gc[k];
            }
            coord.insert(coord.end(), lc.begin(), lc.end());
        };
        append_side(xp, bd.xc, bd.sw_x, bd.swz_x, bd.cnt_x);
        append_side(yp, bd.yc, bd.sw_y, bd.swz_y, bd.cnt_y);
        bd.p_ox.push_back(static_cast<uint32_t>(bd.xc.size()));
        bd.p_oy.push_back(static_cast<uint32_t>(bd.yc.size()));
        bd.p_mx.push_back(static_cast<uint32_t>(bd.sw_x.size()));
        bd.p_my.push_back(static_cast<uint32_t>(bd.sw_y.size()));

        // TL_Coal (only Q1/Q2/Q3)
        if (!is_q4) {
            size_t xi = 0, yi = 0;
            dd cur_C{0.0, 0.0}, cur_I{0.0, 0.0};
            int64_t prev_u = 0; bool has_prev = false;
            while (xi < m || yi < m) {
                int64_t nz = std::numeric_limits<int64_t>::max();
                if (xi < m && xp[xi].z < nz) nz = xp[xi].z;
                if (yi < m && yp[yi].z < nz) nz = yp[yi].z;
                dd dw{0.0, 0.0};
                while (xi < m && xp[xi].z == nz) { dw = dd_add(dw, dd_make(xp[xi].w)); ++xi; }
                while (yi < m && yp[yi].z == nz) { dw = dd_sub(dw, dd_make(yp[yi].w)); ++yi; }
                if (has_prev) cur_I = dd_add(cur_I, dd_mul(cur_C, dd_from_i64(nz - prev_u)));
                cur_C = dd_add(cur_C, dw);
                prev_u = nz; has_prev = true;
                bd.tl_u.push_back(nz); bd.tl_C.push_back(cur_C); bd.tl_I.push_back(cur_I);
            }
        }
        bd.p_otl.push_back(static_cast<uint32_t>(bd.tl_u.size()));

        // SS-HINT-PreAgg partition
        if (build_hint) {
            int64_t dmin = s_all[i].x, dmax = s_all[i].y;
            for (size_t u = i; u < j; ++u) { dmin = std::min(dmin, s_all[u].x); dmax = std::max(dmax, s_all[u].y); }
            int64_t span = std::max<int64_t>(1, dmax - dmin);
            int bits = 4; size_t target = std::max<size_t>(1, m / 32);
            while (bits < 15 && (1ULL << bits) < target) bits++;
            uint32_t div_off = static_cast<uint32_t>(bd.h_divs.size());
            bd.h_pinfo.push_back(GPUHPartInfo{bits, div_off, dmin, dmax, span});

            auto map_pt = [&](int64_t v) -> uint32_t {
                uint32_t U = 1U << bits;
                if (v <= dmin) return 0U;
                if (v >= dmax) return U - 1U;
                double frac = static_cast<double>(v - dmin) / static_cast<double>(span);
                uint32_t r = static_cast<uint32_t>(frac * static_cast<double>(U - 1U));
                return (r >= U) ? (U - 1U) : r;
            };
            struct Ent { uint32_t pid; GPUHItem it; };
            std::vector<std::array<std::vector<Ent>, 4>> tmp(static_cast<size_t>(bits + 1));
            for (size_t u = i; u < j; ++u) {
                GPUHItem it{s_all[u].x, s_all[u].y, s_all[u].w};
                uint32_t la = map_pt(it.x), lb = map_pt(it.y);
                int lvl = bits; bool fo = true;
                while (lvl >= 0 && la <= lb) {
                    if (la == lb) { tmp[lvl][fo ? 0 : 2].push_back(Ent{la, it}); break; }
                    if (la & 1U) { tmp[lvl][fo ? 1 : 3].push_back(Ent{la, it}); fo = false; la++; }
                    if (!(lb & 1U)) { tmp[lvl][2].push_back(Ent{lb, it}); if (lb == 0) break; lb--; }
                    la >>= 1; lb >>= 1; lvl--;
                }
            }
            for (int l = 0; l <= bits; ++l) {
                for (int d = 0; d < 4; ++d) {
                    auto& v = tmp[l][d];
                    GPUHDivView dv{0U, static_cast<uint32_t>(bd.h_pids.size()), static_cast<uint32_t>(bd.h_items.size())};
                    if (v.empty()) { bd.h_divs.push_back(dv); continue; }
                    std::sort(v.begin(), v.end(), [d](const Ent& a, const Ent& b) {
                        if (a.pid != b.pid) return a.pid < b.pid;
                        if (d == 0 || d == 1) return a.it.x < b.it.x;
                        if (d == 2) return a.it.y > b.it.y;
                        return false;
                    });
                    uint32_t local_items = 0;
                    size_t a = 0;
                    while (a < v.size()) {
                        uint32_t hpid = v[a].pid;
                        bd.h_pids.push_back(hpid);
                        bd.h_offs.push_back(local_items);
                        GPUHMeta mt{0U, v[a].it.x, v[a].it.x, v[a].it.y, v[a].it.y, dd{0,0}, dd{0,0}, dd{0,0}, dd{0,0}};
                        while (a < v.size() && v[a].pid == hpid) {
                            const auto& it = v[a].it;
                            bd.h_items.push_back(it);
                            local_items++; mt.cnt++;
                            mt.mn_x = std::min(mt.mn_x, it.x); mt.mx_x = std::max(mt.mx_x, it.x);
                            mt.mn_y = std::min(mt.mn_y, it.y); mt.mx_y = std::max(mt.mx_y, it.y);
                            dd lw = dd_make(it.w);
                            mt.sum_w = dd_add(mt.sum_w, lw);
                            mt.sum_wx = dd_add(mt.sum_wx, dd_mul(lw, dd_from_i64(it.x)));
                            mt.sum_wy = dd_add(mt.sum_wy, dd_mul(lw, dd_from_i64(it.y)));
                            mt.sum_wlen = dd_add(mt.sum_wlen, dd_mul(lw, dd_from_i64(it.y - it.x)));
                            ++a;
                        }
                        bd.h_meta.push_back(mt);
                        dv.n_pids++;
                    }
                    bd.h_offs.push_back(local_items);
                    bd.h_pids.push_back(UINT32_MAX);
                    bd.h_meta.push_back(GPUHMeta{});
                    bd.h_divs.push_back(dv);
                }
            }
        }
        i = j;
    }

    bd.r_pid.resize(tbl.nr, -1);
    for (size_t q = 0; q < tbl.nr; ++q) {
        if (bd.P == 1) { bd.r_pid[q] = (tbl.r_key[q] == s_all[0].k) ? 0 : -1; continue; }
        auto it = kmap.find(tbl.r_key[q]);
        if (it != kmap.end()) bd.r_pid[q] = it->second;
    }
    return bd;
}

static float cuda_elapsed(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

static void bench_gpu_dataset(const std::string& suite, const std::string& ds,
                              const IntervalTable& tbl, bool is_q4, int64_t tau,
                              bool include_hint, bool include_cold_pcie) {
    const uint32_t nS = static_cast<uint32_t>(tbl.ns);
    const uint32_t nR = static_cast<uint32_t>(tbl.nr);
    const bool strict = (!is_q4) || (tau == 0);
    std::string wname = is_q4 ? "Q4_DUR_COUNT" : "Q1_PRORATA";

    HostCSRBundle bd = build_host_csr(tbl, is_q4, tau, include_hint);

    // Upload query arrays + CSR headers
    int32_t* d_rpid = nullptr;
    int64_t *d_rst = nullptr, *d_ren = nullptr, *d_porig = nullptr;
    double* d_qout = nullptr;
    uint32_t* d_qcnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rpid, nR * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rst, nR * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_ren, nR * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_porig, std::max<size_t>(1, bd.p_orig.size()) * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_qout, nR * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_qcnt, nR * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_rpid, bd.r_pid.data(), nR * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rst, tbl.r_st.data(), nR * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ren, tbl.r_en.data(), nR * sizeof(int64_t), cudaMemcpyHostToDevice));
    if (!bd.p_orig.empty()) CUDA_CHECK(cudaMemcpy(d_porig, bd.p_orig.data(), bd.p_orig.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int TPB = 256;
    const int GRID_R = static_cast<int>((nR + TPB - 1) / TPB);

    // ---- 1) Warm GPU_RampInterval ----
    uint32_t *d_pox = nullptr, *d_poy = nullptr, *d_pmx = nullptr, *d_pmy = nullptr;
    int64_t *d_xc = nullptr, *d_yc = nullptr;
    dd *d_swx = nullptr, *d_swzx = nullptr, *d_swy = nullptr, *d_swzy = nullptr;
    uint32_t *d_cntx = nullptr, *d_cnty = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pox, bd.p_ox.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_poy, bd.p_oy.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pmx, bd.p_mx.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pmy, bd.p_my.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xc, std::max<size_t>(1, bd.xc.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_yc, std::max<size_t>(1, bd.yc.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_swx, std::max<size_t>(1, bd.sw_x.size()) * sizeof(dd)));
    CUDA_CHECK(cudaMalloc(&d_swzx, std::max<size_t>(1, bd.swz_x.size()) * sizeof(dd)));
    CUDA_CHECK(cudaMalloc(&d_swy, std::max<size_t>(1, bd.sw_y.size()) * sizeof(dd)));
    CUDA_CHECK(cudaMalloc(&d_swzy, std::max<size_t>(1, bd.swz_y.size()) * sizeof(dd)));
    CUDA_CHECK(cudaMalloc(&d_cntx, std::max<size_t>(1, bd.cnt_x.size()) * 4));
    CUDA_CHECK(cudaMalloc(&d_cnty, std::max<size_t>(1, bd.cnt_y.size()) * 4));
    CUDA_CHECK(cudaMemcpy(d_pox, bd.p_ox.data(), bd.p_ox.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_poy, bd.p_oy.data(), bd.p_oy.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pmx, bd.p_mx.data(), bd.p_mx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pmy, bd.p_my.data(), bd.p_my.size() * 4, cudaMemcpyHostToDevice));
    if (!bd.xc.empty()) CUDA_CHECK(cudaMemcpy(d_xc, bd.xc.data(), bd.xc.size() * 8, cudaMemcpyHostToDevice));
    if (!bd.yc.empty()) CUDA_CHECK(cudaMemcpy(d_yc, bd.yc.data(), bd.yc.size() * 8, cudaMemcpyHostToDevice));
    if (!bd.sw_x.empty()) CUDA_CHECK(cudaMemcpy(d_swx, bd.sw_x.data(), bd.sw_x.size() * sizeof(dd), cudaMemcpyHostToDevice));
    if (!bd.swz_x.empty()) CUDA_CHECK(cudaMemcpy(d_swzx, bd.swz_x.data(), bd.swz_x.size() * sizeof(dd), cudaMemcpyHostToDevice));
    if (!bd.sw_y.empty()) CUDA_CHECK(cudaMemcpy(d_swy, bd.sw_y.data(), bd.sw_y.size() * sizeof(dd), cudaMemcpyHostToDevice));
    if (!bd.swz_y.empty()) CUDA_CHECK(cudaMemcpy(d_swzy, bd.swz_y.data(), bd.swz_y.size() * sizeof(dd), cudaMemcpyHostToDevice));
    if (!bd.cnt_x.empty()) CUDA_CHECK(cudaMemcpy(d_cntx, bd.cnt_x.data(), bd.cnt_x.size() * 4, cudaMemcpyHostToDevice));
    if (!bd.cnt_y.empty()) CUDA_CHECK(cudaMemcpy(d_cnty, bd.cnt_y.data(), bd.cnt_y.size() * 4, cudaMemcpyHostToDevice));

    auto launch_ramp = [&]() {
        if (is_q4) {
            kernel_ramp_probe_q4_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, strict ? 1 : 0,
                                                      d_porig, d_pox, d_poy, d_pmx, d_pmy,
                                                      d_xc, d_swx, d_cntx, d_yc, d_swy, d_cnty, d_qout, d_qcnt);
        } else {
            kernel_ramp_probe_q123_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau,
                                                        d_porig, d_pox, d_poy, d_pmx, d_pmy,
                                                        d_xc, d_swx, d_swzx, d_yc, d_swy, d_swzy, d_qout);
        }
    };
    launch_ramp(); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> r_out(nR, 0.0); std::vector<uint32_t> r_cnt(nR, 0U);
    CUDA_CHECK(cudaMemcpy(r_out.data(), d_qout, nR * sizeof(double), cudaMemcpyDeviceToHost));
    if (is_q4) CUDA_CHECK(cudaMemcpy(r_cnt.data(), d_qcnt, nR * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    std::vector<double> t_ramp;
    for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaEventRecord(ev0)); launch_ramp(); CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        t_ramp.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
    }
    double ramp_ms = med_vec(t_ramp);
    double ramp_mb = bd.ramp_mb(is_q4);
    CUDA_CHECK(cudaFree(d_pox)); CUDA_CHECK(cudaFree(d_poy)); CUDA_CHECK(cudaFree(d_pmx)); CUDA_CHECK(cudaFree(d_pmy));
    CUDA_CHECK(cudaFree(d_xc)); CUDA_CHECK(cudaFree(d_yc));
    CUDA_CHECK(cudaFree(d_swx)); CUDA_CHECK(cudaFree(d_swzx)); CUDA_CHECK(cudaFree(d_swy)); CUDA_CHECK(cudaFree(d_swzy));
    CUDA_CHECK(cudaFree(d_cntx)); CUDA_CHECK(cudaFree(d_cnty));

    // ---- 2) Warm GPU_TL_Coal (Q1 only!) ----
    double tl_ms = -1.0, tl_mb = 0.0;
    if (!is_q4) {
        uint32_t* d_potl = nullptr; int64_t* d_tlu = nullptr; dd *d_tlc = nullptr, *d_tli = nullptr;
        CUDA_CHECK(cudaMalloc(&d_potl, bd.p_otl.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tlu, std::max<size_t>(1, bd.tl_u.size()) * 8));
        CUDA_CHECK(cudaMalloc(&d_tlc, std::max<size_t>(1, bd.tl_C.size()) * sizeof(dd)));
        CUDA_CHECK(cudaMalloc(&d_tli, std::max<size_t>(1, bd.tl_I.size()) * sizeof(dd)));
        CUDA_CHECK(cudaMemcpy(d_potl, bd.p_otl.data(), bd.p_otl.size() * 4, cudaMemcpyHostToDevice));
        if (!bd.tl_u.empty()) {
            CUDA_CHECK(cudaMemcpy(d_tlu, bd.tl_u.data(), bd.tl_u.size() * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tlc, bd.tl_C.data(), bd.tl_C.size() * sizeof(dd), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tli, bd.tl_I.data(), bd.tl_I.size() * sizeof(dd), cudaMemcpyHostToDevice));
        }
        kernel_tl_probe_q123_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, d_porig, d_potl, d_tlu, d_tlc, d_tli, d_qout);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> tl_out(nR, 0.0);
        CUDA_CHECK(cudaMemcpy(tl_out.data(), d_qout, nR * sizeof(double), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < nR; ++i) {
            double rel = std::abs(r_out[i] - tl_out[i]) / (1.0 + std::abs(r_out[i]));
            if (rel > 1e-8) throw std::runtime_error("GPU_TL_Coal parity mismatch on " + ds + " rel=" + std::to_string(rel));
        }
        std::vector<double> t_tl;
        for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaEventRecord(ev0));
            kernel_tl_probe_q123_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, d_porig, d_potl, d_tlu, d_tlc, d_tli, d_qout);
            CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
            t_tl.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
        }
        tl_ms = med_vec(t_tl); tl_mb = bd.tl_mb();
        CUDA_CHECK(cudaFree(d_potl)); CUDA_CHECK(cudaFree(d_tlu)); CUDA_CHECK(cudaFree(d_tlc)); CUDA_CHECK(cudaFree(d_tli));
    }

    // ---- 3) Warm GPU_ForwardScan ----
    uint32_t* d_pofs = nullptr; int64_t *d_fx = nullptr, *d_fy = nullptr, *d_fmy = nullptr; double* d_fw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pofs, bd.p_ofs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_fx, std::max<size_t>(1, bd.fs_x.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_fy, std::max<size_t>(1, bd.fs_y.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_fw, std::max<size_t>(1, bd.fs_w.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_fmy, std::max<size_t>(1, bd.fs_max_y.size()) * 8));
    CUDA_CHECK(cudaMemcpy(d_pofs, bd.p_ofs.data(), bd.p_ofs.size() * 4, cudaMemcpyHostToDevice));
    if (!bd.fs_x.empty()) {
        CUDA_CHECK(cudaMemcpy(d_fx, bd.fs_x.data(), bd.fs_x.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fy, bd.fs_y.data(), bd.fs_y.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fw, bd.fs_w.data(), bd.fs_w.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fmy, bd.fs_max_y.data(), bd.fs_max_y.size() * 8, cudaMemcpyHostToDevice));
    }
    kernel_gpu_forward_scan_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                 d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> fs_out(nR, 0.0); std::vector<uint32_t> fs_cnt(nR, 0U);
    CUDA_CHECK(cudaMemcpy(fs_out.data(), d_qout, nR * sizeof(double), cudaMemcpyDeviceToHost));
    if (is_q4) CUDA_CHECK(cudaMemcpy(fs_cnt.data(), d_qcnt, nR * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    double max_rel_fs = 0.0, tot_s_r = 0.0;
    for (uint32_t i = 0; i < nR; ++i) {
        double rel = std::abs(r_out[i] - fs_out[i]) / (1.0 + std::abs(fs_out[i]));
        if (rel > max_rel_fs) max_rel_fs = rel;
        tot_s_r += r_out[i];
        if (is_q4 && r_cnt[i] != fs_cnt[i]) throw std::runtime_error("GPU Q4 count mismatch vs GPU_ForwardScan on " + ds);
    }
    if (max_rel_fs > 1e-8) throw std::runtime_error("GPU parity mismatch vs GPU_ForwardScan on " + ds + " max_rel=" + std::to_string(max_rel_fs));
    std::vector<double> t_fs;
    for (int rep = 0; rep < 3; ++rep) {
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_gpu_forward_scan_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                     d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
        CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        t_fs.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
        if (t_fs.back() > 3000.0) break;
    }
    double fs_ms = med_vec(t_fs);
    CUDA_CHECK(cudaFree(d_pofs)); CUDA_CHECK(cudaFree(d_fx)); CUDA_CHECK(cudaFree(d_fy)); CUDA_CHECK(cudaFree(d_fw)); CUDA_CHECK(cudaFree(d_fmy));

    // ---- 4) Warm GPU_SS_HINT_PreAgg ----
    double hpa_ms = -1.0, hpa_mb = 0.0;
    if (bd.has_hint) {
        GPUHPartInfo* d_pi = nullptr; GPUHDivView* d_divs = nullptr;
        uint32_t *d_pids = nullptr, *d_offs = nullptr;
        GPUHMeta* d_meta = nullptr; GPUHItem* d_items = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pi, std::max<size_t>(1, bd.h_pinfo.size()) * sizeof(GPUHPartInfo)));
        CUDA_CHECK(cudaMalloc(&d_divs, std::max<size_t>(1, bd.h_divs.size()) * sizeof(GPUHDivView)));
        CUDA_CHECK(cudaMalloc(&d_pids, std::max<size_t>(1, bd.h_pids.size()) * 4));
        CUDA_CHECK(cudaMalloc(&d_offs, std::max<size_t>(1, bd.h_offs.size()) * 4));
        CUDA_CHECK(cudaMalloc(&d_meta, std::max<size_t>(1, bd.h_meta.size()) * sizeof(GPUHMeta)));
        CUDA_CHECK(cudaMalloc(&d_items, std::max<size_t>(1, bd.h_items.size()) * sizeof(GPUHItem)));
        if (!bd.h_pinfo.empty()) CUDA_CHECK(cudaMemcpy(d_pi, bd.h_pinfo.data(), bd.h_pinfo.size() * sizeof(GPUHPartInfo), cudaMemcpyHostToDevice));
        if (!bd.h_divs.empty()) CUDA_CHECK(cudaMemcpy(d_divs, bd.h_divs.data(), bd.h_divs.size() * sizeof(GPUHDivView), cudaMemcpyHostToDevice));
        if (!bd.h_pids.empty()) CUDA_CHECK(cudaMemcpy(d_pids, bd.h_pids.data(), bd.h_pids.size() * 4, cudaMemcpyHostToDevice));
        if (!bd.h_offs.empty()) CUDA_CHECK(cudaMemcpy(d_offs, bd.h_offs.data(), bd.h_offs.size() * 4, cudaMemcpyHostToDevice));
        if (!bd.h_meta.empty()) CUDA_CHECK(cudaMemcpy(d_meta, bd.h_meta.data(), bd.h_meta.size() * sizeof(GPUHMeta), cudaMemcpyHostToDevice));
        if (!bd.h_items.empty()) CUDA_CHECK(cudaMemcpy(d_items, bd.h_items.data(), bd.h_items.size() * sizeof(GPUHItem), cudaMemcpyHostToDevice));
        kernel_gpu_ss_hpa_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                               d_pi, d_divs, d_pids, d_offs, d_meta, d_items, d_qout, d_qcnt);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> h_out(nR, 0.0); std::vector<uint32_t> h_cnt(nR, 0U);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_qout, nR * sizeof(double), cudaMemcpyDeviceToHost));
        if (is_q4) CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_qcnt, nR * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < nR; ++i) {
            double rel = std::abs(r_out[i] - h_out[i]) / (1.0 + std::abs(r_out[i]));
            if (rel > 1e-8 || (is_q4 && r_cnt[i] != h_cnt[i])) throw std::runtime_error("GPU_SS_HINT_PreAgg parity mismatch on " + ds);
        }
        std::vector<double> t_hpa;
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_CHECK(cudaEventRecord(ev0));
            kernel_gpu_ss_hpa_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                   d_pi, d_divs, d_pids, d_offs, d_meta, d_items, d_qout, d_qcnt);
            CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
            t_hpa.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
            if (t_hpa.back() > 3000.0) break;
        }
        hpa_ms = med_vec(t_hpa); hpa_mb = bd.hint_mb();
        CUDA_CHECK(cudaFree(d_pi)); CUDA_CHECK(cudaFree(d_divs)); CUDA_CHECK(cudaFree(d_pids));
        CUDA_CHECK(cudaFree(d_offs)); CUDA_CHECK(cudaFree(d_meta)); CUDA_CHECK(cudaFree(d_items));
    }

    // ---- 5) Cold PCIe E2E on P=1: Narrow-Bit Origin-Shifted CUB Ramp vs Cold CUB ForwardScan ----
    double cold_h2d = 0.0, cold_build = 0.0, cold_probe = 0.0, cold_d2h = 0.0, cold_tot = 0.0;
    double fs_cold_build = 0.0, fs_cold_probe = 0.0, fs_cold_tot = 0.0;
    int end_bit_used = 0;
    if (include_cold_pcie && bd.P == 1) {
        int64_t t_origin = bd.p_orig[0];
        uint64_t mx_v = bd.max_shifted_p1 + 2ULL;
        int end_bit = (mx_v <= 1ULL) ? 1 : (64 - __builtin_clzll(mx_v));
        if (end_bit > 64) end_bit = 64;
        end_bit_used = end_bit;
        uint64_t sentinel = (end_bit == 64) ? UINT64_MAX : ((1ULL << end_bit) - 1ULL);

        int64_t *d_sst = nullptr, *d_sen = nullptr, *d_crst = nullptr, *d_cren = nullptr;
        double *d_sw = nullptr, *d_cqout = nullptr;
        uint32_t *d_cqcnt = nullptr;
        uint64_t *d_xk0 = nullptr, *d_xk1 = nullptr, *d_yk0 = nullptr, *d_yk1 = nullptr;
        double *d_xv0 = nullptr, *d_xv1 = nullptr, *d_yv0 = nullptr, *d_yv1 = nullptr;
        dd *d_rw = nullptr, *d_rwz = nullptr, *d_pw = nullptr, *d_pwz = nullptr;
        dd *d_cswx = nullptr, *d_cswzx = nullptr, *d_cswy = nullptr, *d_cswzy = nullptr;
        uint32_t *d_rc = nullptr, *d_pc = nullptr, *d_ccx = nullptr, *d_ccy = nullptr;
        int64_t *d_cxc = nullptr, *d_cyc = nullptr;
        // Cold FS buffers
        uint32_t *d_idx0 = nullptr, *d_idx1 = nullptr, *d_fpofs = nullptr;
        int64_t *d_cfx = nullptr, *d_cfy = nullptr, *d_cfmy = nullptr;
        double *d_cfw = nullptr;
        int32_t* d_fp0 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_sst, nS * 8)); CUDA_CHECK(cudaMalloc(&d_sen, nS * 8)); CUDA_CHECK(cudaMalloc(&d_sw, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_crst, nR * 8)); CUDA_CHECK(cudaMalloc(&d_cren, nR * 8));
        CUDA_CHECK(cudaMalloc(&d_cqout, nR * 8)); CUDA_CHECK(cudaMalloc(&d_cqcnt, nR * 4));
        CUDA_CHECK(cudaMalloc(&d_xk0, nS * 8)); CUDA_CHECK(cudaMalloc(&d_xk1, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_yk0, nS * 8)); CUDA_CHECK(cudaMalloc(&d_yk1, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_xv0, nS * 8)); CUDA_CHECK(cudaMalloc(&d_xv1, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_yv0, nS * 8)); CUDA_CHECK(cudaMalloc(&d_yv1, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_rw, nS * sizeof(dd))); CUDA_CHECK(cudaMalloc(&d_rwz, nS * sizeof(dd)));
        CUDA_CHECK(cudaMalloc(&d_pw, nS * sizeof(dd))); CUDA_CHECK(cudaMalloc(&d_pwz, nS * sizeof(dd)));
        CUDA_CHECK(cudaMalloc(&d_rc, nS * 4)); CUDA_CHECK(cudaMalloc(&d_pc, nS * 4));
        CUDA_CHECK(cudaMalloc(&d_cxc, nS * 8)); CUDA_CHECK(cudaMalloc(&d_cyc, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_cswx, (nS + 1) * sizeof(dd))); CUDA_CHECK(cudaMalloc(&d_cswzx, (nS + 1) * sizeof(dd)));
        CUDA_CHECK(cudaMalloc(&d_cswy, (nS + 1) * sizeof(dd))); CUDA_CHECK(cudaMalloc(&d_cswzy, (nS + 1) * sizeof(dd)));
        CUDA_CHECK(cudaMalloc(&d_ccx, (nS + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_ccy, (nS + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_idx0, nS * 4)); CUDA_CHECK(cudaMalloc(&d_idx1, nS * 4));
        CUDA_CHECK(cudaMalloc(&d_cfx, nS * 8)); CUDA_CHECK(cudaMalloc(&d_cfy, nS * 8)); CUDA_CHECK(cudaMalloc(&d_cfmy, nS * 8));
        CUDA_CHECK(cudaMalloc(&d_cfw, nS * 8));
        std::vector<uint32_t> hpofs = {0U, nS};
        std::vector<int32_t> hfp0(nR, 0);
        CUDA_CHECK(cudaMalloc(&d_fpofs, 8)); CUDA_CHECK(cudaMemcpy(d_fpofs, hpofs.data(), 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_fp0, nR * 4)); CUDA_CHECK(cudaMemcpy(d_fp0, hfp0.data(), nR * 4, cudaMemcpyHostToDevice));

        size_t ts1 = 0, ts2 = 0, tsc1 = 0, tsc2 = 0, tsc3 = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, ts1, d_xk0, d_xk1, d_xv0, d_xv1, nS, 0, end_bit));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, ts2, d_xk0, d_xk1, d_idx0, d_idx1, nS, 0, end_bit));
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, tsc1, d_rw, d_pw, DDAddOp(), nS));
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tsc2, d_rc, d_pc, nS));
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, tsc3, d_cfy, d_cfmy, I64MaxOp(), nS));
        size_t tmp_bytes = std::max({ts1, ts2, tsc1, tsc2, tsc3});
        void* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

        const int GRID_S = static_cast<int>((nS + TPB - 1) / TPB);
        const int GRID_S1 = static_cast<int>((nS + 1 + TPB - 1) / TPB);
        std::vector<double> ch_out(nR);

        auto run_cold_ramp = [&](double& h2d, double& bld, double& prb, double& d2h) {
            double t0 = now_ms();
            CUDA_CHECK(cudaMemcpy(d_sst, tbl.s_st.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sen, tbl.s_en.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sw, tbl.s_w.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_crst, tbl.r_st.data(), nR * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cren, tbl.r_en.data(), nR * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            double t1 = now_ms();

            kernel_prepare_eroded_nb<<<GRID_S, TPB>>>(d_sst, d_sen, d_sw, nS, tau, strict ? 1 : 0, t_origin, sentinel,
                                                      d_xk0, d_xv0, d_yk0, d_yv0);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_xk0, d_xk1, d_xv0, d_xv1, nS, 0, end_bit));
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_yk0, d_yk1, d_yv0, d_yv1, nS, 0, end_bit));
            kernel_fill_dd_rev_nb<<<GRID_S, TPB>>>(d_xk1, d_xv1, nS, sentinel, d_rw, d_rwz, d_rc);
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, tmp_bytes, d_rw, d_pw, DDAddOp(), nS));
            if (!is_q4) CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, tmp_bytes, d_rwz, d_pwz, DDAddOp(), nS));
            else CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_rc, d_pc, nS));
            kernel_unreverse_dd_nb<<<GRID_S1, TPB>>>(d_xk1, d_pw, d_pwz, d_pc, nS, sentinel, d_cxc, d_cswx, d_cswzx, d_ccx);

            kernel_fill_dd_rev_nb<<<GRID_S, TPB>>>(d_yk1, d_yv1, nS, sentinel, d_rw, d_rwz, d_rc);
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, tmp_bytes, d_rw, d_pw, DDAddOp(), nS));
            if (!is_q4) CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, tmp_bytes, d_rwz, d_pwz, DDAddOp(), nS));
            else CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp, tmp_bytes, d_rc, d_pc, nS));
            kernel_unreverse_dd_nb<<<GRID_S1, TPB>>>(d_yk1, d_pw, d_pwz, d_pc, nS, sentinel, d_cyc, d_cswy, d_cswzy, d_ccy);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t2 = now_ms();

            if (is_q4) kernel_ramp_probe_q4_p1<<<GRID_R, TPB>>>(d_crst, d_cren, nR, tau, t_origin, strict ? 1 : 0, d_cxc, nS, d_cswx, d_ccx, d_cyc, nS, d_cswy, d_ccy, d_cqout, d_cqcnt);
            else kernel_ramp_probe_q123_p1<<<GRID_R, TPB>>>(d_crst, d_cren, nR, tau, t_origin, d_cxc, nS, d_cswx, d_cswzx, d_cyc, nS, d_cswy, d_cswzy, d_cqout);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t3 = now_ms();
            CUDA_CHECK(cudaMemcpy(ch_out.data(), d_cqout, nR * 8, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double t4 = now_ms();
            h2d = t1 - t0; bld = t2 - t1; prb = t3 - t2; d2h = t4 - t3;
        };

        auto run_cold_fs = [&](double& h2d, double& bld, double& prb, double& d2h) {
            double t0 = now_ms();
            CUDA_CHECK(cudaMemcpy(d_sst, tbl.s_st.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sen, tbl.s_en.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sw, tbl.s_w.data(), nS * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_crst, tbl.r_st.data(), nR * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cren, tbl.r_en.data(), nR * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            double t1 = now_ms();

            kernel_prepare_fs_cold<<<GRID_S, TPB>>>(d_sst, d_sen, nS, tau, strict ? 1 : 0, t_origin, sentinel, d_xk0, d_idx0);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, tmp_bytes, d_xk0, d_xk1, d_idx0, d_idx1, nS, 0, end_bit));
            kernel_gather_fs_cold<<<GRID_S, TPB>>>(d_xk1, d_idx1, d_sen, d_sw, nS, tau, t_origin, sentinel, d_cfx, d_cfy, d_cfw);
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, tmp_bytes, d_cfy, d_cfmy, I64MaxOp(), nS));
            CUDA_CHECK(cudaDeviceSynchronize());
            double t2 = now_ms();

            kernel_gpu_forward_scan_csr<<<GRID_R, TPB>>>(d_fp0, d_crst, d_cren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                         d_fpofs, d_cfx, d_cfy, d_cfw, d_cfmy, d_cqout, d_cqcnt);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t3 = now_ms();
            CUDA_CHECK(cudaMemcpy(ch_out.data(), d_cqout, nR * 8, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            double t4 = now_ms();
            h2d = t1 - t0; bld = t2 - t1; prb = t3 - t2; d2h = t4 - t3;
        };

        double a0, b0, c0, d0;
        run_cold_ramp(a0, b0, c0, d0);
        for (uint32_t i = 0; i < nR; ++i) {
            double rel = std::abs(ch_out[i] - r_out[i]) / (1.0 + std::abs(r_out[i]));
            if (rel > 1e-8) throw std::runtime_error("Cold GPU Ramp parity mismatch on " + ds + " rel=" + std::to_string(rel));
        }
        std::vector<double> vh, vb, vp, vd, vt;
        for (int rep = 0; rep < 3; ++rep) { run_cold_ramp(a0, b0, c0, d0); vh.push_back(a0); vb.push_back(b0); vp.push_back(c0); vd.push_back(d0); vt.push_back(a0 + b0 + c0 + d0); }
        cold_h2d = med_vec(vh); cold_build = med_vec(vb); cold_probe = med_vec(vp); cold_d2h = med_vec(vd); cold_tot = med_vec(vt);

        run_cold_fs(a0, b0, c0, d0);
        for (uint32_t i = 0; i < nR; ++i) {
            double rel = std::abs(ch_out[i] - r_out[i]) / (1.0 + std::abs(r_out[i]));
            if (rel > 1e-8) throw std::runtime_error("Cold GPU FS parity mismatch on " + ds + " rel=" + std::to_string(rel));
        }
        std::vector<double> fvb, fvp, fvt;
        for (int rep = 0; rep < 3; ++rep) { run_cold_fs(a0, b0, c0, d0); fvb.push_back(b0); fvp.push_back(c0); fvt.push_back(a0 + b0 + c0 + d0); if (fvt.back() > 3000.0) break; }
        fs_cold_build = med_vec(fvb); fs_cold_probe = med_vec(fvp); fs_cold_tot = med_vec(fvt);

        CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_sst)); CUDA_CHECK(cudaFree(d_sen)); CUDA_CHECK(cudaFree(d_sw));
        CUDA_CHECK(cudaFree(d_crst)); CUDA_CHECK(cudaFree(d_cren)); CUDA_CHECK(cudaFree(d_cqout)); CUDA_CHECK(cudaFree(d_cqcnt));
        CUDA_CHECK(cudaFree(d_xk0)); CUDA_CHECK(cudaFree(d_xk1)); CUDA_CHECK(cudaFree(d_yk0)); CUDA_CHECK(cudaFree(d_yk1));
        CUDA_CHECK(cudaFree(d_xv0)); CUDA_CHECK(cudaFree(d_xv1)); CUDA_CHECK(cudaFree(d_yv0)); CUDA_CHECK(cudaFree(d_yv1));
        CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_rwz)); CUDA_CHECK(cudaFree(d_pw)); CUDA_CHECK(cudaFree(d_pwz));
        CUDA_CHECK(cudaFree(d_rc)); CUDA_CHECK(cudaFree(d_pc)); CUDA_CHECK(cudaFree(d_cxc)); CUDA_CHECK(cudaFree(d_cyc));
        CUDA_CHECK(cudaFree(d_cswx)); CUDA_CHECK(cudaFree(d_cswzx)); CUDA_CHECK(cudaFree(d_cswy)); CUDA_CHECK(cudaFree(d_cswzy));
        CUDA_CHECK(cudaFree(d_ccx)); CUDA_CHECK(cudaFree(d_ccy));
        CUDA_CHECK(cudaFree(d_idx0)); CUDA_CHECK(cudaFree(d_idx1)); CUDA_CHECK(cudaFree(d_fpofs)); CUDA_CHECK(cudaFree(d_fp0));
        CUDA_CHECK(cudaFree(d_cfx)); CUDA_CHECK(cudaFree(d_cfy)); CUDA_CHECK(cudaFree(d_cfmy)); CUDA_CHECK(cudaFree(d_cfw));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_rpid)); CUDA_CHECK(cudaFree(d_rst)); CUDA_CHECK(cudaFree(d_ren));
    CUDA_CHECK(cudaFree(d_porig)); CUDA_CHECK(cudaFree(d_qout)); CUDA_CHECK(cudaFree(d_qcnt));

    double mqps = (static_cast<double>(nR) / (ramp_ms * 1e-3)) / 1e6;
    std::cout << std::fixed << std::setprecision(3)
              << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
              << "\",\"P\":" << bd.P << ",\"nS\":" << nS << ",\"nR\":" << nR
              << ",\"gpu_ramp_warm_ms\":" << ramp_ms << ",\"gpu_ramp_mqps\":" << std::setprecision(1) << mqps
              << std::setprecision(3) << ",\"gpu_ramp_mb\":" << ramp_mb
              << ",\"gpu_tl_warm_ms\":" << tl_ms << ",\"gpu_tl_mb\":" << tl_mb
              << ",\"gpu_hpa_warm_ms\":" << hpa_ms << ",\"gpu_hpa_mb\":" << hpa_mb
              << ",\"gpu_fs_warm_ms\":" << fs_ms
              << ",\"speedup_vs_gpu_hpa\":" << std::setprecision(2) << (hpa_ms > 0.0 ? (hpa_ms / std::max(0.001, ramp_ms)) : -1.0)
              << ",\"speedup_vs_gpu_fs\":" << (fs_ms / std::max(0.001, ramp_ms))
              << std::setprecision(3) << ",\"end_bit\":" << end_bit_used
              << ",\"cold_h2d_ms\":" << cold_h2d << ",\"cold_build_ms\":" << cold_build
              << ",\"cold_probe_ms\":" << cold_probe << ",\"cold_d2h_ms\":" << cold_d2h
              << ",\"cold_total_ms\":" << cold_tot
              << ",\"fs_cold_build_ms\":" << fs_cold_build << ",\"fs_cold_probe_ms\":" << fs_cold_probe
              << ",\"fs_cold_total_ms\":" << fs_cold_tot
              << ",\"max_rel_err\":" << std::scientific << max_rel_fs << std::fixed
              << ",\"total_agg\":" << std::setprecision(2) << tot_s_r << "}\n" << std::flush;
}

static int run_self_test() {
    auto tbl_p1 = gen_p1_k(10000, 2000, 64.0, true, 12345);
    bench_gpu_dataset("SELF_TEST", "Synth_P1_10k", tbl_p1, false, 0, true, true);
    bench_gpu_dataset("SELF_TEST", "Synth_P1_10k", tbl_p1, true, 1500, true, true);
    auto tbl_mp = gen_multipart(12000, 3000, 17, 32.0, 54321);
    bench_gpu_dataset("SELF_TEST", "Synth_P17_12k", tbl_mp, false, 0, true, false);
    bench_gpu_dataset("SELF_TEST", "Synth_P17_12k", tbl_mp, true, 1500, true, false);
    std::cout << "[SELF-TEST] PASS: A100 GPU_RampInterval, GPU_TL_Coal, GPU_ForwardScan, GPU_SS_HINT_PreAgg (P=1 & P=17 CSR + narrow-bit Cold CUB) 100% parity verified.\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    // real <bin_path> <ds_name> <tau_q4> <include_hint:0|1> <include_cold_pcie:0|1> [qbin_path]
    if (mode == "real") {
        IntervalTable tbl = load_binary(argv[2]);
        std::string ds = argv[3];
        int64_t tau_q4 = std::stoll(argv[4]);
        bool inc_hint = (std::stoi(argv[5]) != 0);
        bool inc_cold = (std::stoi(argv[6]) != 0);
        if (argc >= 8 && std::string(argv[7]) != "NONE") apply_qbin(tbl, argv[7]);
        bench_gpu_dataset("A_GPU_Real", ds, tbl, false, 0, inc_hint, inc_cold);
        bench_gpu_dataset("A_GPU_Real", ds, tbl, true, tau_q4, inc_hint, inc_cold);
        return 0;
    }

    if (mode == "skew_sweep") {
        for (bool skewed : {false, true}) {
            for (double tk : {4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0}) {
                auto tbl = gen_p1_k(2000000, 200000, tk, skewed, 70000 + static_cast<uint64_t>(tk) + (skewed ? 1000 : 0));
                std::ostringstream ds;
                ds << (skewed ? "Skewed_2Mx200k_k" : "Uniform_2Mx200k_k") << static_cast<int>(tk);
                bench_gpu_dataset("B_GPU_Divergence_Sweep", ds.str(), tbl, false, 0, true, false);
            }
        }
        return 0;
    }
    return 2;
}
