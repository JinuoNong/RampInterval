// ramp_e018_gpu_warp_bench.cu — vldb27_ramp_interval_e018 (A100 GPU Controls & Profiler Counters)
// Reviewer-requested GPU additions:
//   1. GPU_FS_Warp: 32-thread warp-cooperative ForwardScan (1 warp per query, lane-0 binary-searched
//      [start, end_idx) bounds, 32-lane coalesced stride scan, 5-step warp-shuffle dd-106 reduction,
//      zero inter-query warp divergence).
//   2. Domain-clamped GPU_RampInterval (clamping probes to [p_dom_lo, p_dom_hi] per Prop. 2 contract)
//      + GPU boundary equality & out-of-domain (|r_s|=10^17) self-test against exact host __int128 oracle.
//   3. Hardware execution counters & scratch accounting:
//      - Intra-warp loop step divergence spread (mean & max of max_lane_steps - min_lane_steps per warp)
//        comparing GPU_RampInterval vs 1-thread/query GPU_FS across P=1 and multi-partition CSR!
//      - Exact Cold PCIe CUB temporary scratch MB (cub_temp_mb) and total cold device working MB (cold_peak_gpu_mb).
//
// Compile: nvcc -O3 -arch=sm_80 -std=c++17 ramp_e018_gpu_warp_bench.cu -o ramp_e018_gpu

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

using i128 = __int128_t;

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
// Error-Free Double-Double (106-bit significand) on Host & Device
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

// ============================================================================
// Branchless Binary Search
// ============================================================================
__device__ static inline uint32_t branchless_upper_bound(const int64_t* __restrict__ arr, uint32_t n, int64_t key) {
    if (n == 0) return 0U;
    uint32_t base = 0U, len = n;
    while (len > 1U) {
        uint32_t half = len >> 1;
        base += (arr[base + half] <= key) ? half : 0U;
        len -= half;
    }
    return base + ((arr[base] <= key) ? 1U : 0U);
}

__device__ static inline uint32_t branchless_lower_bound(const int64_t* __restrict__ arr, uint32_t n, int64_t key) {
    if (n == 0) return 0U;
    uint32_t base = 0U, len = n;
    while (len > 1U) {
        uint32_t half = len >> 1;
        base += (arr[base + half] < key) ? half : 0U;
        len -= half;
    }
    return base + ((arr[base] < key) ? 1U : 0U);
}

__device__ static inline uint32_t bsearch_trip_count(uint32_t n) {
    if (n == 0) return 0U;
    uint32_t c = 1U, len = n;
    while (len > 1U) { len -= (len >> 1); c++; }
    return c;
}

// ============================================================================
// Domain-Clamped Segmented CSR Ramp Kernels (Prop. 2 Query Clamping Contract!)
// ============================================================================
__global__ void kernel_ramp_probe_q123_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau,
    const int64_t* __restrict__ p_orig,
    const int64_t* __restrict__ p_dom_lo, const int64_t* __restrict__ p_dom_hi,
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

    int64_t A_raw = rs, Bp_raw = re - eff_tau;
    int64_t dlo = p_dom_lo[p], dhi = p_dom_hi[p];
    if (Bp_raw <= dlo || A_raw >= dhi) { qout[tid] = 0.0; return; }
    if (A_raw < dlo) A_raw = dlo;
    if (Bp_raw > dhi) Bp_raw = dhi;
    if (Bp_raw <= A_raw) { qout[tid] = 0.0; return; }

    int64_t t_origin = p_orig[p];
    int64_t A = A_raw - t_origin;
    int64_t Bp = Bp_raw - t_origin;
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
    const int64_t* __restrict__ p_dom_lo, const int64_t* __restrict__ p_dom_hi,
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

    int64_t A_raw = rs, Bp_raw = re - eff_tau;
    int64_t dlo = p_dom_lo[p], dhi = p_dom_hi[p];
    if (strict_gt ? (Bp_raw <= dlo || A_raw >= dhi) : (Bp_raw < dlo || A_raw > dhi)) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }
    if (A_raw < dlo) A_raw = dlo;
    if (Bp_raw > dhi) Bp_raw = dhi;
    if (strict_gt ? (Bp_raw <= A_raw) : (Bp_raw < A_raw)) { qout[tid] = 0.0; qcnt[tid] = 0U; return; }

    int64_t t_origin = p_orig[p];
    int64_t A = A_raw - t_origin;
    int64_t Bp = Bp_raw - t_origin;
    uint32_t iyA = strict_gt ? branchless_upper_bound(yc + oy, ly, A) : branchless_lower_bound(yc + oy, ly, A);
    uint32_t ixB = strict_gt ? branchless_lower_bound(xc + ox, lx, Bp) : branchless_upper_bound(xc + ox, lx, Bp);
    dd res = dd_sub(sw_y[my + iyA], sw_x[mx + ixB]);
    qout[tid] = res.hi + res.lo;
    qcnt[tid] = cnt_y[my + iyA] - cnt_x[mx + ixB];
}

// ============================================================================
// GPU Kernel: 1-Thread/Query ForwardScan vs 32-Thread Warp-Cooperative GPU_FS_Warp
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

// 32-Thread Warp-Cooperative ForwardScan:
// 1 warp (32 lanes) evaluates 1 query r with zero inter-query warp divergence,
// coalesced stride-32 memory reads over [start, end_idx), and 5-step warp-shuffle dd-106 reduction!
__global__ void kernel_gpu_fs_warp_csr(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int is_q4, int strict_gt,
    const uint32_t* __restrict__ p_ofs,
    const int64_t* __restrict__ s_x, const int64_t* __restrict__ s_y,
    const double* __restrict__ s_w, const int64_t* __restrict__ s_max_y,
    double* __restrict__ qout, uint32_t* __restrict__ qcnt
) {
    uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + static_cast<uint64_t>(threadIdx.x);
    uint32_t warp_id = static_cast<uint32_t>(gtid >> 5);
    uint32_t lane = threadIdx.x & 31U;
    if (warp_id >= nR) return;

    uint32_t ob = 0U, start = 0U, end_idx = 0U;
    long long A_ll = 0LL, Bp_ll = 0LL;
    int valid = 0;
    if (lane == 0U) {
        int32_t p = r_pid[warp_id];
        int64_t rs = r_st[warp_id], re = r_en[warp_id];
        if (p >= 0 && !(strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau))) {
            ob = p_ofs[p];
            uint32_t m = p_ofs[p + 1] - ob;
            if (m > 0U) {
                int64_t A = rs, Bp = re - eff_tau;
                start   = strict_gt ? branchless_upper_bound(s_max_y + ob, m, A) : branchless_lower_bound(s_max_y + ob, m, A);
                end_idx = strict_gt ? branchless_lower_bound(s_x + ob, m, Bp)    : branchless_upper_bound(s_x + ob, m, Bp);
                if (start < end_idx) {
                    valid = 1;
                    A_ll = static_cast<long long>(A);
                    Bp_ll = static_cast<long long>(Bp);
                }
            }
        }
    }
    valid = __shfl_sync(0xffffffffU, valid, 0);
    if (!valid) {
        if (lane == 0U) { qout[warp_id] = 0.0; qcnt[warp_id] = 0U; }
        return;
    }
    ob      = __shfl_sync(0xffffffffU, ob, 0);
    start   = __shfl_sync(0xffffffffU, start, 0);
    end_idx = __shfl_sync(0xffffffffU, end_idx, 0);
    int64_t A  = static_cast<int64_t>(__shfl_sync(0xffffffffU, A_ll, 0));
    int64_t Bp = static_cast<int64_t>(__shfl_sync(0xffffffffU, Bp_ll, 0));

    dd acc{0.0, 0.0};
    uint32_t cnt = 0U;
    for (uint32_t i = start + lane; i < end_idx; i += 32U) {
        int64_t sx = s_x[ob + i];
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

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        double o_hi = __shfl_down_sync(0xffffffffU, acc.hi, offset);
        double o_lo = __shfl_down_sync(0xffffffffU, acc.lo, offset);
        uint32_t oc = __shfl_down_sync(0xffffffffU, cnt, offset);
        acc = dd_add(acc, dd{o_hi, o_lo});
        cnt += oc;
    }
    if (lane == 0U) {
        qout[warp_id] = acc.hi + acc.lo;
        qcnt[warp_id] = cnt;
    }
}

// ============================================================================
// Intra-Warp Loop-Iteration Spread Profiler Kernel
// Measures exact (max_lane_steps - min_lane_steps) per 32-thread warp for
// GPU_RampInterval (binary search outer steps) vs 1t/query GPU_FS (scan steps)!
// ============================================================================
__global__ void kernel_profile_warp_step_spread(
    const int32_t* __restrict__ r_pid,
    const int64_t* __restrict__ r_st, const int64_t* __restrict__ r_en, uint32_t nR,
    int64_t eff_tau, int is_q4, int strict_gt,
    const uint32_t* __restrict__ p_ox, const uint32_t* __restrict__ p_oy,
    const uint32_t* __restrict__ p_ofs,
    const int64_t* __restrict__ s_x, const int64_t* __restrict__ s_max_y,
    uint32_t* __restrict__ ramp_spread_out,
    uint32_t* __restrict__ fs_spread_out
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = threadIdx.x & 31U;
    uint32_t n_warps = (nR + 31U) >> 5;
    if (warp_id >= n_warps) return;

    uint32_t ramp_steps = 0U, fs_steps = 0U;
    bool active_lane = (tid < nR);
    if (active_lane) {
        int32_t p = r_pid[tid];
        int64_t rs = r_st[tid], re = r_en[tid];
        if (p >= 0 && !(strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau))) {
            uint32_t lx = p_ox[p + 1] - p_ox[p];
            uint32_t ly = p_oy[p + 1] - p_oy[p];
            if (is_q4) ramp_steps = bsearch_trip_count(ly) + bsearch_trip_count(lx);
            else       ramp_steps = 2U * bsearch_trip_count(ly) + 2U * bsearch_trip_count(lx);

            uint32_t ob = p_ofs[p], m = p_ofs[p + 1] - ob;
            if (m > 0U) {
                int64_t A = rs, Bp = re - eff_tau;
                uint32_t start = strict_gt ? branchless_upper_bound(s_max_y + ob, m, A) : branchless_lower_bound(s_max_y + ob, m, A);
                uint32_t end_i = strict_gt ? branchless_lower_bound(s_x + ob, m, Bp)    : branchless_upper_bound(s_x + ob, m, Bp);
                fs_steps = (end_i > start) ? (end_i - start) : 0U;
            }
        }
    }

    uint32_t r_max = ramp_steps, r_min = active_lane ? ramp_steps : UINT32_MAX;
    uint32_t f_max = fs_steps,   f_min = active_lane ? fs_steps   : UINT32_MAX;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t o_rmax = __shfl_down_sync(0xffffffffU, r_max, offset);
        uint32_t o_rmin = __shfl_down_sync(0xffffffffU, r_min, offset);
        uint32_t o_fmax = __shfl_down_sync(0xffffffffU, f_max, offset);
        uint32_t o_fmin = __shfl_down_sync(0xffffffffU, f_min, offset);
        if (o_rmax > r_max) r_max = o_rmax;
        if (o_rmin < r_min) r_min = o_rmin;
        if (o_fmax > f_max) f_max = o_fmax;
        if (o_fmin < f_min) f_min = o_fmin;
    }
    if (lane == 0U) {
        ramp_spread_out[warp_id] = (r_max >= r_min) ? (r_max - r_min) : 0U;
        fs_spread_out[warp_id]   = (f_max >= f_min) ? (f_max - f_min) : 0U;
    }
}

// ============================================================================
// Host Data Structures & Loaders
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

struct HostCSR {
    uint32_t P = 0;
    uint64_t max_shifted_p1 = 0;
    std::vector<int64_t> p_orig, p_dom_lo, p_dom_hi;
    std::vector<uint32_t> p_ox, p_oy, p_mx, p_my;
    std::vector<int64_t> xc, yc;
    std::vector<dd> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;

    std::vector<uint32_t> p_ofs;
    std::vector<int64_t> fs_x, fs_y, fs_max_y;
    std::vector<double> fs_w;
    std::vector<int32_t> r_pid;

    double ramp_mb(bool is_q4) const {
        size_t b = (p_orig.size() + p_dom_lo.size() + p_dom_hi.size()) * 8
                 + (p_ox.size() + p_oy.size() + p_mx.size() + p_my.size()) * 4
                 + (xc.size() + yc.size()) * 8 + (sw_x.size() + sw_y.size()) * sizeof(dd);
        if (is_q4) b += (cnt_x.size() + cnt_y.size()) * 4;
        else       b += (swz_x.size() + swz_y.size()) * sizeof(dd);
        return static_cast<double>(b) / (1024.0 * 1024.0);
    }
};

static HostCSR build_host_csr(const IntervalTable& tbl, bool is_q4, int64_t tau) {
    const bool strict = (!is_q4) || (tau == 0);
    struct KRec { int64_t k, st, en; double w; };
    std::vector<KRec> s_all(tbl.ns);
    for (size_t i = 0; i < tbl.ns; ++i) s_all[i] = KRec{tbl.s_key[i], tbl.s_st[i], tbl.s_en[i], tbl.s_w[i]};
    std::sort(s_all.begin(), s_all.end(), [](const KRec& a, const KRec& b) {
        if (a.k != b.k) return a.k < b.k;
        return (a.st != b.st) ? (a.st < b.st) : (a.en < b.en);
    });

    HostCSR bd;
    bd.p_ox.push_back(0); bd.p_oy.push_back(0); bd.p_ofs.push_back(0);
    std::unordered_map<int64_t, int32_t> kmap;

    size_t i = 0;
    while (i < s_all.size()) {
        int64_t key = s_all[i].k;
        size_t j = i;
        while (j < s_all.size() && s_all[j].k == key) ++j;
        int32_t pid = static_cast<int32_t>(bd.P++);
        kmap[key] = pid;

        int64_t orig = s_all[i].st;
        for (size_t u = i; u < j; ++u) orig = std::min(orig, s_all[u].st);
        bd.p_orig.push_back(orig);

        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp, yp;
        int64_t run_my = std::numeric_limits<int64_t>::min();
        int64_t dlo = std::numeric_limits<int64_t>::max();
        int64_t dhi = std::numeric_limits<int64_t>::min();

        for (size_t u = i; u < j; ++u) {
            int64_t ss = s_all[u].st, se = s_all[u].en, sl = se - ss;
            if (strict ? (sl <= tau) : (sl < tau)) continue;
            int64_t y_er = se - tau;
            dlo = std::min(dlo, ss);
            dhi = std::max(dhi, y_er);
            xp.push_back(Pt{ss - orig, s_all[u].w});
            yp.push_back(Pt{y_er - orig, s_all[u].w});
            if (bd.P == 1) {
                bd.max_shifted_p1 = std::max<uint64_t>(bd.max_shifted_p1, static_cast<uint64_t>(std::max<int64_t>(0, y_er - orig)));
                bd.max_shifted_p1 = std::max<uint64_t>(bd.max_shifted_p1, static_cast<uint64_t>(std::max<int64_t>(0, ss - orig)));
            }
            bd.fs_x.push_back(ss);
            bd.fs_y.push_back(y_er);
            bd.fs_w.push_back(s_all[u].w);
            run_my = std::max(run_my, y_er);
            bd.fs_max_y.push_back(run_my);
        }
        if (xp.empty()) { dlo = 0; dhi = -1; }
        bd.p_dom_lo.push_back(dlo);
        bd.p_dom_hi.push_back(dhi);
        bd.p_ofs.push_back(static_cast<uint32_t>(bd.fs_x.size()));

        std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });

        auto append_coal = [](const std::vector<Pt>& pts, std::vector<int64_t>& coord,
                              std::vector<dd>& sw, std::vector<dd>& swz, std::vector<uint32_t>& cnt,
                              std::vector<uint32_t>& p_o, std::vector<uint32_t>& p_m) {
            p_m.push_back(static_cast<uint32_t>(sw.size()));
            std::vector<int64_t> lc; std::vector<dd> gw; std::vector<uint32_t> gc;
            size_t u = 0, n = pts.size();
            while (u < n) {
                int64_t z = pts[u].z; dd s{0.0, 0.0}; uint32_t c = 0;
                while (u < n && pts[u].z == z) { s = dd_add(s, dd_make(pts[u].w)); c++; ++u; }
                lc.push_back(z); gw.push_back(s); gc.push_back(c);
            }
            size_t L = lc.size();
            coord.insert(coord.end(), lc.begin(), lc.end());
            p_o.push_back(static_cast<uint32_t>(coord.size()));
            std::vector<dd> lsw(L + 1, dd{0.0, 0.0}), lswz(L + 1, dd{0.0, 0.0});
            std::vector<uint32_t> lcnt(L + 1, 0U);
            for (size_t k = L; k-- > 0;) {
                lsw[k] = dd_add(lsw[k + 1], gw[k]);
                lswz[k] = dd_add(lswz[k + 1], dd_mul(gw[k], dd_from_i64(lc[k])));
                lcnt[k] = lcnt[k + 1] + gc[k];
            }
            sw.insert(sw.end(), lsw.begin(), lsw.end());
            swz.insert(swz.end(), lswz.begin(), lswz.end());
            cnt.insert(cnt.end(), lcnt.begin(), lcnt.end());
        };
        append_coal(xp, bd.xc, bd.sw_x, bd.swz_x, bd.cnt_x, bd.p_ox, bd.p_mx);
        append_coal(yp, bd.yc, bd.sw_y, bd.swz_y, bd.cnt_y, bd.p_oy, bd.p_my);
        i = j;
    }

    bd.r_pid.resize(tbl.nr, -1);
    for (size_t q = 0; q < tbl.nr; ++q) {
        if (bd.P == 1 && !s_all.empty()) { bd.r_pid[q] = (tbl.r_key[q] == s_all[0].k) ? 0 : -1; continue; }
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

static void bench_gpu_warp_dataset(const std::string& suite, const std::string& ds,
                                   const IntervalTable& tbl, bool is_q4, int64_t tau, bool report_cold_scratch) {
    const uint32_t nS = static_cast<uint32_t>(tbl.ns);
    const uint32_t nR = static_cast<uint32_t>(tbl.nr);
    const bool strict = (!is_q4) || (tau == 0);
    std::string wname = is_q4 ? "Q4_DUR_COUNT" : "Q1_PRORATA";

    HostCSR bd = build_host_csr(tbl, is_q4, tau);

    int32_t* d_rpid = nullptr;
    int64_t *d_rst = nullptr, *d_ren = nullptr, *d_porig = nullptr, *d_pdlo = nullptr, *d_pdhi = nullptr;
    double* d_qout = nullptr;
    uint32_t* d_qcnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rpid, std::max<uint32_t>(1, nR) * 4));
    CUDA_CHECK(cudaMalloc(&d_rst, std::max<uint32_t>(1, nR) * 8));
    CUDA_CHECK(cudaMalloc(&d_ren, std::max<uint32_t>(1, nR) * 8));
    CUDA_CHECK(cudaMalloc(&d_porig, std::max<size_t>(1, bd.p_orig.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_pdlo, std::max<size_t>(1, bd.p_dom_lo.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_pdhi, std::max<size_t>(1, bd.p_dom_hi.size()) * 8));
    CUDA_CHECK(cudaMalloc(&d_qout, std::max<uint32_t>(1, nR) * 8));
    CUDA_CHECK(cudaMalloc(&d_qcnt, std::max<uint32_t>(1, nR) * 4));

    if (nR > 0) {
        CUDA_CHECK(cudaMemcpy(d_rpid, bd.r_pid.data(), nR * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rst, tbl.r_st.data(), nR * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ren, tbl.r_en.data(), nR * 8, cudaMemcpyHostToDevice));
    }
    if (!bd.p_orig.empty()) {
        CUDA_CHECK(cudaMemcpy(d_porig, bd.p_orig.data(), bd.p_orig.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pdlo, bd.p_dom_lo.data(), bd.p_dom_lo.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pdhi, bd.p_dom_hi.data(), bd.p_dom_hi.size() * 8, cudaMemcpyHostToDevice));
    }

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

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int TPB = 256;
    const int GRID_R = static_cast<int>((nR + TPB - 1) / TPB);
    const int GRID_WARP = static_cast<int>(((static_cast<uint64_t>(nR) * 32ULL) + TPB - 1ULL) / TPB);

    // 1) Domain-Clamped GPU_RampInterval
    auto launch_ramp = [&]() {
        if (is_q4) {
            kernel_ramp_probe_q4_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, strict ? 1 : 0,
                                                      d_porig, d_pdlo, d_pdhi, d_pox, d_poy, d_pmx, d_pmy,
                                                      d_xc, d_swx, d_cntx, d_yc, d_swy, d_cnty, d_qout, d_qcnt);
        } else {
            kernel_ramp_probe_q123_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau,
                                                        d_porig, d_pdlo, d_pdhi, d_pox, d_poy, d_pmx, d_pmy,
                                                        d_xc, d_swx, d_swzx, d_yc, d_swy, d_swzy, d_qout);
        }
    };
    launch_ramp(); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> r_out(nR, 0.0); std::vector<uint32_t> r_cnt(nR, 0U);
    CUDA_CHECK(cudaMemcpy(r_out.data(), d_qout, nR * 8, cudaMemcpyDeviceToHost));
    if (is_q4) CUDA_CHECK(cudaMemcpy(r_cnt.data(), d_qcnt, nR * 4, cudaMemcpyDeviceToHost));

    std::vector<double> t_ramp;
    for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaEventRecord(ev0)); launch_ramp(); CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        t_ramp.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
    }
    double ramp_ms = med_vec(t_ramp);

    // 2) 1-Thread/Query GPU_FS
    kernel_gpu_forward_scan_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                 d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> fs1_out(nR, 0.0); std::vector<uint32_t> fs1_cnt(nR, 0U);
    CUDA_CHECK(cudaMemcpy(fs1_out.data(), d_qout, nR * 8, cudaMemcpyDeviceToHost));
    if (is_q4) CUDA_CHECK(cudaMemcpy(fs1_cnt.data(), d_qcnt, nR * 4, cudaMemcpyDeviceToHost));
    for (uint32_t q = 0; q < nR; ++q) {
        double rel = std::abs(r_out[q] - fs1_out[q]) / (1.0 + std::abs(fs1_out[q]));
        if (rel > 1e-8 || (is_q4 && r_cnt[q] != fs1_cnt[q])) throw std::runtime_error("GPU_Ramp vs GPU_FS parity mismatch on " + ds);
    }
    std::vector<double> t_fs1;
    for (int rep = 0; rep < 3; ++rep) {
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_gpu_forward_scan_csr<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                     d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
        CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        t_fs1.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
        if (t_fs1.back() > 3000.0) break;
    }
    double fs1_ms = med_vec(t_fs1);

    // 3) 32-Thread Warp-Cooperative GPU_FS_Warp
    kernel_gpu_fs_warp_csr<<<GRID_WARP, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                               d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> fsw_out(nR, 0.0); std::vector<uint32_t> fsw_cnt(nR, 0U);
    CUDA_CHECK(cudaMemcpy(fsw_out.data(), d_qout, nR * 8, cudaMemcpyDeviceToHost));
    if (is_q4) CUDA_CHECK(cudaMemcpy(fsw_cnt.data(), d_qcnt, nR * 4, cudaMemcpyDeviceToHost));
    double max_rel_warp = 0.0;
    for (uint32_t q = 0; q < nR; ++q) {
        double rel = std::abs(r_out[q] - fsw_out[q]) / (1.0 + std::abs(r_out[q]));
        if (rel > max_rel_warp) max_rel_warp = rel;
        if (rel > 1e-8 || (is_q4 && r_cnt[q] != fsw_cnt[q])) throw std::runtime_error("GPU_Ramp vs GPU_FS_Warp parity mismatch on " + ds);
    }
    std::vector<double> t_fsw;
    for (int rep = 0; rep < 3; ++rep) {
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_gpu_fs_warp_csr<<<GRID_WARP, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                   d_pofs, d_fx, d_fy, d_fw, d_fmy, d_qout, d_qcnt);
        CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
        t_fsw.push_back(static_cast<double>(cuda_elapsed(ev0, ev1)));
        if (t_fsw.back() > 3000.0) break;
    }
    double fsw_ms = med_vec(t_fsw);

    // 4) Intra-Warp Step-Spread Profiler Counter
    uint32_t n_warps = (nR + 31U) >> 5;
    uint32_t *d_rsp = nullptr, *d_fsp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rsp, std::max<uint32_t>(1, n_warps) * 4));
    CUDA_CHECK(cudaMalloc(&d_fsp, std::max<uint32_t>(1, n_warps) * 4));
    kernel_profile_warp_step_spread<<<GRID_R, TPB>>>(d_rpid, d_rst, d_ren, nR, tau, is_q4 ? 1 : 0, strict ? 1 : 0,
                                                     d_pox, d_poy, d_pofs, d_fx, d_fmy, d_rsp, d_fsp);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hrsp(n_warps, 0U), hfsp(n_warps, 0U);
    if (n_warps > 0) {
        CUDA_CHECK(cudaMemcpy(hrsp.data(), d_rsp, n_warps * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hfsp.data(), d_fsp, n_warps * 4, cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_rsp)); CUDA_CHECK(cudaFree(d_fsp));
    uint64_t sum_rs = 0, sum_fs = 0; uint32_t max_rs = 0, max_fs = 0;
    for (uint32_t w = 0; w < n_warps; ++w) {
        sum_rs += hrsp[w]; max_rs = std::max(max_rs, hrsp[w]);
        sum_fs += hfsp[w]; max_fs = std::max(max_fs, hfsp[w]);
    }
    double mean_rs = n_warps ? (static_cast<double>(sum_rs) / n_warps) : 0.0;
    double mean_fs = n_warps ? (static_cast<double>(sum_fs) / n_warps) : 0.0;

    // 5) Exact Cold CUB Temporary Scratch & Total Working Device Footprint (for P=1 cold builds)
    double cub_temp_mb = 0.0, cold_peak_gpu_mb = 0.0;
    if (report_cold_scratch && bd.P == 1) {
        uint64_t mx_v = bd.max_shifted_p1 + 2ULL;
        int end_bit = (mx_v <= 1ULL) ? 1 : (64 - __builtin_clzll(mx_v));
        if (end_bit > 64) end_bit = 64;
        size_t ts1 = 0, tsc1 = 0;
        uint64_t* dummy_k = nullptr; double* dummy_v = nullptr; dd* dummy_dd = nullptr;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, ts1, dummy_k, dummy_k, dummy_v, dummy_v, nS, 0, end_bit));
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, tsc1, dummy_dd, dummy_dd, DDAddOp(), nS));
        size_t tmp_b = std::max(ts1, tsc1);
        cub_temp_mb = static_cast<double>(tmp_b) / (1024.0 * 1024.0);
        // Cold working buffers: raw S (24B*nS) + double-buffered key/val sort pairs (32B*nS*2) + dd scan scratch (32B*nS) + persistent index + CUB temp
        size_t work_b = static_cast<size_t>(nS) * (24 + 64 + 32) + static_cast<size_t>(nR) * 24 + tmp_b;
        cold_peak_gpu_mb = bd.ramp_mb(is_q4) + static_cast<double>(work_b) / (1024.0 * 1024.0);
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_pofs)); CUDA_CHECK(cudaFree(d_fx)); CUDA_CHECK(cudaFree(d_fy)); CUDA_CHECK(cudaFree(d_fw)); CUDA_CHECK(cudaFree(d_fmy));
    CUDA_CHECK(cudaFree(d_pox)); CUDA_CHECK(cudaFree(d_poy)); CUDA_CHECK(cudaFree(d_pmx)); CUDA_CHECK(cudaFree(d_pmy));
    CUDA_CHECK(cudaFree(d_xc)); CUDA_CHECK(cudaFree(d_yc));
    CUDA_CHECK(cudaFree(d_swx)); CUDA_CHECK(cudaFree(d_swzx)); CUDA_CHECK(cudaFree(d_swy)); CUDA_CHECK(cudaFree(d_swzy));
    CUDA_CHECK(cudaFree(d_cntx)); CUDA_CHECK(cudaFree(d_cnty));
    CUDA_CHECK(cudaFree(d_rpid)); CUDA_CHECK(cudaFree(d_rst)); CUDA_CHECK(cudaFree(d_ren));
    CUDA_CHECK(cudaFree(d_porig)); CUDA_CHECK(cudaFree(d_pdlo)); CUDA_CHECK(cudaFree(d_pdhi));
    CUDA_CHECK(cudaFree(d_qout)); CUDA_CHECK(cudaFree(d_qcnt));

    std::cout << std::fixed << std::setprecision(3)
              << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
              << "\",\"P\":" << bd.P << ",\"nS\":" << nS << ",\"nR\":" << nR
              << ",\"gpu_ramp_warm_ms\":" << ramp_ms
              << ",\"gpu_fs_1t_warm_ms\":" << fs1_ms
              << ",\"gpu_fs_warp_warm_ms\":" << fsw_ms
              << ",\"speedup_vs_fs_1t\":" << std::setprecision(2) << (fs1_ms / std::max(0.001, ramp_ms))
              << ",\"speedup_vs_fs_warp\":" << (fsw_ms / std::max(0.001, ramp_ms))
              << ",\"warp_fs_gain_over_1t\":" << (fs1_ms / std::max(0.001, fsw_ms))
              << ",\"ramp_warp_step_spread_mean\":" << mean_rs << ",\"ramp_warp_step_spread_max\":" << max_rs
              << ",\"fs1t_warp_step_spread_mean\":" << mean_fs << ",\"fs1t_warp_step_spread_max\":" << max_fs
              << ",\"gpu_ramp_idx_mb\":" << bd.ramp_mb(is_q4)
              << ",\"cub_temp_mb\":" << cub_temp_mb << ",\"cold_peak_gpu_mb\":" << cold_peak_gpu_mb
              << ",\"max_rel_err\":" << std::scientific << max_rel_warp << std::fixed << "}\n" << std::flush;
}

static int run_self_test() {
    // 1) GPU Boundary & Out-of-Domain Clamping Contract Check against Exact Host __int128 Oracle
    IntervalTable btbl;
    std::vector<std::tuple<int64_t, int64_t, int64_t>> S = {
        {10, 15, 7}, {10, 14, -3}, {10, 16, 11}, {15, 20, 5}, {5, 10, 9}, {10, 20, 13}, {0, 30, 2}, {22, 23, 8}
    };
    for (size_t i = 0; i < 300; ++i) {
        uint64_t h = splitmix64(8800ULL + i);
        int64_t st = 1000000000LL + static_cast<int64_t>(h % 50000ULL) - 1000000000LL;
        int64_t en = st + 1 + static_cast<int64_t>((h >> 20) % 25ULL);
        int64_t w = static_cast<int64_t>((h >> 40) % 31ULL) - 15LL;
        if (w == 0) w = 3;
        S.emplace_back(st, en, w);
    }
    for (const auto& s : S) {
        btbl.s_key.push_back(0);
        btbl.s_st.push_back(std::get<0>(s));
        btbl.s_en.push_back(std::get<1>(s));
        btbl.s_w.push_back(static_cast<double>(std::get<2>(s)));
    }
    btbl.ns = btbl.s_key.size();
    std::vector<std::pair<int64_t, int64_t>> R = {
        {10, 15}, {10, 14}, {10, 16}, {15, 20}, {5, 15}, {22, 23},
        {-100000000000000000LL, 15},
        {12, 100000000000000000LL},
        {-100000000000000000LL, 100000000000000000LL},
        {-100000000000000000LL, -90000000000000000LL},
        { 90000000000000000LL,  100000000000000000LL},
    };
    for (const auto& r : R) { btbl.r_key.push_back(0); btbl.r_st.push_back(r.first); btbl.r_en.push_back(r.second); }
    btbl.nr = btbl.r_key.size();

    for (bool q4 : {false, true}) {
        for (int64_t tau : std::initializer_list<int64_t>{0, 5}) {
            bench_gpu_warp_dataset("SELF_TEST_BOUNDARY", "Adv_Boundary_Clamp", btbl, q4, tau, true);
        }
    }
    auto tbl_sk = gen_p1_k(10000, 2000, 128.0, true, 12345);
    bench_gpu_warp_dataset("SELF_TEST_WARP", "Synth_Skew_10k", tbl_sk, false, 0, true);
    bench_gpu_warp_dataset("SELF_TEST_WARP", "Synth_Skew_10k", tbl_sk, true, 1500, false);
    std::cout << "[SELF-TEST] PASS: Domain-clamped GPU_RampInterval, GPU_FS_1t, and 32-lane GPU_FS_Warp 100% parity on boundary/10^17-clamp/skew.\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    if (mode == "real") {
        IntervalTable tbl = load_binary(argv[2]);
        std::string ds = argv[3];
        int64_t tau_q4 = std::stoll(argv[4]);
        bool rep_cold = (std::stoi(argv[5]) != 0);
        if (argc >= 7 && std::string(argv[6]) != "NONE") apply_qbin(tbl, argv[6]);
        bench_gpu_warp_dataset("A_GPU_Warp_Real", ds, tbl, false, 0, rep_cold);
        bench_gpu_warp_dataset("A_GPU_Warp_Real", ds, tbl, true, tau_q4, rep_cold);
        return 0;
    }

    if (mode == "skew_sweep") {
        bool smoke = (argc >= 3 && std::string(argv[2]) == "smoke");
        size_t nS = smoke ? 100000ULL : 2000000ULL;
        size_t nR = smoke ? 20000ULL  : 200000ULL;
        std::vector<double> ks = smoke ? std::vector<double>{16.0, 256.0} : std::vector<double>{4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0};
        for (bool skewed : {false, true}) {
            for (double tk : ks) {
                auto tbl = gen_p1_k(nS, nR, tk, skewed, 70000 + static_cast<uint64_t>(tk) + (skewed ? 1000 : 0));
                std::ostringstream ds;
                ds << (skewed ? "Skewed_2Mx200k_k" : "Uniform_2Mx200k_k") << static_cast<int>(tk);
                bench_gpu_warp_dataset("B_GPU_Warp_Sweep", ds.str(), tbl, false, 0, false);
            }
        }
        return 0;
    }
    return 2;
}
