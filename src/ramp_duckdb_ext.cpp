// ramp_duckdb_ext.cpp — Native DuckDB 1.5.6 C++ Loadable Extension (vldb27_ramp_interval_e016)
// Registers SQL table function:
//   ramp_overlap_agg(s_table VARCHAR, r_table VARCHAR, query_kind VARCHAR, tau BIGINT)
// Returns (qid BIGINT, agg_val DOUBLE, match_cnt BIGINT) via vectorized DataChunks.
// Reads live DuckDB tables directly via DuckDB C API (duckdb_fetch_chunk), executes
// 16-thread ShiftRadix RampJoin_Auto operator, and streams outputs into DuckDB SQL pipelines.
// Also registers ramp_last_timing() -> (scan_ms DOUBLE, exec_ms DOUBLE, total_ms DOUBLE, mode VARCHAR)
// for transparent end-to-end breakdown inside SQL.

#define DUCKDB_EXTENSION_NAME ramp_interval
#define DUCKDB_EXTENSION_API_VERSION_MAJOR 1
#define DUCKDB_EXTENSION_API_VERSION_MINOR 2
#define DUCKDB_EXTENSION_API_VERSION_PATCH 0

#include "duckdb_extension.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

DUCKDB_EXTENSION_EXTERN

namespace {

static duckdb_connection g_conn = nullptr;
static std::mutex g_conn_mu;
static std::mutex g_timing_mu;
static double g_last_scan_ms = 0.0;
static double g_last_exec_ms = 0.0;
static double g_last_total_ms = 0.0;
static int64_t g_last_ns = 0;
static int64_t g_last_nr = 0;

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

static inline long double abs_ld(long double x) { return (x < 0.0L) ? -x : x; }

class ThreadPool {
public:
    explicit ThreadPool(int nthreads) : t_(std::max(1, nthreads)) {
        if (t_ > 1) {
            workers_.reserve(static_cast<size_t>(t_ - 1));
            for (int tid = 1; tid < t_; ++tid) workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }
    ~ThreadPool() {
        if (t_ > 1) {
            { std::lock_guard<std::mutex> lk(mu_); stop_ = true; gen_++; }
            cv_start_.notify_all();
            for (auto& w : workers_) w.join();
        }
    }
    int size() const { return t_; }
    template <typename Fn> void run(Fn&& fn) {
        if (t_ <= 1) { fn(0); return; }
        std::function<void(int)> task(std::forward<Fn>(fn));
        { std::lock_guard<std::mutex> lk(mu_); cur_fn_ = &task; pending_.store(t_, std::memory_order_release); gen_++; }
        cv_start_.notify_all();
        task(0);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) return;
        std::unique_lock<std::mutex> dlk(done_mu_);
        cv_done_.wait(dlk, [&]() { return pending_.load(std::memory_order_acquire) == 0; });
    }
    template <typename Fn> void parallel_for(size_t n, Fn&& fn) {
        if (n == 0) return;
        if (t_ <= 1 || n == 1) { fn(0, 0, n); return; }
        size_t active_t = std::min<size_t>(static_cast<size_t>(t_), n);
        run([&](int tid) {
            if (static_cast<size_t>(tid) >= active_t) return;
            size_t beg = (static_cast<size_t>(tid) * n) / active_t;
            size_t end = (static_cast<size_t>(tid + 1) * n) / active_t;
            if (beg < end) fn(tid, beg, end);
        });
    }
private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            std::function<void(int)>* f = nullptr;
            { std::unique_lock<std::mutex> lk(mu_); cv_start_.wait(lk, [&]() { return gen_ != my_gen; }); if (stop_) return; my_gen = gen_; f = cur_fn_; }
            (*f)(tid);
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) { { std::lock_guard<std::mutex> dlk(done_mu_); } cv_done_.notify_one(); }
        }
    }
    int t_; std::vector<std::thread> workers_;
    std::mutex mu_, done_mu_; std::condition_variable cv_start_, cv_done_;
    std::function<void(int)>* cur_fn_ = nullptr; std::atomic<int> pending_{0}; uint64_t gen_ = 0; bool stop_ = false;
};

static ThreadPool& global_pool() {
    static ThreadPool pool(16);
    return pool;
}

template <typename T, typename Cmp>
static void parallel_merge_two(ThreadPool& pool, const T* A, size_t nA, const T* B, size_t nB, T* dst, Cmp cmp) {
    if (nA == 0 && nB == 0) return;
    int nt = pool.size();
    if (nt <= 1 || (nA + nB) < 32768 || nA == 0 || nB == 0) { std::merge(A, A + nA, B, B + nB, dst, cmp); return; }
    if (nA < nB) { parallel_merge_two(pool, B, nB, A, nA, dst, cmp); return; }
    size_t K = std::min<size_t>(static_cast<size_t>(nt), std::max<size_t>(2, (nA + nB) / 16384));
    K = std::min<size_t>(K, nA);
    if (K <= 1) { std::merge(A, A + nA, B, B + nB, dst, cmp); return; }
    std::vector<size_t> ap(K + 1, 0), bp(K + 1, 0); ap[K] = nA; bp[K] = nB;
    for (size_t j = 1; j < K; ++j) { ap[j] = (j * nA) / K; bp[j] = static_cast<size_t>(std::lower_bound(B, B + nB, A[ap[j]], cmp) - B); }
    pool.run([&](int tid) {
        if (static_cast<size_t>(tid) >= K) return;
        size_t j = static_cast<size_t>(tid);
        std::merge(A + ap[j], A + ap[j + 1], B + bp[j], B + bp[j + 1], dst + ap[j] + bp[j], cmp);
    });
}

template <typename T, typename Cmp>
static void parallel_sort(ThreadPool& pool, std::vector<T>& vec, std::vector<T>& tmp, Cmp cmp) {
    const size_t n = vec.size();
    const int nt = pool.size();
    if (nt <= 1 || n < 32768) { std::sort(vec.begin(), vec.end(), cmp); return; }
    size_t K = std::min<size_t>(static_cast<size_t>(nt), std::max<size_t>(2, n / 8192));
    if (K <= 1) { std::sort(vec.begin(), vec.end(), cmp); return; }
    std::vector<std::pair<size_t, size_t>> rg;
    for (size_t i = 0; i < K; ++i) { size_t b = (i * n) / K, e = ((i + 1) * n) / K; if (b < e) rg.emplace_back(b, e); }
    pool.run([&](int tid) { if (static_cast<size_t>(tid) < rg.size()) std::sort(vec.begin() + rg[tid].first, vec.begin() + rg[tid].second, cmp); });
    tmp.resize(n);
    while (rg.size() > 1) {
        size_t pairs = rg.size() / 2;
        std::vector<std::pair<size_t, size_t>> nrg;
        for (size_t i = 0; i < pairs; ++i) nrg.emplace_back(rg[2 * i].first, rg[2 * i + 1].second);
        if (pairs == 1) {
            parallel_merge_two(pool, vec.data() + rg[0].first, rg[0].second - rg[0].first,
                               vec.data() + rg[1].first, rg[1].second - rg[1].first, tmp.data() + rg[0].first, cmp);
            if (rg.size() & 1U) { nrg.push_back(rg.back()); std::copy(vec.data() + rg.back().first, vec.data() + rg.back().second, tmp.data() + rg.back().first); }
        } else {
            pool.run([&](int tid) {
                size_t p = static_cast<size_t>(tid);
                if (p < pairs) std::merge(vec.data() + rg[2 * p].first, vec.data() + rg[2 * p].second,
                                          vec.data() + rg[2 * p + 1].first, vec.data() + rg[2 * p + 1].second, tmp.data() + rg[2 * p].first, cmp);
                else if (p == pairs && (rg.size() & 1U)) std::copy(vec.data() + rg.back().first, vec.data() + rg.back().second, tmp.data() + rg.back().first);
            });
            if (rg.size() & 1U) {
                nrg.push_back(rg.back());
                if (static_cast<size_t>(nt) <= pairs) std::copy(vec.data() + rg.back().first, vec.data() + rg.back().second, tmp.data() + rg.back().first);
            }
        }
        vec.swap(tmp); rg.swap(nrg);
    }
}

enum class QueryKind { Q1 = 0, Q2 = 1, Q3 = 2, Q4 = 3 };
struct IntervalRec { int64_t key, st, en; double w; int64_t qid; };
struct YPt { int64_t z; double ew; };

static inline bool cmp_irec(const IntervalRec& a, const IntervalRec& c) {
    if (a.key != c.key) return a.key < c.key;
    if (a.st != c.st) return a.st < c.st;
    return a.en < c.en;
}

static inline int shift_radix_passes(uint64_t max_u) {
    if (max_u == 0) return 0;
    return ((64 - __builtin_clzll(max_u)) + 10) / 11;
}

static void radix_sort_ypt(ThreadPool* pool_ptr, std::vector<YPt>& vec, std::vector<YPt>& tmp, int64_t min_z, int64_t max_z) {
    const size_t n = vec.size();
    if (n <= 1) return;
    if (min_z < 0 || n < 512) {
        if (pool_ptr && pool_ptr->size() > 1 && n >= 32768) parallel_sort(*pool_ptr, vec, tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
        else std::sort(vec.begin(), vec.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
        return;
    }
    const uint64_t max_u = static_cast<uint64_t>(max_z);
    if (max_u == 0) return;
    const int passes = shift_radix_passes(max_u);
    static constexpr int RB = 11;
    static constexpr uint32_t RS = 1U << RB;
    static constexpr uint64_t RM = RS - 1U;
    tmp.resize(n);
    const int t = (pool_ptr && pool_ptr->size() > 1 && n >= 32768) ? pool_ptr->size() : 1;
    YPt* src = vec.data(); YPt* dst = tmp.data();
    if (t == 1) {
        uint32_t hist[RS];
        for (int p = 0; p < passes; ++p) {
            int sh = p * RB;
            std::fill(hist, hist + RS, 0U);
            for (size_t i = 0; i < n; ++i) hist[(static_cast<uint64_t>(src[i].z) >> sh) & RM]++;
            bool single = false; uint32_t sum = 0;
            for (uint32_t b = 0; b < RS; ++b) { uint32_t c = hist[b]; if (c == n) { single = true; break; } hist[b] = sum; sum += c; }
            if (single) continue;
            for (size_t i = 0; i < n; ++i) dst[hist[(static_cast<uint64_t>(src[i].z) >> sh) & RM]++] = src[i];
            std::swap(src, dst);
        }
    } else {
        std::vector<std::array<uint32_t, RS>> th_hist(static_cast<size_t>(t));
        std::vector<std::array<size_t, RS>> th_off(static_cast<size_t>(t));
        for (int p = 0; p < passes; ++p) {
            int sh = p * RB;
            pool_ptr->parallel_for(n, [&](int tid, size_t beg, size_t end) {
                auto& h = th_hist[static_cast<size_t>(tid)]; h.fill(0U);
                for (size_t i = beg; i < end; ++i) h[(static_cast<uint64_t>(src[i].z) >> sh) & RM]++;
            });
            size_t sum = 0; bool single = false;
            for (uint32_t b = 0; b < RS; ++b) {
                size_t bt = 0;
                for (int tid = 0; tid < t; ++tid) { th_off[static_cast<size_t>(tid)][b] = sum + bt; bt += th_hist[static_cast<size_t>(tid)][b]; }
                if (bt == n) { single = true; break; }
                sum += bt;
            }
            if (single) continue;
            pool_ptr->parallel_for(n, [&](int tid, size_t beg, size_t end) {
                auto off = th_off[static_cast<size_t>(tid)];
                for (size_t i = beg; i < end; ++i) dst[off[(static_cast<uint64_t>(src[i].z) >> sh) & RM]++] = src[i];
            });
            std::swap(src, dst);
        }
    }
    if (src != vec.data()) vec.swap(tmp);
}

struct OutputRow { int64_t qid; double agg_val; int64_t match_cnt; };

static void execute_ramp_operator(const std::vector<int64_t>& s_k, const std::vector<int64_t>& s_st,
                                  const std::vector<int64_t>& s_en, const std::vector<double>& s_w,
                                  const std::vector<int64_t>& r_id, const std::vector<int64_t>& r_k,
                                  const std::vector<int64_t>& r_st, const std::vector<int64_t>& r_en,
                                  QueryKind qk, int64_t tau, std::vector<OutputRow>& out_rows) {
    ThreadPool& pool = global_pool();
    const int t = pool.size();
    const size_t nS = s_k.size(), nR = r_k.size();
    if (nS == 0 || nR == 0) return;

    const int64_t eff_tau = (qk == QueryKind::Q1 || qk == QueryKind::Q3) ? 0 : tau;
    const bool is_q4 = (qk == QueryKind::Q4);
    const bool strict_gt = (!is_q4) || (eff_tau == 0);
    static constexpr int NB = 256;
    const uint32_t mask = NB - 1;

    std::vector<std::vector<IntervalRec>> sbuck(NB), rbuck(NB);
    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const double* w, const int64_t* ids, std::vector<std::vector<IntervalRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NB, 0));
        pool.parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto& c = cnt[tid];
            for (size_t i = beg; i < end; ++i) c[static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask]++;
        });
        std::vector<std::vector<size_t>> off(t, std::vector<size_t>(NB, 0));
        for (int b = 0; b < NB; ++b) {
            size_t tot = 0;
            for (int tid = 0; tid < t; ++tid) { off[tid][b] = tot; tot += cnt[tid][b]; }
            out[b].resize(tot);
        }
        pool.parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto cur = off[tid];
            for (size_t i = beg; i < end; ++i) {
                uint32_t bk = static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask;
                out[bk][cur[bk]++] = IntervalRec{keys[i], st[i], en[i], (w ? w[i] : 1.0), (ids ? ids[i] : static_cast<int64_t>(i))};
            }
        });
    };
    part_side(nS, s_k.data(), s_st.data(), s_en.data(), s_w.data(), nullptr, sbuck);
    part_side(nR, r_k.data(), r_st.data(), r_en.data(), nullptr, r_id.data(), rbuck);

    std::vector<bool> presorted(NB, false);
    {
        std::vector<IntervalRec> ptmp;
        for (int b = 0; b < NB; ++b) {
            if (sbuck[b].size() > 200000 || rbuck[b].size() > 200000) {
                parallel_sort(pool, sbuck[b], ptmp, cmp_irec);
                parallel_sort(pool, rbuck[b], ptmp, cmp_irec);
                presorted[b] = true;
            }
        }
    }

    std::vector<std::vector<OutputRow>> thr_out(t);
    struct HeavySlice { const IntervalRec* S; size_t ns; const IntervalRec* R; size_t nr; };
    std::vector<std::vector<HeavySlice>> thr_heavy(t);
    std::atomic<int> next_b{0};

    auto eval_part = [&](int tid, ThreadPool* hpool, const IntervalRec* S, size_t ns, const IntervalRec* R, size_t nr) {
        int64_t min_A = std::numeric_limits<int64_t>::max(), max_Bp = std::numeric_limits<int64_t>::min();
        size_t valid_R = 0; double sum_lr = 0.0;
        for (size_t ri = 0; ri < nr; ++ri) {
            int64_t rl = R[ri].en - R[ri].st;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            valid_R++; sum_lr += static_cast<double>(rl - eff_tau);
            if (R[ri].st < min_A) min_A = R[ri].st;
            if (R[ri].en - eff_tau > max_Bp) max_Bp = R[ri].en - eff_tau;
        }
        if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) return;

        // Cost-guided dispatch between ShiftRadix RampInterval and ForwardScan
        bool use_ramp = false;
        if (ns > 32 && ns * valid_R > 256) {
            size_t step = std::max<size_t>(1, ns / 32);
            double sum_ls = 0.0; size_t nsamp = 0, nsurv = 0; int64_t max_se = S[0].en;
            for (size_t i = 0; i < ns; i += step) {
                int64_t sl = S[i].en - S[i].st;
                if (S[i].en > max_se) max_se = S[i].en;
                if (sl > eff_tau && S[i].st < max_Bp && (S[i].en - eff_tau) > min_A) { sum_ls += static_cast<double>(sl - eff_tau); nsurv++; }
                nsamp++;
            }
            if (nsurv > 0) {
                double m_est = static_cast<double>(ns) * static_cast<double>(nsurv) / static_cast<double>(nsamp);
                double mean_ls = sum_ls / static_cast<double>(nsurv), mean_lr = sum_lr / static_cast<double>(valid_R);
                int64_t lo_d = std::max(S[0].st, min_A), hi_d = std::min(std::max(S[ns - 1].en, max_se), max_Bp + eff_tau);
                double dom = std::max(1.0, static_cast<double>(hi_d - lo_d) + mean_ls);
                double k_hat = std::min(m_est, m_est * (mean_lr + mean_ls) / dom);
                int passes = std::max(1, shift_radix_passes(static_cast<uint64_t>(std::max<int64_t>(1, std::max(max_se, S[ns - 1].en) - min_A))));
                double c_fs = static_cast<double>(valid_R) * (60.0 + 8.5 * k_hat) + 12.0 * m_est;
                double c_rm = m_est * (24.0 + 16.0 * static_cast<double>(passes)) + static_cast<double>(valid_R) * (160.0 + 24.0 * std::log2(std::max(2.0, m_est)));
                use_ramp = (c_rm < c_fs);
            }
        }

        if (!use_ramp) {
            auto& out = thr_out[tid];
            // Clean dual-cursor ForwardScan
            struct Item { int64_t x, y; double ew; };
            std::vector<Item> fs; fs.reserve(ns);
            for (size_t i = 0; i < ns; ++i) {
                int64_t ss = S[i].st; if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
                int64_t se = S[i].en, sl = se - ss; if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
                int64_t ya = se - eff_tau; if (strict_gt ? (ya <= min_A) : (ya < min_A)) continue;
                double ew = (qk == QueryKind::Q3) ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
                fs.push_back(Item{ss, ya, ew});
            }
            if (fs.empty()) return;
            std::vector<size_t> qm; qm.reserve(valid_R);
            for (size_t ri = 0; ri < nr; ++ri) {
                int64_t rl = R[ri].en - R[ri].st;
                if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
                qm.push_back(ri);
            }
            const size_t m = fs.size(), nv = qm.size();
            std::vector<long double> qa(nv, 0.0L); std::vector<int64_t> qc(nv, 0);
            size_t i = 0, j = 0;
            while (i < m && j < nv) {
                int64_t rA = R[qm[j]].st;
                if (fs[i].x < rA || (!strict_gt && fs[i].x == rA)) {
                    int64_t sy = fs[i].y; double ew = fs[i].ew;
                    for (size_t r = j; r < nv; ++r) {
                        const auto& rq = R[qm[r]]; int64_t qA = rq.st;
                        if (strict_gt ? (qA >= sy) : (qA > sy)) break;
                        int64_t hi = std::min(rq.en - eff_tau, sy);
                        if (is_q4) { if (strict_gt ? (hi > qA) : (hi >= qA)) { qa[r] += static_cast<long double>(ew); qc[r]++; } }
                        else { int64_t ov = hi - qA; if (ov > 0) { qa[r] += static_cast<long double>(ov) * static_cast<long double>(ew); qc[r]++; } }
                    }
                    ++i;
                } else {
                    const auto& rq = R[qm[j]]; int64_t qBp = rq.en - eff_tau;
                    long double la = qa[j]; int64_t lc = qc[j];
                    for (size_t s = i; s < m; ++s) {
                        if (strict_gt ? (fs[s].x >= qBp) : (fs[s].x > qBp)) break;
                        int64_t hi = std::min(qBp, fs[s].y), lo = fs[s].x;
                        if (is_q4) { if (strict_gt ? (hi > lo) : (hi >= lo)) { la += static_cast<long double>(fs[s].ew); lc++; } }
                        else { int64_t ov = hi - lo; if (ov > 0) { la += static_cast<long double>(ov) * static_cast<long double>(fs[s].ew); lc++; } }
                    }
                    qa[j] = la; qc[j] = lc; ++j;
                }
            }
            for (size_t r = 0; r < nv; ++r) {
                if (qc[r] > 0 || abs_ld(qa[r]) > 1e-12L) out.push_back(OutputRow{R[qm[r]].qid, static_cast<double>(qa[r]), qc[r]});
            }
            return;
        }

        // ShiftRadix RampInterval path
        const int64_t t_orig = min_A;
        std::vector<YPt> x_pts, y_pts, y_tmp;
        int64_t min_y = std::numeric_limits<int64_t>::max(), max_y = std::numeric_limits<int64_t>::min();
        if (hpool && hpool->size() > 1 && ns > 32768) {
            int ht = hpool->size();
            std::vector<std::vector<YPt>> px(ht), py(ht);
            std::vector<int64_t> lmn(ht, min_y), lmx(ht, max_y);
            hpool->parallel_for(ns, [&](int mtid, size_t beg, size_t end) {
                auto& lx = px[mtid]; auto& ly = py[mtid]; int64_t mn = lmn[mtid], mx = lmx[mtid];
                for (size_t i = beg; i < end; ++i) {
                    int64_t ss = S[i].st; if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
                    int64_t se = S[i].en, sl = se - ss; if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
                    int64_t ya = se - eff_tau; if (strict_gt ? (ya <= min_A) : (ya < min_A)) continue;
                    double ew = (qk == QueryKind::Q3) ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
                    int64_t ys = ya - t_orig; if (ys < mn) mn = ys; if (ys > mx) mx = ys;
                    lx.push_back(YPt{ss - t_orig, ew}); ly.push_back(YPt{ys, ew});
                }
                lmn[mtid] = mn; lmx[mtid] = mx;
            });
            std::vector<size_t> off(ht + 1, 0);
            for (int i = 0; i < ht; ++i) { off[i + 1] = off[i] + px[i].size(); min_y = std::min(min_y, lmn[i]); max_y = std::max(max_y, lmx[i]); }
            x_pts.resize(off[ht]); y_pts.resize(off[ht]);
            hpool->run([&](int mtid) {
                if (!px[mtid].empty()) { std::copy(px[mtid].begin(), px[mtid].end(), x_pts.begin() + off[mtid]); std::copy(py[mtid].begin(), py[mtid].end(), y_pts.begin() + off[mtid]); }
            });
        } else {
            x_pts.reserve(ns); y_pts.reserve(ns);
            for (size_t i = 0; i < ns; ++i) {
                int64_t ss = S[i].st; if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
                int64_t se = S[i].en, sl = se - ss; if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
                int64_t ya = se - eff_tau; if (strict_gt ? (ya <= min_A) : (ya < min_A)) continue;
                double ew = (qk == QueryKind::Q3) ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
                int64_t ys = ya - t_orig; if (ys < min_y) min_y = ys; if (ys > max_y) max_y = ys;
                x_pts.push_back(YPt{ss - t_orig, ew}); y_pts.push_back(YPt{ys, ew});
            }
        }
        const size_t m = x_pts.size();
        if (m == 0) return;
        radix_sort_ypt(hpool, y_pts, y_tmp, min_y, max_y);

        auto coalesce = [](const std::vector<YPt>& pts, std::vector<int64_t>& coord, std::vector<long double>& gw, std::vector<int64_t>& gc) {
            size_t i = 0, n = pts.size();
            while (i < n) {
                int64_t z = pts[i].z; long double s = 0.0L; int64_t c = 0;
                while (i < n && pts[i].z == z) { s += static_cast<long double>(pts[i].ew); c++; ++i; }
                coord.push_back(z); gw.push_back(s); gc.push_back(c);
            }
        };
        std::vector<int64_t> xc, yc, gcx, gcy;
        std::vector<long double> gwx, gwy;
        coalesce(x_pts, xc, gwx, gcx);
        coalesce(y_pts, yc, gwy, gcy);
        const size_t lx = xc.size(), ly = yc.size();

        std::vector<long double> sw_x(lx + 1, 0.0L), swz_x(lx + 1, 0.0L), sw_y(ly + 1, 0.0L), swz_y(ly + 1, 0.0L);
        std::vector<int64_t> cnt_x(lx + 1, 0), cnt_y(ly + 1, 0);
        for (size_t i = lx; i-- > 0;) {
            sw_x[i] = sw_x[i + 1] + gwx[i];
            if (!is_q4) swz_x[i] = swz_x[i + 1] + gwx[i] * static_cast<long double>(xc[i]);
            cnt_x[i] = cnt_x[i + 1] + gcx[i];
        }
        long double total_w = 0.0L;
        if (is_q4) {
            for (size_t i = 0; i < ly; ++i) { sw_y[i + 1] = sw_y[i] + gwy[i]; cnt_y[i + 1] = cnt_y[i] + gcy[i]; }
            total_w = sw_y[ly];
        } else {
            for (size_t i = ly; i-- > 0;) {
                sw_y[i] = sw_y[i + 1] + gwy[i];
                swz_y[i] = swz_y[i + 1] + gwy[i] * static_cast<long double>(yc[i]);
            }
        }

        auto probe_chunk = [&](size_t qb, size_t qe, std::vector<OutputRow>& dst) {
            bool first = true; size_t py = 0, px = 0;
            for (size_t ri = qb; ri < qe; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en;
                if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                int64_t A = rs - t_orig, Bp = (re - eff_tau) - t_orig;
                if (is_q4) {
                    if (first) {
                        py = strict_gt ? static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), A) - yc.begin())
                                       : static_cast<size_t>(std::lower_bound(yc.begin(), yc.end(), A) - yc.begin());
                        first = false;
                    } else {
                        if (strict_gt) { while (py < ly && yc[py] <= A) py++; }
                        else { while (py < ly && yc[py] < A) py++; }
                    }
                    size_t ubx = strict_gt ? static_cast<size_t>(std::lower_bound(xc.begin(), xc.end(), Bp) - xc.begin())
                                           : static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), Bp) - xc.begin());
                    int64_t cnt = static_cast<int64_t>(m) - cnt_y[py] - cnt_x[ubx];
                    long double acc = total_w - sw_y[py] - sw_x[ubx];
                    if (cnt > 0 || abs_ld(acc) > 1e-15L) dst.push_back(OutputRow{R[ri].qid, static_cast<double>(acc), cnt});
                } else {
                    if (first) {
                        py = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), A) - yc.begin());
                        px = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), A) - xc.begin());
                        first = false;
                    } else {
                        while (py < ly && yc[py] <= A) py++;
                        while (px < lx && xc[px] <= A) px++;
                    }
                    size_t iyb = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), Bp) - yc.begin());
                    size_t ixb = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), Bp) - xc.begin());
                    long double acc = ((swz_y[py] - static_cast<long double>(A) * sw_y[py])
                                     - (swz_x[px] - static_cast<long double>(A) * sw_x[px]))
                                    - ((swz_y[iyb] - static_cast<long double>(Bp) * sw_y[iyb])
                                     - (swz_x[ixb] - static_cast<long double>(Bp) * sw_x[ixb]));
                    if (abs_ld(acc) > 1e-12L) dst.push_back(OutputRow{R[ri].qid, static_cast<double>(acc), 1});
                }
            }
        };

        if (hpool && hpool->size() > 1 && nr >= 4096) {
            std::atomic<size_t> nq{0};
            hpool->run([&](int mtid) {
                auto& dst = thr_out[mtid];
                while (true) {
                    size_t qb = nq.fetch_add(4096, std::memory_order_relaxed);
                    if (qb >= nr) break;
                    probe_chunk(qb, std::min(nr, qb + 4096), dst);
                }
            });
        } else {
            probe_chunk(0, nr, thr_out[tid]);
        }
    };

    pool.run([&](int tid) {
        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NB) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;
            if (!presorted[b]) { std::sort(sv.begin(), sv.end(), cmp_irec); std::sort(rv.begin(), rv.end(), cmp_irec); }
            size_t si = 0, ri = 0;
            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                size_t ns = se - si, nr = re - ri;
                if (ns > std::max<size_t>(65536, nS / static_cast<size_t>(t)) || nr > std::max<size_t>(32768, nR / static_cast<size_t>(t))) {
                    thr_heavy[tid].push_back({sv.data() + si, ns, rv.data() + ri, nr});
                } else {
                    eval_part(tid, nullptr, sv.data() + si, ns, rv.data() + ri, nr);
                }
                si = se; ri = re;
            }
        }
    });

    for (int stid = 0; stid < t; ++stid) {
        for (const auto& hs : thr_heavy[stid]) eval_part(0, &pool, hs.S, hs.ns, hs.R, hs.nr);
    }

    size_t tot = 0;
    for (int i = 0; i < t; ++i) tot += thr_out[i].size();
    out_rows.clear(); out_rows.reserve(tot);
    for (int i = 0; i < t; ++i) out_rows.insert(out_rows.end(), thr_out[i].begin(), thr_out[i].end());
}

// ============================================================================
// DuckDB C Extension Table Function: ramp_overlap_agg(s_tbl, r_tbl, kind, tau)
// ============================================================================
struct RampBindData {
    std::string s_table;
    std::string r_table;
    QueryKind qkind = QueryKind::Q1;
    int64_t tau = 0;
};

struct RampInitData {
    std::vector<OutputRow> rows;
    size_t pos = 0;
};

static void destroy_bind(void* p) { delete static_cast<RampBindData*>(p); }
static void destroy_init(void* p) { delete static_cast<RampInitData*>(p); }

static void ramp_bind(duckdb_bind_info info) {
    auto* bd = new RampBindData();
    duckdb_value v0 = duckdb_bind_get_parameter(info, 0);
    duckdb_value v1 = duckdb_bind_get_parameter(info, 1);
    duckdb_value v2 = duckdb_bind_get_parameter(info, 2);
    duckdb_value v3 = duckdb_bind_get_parameter(info, 3);
    char* s0 = duckdb_get_varchar(v0);
    char* s1 = duckdb_get_varchar(v1);
    char* s2 = duckdb_get_varchar(v2);
    bd->s_table = s0 ? s0 : "";
    bd->r_table = s1 ? s1 : "";
    std::string ks = s2 ? s2 : "Q1";
    bd->tau = duckdb_get_int64(v3);
    duckdb_free(s0); duckdb_free(s1); duckdb_free(s2);
    duckdb_destroy_value(&v0); duckdb_destroy_value(&v1); duckdb_destroy_value(&v2); duckdb_destroy_value(&v3);

    if (ks == "Q1" || ks == "Q1_PRORATA") bd->qkind = QueryKind::Q1;
    else if (ks == "Q2" || ks == "Q2_EXCESS_TAU") bd->qkind = QueryKind::Q2;
    else if (ks == "Q3" || ks == "Q3_REL_UNCERTAIN") bd->qkind = QueryKind::Q3;
    else if (ks == "Q4" || ks == "Q4_DUR_COUNT") bd->qkind = QueryKind::Q4;
    else { delete bd; duckdb_bind_set_error(info, "Unknown query_kind; use Q1/Q2/Q3/Q4"); return; }

    duckdb_logical_type t_bi = duckdb_create_logical_type(DUCKDB_TYPE_BIGINT);
    duckdb_logical_type t_db = duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE);
    duckdb_bind_add_result_column(info, "qid", t_bi);
    duckdb_bind_add_result_column(info, "agg_val", t_db);
    duckdb_bind_add_result_column(info, "match_cnt", t_bi);
    duckdb_destroy_logical_type(&t_bi);
    duckdb_destroy_logical_type(&t_db);

    duckdb_bind_set_bind_data(info, bd, destroy_bind);
}

static bool scan_s_table(duckdb_connection conn, const std::string& tbl,
                         std::vector<int64_t>& k, std::vector<int64_t>& st,
                         std::vector<int64_t>& en, std::vector<double>& w, std::string& err) {
    duckdb_result res = {};
    std::string sql = "SELECT k::BIGINT, st::BIGINT, en::BIGINT, w::DOUBLE FROM " + tbl;
    if (duckdb_query(conn, sql.c_str(), &res) == DuckDBError) {
        const char* e = duckdb_result_error(&res);
        err = e ? e : "Failed to scan S table";
        duckdb_destroy_result(&res);
        return false;
    }
    while (true) {
        duckdb_data_chunk chunk = duckdb_fetch_chunk(res);
        if (!chunk) break;
        idx_t n = duckdb_data_chunk_get_size(chunk);
        if (n > 0) {
            auto* pk = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 0)));
            auto* ps = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 1)));
            auto* pe = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 2)));
            auto* pw = static_cast<double*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 3)));
            k.insert(k.end(), pk, pk + n);
            st.insert(st.end(), ps, ps + n);
            en.insert(en.end(), pe, pe + n);
            w.insert(w.end(), pw, pw + n);
        }
        duckdb_destroy_data_chunk(&chunk);
    }
    duckdb_destroy_result(&res);
    return true;
}

static bool scan_r_table(duckdb_connection conn, const std::string& tbl,
                         std::vector<int64_t>& qid, std::vector<int64_t>& k,
                         std::vector<int64_t>& st, std::vector<int64_t>& en, std::string& err) {
    duckdb_result res = {};
    std::string sql = "SELECT rowid::BIGINT, k::BIGINT, st::BIGINT, en::BIGINT FROM " + tbl;
    if (duckdb_query(conn, sql.c_str(), &res) == DuckDBError) {
        const char* e = duckdb_result_error(&res);
        err = e ? e : "Failed to scan R table";
        duckdb_destroy_result(&res);
        return false;
    }
    while (true) {
        duckdb_data_chunk chunk = duckdb_fetch_chunk(res);
        if (!chunk) break;
        idx_t n = duckdb_data_chunk_get_size(chunk);
        if (n > 0) {
            auto* pi = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 0)));
            auto* pk = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 1)));
            auto* ps = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 2)));
            auto* pe = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(chunk, 3)));
            qid.insert(qid.end(), pi, pi + n);
            k.insert(k.end(), pk, pk + n);
            st.insert(st.end(), ps, ps + n);
            en.insert(en.end(), pe, pe + n);
        }
        duckdb_destroy_data_chunk(&chunk);
    }
    duckdb_destroy_result(&res);
    return true;
}

static void ramp_init(duckdb_init_info info) {
    auto* bd = static_cast<RampBindData*>(duckdb_init_get_bind_data(info));
    auto* idata = new RampInitData();
    double t0 = now_ms();

    if (!g_conn) {
        delete idata;
        duckdb_init_set_error(info, "Internal DuckDB connection not initialized");
        return;
    }

    std::vector<int64_t> sk, sst, sen, rid, rk, rst, ren;
    std::vector<double> sw;
    std::string err;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(g_conn_mu);
        ok = scan_s_table(g_conn, bd->s_table, sk, sst, sen, sw, err)
          && scan_r_table(g_conn, bd->r_table, rid, rk, rst, ren, err);
    }
    if (!ok) {
        delete idata;
        duckdb_init_set_error(info, err.c_str());
        return;
    }
    double t1 = now_ms();
    execute_ramp_operator(sk, sst, sen, sw, rid, rk, rst, ren, bd->qkind, bd->tau, idata->rows);
    double t2 = now_ms();

    {
        std::lock_guard<std::mutex> lk(g_timing_mu);
        g_last_scan_ms = t1 - t0;
        g_last_exec_ms = t2 - t1;
        g_last_total_ms = t2 - t0;
        g_last_ns = static_cast<int64_t>(sk.size());
        g_last_nr = static_cast<int64_t>(rk.size());
    }
    duckdb_init_set_max_threads(info, 1);
    duckdb_init_set_init_data(info, idata, destroy_init);
}

static void ramp_func(duckdb_function_info info, duckdb_data_chunk output) {
    auto* idata = static_cast<RampInitData*>(duckdb_function_get_init_data(info));
    size_t rem = idata->rows.size() - idata->pos;
    if (rem == 0) { duckdb_data_chunk_set_size(output, 0); return; }
    idx_t cap = duckdb_vector_size();
    idx_t n = static_cast<idx_t>(std::min<size_t>(rem, static_cast<size_t>(cap)));
    auto* out_id = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 0)));
    auto* out_val = static_cast<double*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 1)));
    auto* out_cnt = static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 2)));
    for (idx_t i = 0; i < n; ++i) {
        const auto& r = idata->rows[idata->pos + static_cast<size_t>(i)];
        out_id[i] = r.qid;
        out_val[i] = r.agg_val;
        out_cnt[i] = r.match_cnt;
    }
    idata->pos += static_cast<size_t>(n);
    duckdb_data_chunk_set_size(output, n);
}

// Timing telemetry table function: ramp_last_timing()
struct TimingState { bool done = false; };
static void destroy_ts(void* p) { delete static_cast<TimingState*>(p); }
static void timing_bind(duckdb_bind_info info) {
    duckdb_logical_type t_db = duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE);
    duckdb_logical_type t_bi = duckdb_create_logical_type(DUCKDB_TYPE_BIGINT);
    duckdb_bind_add_result_column(info, "scan_ms", t_db);
    duckdb_bind_add_result_column(info, "exec_ms", t_db);
    duckdb_bind_add_result_column(info, "total_ms", t_db);
    duckdb_bind_add_result_column(info, "ns", t_bi);
    duckdb_bind_add_result_column(info, "nr", t_bi);
    duckdb_destroy_logical_type(&t_db);
    duckdb_destroy_logical_type(&t_bi);
}
static void timing_init(duckdb_init_info info) { duckdb_init_set_init_data(info, new TimingState(), destroy_ts); }
static void timing_func(duckdb_function_info info, duckdb_data_chunk output) {
    auto* st = static_cast<TimingState*>(duckdb_function_get_init_data(info));
    if (st->done) { duckdb_data_chunk_set_size(output, 0); return; }
    st->done = true;
    std::lock_guard<std::mutex> lk(g_timing_mu);
    static_cast<double*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 0)))[0] = g_last_scan_ms;
    static_cast<double*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 1)))[0] = g_last_exec_ms;
    static_cast<double*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 2)))[0] = g_last_total_ms;
    static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 3)))[0] = g_last_ns;
    static_cast<int64_t*>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(output, 4)))[0] = g_last_nr;
    duckdb_data_chunk_set_size(output, 1);
}

} // namespace

DUCKDB_EXTENSION_ENTRYPOINT_CUSTOM(duckdb_extension_info info, struct duckdb_extension_access* access) {
    duckdb_database* db_ptr = access->get_database(info);
    if (!db_ptr) return false;

    if (duckdb_connect(*db_ptr, &g_conn) == DuckDBError) return false;
    duckdb_connection conn = g_conn;

    // Register ramp_overlap_agg(VARCHAR, VARCHAR, VARCHAR, BIGINT)
    duckdb_table_function tf = duckdb_create_table_function();
    duckdb_table_function_set_name(tf, "ramp_overlap_agg");
    duckdb_logical_type t_vc = duckdb_create_logical_type(DUCKDB_TYPE_VARCHAR);
    duckdb_logical_type t_bi = duckdb_create_logical_type(DUCKDB_TYPE_BIGINT);
    duckdb_table_function_add_parameter(tf, t_vc);
    duckdb_table_function_add_parameter(tf, t_vc);
    duckdb_table_function_add_parameter(tf, t_vc);
    duckdb_table_function_add_parameter(tf, t_bi);
    duckdb_destroy_logical_type(&t_vc);
    duckdb_destroy_logical_type(&t_bi);
    duckdb_table_function_set_bind(tf, ramp_bind);
    duckdb_table_function_set_init(tf, ramp_init);
    duckdb_table_function_set_function(tf, ramp_func);
    duckdb_register_table_function(conn, tf);
    duckdb_destroy_table_function(&tf);

    // Register ramp_last_timing()
    duckdb_table_function ttf = duckdb_create_table_function();
    duckdb_table_function_set_name(ttf, "ramp_last_timing");
    duckdb_table_function_set_bind(ttf, timing_bind);
    duckdb_table_function_set_init(ttf, timing_init);
    duckdb_table_function_set_function(ttf, timing_func);
    duckdb_register_table_function(conn, ttf);
    duckdb_destroy_table_function(&ttf);

    return true;
}
