// ramp_reviewer_audit_bench.cpp — e011 Reviewer-Vulnerability Audit Suite:
//   Suite A (timeline): Fubini duality & empirical comparison vs. Pre-Integrated Timeline Index
//     (TimelineIntegral_Uncoalesced & TimelineIntegral_Coalesced) + RampInterval_Coalesced vs frozen RampInterval
//     across partitioned (ClickBench, TPC-H LineNum) and unpartitioned Global P=1 tables at 16 threads.
//   Suite B (q3prec): Q3 fractional relevance (w_s / |s|) rounding audit vs. pairwise __float128 (113-bit) oracle
//     on stratified ClickBench & TPC-H samples plus synthetic nanosecond epoch/span regimes (incl. Shifted_Float128).
//   Suite C (dynscale): Multi-scale dynamic BlockFenwick (B=128) with O(K) linear reverse-Fenwick split rebuild
//     scaling from |S0| = 200k to 2M on both Balanced-64 and SinglePart-P=1 workloads.
//
// Compiles cleanly under g++ 9+:
//   g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_reviewer_audit_bench.cpp -o ramp_e011

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

__extension__ typedef __float128 f128;

static inline long double abs_ld(long double x) { return (x < 0.0L) ? -x : x; }
static inline f128 abs_f128(f128 x) { return (x < static_cast<f128>(0.0)) ? -x : x; }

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

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

// ============================================================================
// Persistent ThreadPool & Parallel Primitives (shared cleanly across arms)
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(int nthreads) : t_(std::max(1, nthreads)) {
        if (t_ > 1) {
            workers_.reserve(static_cast<size_t>(t_ - 1));
            for (int tid = 1; tid < t_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }
    ~ThreadPool() {
        if (t_ > 1) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                gen_++;
            }
            cv_start_.notify_all();
            for (auto& w : workers_) w.join();
        }
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return t_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (t_ <= 1) {
            fn(0);
            return;
        }
        std::function<void(int)> task(std::forward<Fn>(fn));
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task;
            pending_.store(t_, std::memory_order_release);
            gen_++;
        }
        cv_start_.notify_all();
        task(0);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) return;
        std::unique_lock<std::mutex> dlk(done_mu_);
        cv_done_.wait(dlk, [&]() { return pending_.load(std::memory_order_acquire) == 0; });
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn) {
        if (n == 0) return;
        if (t_ <= 1 || n == 1) {
            fn(0, 0, n);
            return;
        }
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
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                f = cur_fn_;
            }
            (*f)(tid);
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                { std::lock_guard<std::mutex> dlk(done_mu_); }
                cv_done_.notify_one();
            }
        }
    }

    int t_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    std::function<void(int)>* cur_fn_ = nullptr;
    std::atomic<int> pending_{0};
    uint64_t gen_ = 0;
    bool stop_ = false;
};

template <typename T, typename Cmp>
static void parallel_merge_two(ThreadPool& pool, const T* A, size_t nA, const T* B, size_t nB, T* dst, Cmp cmp) {
    if (nA == 0 && nB == 0) return;
    int nthreads = pool.size();
    if (nthreads <= 1 || (nA + nB) < 32768 || nA == 0 || nB == 0) {
        std::merge(A, A + nA, B, B + nB, dst, cmp);
        return;
    }
    if (nA < nB) {
        parallel_merge_two(pool, B, nB, A, nA, dst, cmp);
        return;
    }
    size_t K = std::min<size_t>(static_cast<size_t>(nthreads), std::max<size_t>(2, (nA + nB) / 16384));
    K = std::min<size_t>(K, nA);
    if (K <= 1) {
        std::merge(A, A + nA, B, B + nB, dst, cmp);
        return;
    }
    std::vector<size_t> a_pos(K + 1, 0), b_pos(K + 1, 0);
    a_pos[K] = nA;
    b_pos[K] = nB;
    for (size_t j = 1; j < K; ++j) {
        a_pos[j] = (j * nA) / K;
        b_pos[j] = static_cast<size_t>(std::lower_bound(B, B + nB, A[a_pos[j]], cmp) - B);
    }
    pool.run([&](int tid) {
        if (static_cast<size_t>(tid) >= K) return;
        size_t j = static_cast<size_t>(tid);
        std::merge(A + a_pos[j], A + a_pos[j + 1], B + b_pos[j], B + b_pos[j + 1], dst + a_pos[j] + b_pos[j], cmp);
    });
}

template <typename T, typename Cmp>
static void parallel_sort(ThreadPool& pool, std::vector<T>& vec, std::vector<T>& tmp, Cmp cmp) {
    const size_t n = vec.size();
    const int nthreads = pool.size();
    if (nthreads <= 1 || n < 32768) {
        std::sort(vec.begin(), vec.end(), cmp);
        return;
    }
    size_t K = std::min<size_t>(static_cast<size_t>(nthreads), std::max<size_t>(2, n / 8192));
    if (K <= 1) {
        std::sort(vec.begin(), vec.end(), cmp);
        return;
    }
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(K);
    for (size_t i = 0; i < K; ++i) {
        size_t beg = (i * n) / K;
        size_t end = ((i + 1) * n) / K;
        if (beg < end) ranges.emplace_back(beg, end);
    }
    pool.run([&](int tid) {
        if (static_cast<size_t>(tid) >= ranges.size()) return;
        auto rg = ranges[static_cast<size_t>(tid)];
        std::sort(vec.begin() + rg.first, vec.begin() + rg.second, cmp);
    });
    tmp.resize(n);
    while (ranges.size() > 1) {
        size_t pairs = ranges.size() / 2;
        std::vector<std::pair<size_t, size_t>> next_ranges;
        next_ranges.reserve((ranges.size() + 1) / 2);
        for (size_t i = 0; i < pairs; ++i) {
            next_ranges.emplace_back(ranges[2 * i].first, ranges[2 * i + 1].second);
        }
        if (pairs == 1) {
            auto r1 = ranges[0], r2 = ranges[1];
            parallel_merge_two(pool, vec.data() + r1.first, r1.second - r1.first,
                               vec.data() + r2.first, r2.second - r2.first,
                               tmp.data() + r1.first, cmp);
            if (ranges.size() & 1U) {
                auto tail = ranges.back();
                next_ranges.push_back(tail);
                std::copy(vec.data() + tail.first, vec.data() + tail.second, tmp.data() + tail.first);
            }
        } else {
            pool.run([&](int tid) {
                size_t p = static_cast<size_t>(tid);
                if (p < pairs) {
                    auto r1 = ranges[2 * p], r2 = ranges[2 * p + 1];
                    std::merge(vec.data() + r1.first, vec.data() + r1.second,
                               vec.data() + r2.first, vec.data() + r2.second,
                               tmp.data() + r1.first, cmp);
                } else if (p == pairs && (ranges.size() & 1U)) {
                    auto tail = ranges.back();
                    std::copy(vec.data() + tail.first, vec.data() + tail.second, tmp.data() + tail.first);
                }
            });
            if (ranges.size() & 1U) {
                next_ranges.push_back(ranges.back());
                if (static_cast<size_t>(nthreads) <= pairs) {
                    auto tail = ranges.back();
                    std::copy(vec.data() + tail.first, vec.data() + tail.second, tmp.data() + tail.first);
                }
            }
        }
        vec.swap(tmp);
        ranges.swap(next_ranges);
    }
}

// ============================================================================
// Common Static Interval Table & Kernel Contracts (Suite A)
// ============================================================================
enum class QueryKind {
    PRO_RATA_WEIGHTED = 0, // SUM w_s * max(0, |r \cap s| - tau)
    REL_UNCERTAIN_RD  = 1, // SUM (|r \cap s| / |s|) * w_s
    DURATION_COUNT    = 2  // SUM w_s * I[|r \cap s| >= tau]
};

struct IntervalTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

struct IntervalRec {
    int64_t key;
    int64_t st;
    int64_t en;
    double w;
    uint32_t id;
};

struct YPt {
    int64_t z;
    double ew;
};

struct PartitionSlice {
    const IntervalRec* S;
    size_t nS;
    const IntervalRec* R;
    size_t nR;
};

struct RampOutcome {
    uint64_t active_queries = 0;
    uint64_t count_sum = 0;
    double total_agg = 0.0;
    uint64_t sig_hash = 0;
    std::vector<double> qvals;
    double p1_part_ms = 0.0;
    double p2_build_ms = 0.0;
    double p3_probe_ms = 0.0;
    double elapsed_ms = 0.0;
    size_t parts_total = 0;
    size_t parts_bypassed = 0;
    size_t index_bytes = 0;
    size_t unique_breakpoints = 0;
    bool timed_out = false;
};

struct UnifiedScratch {
    std::vector<IntervalRec> s_act;
    std::vector<YPt> x_pts, y_pts, y_tmp;
    std::vector<YPt> tl_ev, tl_ev_tmp;
    std::vector<std::vector<YPt>> part_x, part_y;
    std::vector<std::vector<size_t>> part_idx;
    // Ramp arrays
    std::vector<int64_t> x_coord, y_coord;
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;
    // Timeline arrays
    std::vector<int64_t> tl_u;
    std::vector<long double> tl_C, tl_I, tl_C_all;
};

static constexpr int NUM_BUCKETS = 256;
static constexpr size_t MORSEL_SIZE = 4096;

static inline bool is_heavy_work(size_t nS, size_t nR, size_t totS, size_t totR, int t) {
    if (t <= 1) return false;
    size_t thS = std::max<size_t>(65536, totS / static_cast<size_t>(t));
    size_t thR = std::max<size_t>(32768, totR / static_cast<size_t>(t));
    return nS > thS || nR > thR;
}

static inline uint64_t hash_query_res(uint32_t qid, QueryKind kind, uint64_t cnt) {
    if (kind == QueryKind::DURATION_COUNT && cnt > 0) {
        return splitmix64((static_cast<uint64_t>(qid) << 32) ^ cnt);
    }
    return 0ULL;
}

static inline bool cmp_irec(const IntervalRec& a, const IntervalRec& c) {
    if (a.key != c.key) return a.key < c.key;
    if (a.st != c.st) return a.st < c.st;
    return a.en < c.en;
}

static inline void eval_pair_scalar(QueryKind kind, int64_t eff_tau, int64_t rs, int64_t re,
                                    int64_t ss, int64_t se, double sw,
                                    long double& acc, uint64_t& cnt) {
    int64_t ov = std::min(re, se) - std::max(rs, ss);
    if (kind == QueryKind::DURATION_COUNT) {
        if (ov >= eff_tau) { acc += static_cast<long double>(sw); cnt++; }
    } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
        if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(sw);
    } else {
        int64_t sl = se - ss;
        if (ov > 0 && sl > 0) acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(sw);
    }
}

static void radix_partition_inputs(
    ThreadPool& pool, const IntervalTable& tbl,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck
) {
    const int t = pool.size();
    const uint32_t mask = NUM_BUCKETS - 1;
    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const double* w, std::vector<std::vector<IntervalRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NUM_BUCKETS, 0));
        pool.parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto& c = cnt[tid];
            for (size_t i = beg; i < end; ++i) {
                c[static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask]++;
            }
        });
        out.assign(NUM_BUCKETS, {});
        std::vector<std::vector<size_t>> off(t, std::vector<size_t>(NUM_BUCKETS, 0));
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            size_t tot = 0;
            for (int tid = 0; tid < t; ++tid) { off[tid][b] = tot; tot += cnt[tid][b]; }
            out[b].resize(tot);
        }
        pool.parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto cur = off[tid];
            for (size_t i = beg; i < end; ++i) {
                uint32_t bk = static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask;
                double wv = (w != nullptr) ? w[i] : 1.0;
                out[bk][cur[bk]++] = IntervalRec{keys[i], st[i], en[i], wv, static_cast<uint32_t>(i)};
            }
        });
    };
    part_side(tbl.ns, tbl.s_key.data(), tbl.s_st.data(), tbl.s_en.data(), tbl.s_w.data(), sbuck);
    part_side(tbl.nr, tbl.r_key.data(), tbl.r_st.data(), tbl.r_en.data(), nullptr, rbuck);
}

// ============================================================================
// Suite A Engines:
//   - Unified RampInterval (coalesce_endpoints = false/true)
//   - Unified TimelineIntegral (coalesce_breakpoints = false/true, Q1-Q3 only)
// ============================================================================
static bool common_prepare_seq(
    UnifiedScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double tb0, int64_t& t_origin, size_t& m_out, bool build_x_pts
) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = (kind != QueryKind::DURATION_COUNT);

    int64_t min_A = std::numeric_limits<int64_t>::max();
    int64_t max_Bp = std::numeric_limits<int64_t>::min();
    size_t valid_R = 0;
    for (size_t ri = 0; ri < nR; ++ri) {
        int64_t rs = R[ri].st, re = R[ri].en;
        int64_t rl = re - rs;
        if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
        valid_R++;
        if (rs < min_A) min_A = rs;
        if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
    }
    if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
        kb += now_ms() - tb0;
        byp = true;
        return false;
    }
    t_origin = min_A;
    sc.s_act.clear();
    sc.y_pts.clear();
    if (build_x_pts) sc.x_pts.clear();

    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
        int64_t se = S[i].en, sl = se - ss;
        if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau;
        if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
        double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
            ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
            : S[i].w;
        IntervalRec rec = S[i];
        rec.w = ew;
        sc.s_act.push_back(rec);
        sc.y_pts.push_back(YPt{y_abs - t_origin, ew});
        if (build_x_pts) sc.x_pts.push_back(YPt{ss - t_origin, ew});
    }
    const size_t m = sc.s_act.size();
    m_out = m;
    if (m == 0) {
        kb += now_ms() - tb0;
        byp = true;
        return false;
    }
    if (m <= 32 || m * valid_R <= 256) {
        kb += now_ms() - tb0;
        byp = true;
        kbytes += m * sizeof(IntervalRec);
        double tp0 = now_ms();
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (size_t si = 0; si < m; ++si) {
                const auto& s = sc.s_act[si];
                if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                if (kind == QueryKind::DURATION_COUNT) {
                    if (ov >= eff_tau) { acc += static_cast<long double>(s.w); cnt++; }
                } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                    if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(s.w);
                } else {
                    if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
                }
            }
            if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return false;
    }
    return true;
}

static bool common_prepare_heavy(
    ThreadPool& pool, UnifiedScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double tb0, int64_t& t_origin, size_t& m_out
) {
    const int t = pool.size();
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = (kind != QueryKind::DURATION_COUNT);

    std::vector<int64_t> lmin(t, std::numeric_limits<int64_t>::max());
    std::vector<int64_t> lmax(t, std::numeric_limits<int64_t>::min());
    std::vector<size_t> lcnt(t, 0);
    pool.parallel_for(nR, [&](int tid, size_t beg, size_t end) {
        int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
        size_t vc = 0;
        for (size_t ri = beg; ri < end; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            vc++;
            if (rs < mn) mn = rs;
            if (re - eff_tau > mx) mx = re - eff_tau;
        }
        lmin[tid] = mn; lmax[tid] = mx; lcnt[tid] = vc;
    });
    int64_t min_A = std::numeric_limits<int64_t>::max();
    int64_t max_Bp = std::numeric_limits<int64_t>::min();
    size_t valid_R = 0;
    for (int i = 0; i < t; ++i) {
        valid_R += lcnt[i];
        if (lmin[i] < min_A) min_A = lmin[i];
        if (lmax[i] > max_Bp) max_Bp = lmax[i];
    }
    if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
        kb += now_ms() - tb0;
        byp = true;
        return false;
    }

    t_origin = min_A;
    sc.part_x.resize(t);
    sc.part_y.resize(t);
    pool.parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        auto& lx = sc.part_x[tid];
        auto& ly = sc.part_y[tid];
        lx.clear(); ly.clear();
        for (size_t i = beg; i < end; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
            double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
                ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
                : S[i].w;
            lx.push_back(YPt{ss - t_origin, ew});
            ly.push_back(YPt{y_abs - t_origin, ew});
        }
    });
    std::vector<size_t> off_s(t + 1, 0);
    for (int i = 0; i < t; ++i) off_s[i + 1] = off_s[i] + sc.part_x[i].size();
    const size_t m = off_s[t];
    m_out = m;
    if (m == 0) {
        kb += now_ms() - tb0;
        byp = true;
        return false;
    }
    if (m <= 32 || m * valid_R <= 256) {
        return common_prepare_seq(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs,
                                  kb, kp, byp, kbytes, qout, tb0, t_origin, m_out, false);
    }
    sc.x_pts.resize(m);
    sc.y_pts.resize(m);
    pool.run([&](int tid) {
        if (!sc.part_x[tid].empty()) {
            std::copy(sc.part_x[tid].begin(), sc.part_x[tid].end(), sc.x_pts.begin() + off_s[tid]);
            std::copy(sc.part_y[tid].begin(), sc.part_y[tid].end(), sc.y_pts.begin() + off_s[tid]);
        }
    });
    return true;
}

static void ramp_kernel_impl(
    ThreadPool* pool_ptr, UnifiedScratch& sc, bool coalesce_ep, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, size_t& uniq_bp, double* qout
) {
    double tb0 = now_ms();
    const int t = (pool_ptr != nullptr) ? pool_ptr->size() : 1;
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    int64_t t_origin = 0;
    size_t m = 0;
    bool heavy = (pool_ptr != nullptr && t > 1 && nS > 32);
    bool ok = heavy
        ? common_prepare_heavy(*pool_ptr, sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs, kb, kp, byp, kbytes, qout, tb0, t_origin, m)
        : common_prepare_seq(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs, kb, kp, byp, kbytes, qout, tb0, t_origin, m, false);
    if (!ok) return;

    if (heavy) parallel_sort(*pool_ptr, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
    else std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });

    size_t lx = m, ly = m;
    long double total_w = 0.0L;

    if (!coalesce_ep) {
        sc.x_coord.resize(m);
        sc.y_coord.resize(m);
        if (kind == QueryKind::DURATION_COUNT) {
            sc.sw_x.resize(m + 1);
            sc.sw_y.resize(m + 1);
            sc.sw_x[m] = 0.0L;
            sc.sw_y[0] = 0.0L;
            if (heavy) {
                std::vector<long double> ctot_y(t, 0.0L), ctot_x(t, 0.0L);
                pool_ptr->parallel_for(m, [&](int tid, size_t beg, size_t end) {
                    long double ry = 0.0L, rx = 0.0L;
                    for (size_t i = beg; i < end; ++i) {
                        sc.y_coord[i] = sc.y_pts[i].z;
                        ry += static_cast<long double>(sc.y_pts[i].ew);
                        sc.sw_y[i + 1] = ry;
                    }
                    ctot_y[tid] = ry;
                    for (size_t i = end; i-- > beg;) {
                        sc.x_coord[i] = sc.x_pts[i].z;
                        rx += static_cast<long double>(sc.x_pts[i].ew);
                        sc.sw_x[i] = rx;
                    }
                    ctot_x[tid] = rx;
                });
                std::vector<long double> off_y(t, 0.0L), off_x(t, 0.0L);
                long double py = 0.0L, sx = 0.0L;
                for (int i = 0; i < t; ++i) { off_y[i] = py; py += ctot_y[i]; }
                for (int i = t - 1; i >= 0; --i) { off_x[i] = sx; sx += ctot_x[i]; }
                total_w = py;
                pool_ptr->parallel_for(m, [&](int tid, size_t beg, size_t end) {
                    long double oy = off_y[tid], ox = off_x[tid];
                    if (oy != 0.0L) for (size_t i = beg; i < end; ++i) sc.sw_y[i + 1] += oy;
                    if (ox != 0.0L) for (size_t i = beg; i < end; ++i) sc.sw_x[i] += ox;
                });
            } else {
                for (size_t i = 0; i < m; ++i) {
                    sc.y_coord[i] = sc.y_pts[i].z;
                    long double ew = static_cast<long double>(sc.y_pts[i].ew);
                    sc.sw_y[i + 1] = sc.sw_y[i] + ew;
                    total_w += ew;
                }
                for (size_t i = m; i-- > 0;) {
                    sc.x_coord[i] = sc.s_act[i].st - t_origin;
                    sc.sw_x[i] = sc.sw_x[i + 1] + static_cast<long double>(sc.s_act[i].w);
                }
            }
            kbytes += m * (2 * sizeof(int64_t) + 2 * sizeof(long double));
        } else {
            sc.sw_x.resize(m + 1); sc.swz_x.resize(m + 1);
            sc.sw_y.resize(m + 1); sc.swz_y.resize(m + 1);
            sc.sw_x[m] = 0.0L; sc.swz_x[m] = 0.0L;
            sc.sw_y[m] = 0.0L; sc.swz_y[m] = 0.0L;
            if (heavy) {
                std::vector<long double> tx(t, 0.0L), tzx(t, 0.0L), ty(t, 0.0L), tzy(t, 0.0L);
                pool_ptr->parallel_for(m, [&](int tid, size_t beg, size_t end) {
                    long double rx = 0.0L, rzx = 0.0L, ry = 0.0L, rzy = 0.0L;
                    for (size_t i = end; i-- > beg;) {
                        int64_t xz = sc.x_pts[i].z;
                        long double xw = static_cast<long double>(sc.x_pts[i].ew);
                        sc.x_coord[i] = xz; rx += xw; rzx += xw * static_cast<long double>(xz);
                        sc.sw_x[i] = rx; sc.swz_x[i] = rzx;
                        int64_t yz = sc.y_pts[i].z;
                        long double yw = static_cast<long double>(sc.y_pts[i].ew);
                        sc.y_coord[i] = yz; ry += yw; rzy += yw * static_cast<long double>(yz);
                        sc.sw_y[i] = ry; sc.swz_y[i] = rzy;
                    }
                    tx[tid] = rx; tzx[tid] = rzx; ty[tid] = ry; tzy[tid] = rzy;
                });
                std::vector<long double> ox(t, 0.0L), ozx(t, 0.0L), oy(t, 0.0L), ozy(t, 0.0L);
                long double ax = 0.0L, azx = 0.0L, ay = 0.0L, azy = 0.0L;
                for (int i = t - 1; i >= 0; --i) {
                    ox[i] = ax; ozx[i] = azx; oy[i] = ay; ozy[i] = azy;
                    ax += tx[i]; azx += tzx[i]; ay += ty[i]; azy += tzy[i];
                }
                pool_ptr->parallel_for(m, [&](int tid, size_t beg, size_t end) {
                    long double a1 = ox[tid], a2 = ozx[tid], a3 = oy[tid], a4 = ozy[tid];
                    if (a1 == 0.0L && a2 == 0.0L && a3 == 0.0L && a4 == 0.0L) return;
                    for (size_t i = beg; i < end; ++i) {
                        sc.sw_x[i] += a1; sc.swz_x[i] += a2;
                        sc.sw_y[i] += a3; sc.swz_y[i] += a4;
                    }
                });
            } else {
                for (size_t i = m; i-- > 0;) {
                    int64_t xz = sc.s_act[i].st - t_origin;
                    long double xw = static_cast<long double>(sc.s_act[i].w);
                    sc.x_coord[i] = xz;
                    sc.sw_x[i] = sc.sw_x[i + 1] + xw;
                    sc.swz_x[i] = sc.swz_x[i + 1] + xw * static_cast<long double>(xz);
                    int64_t yz = sc.y_pts[i].z;
                    long double yw = static_cast<long double>(sc.y_pts[i].ew);
                    sc.y_coord[i] = yz;
                    sc.sw_y[i] = sc.sw_y[i + 1] + yw;
                    sc.swz_y[i] = sc.swz_y[i + 1] + yw * static_cast<long double>(yz);
                }
            }
            kbytes += m * (2 * sizeof(int64_t) + 4 * sizeof(long double));
        }
        uniq_bp += 2 * m;
    } else {
        // Coalesce duplicate coordinates in X and Y independently (still supports all Q1..Q4!)
        sc.x_coord.clear(); sc.y_coord.clear();
        std::vector<long double> x_gw, y_gw;
        std::vector<uint32_t> x_gc, y_gc;
        for (size_t i = 0; i < m; ) {
            int64_t xz = heavy ? sc.x_pts[i].z : (sc.s_act[i].st - t_origin);
            long double sumw = 0.0L;
            uint32_t cnt = 0;
            while (i < m) {
                int64_t cz = heavy ? sc.x_pts[i].z : (sc.s_act[i].st - t_origin);
                if (cz != xz) break;
                sumw += static_cast<long double>(heavy ? sc.x_pts[i].ew : sc.s_act[i].w);
                cnt++;
                ++i;
            }
            sc.x_coord.push_back(xz); x_gw.push_back(sumw); x_gc.push_back(cnt);
        }
        for (size_t i = 0; i < m; ) {
            int64_t yz = sc.y_pts[i].z;
            long double sumw = 0.0L;
            uint32_t cnt = 0;
            while (i < m && sc.y_pts[i].z == yz) {
                sumw += static_cast<long double>(sc.y_pts[i].ew);
                cnt++;
                ++i;
            }
            sc.y_coord.push_back(yz); y_gw.push_back(sumw); y_gc.push_back(cnt);
        }
        lx = sc.x_coord.size();
        ly = sc.y_coord.size();
        uniq_bp += (lx + ly);
        if (kind == QueryKind::DURATION_COUNT) {
            sc.sw_x.resize(lx + 1); sc.cnt_x.resize(lx + 1);
            sc.sw_y.resize(ly + 1); sc.cnt_y.resize(ly + 1);
            sc.sw_x[lx] = 0.0L; sc.cnt_x[lx] = 0;
            for (size_t i = lx; i-- > 0;) {
                sc.sw_x[i] = sc.sw_x[i + 1] + x_gw[i];
                sc.cnt_x[i] = sc.cnt_x[i + 1] + x_gc[i];
            }
            sc.sw_y[0] = 0.0L; sc.cnt_y[0] = 0;
            for (size_t i = 0; i < ly; ++i) {
                sc.sw_y[i + 1] = sc.sw_y[i] + y_gw[i];
                sc.cnt_y[i + 1] = sc.cnt_y[i] + y_gc[i];
            }
            total_w = sc.sw_y[ly];
            kbytes += (lx + ly) * (sizeof(int64_t) + sizeof(long double) + sizeof(uint32_t));
        } else {
            sc.sw_x.resize(lx + 1); sc.swz_x.resize(lx + 1);
            sc.sw_y.resize(ly + 1); sc.swz_y.resize(ly + 1);
            sc.sw_x[lx] = 0.0L; sc.swz_x[lx] = 0.0L;
            for (size_t i = lx; i-- > 0;) {
                sc.sw_x[i] = sc.sw_x[i + 1] + x_gw[i];
                sc.swz_x[i] = sc.swz_x[i + 1] + x_gw[i] * static_cast<long double>(sc.x_coord[i]);
            }
            sc.sw_y[ly] = 0.0L; sc.swz_y[ly] = 0.0L;
            for (size_t i = ly; i-- > 0;) {
                sc.sw_y[i] = sc.sw_y[i + 1] + y_gw[i];
                sc.swz_y[i] = sc.swz_y[i + 1] + y_gw[i] * static_cast<long double>(sc.y_coord[i]);
            }
            kbytes += (lx + ly) * (sizeof(int64_t) + 2 * sizeof(long double));
        }
    }
    kb += now_ms() - tb0;

    double tp0 = now_ms();
    auto probe_range = [&](size_t qb, size_t qe, uint64_t& t_qc, uint64_t& t_cs, long double& t_sum, uint64_t& t_hs) {
        if (kind == QueryKind::DURATION_COUNT) {
            bool first = true;
            size_t ptr_yA = 0;
            for (size_t ri = qb; ri < qe; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en;
                if (re - rs < tau) continue;
                int64_t A = rs - t_origin, Bp = (re - tau) - t_origin;
                if (first) {
                    ptr_yA = static_cast<size_t>(std::lower_bound(sc.y_coord.begin(), sc.y_coord.end(), A) - sc.y_coord.begin());
                    first = false;
                } else {
                    while (ptr_yA < ly && sc.y_coord[ptr_yA] < A) ptr_yA++;
                }
                size_t ub_x = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
                uint64_t cnt = coalesce_ep
                    ? (static_cast<uint64_t>(m) - sc.cnt_y[ptr_yA] - sc.cnt_x[ub_x])
                    : (m - ptr_yA - (m - ub_x));
                long double acc = total_w - sc.sw_y[ptr_yA] - sc.sw_x[ub_x];
                if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                    t_qc++; t_cs += cnt; t_sum += acc;
                    t_hs ^= hash_query_res(R[ri].id, kind, cnt);
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            return;
        }
        bool first = true;
        size_t ptr_yA = 0, ptr_xA = 0;
        for (size_t ri = qb; ri < qe; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs <= eff_tau) continue;
            int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;
            if (first) {
                ptr_yA = static_cast<size_t>(std::upper_bound(sc.y_coord.begin(), sc.y_coord.end(), A) - sc.y_coord.begin());
                ptr_xA = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), A) - sc.x_coord.begin());
                first = false;
            } else {
                while (ptr_yA < ly && sc.y_coord[ptr_yA] <= A) ptr_yA++;
                while (ptr_xA < lx && sc.x_coord[ptr_xA] <= A) ptr_xA++;
            }
            size_t ub_yB = static_cast<size_t>(std::upper_bound(sc.y_coord.begin(), sc.y_coord.end(), Bp) - sc.y_coord.begin());
            size_t ub_xB = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
            long double term_yA = sc.swz_y[ptr_yA] - static_cast<long double>(A) * sc.sw_y[ptr_yA];
            long double term_xA = sc.swz_x[ptr_xA] - static_cast<long double>(A) * sc.sw_x[ptr_xA];
            long double term_yB = sc.swz_y[ub_yB]  - static_cast<long double>(Bp) * sc.sw_y[ub_yB];
            long double term_xB = sc.swz_x[ub_xB]  - static_cast<long double>(Bp) * sc.sw_x[ub_xB];
            long double acc = (term_yA - term_xA) - (term_yB - term_xB);
            if (abs_ld(acc) > 1e-12L) {
                t_qc++; t_sum += acc;
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
    };

    if (heavy) {
        std::atomic<size_t> next_q{0};
        std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
        std::vector<long double> lsum(t, 0.0L);
        pool_ptr->run([&](int tid) {
            uint64_t c1 = 0, c2 = 0, c3 = 0; long double s1 = 0.0L;
            while (true) {
                size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                if (qb >= nR) break;
                size_t qe = std::min(nR, qb + MORSEL_SIZE);
                probe_range(qb, qe, c1, c2, s1, c3);
            }
            lqc[tid] = c1; lcs[tid] = c2; lsum[tid] = s1; lhs[tid] = c3;
        });
        for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_cs += lcs[i]; out_sum += lsum[i]; out_hs ^= lhs[i]; }
    } else {
        probe_range(0, nR, out_qc, out_cs, out_sum, out_hs);
    }
    kp += now_ms() - tp0;
}

static void timeline_integral_kernel_impl(
    ThreadPool* pool_ptr, UnifiedScratch& sc, bool coalesce_bp, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, size_t& uniq_bp, double* qout
) {
    if (kind == QueryKind::DURATION_COUNT) {
        throw std::runtime_error("TimelineIntegral does not structurally support Q4 DURATION_COUNT!");
    }
    double tb0 = now_ms();
    const int t = (pool_ptr != nullptr) ? pool_ptr->size() : 1;
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    int64_t t_origin = 0;
    size_t m = 0;
    bool heavy = (pool_ptr != nullptr && t > 1 && nS > 32);
    bool ok = heavy
        ? common_prepare_heavy(*pool_ptr, sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs, kb, kp, byp, kbytes, qout, tb0, t_origin, m)
        : common_prepare_seq(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs, kb, kp, byp, kbytes, qout, tb0, t_origin, m, true);
    if (!ok) return;

    if (heavy) {
        parallel_sort(*pool_ptr, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
        pool_ptr->parallel_for(m, [&](int /*tid*/, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) sc.y_pts[i].ew = -sc.y_pts[i].ew;
        });
        const size_t E = 2 * m;
        sc.tl_ev.resize(E);
        parallel_merge_two(*pool_ptr, sc.x_pts.data(), m, sc.y_pts.data(), m, sc.tl_ev.data(),
                           [](const YPt& a, const YPt& b) { return a.z < b.z; });
        // Pass 1: 2-pass parallel prefix sum on event delta-weights -> tl_C_all[0..E-1]
        sc.tl_C_all.resize(E);
        std::vector<long double> ctot(t, 0.0L), coff(t, 0.0L);
        pool_ptr->parallel_for(E, [&](int tid, size_t beg, size_t end) {
            long double run = 0.0L;
            for (size_t i = beg; i < end; ++i) {
                run += static_cast<long double>(sc.tl_ev[i].ew);
                sc.tl_C_all[i] = run;
            }
            ctot[tid] = run;
        });
        long double ap = 0.0L;
        for (int i = 0; i < t; ++i) { coff[i] = ap; ap += ctot[i]; }
        pool_ptr->parallel_for(E, [&](int tid, size_t beg, size_t end) {
            long double o = coff[tid];
            if (o != 0.0L) for (size_t i = beg; i < end; ++i) sc.tl_C_all[i] += o;
        });

        size_t L = E;
        if (!coalesce_bp) {
            sc.tl_u.resize(E);
            sc.tl_C.resize(E);
            pool_ptr->parallel_for(E, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t i = beg; i < end; ++i) {
                    sc.tl_u[i] = sc.tl_ev[i].z;
                    sc.tl_C[i] = sc.tl_C_all[i];
                }
            });
        } else {
            sc.part_idx.resize(t);
            pool_ptr->parallel_for(E, [&](int tid, size_t beg, size_t end) {
                auto& ls = sc.part_idx[tid];
                ls.clear();
                for (size_t i = beg; i < end; ++i) {
                    if (i + 1 == E || sc.tl_ev[i].z != sc.tl_ev[i + 1].z) ls.push_back(i);
                }
            });
            std::vector<size_t> k_off(t + 1, 0);
            for (int i = 0; i < t; ++i) k_off[i + 1] = k_off[i] + sc.part_idx[i].size();
            L = k_off[t];
            sc.tl_u.resize(L);
            sc.tl_C.resize(L);
            pool_ptr->run([&](int tid) {
                size_t p = k_off[tid];
                for (size_t idx : sc.part_idx[tid]) {
                    sc.tl_u[p] = sc.tl_ev[idx].z;
                    sc.tl_C[p] = sc.tl_C_all[idx];
                    p++;
                }
            });
        }
        // Pass 2: 2-pass parallel prefix sum on piecewise-linear antiderivative tl_I[0..L-1]
        sc.tl_I.resize(L);
        std::vector<long double> itot(t, 0.0L), ioff(t, 0.0L);
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double run = 0.0L;
            for (size_t i = beg; i < end; ++i) {
                if (i > 0) run += sc.tl_C[i - 1] * static_cast<long double>(sc.tl_u[i] - sc.tl_u[i - 1]);
                sc.tl_I[i] = run;
            }
            itot[tid] = run;
        });
        long double ia = 0.0L;
        for (int i = 0; i < t; ++i) { ioff[i] = ia; ia += itot[i]; }
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double o = ioff[tid];
            if (o != 0.0L) for (size_t i = beg; i < end; ++i) sc.tl_I[i] += o;
        });
    } else {
        std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
        sc.tl_u.clear(); sc.tl_C.clear(); sc.tl_I.clear();
        if (!coalesce_bp) {
            sc.tl_u.reserve(2 * m); sc.tl_C.reserve(2 * m); sc.tl_I.reserve(2 * m);
        }
        size_t xi = 0, yi = 0;
        long double cur_C = 0.0L, cur_I = 0.0L;
        int64_t prev_u = 0;
        bool has_prev = false;
        while (xi < m || yi < m) {
            if (coalesce_bp) {
                int64_t nz = std::numeric_limits<int64_t>::max();
                if (xi < m && sc.x_pts[xi].z < nz) nz = sc.x_pts[xi].z;
                if (yi < m && sc.y_pts[yi].z < nz) nz = sc.y_pts[yi].z;
                long double dw = 0.0L;
                while (xi < m && sc.x_pts[xi].z == nz) { dw += static_cast<long double>(sc.x_pts[xi].ew); ++xi; }
                while (yi < m && sc.y_pts[yi].z == nz) { dw -= static_cast<long double>(sc.y_pts[yi].ew); ++yi; }
                if (has_prev) cur_I += cur_C * static_cast<long double>(nz - prev_u);
                cur_C += dw;
                prev_u = nz;
                has_prev = true;
                sc.tl_u.push_back(nz);
                sc.tl_C.push_back(cur_C);
                sc.tl_I.push_back(cur_I);
            } else {
                int64_t nz = 0;
                long double dw = 0.0L;
                if (yi >= m || (xi < m && sc.x_pts[xi].z <= sc.y_pts[yi].z)) {
                    nz = sc.x_pts[xi].z;
                    dw = static_cast<long double>(sc.x_pts[xi].ew);
                    ++xi;
                } else {
                    nz = sc.y_pts[yi].z;
                    dw = -static_cast<long double>(sc.y_pts[yi].ew);
                    ++yi;
                }
                if (has_prev) cur_I += cur_C * static_cast<long double>(nz - prev_u);
                cur_C += dw;
                prev_u = nz;
                has_prev = true;
                sc.tl_u.push_back(nz);
                sc.tl_C.push_back(cur_C);
                sc.tl_I.push_back(cur_I);
            }
        }
    }

    const size_t L = sc.tl_u.size();
    uniq_bp += L;
    kbytes += L * (sizeof(int64_t) + 2 * sizeof(long double));
    kb += now_ms() - tb0;

    auto eval_at = [&](size_t idx, int64_t c) -> long double {
        if (idx == 0) return 0.0L;
        if (idx >= L) return sc.tl_I[L - 1];
        size_t k = idx - 1;
        return sc.tl_I[k] + sc.tl_C[k] * static_cast<long double>(c - sc.tl_u[k]);
    };

    double tp0 = now_ms();
    auto probe_range = [&](size_t qb, size_t qe, uint64_t& t_qc, long double& t_sum) {
        bool first = true;
        size_t ptr_A = 0;
        for (size_t ri = qb; ri < qe; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs <= eff_tau) continue;
            int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;
            if (first) {
                ptr_A = static_cast<size_t>(std::upper_bound(sc.tl_u.begin(), sc.tl_u.end(), A) - sc.tl_u.begin());
                first = false;
            } else {
                while (ptr_A < L && sc.tl_u[ptr_A] <= A) ptr_A++;
            }
            size_t ub_B = static_cast<size_t>(std::upper_bound(sc.tl_u.begin(), sc.tl_u.end(), Bp) - sc.tl_u.begin());
            long double acc = eval_at(ub_B, Bp) - eval_at(ptr_A, A);
            if (abs_ld(acc) > 1e-12L) {
                t_qc++; t_sum += acc;
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
    };

    if (heavy) {
        std::atomic<size_t> next_q{0};
        std::vector<uint64_t> lqc(t, 0);
        std::vector<long double> lsum(t, 0.0L);
        pool_ptr->run([&](int tid) {
            uint64_t c1 = 0; long double s1 = 0.0L;
            while (true) {
                size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                if (qb >= nR) break;
                size_t qe = std::min(nR, qb + MORSEL_SIZE);
                probe_range(qb, qe, c1, s1);
            }
            lqc[tid] = c1; lsum[tid] = s1;
        });
        for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_sum += lsum[i]; }
    } else {
        probe_range(0, nR, out_qc, out_sum);
    }
    kp += now_ms() - tp0;
}

enum class SuiteAArm {
    RAMP_KEY,
    RAMP_MORSEL,
    RAMP_COAL_KEY,
    RAMP_COAL_MORSEL,
    TL_UNCOAL_KEY,
    TL_UNCOAL_MORSEL,
    TL_COAL_KEY,
    TL_COAL_MORSEL
};

static std::string suitea_arm_str(SuiteAArm a) {
    switch (a) {
        case SuiteAArm::RAMP_KEY: return "RampInterval_Key";
        case SuiteAArm::RAMP_MORSEL: return "RampInterval_Morsel";
        case SuiteAArm::RAMP_COAL_KEY: return "RampInterval_Coalesced_Key";
        case SuiteAArm::RAMP_COAL_MORSEL: return "RampInterval_Coalesced_Morsel";
        case SuiteAArm::TL_UNCOAL_KEY: return "TimelineIntegral_Uncoalesced_Key";
        case SuiteAArm::TL_UNCOAL_MORSEL: return "TimelineIntegral_Uncoalesced_Morsel";
        case SuiteAArm::TL_COAL_KEY: return "TimelineIntegral_Coalesced_Key";
        case SuiteAArm::TL_COAL_MORSEL: return "TimelineIntegral_Coalesced_Morsel";
    }
    return "Unknown";
}

static RampOutcome run_suitea_arm(ThreadPool& pool, SuiteAArm arm, const IntervalTable& tbl, QueryKind kind, int64_t tau) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    const int t = pool.size();
    const bool use_morsel = (arm == SuiteAArm::RAMP_MORSEL || arm == SuiteAArm::RAMP_COAL_MORSEL ||
                             arm == SuiteAArm::TL_UNCOAL_MORSEL || arm == SuiteAArm::TL_COAL_MORSEL);
    const bool is_tl = (arm == SuiteAArm::TL_UNCOAL_KEY || arm == SuiteAArm::TL_UNCOAL_MORSEL ||
                        arm == SuiteAArm::TL_COAL_KEY || arm == SuiteAArm::TL_COAL_MORSEL);
    const bool coal = (arm == SuiteAArm::RAMP_COAL_KEY || arm == SuiteAArm::RAMP_COAL_MORSEL ||
                       arm == SuiteAArm::TL_COAL_KEY || arm == SuiteAArm::TL_COAL_MORSEL);

    std::vector<double> qvals(tbl.nr, 0.0);
    double* qout = qvals.data();
    RampOutcome out;
    out.p1_part_ms = t1 - t0;

    auto dispatch = [&](ThreadPool* p_ptr, UnifiedScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                        uint64_t& qc, uint64_t& cs, long double& sm, uint64_t& hs, double& kb, double& kp, bool& byp, size_t& kbytes, size_t& ubp) {
        if (is_tl) {
            timeline_integral_kernel_impl(p_ptr, sc, coal, kind, tau, S, nS, R, nR, qc, cs, sm, hs, kb, kp, byp, kbytes, ubp, qout);
        } else {
            ramp_kernel_impl(p_ptr, sc, coal, kind, tau, S, nS, R, nR, qc, cs, sm, hs, kb, kp, byp, kbytes, ubp, qout);
        }
    };

    if (!use_morsel) {
        std::vector<uint64_t> q_cnt(NUM_BUCKETS, 0), c_sum(NUM_BUCKETS, 0), h_sig(NUM_BUCKETS, 0);
        std::vector<long double> l_tot(NUM_BUCKETS, 0.0L);
        std::vector<double> b_ms(NUM_BUCKETS, 0.0), p_ms(NUM_BUCKETS, 0.0);
        std::vector<size_t> p_tot(NUM_BUCKETS, 0), p_byp(NUM_BUCKETS, 0), p_bytes(NUM_BUCKETS, 0), p_ubp(NUM_BUCKETS, 0);
        std::atomic<int> next_b{0};
        pool.run([&](int /*tid*/) {
            UnifiedScratch sc;
            while (true) {
                int b = next_b.fetch_add(1, std::memory_order_relaxed);
                if (b >= NUM_BUCKETS) break;
                auto& sv = sbuck[b];
                auto& rv = rbuck[b];
                if (sv.empty() || rv.empty()) continue;
                double tb0 = now_ms();
                std::sort(sv.begin(), sv.end(), cmp_irec);
                std::sort(rv.begin(), rv.end(), cmp_irec);
                double acc_bms = now_ms() - tb0, acc_pms = 0.0;
                uint64_t l_qc = 0, l_cs = 0, l_hs = 0;
                long double l_sum = 0.0L;
                size_t l_pt = 0, l_pb = 0, l_ib = 0, l_ubp = 0;
                size_t si = 0, ri = 0;
                while (si < sv.size() && ri < rv.size()) {
                    int64_t ks = sv[si].key, kr = rv[ri].key;
                    if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                    if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                    size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                    size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                    l_pt++;
                    double kb = 0.0, kp = 0.0;
                    bool byp = false;
                    size_t kbytes = 0, ubp = 0;
                    dispatch(nullptr, sc, sv.data() + si, se - si, rv.data() + ri, re - ri, l_qc, l_cs, l_sum, l_hs, kb, kp, byp, kbytes, ubp);
                    acc_bms += kb; acc_pms += kp;
                    if (byp) l_pb++;
                    l_ib += kbytes; l_ubp += ubp;
                    si = se; ri = re;
                }
                q_cnt[b] = l_qc; c_sum[b] = l_cs; l_tot[b] = l_sum; h_sig[b] = l_hs;
                b_ms[b] = acc_bms; p_ms[b] = acc_pms;
                p_tot[b] = l_pt; p_byp[b] = l_pb; p_bytes[b] = l_ib; p_ubp[b] = l_ubp;
            }
        });
        long double g_tot = 0.0L;
        double sb = 0.0, sp = 0.0;
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.active_queries += q_cnt[b]; out.count_sum += c_sum[b]; g_tot += l_tot[b]; out.sig_hash ^= h_sig[b];
            sb += b_ms[b]; sp += p_ms[b];
            out.parts_total += p_tot[b]; out.parts_bypassed += p_byp[b];
            out.index_bytes += p_bytes[b]; out.unique_breakpoints += p_ubp[b];
        }
        out.total_agg = static_cast<double>(g_tot);
        out.p2_build_ms = sb / static_cast<double>(t);
        out.p3_probe_ms = sp / static_cast<double>(t);
    } else {
        std::vector<int> light_b, heavy_b;
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            if (sbuck[b].empty() || rbuck[b].empty()) continue;
            if (is_heavy_work(sbuck[b].size(), rbuck[b].size(), tbl.ns, tbl.nr, t)) heavy_b.push_back(b);
            else light_b.push_back(b);
        }
        double sum_sort_light = 0.0, wall_sort_heavy = 0.0;
        if (!light_b.empty()) {
            std::atomic<size_t> nlb{0};
            std::vector<double> tsort(t, 0.0);
            pool.run([&](int tid) {
                double ts = now_ms();
                while (true) {
                    size_t idx = nlb.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= light_b.size()) break;
                    int b = light_b[idx];
                    std::sort(sbuck[b].begin(), sbuck[b].end(), cmp_irec);
                    std::sort(rbuck[b].begin(), rbuck[b].end(), cmp_irec);
                }
                tsort[tid] = now_ms() - ts;
            });
            for (double v : tsort) sum_sort_light += v;
        }
        if (!heavy_b.empty()) {
            double ts = now_ms();
            std::vector<IntervalRec> stmp;
            for (int b : heavy_b) {
                parallel_sort(pool, sbuck[b], stmp, cmp_irec);
                parallel_sort(pool, rbuck[b], stmp, cmp_irec);
            }
            wall_sort_heavy = now_ms() - ts;
        }
        std::vector<PartitionSlice> light_p, heavy_p;
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            const auto& sv = sbuck[b];
            const auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;
            size_t si = 0, ri = 0;
            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                PartitionSlice ps{sv.data() + si, se - si, rv.data() + ri, re - ri};
                if (is_heavy_work(ps.nS, ps.nR, tbl.ns, tbl.nr, t)) heavy_p.push_back(ps);
                else light_p.push_back(ps);
                si = se; ri = re;
            }
        }
        uint64_t tot_qc = 0, tot_cs = 0, tot_hs = 0;
        long double tot_sum = 0.0L;
        size_t tot_byp = 0, tot_bytes = 0, tot_ubp = 0;
        double lb_sum = 0.0, lp_sum = 0.0, hb_wall = 0.0, hp_wall = 0.0;

        if (!light_p.empty()) {
            std::atomic<size_t> nlp{0};
            std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
            std::vector<long double> lsum(t, 0.0L);
            std::vector<double> lkb(t, 0.0), lkp(t, 0.0);
            std::vector<size_t> lbyp(t, 0), lbytes(t, 0), lubp(t, 0);
            pool.run([&](int tid) {
                UnifiedScratch sc;
                while (true) {
                    size_t idx = nlp.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= light_p.size()) break;
                    const auto& ps = light_p[idx];
                    double kb = 0.0, kp = 0.0;
                    bool byp = false;
                    size_t kbytes = 0, ubp = 0;
                    dispatch(nullptr, sc, ps.S, ps.nS, ps.R, ps.nR, lqc[tid], lcs[tid], lsum[tid], lhs[tid], kb, kp, byp, kbytes, ubp);
                    lkb[tid] += kb; lkp[tid] += kp;
                    if (byp) lbyp[tid]++;
                    lbytes[tid] += kbytes; lubp[tid] += ubp;
                }
            });
            for (int i = 0; i < t; ++i) {
                tot_qc += lqc[i]; tot_cs += lcs[i]; tot_sum += lsum[i]; tot_hs ^= lhs[i];
                lb_sum += lkb[i]; lp_sum += lkp[i]; tot_byp += lbyp[i]; tot_bytes += lbytes[i]; tot_ubp += lubp[i];
            }
        }
        UnifiedScratch hsc;
        for (const auto& ps : heavy_p) {
            double kb = 0.0, kp = 0.0;
            bool byp = false;
            size_t kbytes = 0, ubp = 0;
            dispatch(&pool, hsc, ps.S, ps.nS, ps.R, ps.nR, tot_qc, tot_cs, tot_sum, tot_hs, kb, kp, byp, kbytes, ubp);
            hb_wall += kb; hp_wall += kp;
            if (byp) tot_byp++;
            tot_bytes += kbytes; tot_ubp += ubp;
        }
        out.active_queries = tot_qc; out.count_sum = tot_cs; out.total_agg = static_cast<double>(tot_sum); out.sig_hash = tot_hs;
        out.parts_total = light_p.size() + heavy_p.size();
        out.parts_bypassed = tot_byp;
        out.index_bytes = tot_bytes;
        out.unique_breakpoints = tot_ubp;
        out.p2_build_ms = (sum_sort_light + lb_sum) / static_cast<double>(t) + wall_sort_heavy + hb_wall;
        out.p3_probe_ms = lp_sum / static_cast<double>(t) + hp_wall;
    }
    out.qvals = std::move(qvals);
    out.elapsed_ms = now_ms() - t0;
    return out;
}

static void assert_parity(const std::string& tag, const RampOutcome& ref, const RampOutcome& got) {
    if (ref.qvals.size() != got.qvals.size()) throw std::runtime_error(tag + ": qvals size mismatch");
    if (ref.active_queries != got.active_queries) {
        std::ostringstream oss;
        oss << tag << ": active_q mismatch (" << ref.active_queries << " vs " << got.active_queries << ")";
        throw std::runtime_error(oss.str());
    }
    if (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash) {
        std::ostringstream oss;
        oss << tag << ": count/sig mismatch (" << ref.count_sum << "/" << ref.sig_hash << " vs " << got.count_sum << "/" << got.sig_hash << ")";
        throw std::runtime_error(oss.str());
    }
    double max_rel = 0.0;
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double a = ref.qvals[i], b = got.qvals[i];
        double rel = std::abs(a - b) / std::max(1.0, std::abs(a));
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-7) {
            std::ostringstream oss;
            oss << std::setprecision(15) << tag << " q[" << i << "] mismatch: ref=" << a << " got=" << b << " rel=" << rel;
            throw std::runtime_error(oss.str());
        }
    }
    double agg_rel = std::abs(ref.total_agg - got.total_agg) / std::max(1.0, std::abs(ref.total_agg));
    if (agg_rel > 1e-9) {
        std::ostringstream oss;
        oss << std::setprecision(15) << tag << " total_agg mismatch: ref=" << ref.total_agg << " got=" << got.total_agg;
        throw std::runtime_error(oss.str());
    }
}

// ============================================================================
// Suite B: Q3 Fractional Relevance Precision Audit vs Pairwise __float128 Oracle
// ============================================================================
struct Q3PrecDataset {
    std::string name;
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

static std::vector<f128> compute_q3_float128_oracle(const Q3PrecDataset& d, ThreadPool& pool) {
    struct IV { int64_t st; int64_t en; double w; };
    struct QR { int64_t st; int64_t en; size_t id; };
    std::unordered_map<int64_t, std::vector<IV>> S_parts;
    std::unordered_map<int64_t, std::vector<QR>> R_parts;
    for (size_t i = 0; i < d.ns; ++i) {
        if (d.s_en[i] > d.s_st[i]) S_parts[d.s_key[i]].push_back({d.s_st[i], d.s_en[i], d.s_w[i]});
    }
    for (size_t i = 0; i < d.nr; ++i) {
        if (d.r_en[i] > d.r_st[i]) R_parts[d.r_key[i]].push_back({d.r_st[i], d.r_en[i], i});
    }
    std::vector<int64_t> keys;
    keys.reserve(R_parts.size());
    for (const auto& kv : R_parts) {
        if (S_parts.count(kv.first)) keys.push_back(kv.first);
    }

    std::vector<f128> oracle(d.nr, static_cast<f128>(0.0));
    std::atomic<size_t> next_k{0};
    pool.run([&](int /*tid*/) {
        while (true) {
            size_t ki = next_k.fetch_add(1, std::memory_order_relaxed);
            if (ki >= keys.size()) break;
            int64_t key = keys[ki];
            auto sv = S_parts[key];
            auto rv = R_parts[key];
            std::sort(sv.begin(), sv.end(), [](const IV& a, const IV& b) { return a.st < b.st; });
            std::sort(rv.begin(), rv.end(), [](const QR& a, const QR& b) { return a.st < b.st; });
            std::vector<size_t> active;
            size_t sp = 0;
            for (const auto& q : rv) {
                size_t widx = 0;
                for (size_t a : active) if (sv[a].en > q.st) active[widx++] = a;
                active.resize(widx);
                while (sp < sv.size() && sv[sp].st < q.en) {
                    if (sv[sp].en > q.st) active.push_back(sp);
                    ++sp;
                }
                f128 acc = static_cast<f128>(0.0);
                for (size_t a : active) {
                    int64_t ov = std::min(q.en, sv[a].en) - std::max(q.st, sv[a].st);
                    if (ov > 0) {
                        int64_t sl = sv[a].en - sv[a].st;
                        acc += (static_cast<f128>(ov) / static_cast<f128>(sl)) * static_cast<f128>(sv[a].w);
                    }
                }
                oracle[q.id] = acc;
            }
        }
    });
    return oracle;
}

template <typename AccT>
static std::pair<double, std::vector<AccT>> run_q3_ramp_prec(const Q3PrecDataset& d, bool use_shift, ThreadPool& pool) {
    struct IV { int64_t st; int64_t en; double w; };
    struct QR { int64_t st; int64_t en; size_t id; };
    std::unordered_map<int64_t, std::vector<IV>> S_parts;
    std::unordered_map<int64_t, std::vector<QR>> R_parts;
    for (size_t i = 0; i < d.ns; ++i) {
        if (d.s_en[i] > d.s_st[i]) S_parts[d.s_key[i]].push_back({d.s_st[i], d.s_en[i], d.s_w[i]});
    }
    for (size_t i = 0; i < d.nr; ++i) {
        if (d.r_en[i] > d.r_st[i]) R_parts[d.r_key[i]].push_back({d.r_st[i], d.r_en[i], i});
    }
    std::vector<int64_t> keys;
    keys.reserve(R_parts.size());
    for (const auto& kv : R_parts) {
        if (S_parts.count(kv.first)) keys.push_back(kv.first);
    }

    double t0 = now_ms();
    std::vector<AccT> out(d.nr, static_cast<AccT>(0));
    std::atomic<size_t> next_k{0};
    pool.run([&](int /*tid*/) {
        struct Pt { int64_t z; AccT ew; };
        while (true) {
            size_t ki = next_k.fetch_add(1, std::memory_order_relaxed);
            if (ki >= keys.size()) break;
            int64_t key = keys[ki];
            const auto& sv = S_parts[key];
            const auto& rv = R_parts[key];
            size_t m = sv.size();
            int64_t origin = 0;
            if (use_shift) {
                origin = rv[0].st;
                for (const auto& q : rv) origin = std::min(origin, q.st);
            }
            std::vector<Pt> xp(m), yp(m);
            for (size_t i = 0; i < m; ++i) {
                int64_t sl = sv[i].en - sv[i].st;
                AccT ew = static_cast<AccT>(sv[i].w) / static_cast<AccT>(sl);
                xp[i] = {sv[i].st - origin, ew};
                yp[i] = {sv[i].en - origin, ew};
            }
            std::sort(xp.begin(), xp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
            std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
            std::vector<int64_t> xc(m), yc(m);
            std::vector<AccT> swx(m + 1, static_cast<AccT>(0)), swzx(m + 1, static_cast<AccT>(0));
            std::vector<AccT> swy(m + 1, static_cast<AccT>(0)), swzy(m + 1, static_cast<AccT>(0));
            for (size_t i = m; i-- > 0;) {
                xc[i] = xp[i].z; yc[i] = yp[i].z;
                swx[i] = swx[i + 1] + xp[i].ew;
                swzx[i] = swzx[i + 1] + xp[i].ew * static_cast<AccT>(xp[i].z);
                swy[i] = swy[i + 1] + yp[i].ew;
                swzy[i] = swzy[i + 1] + yp[i].ew * static_cast<AccT>(yp[i].z);
            }
            auto eval_r = [](const std::vector<int64_t>& c, const std::vector<AccT>& sw,
                             const std::vector<AccT>& swz, int64_t pt) -> AccT {
                size_t idx = static_cast<size_t>(std::upper_bound(c.begin(), c.end(), pt) - c.begin());
                return swz[idx] - static_cast<AccT>(pt) * sw[idx];
            };
            for (const auto& q : rv) {
                int64_t A = q.st - origin, Bp = q.en - origin;
                out[q.id] = (eval_r(yc, swy, swzy, A) - eval_r(xc, swx, swzx, A))
                          - (eval_r(yc, swy, swzy, Bp) - eval_r(xc, swx, swzx, Bp));
            }
        }
    });
    double dt = now_ms() - t0;
    return {dt, std::move(out)};
}

template <typename AccT>
static void emit_q3_prec_row(const std::string& kind_tag, const std::string& ds, const std::string& arm,
                             const std::vector<f128>& oracle, const std::vector<AccT>& got, double ms) {
    f128 max_rel = static_cast<f128>(0.0), sum_rel = static_cast<f128>(0.0);
    f128 max_abs = static_cast<f128>(0.0);
    size_t corrupted = 0, active_ref = 0;
    for (size_t i = 0; i < oracle.size(); ++i) {
        f128 ref = oracle[i];
        f128 val = static_cast<f128>(got[i]);
        f128 abs_e = abs_f128(val - ref);
        if (abs_e > max_abs) max_abs = abs_e;
        f128 rel_e = static_cast<f128>(0.0);
        if (abs_f128(ref) > static_cast<f128>(1e-15)) {
            rel_e = abs_e / abs_f128(ref);
            active_ref++;
        } else if (abs_e > static_cast<f128>(1e-12)) {
            rel_e = abs_e;
        }
        if (rel_e > max_rel) max_rel = rel_e;
        sum_rel += rel_e;
        if (rel_e > static_cast<f128>(1e-6)) corrupted++;
    }
    double corr_pct = 100.0 * static_cast<double>(corrupted) / static_cast<double>(oracle.size());
    double mean_rel = static_cast<double>(sum_rel) / static_cast<double>(oracle.size());
    std::cout << "{\"suite\":\"B_Q3_Prec\",\"kind\":\"" << kind_tag << "\""
              << ",\"dataset\":\"" << ds << "\",\"arm\":\"" << arm << "\""
              << ",\"n_q\":" << oracle.size() << ",\"active_q\":" << active_ref
              << ",\"ms\":" << std::fixed << std::setprecision(2) << ms
              << ",\"corrupted_cnt\":" << corrupted
              << ",\"corrupted_pct\":" << std::setprecision(2) << corr_pct
              << ",\"max_rel_err\":" << std::scientific << std::setprecision(3) << static_cast<double>(max_rel)
              << ",\"mean_rel_err\":" << static_cast<double>(mean_rel)
              << ",\"max_abs_err\":" << static_cast<double>(max_abs)
              << "}\n";
}

static Q3PrecDataset gen_q3_synth_prec(const std::string& name, int64_t base_ts, int64_t span,
                                      int64_t max_len, bool signed_cancel, size_t nS, size_t nR, uint64_t seed,
                                      uint32_t bursts = 0) {
    Q3PrecDataset d;
    d.name = name; d.ns = nS; d.nr = nR;
    d.s_key.assign(nS, 0); d.s_st.resize(nS); d.s_en.resize(nS); d.s_w.resize(nS);
    d.r_key.assign(nR, 0); d.r_st.resize(nR); d.r_en.resize(nR);
    int64_t burst_w = std::max<int64_t>(max_len * 200LL, 1000LL);
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st;
        if (bursts > 1) {
            uint64_t slot = i % bursts;
            int64_t sb = (static_cast<__int128>(span - burst_w) * static_cast<__int128>(slot)) / static_cast<__int128>(bursts - 1);
            st = base_ts + sb + static_cast<int64_t>(h1 % static_cast<uint64_t>(burst_w));
        } else {
            st = base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span));
        }
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.s_st[i] = st; d.s_en[i] = st + len;
        double mag = static_cast<double>(1 + static_cast<int64_t>((h1 >> 32) % 1000ULL));
        d.s_w[i] = (signed_cancel && (i & 1)) ? -mag : mag;
    }
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 17) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 17) ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st;
        if (bursts > 1) {
            uint64_t slot = i % bursts;
            int64_t sb = (static_cast<__int128>(span - burst_w) * static_cast<__int128>(slot)) / static_cast<__int128>(bursts - 1);
            st = base_ts + sb + static_cast<int64_t>(h1 % static_cast<uint64_t>(burst_w));
        } else {
            st = base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span));
        }
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.r_st[i] = st; d.r_en[i] = st + len;
    }
    return d;
}

// ============================================================================
// Suite C: Dynamic Engines (O(K) Linear BlockFenwick + Baselines up to 2M)
// ============================================================================
struct RawInterval { uint32_t id; int64_t key; int64_t st; int64_t en; double w; };
struct DynOp { uint8_t type; uint32_t id; int64_t key; int64_t st; int64_t en; double w; };
struct DynWorkload { std::string name; std::vector<RawInterval> init_S; std::vector<DynOp> ops; };

struct BlockFenwick1D {
    static constexpr size_t SPLIT_THRESH = 256;
    struct Item {
        int64_t z; uint32_t id; double w;
        bool operator<(const Item& o) const { return (z != o.z) ? (z < o.z) : (id < o.id); }
    };
    struct KeyTag {
        int64_t z; uint32_t id;
        bool operator<(const KeyTag& o) const { return (z != o.z) ? (z < o.z) : (id < o.id); }
    };
    struct Block { std::vector<Item> items; long double sw = 0.0L; long double swz = 0.0L; };
    std::vector<Block> blks;
    std::vector<int64_t> max_z;
    std::vector<KeyTag> max_key;
    std::vector<long double> rbit_sw, rbit_swz;

    void rebuild_meta() {
        size_t K = blks.size();
        max_z.resize(K); max_key.resize(K);
        rbit_sw.assign(K + 1, 0.0L); rbit_swz.assign(K + 1, 0.0L);
        for (size_t b = 0; b < K; ++b) {
            const auto& back = blks[b].items.back();
            max_z[b] = back.z;
            max_key[b] = {back.z, back.id};
            rbit_sw[b + 1] = blks[b].sw;
            rbit_swz[b + 1] = blks[b].swz;
        }
        // O(K) linear downward propagation matching reverse-Fenwick update (i -= lsb(i))
        for (size_t i = K; i >= 1; --i) {
            size_t p = i - (i & (~i + 1));
            if (p >= 1) { rbit_sw[p] += rbit_sw[i]; rbit_swz[p] += rbit_swz[i]; }
        }
    }

    void rbit_add(size_t b, long double dw, long double dwz) {
        size_t i = b + 1;
        while (i > 0) { rbit_sw[i] += dw; rbit_swz[i] += dwz; i -= i & (~i + 1); }
    }

    std::pair<long double, long double> rbit_suffix(size_t b) const {
        long double sw = 0.0L, swz = 0.0L;
        size_t K = blks.size(), i = b + 1;
        while (i <= K) { sw += rbit_sw[i]; swz += rbit_swz[i]; i += i & (~i + 1); }
        return {sw, swz};
    }

    void bulk_load(std::vector<Item>& items) {
        std::sort(items.begin(), items.end());
        blks.clear();
        const size_t B = 128;
        for (size_t i = 0; i < items.size(); i += B) {
            size_t e = std::min(items.size(), i + B);
            Block blk;
            blk.items.assign(items.begin() + static_cast<std::ptrdiff_t>(i), items.begin() + static_cast<std::ptrdiff_t>(e));
            for (const auto& x : blk.items) {
                blk.sw += static_cast<long double>(x.w);
                blk.swz += static_cast<long double>(x.w) * static_cast<long double>(x.z);
            }
            blks.push_back(std::move(blk));
        }
        rebuild_meta();
    }

    void insert(int64_t z, uint32_t id, double w) {
        Item it{z, id, w};
        long double ldw = static_cast<long double>(w), ldwz = ldw * static_cast<long double>(z);
        if (blks.empty()) {
            Block nb; nb.items.push_back(it); nb.sw = ldw; nb.swz = ldwz;
            blks.push_back(std::move(nb)); rebuild_meta(); return;
        }
        KeyTag kt{z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b == blks.size()) b = blks.size() - 1;
        auto& blk = blks[b];
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), it);
        blk.items.insert(pos, it);
        blk.sw += ldw; blk.swz += ldwz;
        if (blk.items.size() > SPLIT_THRESH) {
            size_t half = blk.items.size() / 2;
            Block right;
            right.items.assign(blk.items.begin() + static_cast<std::ptrdiff_t>(half), blk.items.end());
            blk.items.resize(half);
            blk.sw = 0.0L; blk.swz = 0.0L;
            for (const auto& x : blk.items) {
                blk.sw += static_cast<long double>(x.w);
                blk.swz += static_cast<long double>(x.w) * static_cast<long double>(x.z);
            }
            for (const auto& x : right.items) {
                right.sw += static_cast<long double>(x.w);
                right.swz += static_cast<long double>(x.w) * static_cast<long double>(x.z);
            }
            blks.insert(blks.begin() + static_cast<std::ptrdiff_t>(b + 1), std::move(right));
            rebuild_meta();
        } else {
            max_z[b] = blk.items.back().z;
            max_key[b] = {blk.items.back().z, blk.items.back().id};
            rbit_add(b, ldw, ldwz);
        }
    }

    void erase(int64_t z, uint32_t id) {
        if (blks.empty()) return;
        KeyTag kt{z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b >= blks.size()) return;
        auto& blk = blks[b];
        Item probe{z, id, 0.0};
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), probe);
        if (pos == blk.items.end() || pos->z != z || pos->id != id) return;
        long double ldw = static_cast<long double>(pos->w), ldwz = ldw * static_cast<long double>(pos->z);
        blk.items.erase(pos);
        if (blk.items.empty()) {
            blks.erase(blks.begin() + static_cast<std::ptrdiff_t>(b));
            rebuild_meta();
            return;
        }
        blk.sw -= ldw; blk.swz -= ldwz;
        max_z[b] = blk.items.back().z;
        max_key[b] = {blk.items.back().z, blk.items.back().id};
        rbit_add(b, -ldw, -ldwz);
    }

    long double eval_ramp(int64_t t) const {
        if (blks.empty()) return 0.0L;
        size_t b = static_cast<size_t>(std::upper_bound(max_z.begin(), max_z.end(), t) - max_z.begin());
        if (b == blks.size()) return 0.0L;
        const auto& items = blks[b].items;
        Item probe{t, std::numeric_limits<uint32_t>::max(), 0.0};
        size_t idx = static_cast<size_t>(std::upper_bound(items.begin(), items.end(), probe) - items.begin());
        long double sw = 0.0L, swz = 0.0L;
        for (size_t i = idx; i < items.size(); ++i) {
            long double lw = static_cast<long double>(items[i].w);
            sw += lw; swz += lw * static_cast<long double>(items[i].z);
        }
        if (b + 1 < blks.size()) {
            auto suf = rbit_suffix(b + 1);
            sw += suf.first; swz += suf.second;
        }
        return swz - static_cast<long double>(t) * sw;
    }
};

struct DynamicFenwickRampEngine {
    struct Part {
        bool has_origin = false;
        int64_t t_origin = 0;
        std::unordered_map<uint32_t, RawInterval> live;
        BlockFenwick1D X, Y;
    };
    std::unordered_map<int64_t, Part> parts;

    void init(const std::vector<RawInterval>& S0) {
        parts.clear();
        std::unordered_map<int64_t, std::vector<RawInterval>> grp;
        for (const auto& iv : S0) if (iv.en > iv.st) grp[iv.key].push_back(iv);
        for (const auto& kv : grp) {
            auto& p = parts[kv.first];
            int64_t orig = kv.second[0].st;
            for (const auto& iv : kv.second) orig = std::min(orig, iv.st);
            p.t_origin = orig; p.has_origin = true;
            std::vector<BlockFenwick1D::Item> xi, yi;
            xi.reserve(kv.second.size()); yi.reserve(kv.second.size());
            p.live.reserve(kv.second.size());
            for (const auto& iv : kv.second) {
                p.live[iv.id] = iv;
                xi.push_back({iv.st - orig, iv.id, iv.w});
                yi.push_back({iv.en - orig, iv.id, iv.w});
            }
            p.X.bulk_load(xi); p.Y.bulk_load(yi);
        }
    }
    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key];
        if (!p.has_origin) { p.t_origin = iv.st; p.has_origin = true; }
        p.live[iv.id] = iv;
        p.X.insert(iv.st - p.t_origin, iv.id, iv.w);
        p.Y.insert(iv.en - p.t_origin, iv.id, iv.w);
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second;
        auto lit = p.live.find(id); if (lit == p.live.end()) return;
        p.X.erase(lit->second.st - p.t_origin, id);
        p.Y.erase(lit->second.en - p.t_origin, id);
        p.live.erase(lit);
    }
    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it = parts.find(key); if (it == parts.end() || it->second.live.empty()) return 0.0;
        const auto& p = it->second;
        int64_t A = rs - p.t_origin, Bp = re - p.t_origin;
        return static_cast<double>((p.Y.eval_ramp(A) - p.X.eval_ramp(A)) - (p.Y.eval_ramp(Bp) - p.X.eval_ramp(Bp)));
    }
};

struct BatchRebuildEngine {
    struct Part {
        std::vector<RawInterval> live;
        std::unordered_map<uint32_t, size_t> pos;
        bool dirty = true;
        int64_t t_origin = 0;
        std::vector<int64_t> xc, yc;
        std::vector<long double> swx, swzx, swy, swzy;
    };
    std::unordered_map<int64_t, Part> parts;
    void init(const std::vector<RawInterval>& S0) { parts.clear(); for (const auto& iv : S0) insert(iv); }
    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key]; p.pos[iv.id] = p.live.size(); p.live.push_back(iv); p.dirty = true;
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second; auto pit = p.pos.find(id); if (pit == p.pos.end()) return;
        size_t idx = pit->second, last = p.live.size() - 1;
        if (idx != last) { p.live[idx] = p.live[last]; p.pos[p.live[idx].id] = idx; }
        p.live.pop_back(); p.pos.erase(pit); p.dirty = true;
    }
    double query(int64_t key, int64_t rs, int64_t re) {
        if (re <= rs) return 0.0;
        auto it = parts.find(key); if (it == parts.end() || it->second.live.empty()) return 0.0;
        auto& p = it->second;
        if (p.dirty) {
            size_t m = p.live.size(); p.dirty = false;
            int64_t orig = p.live[0].st; for (size_t i = 1; i < m; ++i) orig = std::min(orig, p.live[i].st);
            p.t_origin = orig;
            struct Pt { int64_t z; double w; };
            std::vector<Pt> xp(m), yp(m);
            for (size_t i = 0; i < m; ++i) { xp[i] = {p.live[i].st - orig, p.live[i].w}; yp[i] = {p.live[i].en - orig, p.live[i].w}; }
            std::sort(xp.begin(), xp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
            std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
            p.xc.resize(m); p.yc.resize(m); p.swx.resize(m + 1); p.swzx.resize(m + 1); p.swy.resize(m + 1); p.swzy.resize(m + 1);
            p.swx[m] = 0.0L; p.swzx[m] = 0.0L; p.swy[m] = 0.0L; p.swzy[m] = 0.0L;
            for (size_t i = m; i-- > 0;) {
                p.xc[i] = xp[i].z; p.swx[i] = p.swx[i + 1] + static_cast<long double>(xp[i].w);
                p.swzx[i] = p.swzx[i + 1] + static_cast<long double>(xp[i].w) * static_cast<long double>(xp[i].z);
                p.yc[i] = yp[i].z; p.swy[i] = p.swy[i + 1] + static_cast<long double>(yp[i].w);
                p.swzy[i] = p.swzy[i + 1] + static_cast<long double>(yp[i].w) * static_cast<long double>(yp[i].z);
            }
        }
        int64_t A = rs - p.t_origin, Bp = re - p.t_origin;
        auto er = [](const std::vector<int64_t>& c, const std::vector<long double>& sw, const std::vector<long double>& swz, int64_t t) -> long double {
            size_t idx = static_cast<size_t>(std::upper_bound(c.begin(), c.end(), t) - c.begin());
            return swz[idx] - static_cast<long double>(t) * sw[idx];
        };
        return static_cast<double>((er(p.yc, p.swy, p.swzy, A) - er(p.xc, p.swx, p.swzx, A)) - (er(p.yc, p.swy, p.swzy, Bp) - er(p.xc, p.swx, p.swzx, Bp)));
    }
};

struct DynamicHintEngine {
    static constexpr int M = 10;
    struct Item { int64_t st; int64_t en; double w; uint32_t id; };
    struct Bucket { std::vector<Item> vec; long double sum_w = 0.0L; long double sum_wl = 0.0L; };
    struct SlotRef { uint8_t lv; uint8_t kind; uint16_t bid; uint32_t idx; };
    struct Part {
        int64_t dom_lo = 0, dom_hi = 1; uint64_t span = 1;
        std::vector<std::vector<Bucket>> o_in, o_out, r_in, r_out;
        std::unordered_map<uint32_t, std::vector<SlotRef>> id_slots;
    };
    std::unordered_map<int64_t, Part> parts;

    static inline uint32_t to_q(const Part& p, int64_t v) {
        if (v <= p.dom_lo) return 0U;
        if (v >= p.dom_hi) return (1U << M) - 1U;
        double frac = static_cast<double>(v - p.dom_lo) / static_cast<double>(p.span);
        return std::min<uint32_t>(static_cast<uint32_t>(frac * static_cast<double>((1U << M) - 1U)), (1U << M) - 1U);
    }

    void init_from_all(const std::vector<RawInterval>& S0, const std::vector<DynOp>& ops) {
        parts.clear();
        struct Bounds { int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min(); };
        std::unordered_map<int64_t, Bounds> dom;
        for (const auto& iv : S0) {
            if (iv.en <= iv.st) continue;
            auto& b = dom[iv.key]; b.lo = std::min(b.lo, iv.st); b.hi = std::max(b.hi, iv.en);
        }
        for (const auto& op : ops) {
            if (op.type == 0) {
                auto& b = dom[op.key]; b.lo = std::min(b.lo, op.st); b.hi = std::max(b.hi, op.en);
            }
        }
        for (const auto& kv : dom) {
            auto& p = parts[kv.first];
            p.dom_lo = kv.second.lo; p.dom_hi = std::max(kv.second.lo + 1, kv.second.hi);
            p.span = static_cast<uint64_t>(p.dom_hi - p.dom_lo);
            p.o_in.resize(M + 1); p.o_out.resize(M + 1); p.r_in.resize(M + 1); p.r_out.resize(M + 1);
            for (int lv = 0; lv <= M; ++lv) {
                size_t nb = 1ULL << lv;
                p.o_in[lv].resize(nb); p.o_out[lv].resize(nb); p.r_in[lv].resize(nb); p.r_out[lv].resize(nb);
            }
        }
        for (const auto& iv : S0) insert(iv);
    }

    void push_to_bucket(Part& p, uint32_t id, uint8_t lv, uint8_t kind, uint16_t bid, const Item& it) {
        Bucket& bk = (kind == 0) ? p.o_in[lv][bid]
                   : ((kind == 1) ? p.o_out[lv][bid]
                   : ((kind == 2) ? p.r_in[lv][bid] : p.r_out[lv][bid]));
        uint32_t idx = static_cast<uint32_t>(bk.vec.size());
        bk.vec.push_back(it);
        bk.sum_w += static_cast<long double>(it.w);
        bk.sum_wl += static_cast<long double>(it.w) * static_cast<long double>(it.en - it.st);
        p.id_slots[id].push_back({lv, kind, bid, idx});
    }

    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto it_p = parts.find(iv.key);
        if (it_p == parts.end()) return;
        auto& p = it_p->second;
        uint32_t l = to_q(p, iv.st), r = to_q(p, iv.en);
        if (l > r) std::swap(l, r);
        Item item{iv.st, iv.en, iv.w, iv.id};
        uint32_t b_l = l, b_r = r;
        int lv = M;
        while (lv >= 0 && b_l <= b_r) {
            uint32_t ql_anc = l >> (M - lv);
            uint32_t qr_anc = r >> (M - lv);
            if (b_l == b_r) {
                uint8_t k = ((b_l == ql_anc) ? 0 : 2) | ((b_l == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_l), item);
                break;
            }
            if (b_l & 1U) {
                uint8_t k = ((b_l == ql_anc) ? 0 : 2) | ((b_l == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_l), item);
                ++b_l;
            }
            if (!(b_r & 1U)) {
                uint8_t k = ((b_r == ql_anc) ? 0 : 2) | ((b_r == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_r), item);
                if (b_r == 0) break;
                --b_r;
            }
            b_l >>= 1U; b_r >>= 1U; --lv;
        }
    }

    void erase(int64_t key, uint32_t id) {
        auto it_p = parts.find(key); if (it_p == parts.end()) return;
        auto& p = it_p->second;
        auto sit = p.id_slots.find(id); if (sit == p.id_slots.end()) return;
        auto slots = std::move(sit->second);
        p.id_slots.erase(sit);
        for (const auto& sr : slots) {
            Bucket& bk = (sr.kind == 0) ? p.o_in[sr.lv][sr.bid]
                       : ((sr.kind == 1) ? p.o_out[sr.lv][sr.bid]
                       : ((sr.kind == 2) ? p.r_in[sr.lv][sr.bid] : p.r_out[sr.lv][sr.bid]));
            size_t idx = sr.idx;
            Item victim = bk.vec[idx];
            bk.sum_w -= static_cast<long double>(victim.w);
            bk.sum_wl -= static_cast<long double>(victim.w) * static_cast<long double>(victim.en - victim.st);
            size_t last = bk.vec.size() - 1;
            if (idx != last) {
                Item moved = bk.vec[last];
                bk.vec[idx] = moved;
                auto mit = p.id_slots.find(moved.id);
                if (mit != p.id_slots.end()) {
                    for (auto& msr : mit->second) {
                        if (msr.lv == sr.lv && msr.kind == sr.kind && msr.bid == sr.bid && msr.idx == last) {
                            msr.idx = static_cast<uint32_t>(idx);
                            break;
                        }
                    }
                }
            }
            bk.vec.pop_back();
        }
    }

    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it_p = parts.find(key); if (it_p == parts.end()) return 0.0;
        const auto& p = it_p->second;
        uint32_t ql = to_q(p, rs), qr = to_q(p, re);
        if (ql > qr) std::swap(ql, qr);
        long double acc = 0.0L;
        auto scan_bkt = [&](const Bucket& bk) {
            for (const auto& s : bk.vec) {
                int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
            }
        };
        for (int lv = 0; lv <= M; ++lv) {
            uint32_t sh = static_cast<uint32_t>(M - lv);
            uint32_t f = ql >> sh, l = qr >> sh;
            uint32_t nb = 1U << lv;
            for (uint32_t b = f; b <= std::min(l, nb - 1U); ++b) {
                if (b == f || b == l) {
                    scan_bkt(p.o_in[lv][b]);
                    scan_bkt(p.o_out[lv][b]);
                } else {
                    uint32_t qb_lo = b << sh, qb_hi = ((b + 1U) << sh) - 1U;
                    if (ql < qb_lo && qb_hi < qr) acc += p.o_in[lv][b].sum_wl;
                    else scan_bkt(p.o_in[lv][b]);
                    scan_bkt(p.o_out[lv][b]);
                }
            }
            if (f < nb) {
                scan_bkt(p.r_in[lv][f]);
                scan_bkt(p.r_out[lv][f]);
            }
        }
        return static_cast<double>(acc);
    }
};

struct DynamicLazyScanEngine {
    struct Part { std::vector<RawInterval> live; std::unordered_map<uint32_t, size_t> pos; };
    std::unordered_map<int64_t, Part> parts;
    void init(const std::vector<RawInterval>& S0) { parts.clear(); for (const auto& iv : S0) insert(iv); }
    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key]; p.pos[iv.id] = p.live.size(); p.live.push_back(iv);
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second; auto pit = p.pos.find(id); if (pit == p.pos.end()) return;
        size_t idx = pit->second, last = p.live.size() - 1;
        if (idx != last) { p.live[idx] = p.live[last]; p.pos[p.live[idx].id] = idx; }
        p.live.pop_back(); p.pos.erase(pit);
    }
    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it = parts.find(key); if (it == parts.end()) return 0.0;
        long double acc = 0.0L;
        for (const auto& s : it->second.live) {
            int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
            if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
        }
        return static_cast<double>(acc);
    }
};

static DynWorkload gen_dyn_wl(const std::string& name, size_t n0, size_t n_ops, int64_t parts,
                              double target_k, double write_frac, uint64_t seed) {
    DynWorkload wl; wl.name = name;
    const int64_t L = 10000;
    const double per_part = static_cast<double>(n0) / static_cast<double>(parts);
    const int64_t span = std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * per_part / std::max(1.0, target_k)));
    wl.init_S.resize(n0);
    std::vector<RawInterval> alive; alive.reserve(n0 + n_ops);
    for (size_t i = 0; i < n0; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        RawInterval iv{static_cast<uint32_t>(i), k, st, en, 1.0 + static_cast<double>(h1 & 63ULL)};
        wl.init_S[i] = iv; alive.push_back(iv);
    }
    uint32_t next_id = static_cast<uint32_t>(n0);
    wl.ops.reserve(n_ops);
    uint64_t rng = splitmix64(seed ^ 0xdeadbeefULL);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < write_frac) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0) && (alive.size() > n0 / 2);
            if (do_del) {
                size_t pick = static_cast<size_t>((rng >> 32) % alive.size());
                RawInterval vic = alive[pick]; alive[pick] = alive.back(); alive.pop_back();
                wl.ops.push_back({1, vic.id, vic.key, 0, 0, 0.0});
            } else {
                uint64_t h1 = splitmix64(rng ^ 0x123456789abcdef0ULL);
                uint64_t h2 = splitmix64(rng ^ 0xfedcba9876543210ULL);
                int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
                int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
                int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
                RawInterval iv{next_id++, k, st, en, 1.0 + static_cast<double>(h1 & 63ULL)};
                alive.push_back(iv);
                wl.ops.push_back({0, iv.id, iv.key, iv.st, iv.en, iv.w});
            }
        } else {
            uint64_t h1 = splitmix64(rng ^ 0x5555555555555555ULL);
            uint64_t h2 = splitmix64(rng ^ 0xaaaaaaaaaaaaaaaaULL);
            int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
            int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
            int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
            wl.ops.push_back({2, 0, k, st, en, 0.0});
        }
    }
    return wl;
}

template <typename Engine>
static std::tuple<double, double, uint64_t, double> run_dyn_engine(Engine& eng, const std::vector<DynOp>& ops,
                                                                     std::vector<double>* out_q = nullptr, double to_ms = 12000.0) {
    double t0 = now_ms();
    long double agg = 0.0L;
    uint64_t act = 0;
    bool to = false;
    if (out_q) out_q->clear();
    for (size_t i = 0; i < ops.size(); ++i) {
        if ((i & 511) == 0 && now_ms() - t0 > to_ms) { to = true; break; }
        const auto& op = ops[i];
        if (op.type == 0) eng.insert({op.id, op.key, op.st, op.en, op.w});
        else if (op.type == 1) eng.erase(op.key, op.id);
        else {
            double v = eng.query(op.key, op.st, op.en);
            if (out_q) out_q->push_back(v);
            if (std::abs(v) > 1e-12) act++;
            agg += static_cast<long double>(v);
        }
    }
    double dt = now_ms() - t0;
    double thr = (dt > 0.0 && !to) ? (static_cast<double>(ops.size()) / (dt / 1000.0)) : 0.0;
    return {to ? -dt : dt, static_cast<double>(agg), act, thr};
}

// ============================================================================
// Binary Loader & Runners
// ============================================================================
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

static Q3PrecDataset sample_q3_from_table(const std::string& name, const IntervalTable& tbl, size_t max_q) {
    Q3PrecDataset d;
    d.name = name; d.ns = tbl.ns;
    d.s_key = tbl.s_key; d.s_st = tbl.s_st; d.s_en = tbl.s_en; d.s_w = tbl.s_w;
    size_t stride = std::max<size_t>(1, tbl.nr / max_q);
    for (size_t i = 0; i < tbl.nr && d.r_key.size() < max_q; i += stride) {
        d.r_key.push_back(tbl.r_key[i]);
        d.r_st.push_back(tbl.r_st[i]);
        d.r_en.push_back(tbl.r_en[i]);
    }
    d.nr = d.r_key.size();
    return d;
}

static int run_self_test() {
    // 1. Structural Fubini Impossibility Counterexamples
    // 1a: S_a = {[0,10), w=1} vs S_b = {[0,5), w=1; [5,10), w=1}: IDENTICAL C(u) = 1 on [0,10), yet Q2(tau=6) is 4 vs 0, Q4(tau=6) is 1 vs 0!
    {
        auto eval_C_a = [&](int u) { return (u >= 0 && u < 10) ? 1.0 : 0.0; };
        auto eval_C_b = [&](int u) { return ((u >= 0 && u < 5) ? 1.0 : 0.0) + ((u >= 5 && u < 10) ? 1.0 : 0.0); };
        for (int u = -2; u < 12; ++u) {
            if (eval_C_a(u) != eval_C_b(u)) throw std::runtime_error("Counterexample 1a curve C(u) failed!");
        }
        IntervalTable tA{1, 1, {0}, {0}, {10}, {1.0}, {0}, {0}, {10}};
        IntervalTable tB{2, 1, {0, 0}, {0, 5}, {5, 10}, {1.0, 1.0}, {0}, {0}, {10}};
        ThreadPool p1(1);
        auto q2a = run_suitea_arm(p1, SuiteAArm::RAMP_KEY, tA, QueryKind::PRO_RATA_WEIGHTED, 6);
        auto q2b = run_suitea_arm(p1, SuiteAArm::RAMP_KEY, tB, QueryKind::PRO_RATA_WEIGHTED, 6);
        auto q4a = run_suitea_arm(p1, SuiteAArm::RAMP_KEY, tA, QueryKind::DURATION_COUNT, 6);
        auto q4b = run_suitea_arm(p1, SuiteAArm::RAMP_KEY, tB, QueryKind::DURATION_COUNT, 6);
        if (std::abs(q2a.total_agg - 4.0) > 1e-12 || std::abs(q2b.total_agg - 0.0) > 1e-12) throw std::runtime_error("1a Q2 check failed!");
        if (q4a.count_sum != 1 || q4b.count_sum != 0) throw std::runtime_error("1a Q4 check failed!");
    }
    // 1b: Even AFTER tau-erosion, interior interval S_c = {[1,5), tau=2 -> [1,3)} gives C(0)=C(8)=0 for r=[0,10), indistinguishable from empty S_d!
    // TimelineIntegral throws on Q4 while RampInterval gives Q4=1 on S_c and 0 on S_d.
    {
        IntervalTable tC{1, 1, {0}, {1}, {5}, {1.0}, {0}, {0}, {10}};
        ThreadPool p1(1);
        auto r4 = run_suitea_arm(p1, SuiteAArm::RAMP_KEY, tC, QueryKind::DURATION_COUNT, 2);
        auto rc4 = run_suitea_arm(p1, SuiteAArm::RAMP_COAL_KEY, tC, QueryKind::DURATION_COUNT, 2);
        if (r4.count_sum != 1 || rc4.count_sum != 1) throw std::runtime_error("1b Ramp Q4 check failed!");
        bool threw = false;
        try { (void)run_suitea_arm(p1, SuiteAArm::TL_COAL_KEY, tC, QueryKind::DURATION_COUNT, 2); }
        catch (const std::runtime_error&) { threw = true; }
        if (!threw) throw std::runtime_error("Expected TimelineIntegral Q4 structural guard to throw!");
    }

    // 2. Parity across all 8 Suite A arms (Key & Morsel, Q1-Q3 + Ramp/RampCoal on Q4), including duplicate-rich days
    {
        ThreadPool pool4(4);
        for (int trial = 0; trial < 20; ++trial) {
            size_t ns = (trial % 4 == 0) ? 90000 : 1200;
            size_t nr = (trial % 4 == 0) ? 35000 : 400;
            int parts = (trial % 4 == 0) ? 1 : (1 + trial % 5);
            int64_t step = (trial % 2 == 0) ? 86400LL : 1LL; // discrete duplicate timestamps vs continuous
            IntervalTable tbl; tbl.ns = ns; tbl.nr = nr;
            tbl.s_key.resize(ns); tbl.s_st.resize(ns); tbl.s_en.resize(ns); tbl.s_w.resize(ns);
            tbl.r_key.resize(nr); tbl.r_st.resize(nr); tbl.r_en.resize(nr);
            for (size_t i = 0; i < ns; ++i) {
                uint64_t h1 = splitmix64(100 + trial + i * 0x9e3779b97f4a7c15ULL);
                uint64_t h2 = splitmix64(200 + trial + i * 0xbf58476d1ce4e5b9ULL);
                tbl.s_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
                tbl.s_st[i] = 1700000000LL + static_cast<int64_t>((h2 % 200ULL) * static_cast<uint64_t>(step));
                tbl.s_en[i] = tbl.s_st[i] + static_cast<int64_t>((1ULL + ((h2 >> 32) % 30ULL)) * static_cast<uint64_t>(step));
                tbl.s_w[i] = (trial % 3 == 1 && (i & 1)) ? -static_cast<double>(1 + (h1 & 15)) : static_cast<double>(1 + (h1 & 15));
            }
            for (size_t i = 0; i < nr; ++i) {
                uint64_t h1 = splitmix64(300 + trial + i * 0x9e3779b97f4a7c15ULL);
                uint64_t h2 = splitmix64(400 + trial + i * 0xbf58476d1ce4e5b9ULL);
                tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
                tbl.r_st[i] = 1700000000LL + static_cast<int64_t>((h2 % 220ULL) * static_cast<uint64_t>(step)) - 10 * step;
                tbl.r_en[i] = tbl.r_st[i] + static_cast<int64_t>((1ULL + ((h2 >> 32) % 45ULL)) * static_cast<uint64_t>(step));
            }
            QueryKind kinds[3] = {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT};
            QueryKind k = kinds[trial % 3];
            int64_t tau = (trial % 2 == 0) ? (5 * step) : 0;
            auto ref = run_suitea_arm(pool4, SuiteAArm::RAMP_KEY, tbl, k, tau);
            assert_parity("RAMP_MORSEL", ref, run_suitea_arm(pool4, SuiteAArm::RAMP_MORSEL, tbl, k, tau));
            assert_parity("RAMP_COAL_KEY", ref, run_suitea_arm(pool4, SuiteAArm::RAMP_COAL_KEY, tbl, k, tau));
            assert_parity("RAMP_COAL_MORSEL", ref, run_suitea_arm(pool4, SuiteAArm::RAMP_COAL_MORSEL, tbl, k, tau));
            if (k != QueryKind::DURATION_COUNT) {
                assert_parity("TL_UNCOAL_KEY", ref, run_suitea_arm(pool4, SuiteAArm::TL_UNCOAL_KEY, tbl, k, tau));
                assert_parity("TL_UNCOAL_MORSEL", ref, run_suitea_arm(pool4, SuiteAArm::TL_UNCOAL_MORSEL, tbl, k, tau));
                assert_parity("TL_COAL_KEY", ref, run_suitea_arm(pool4, SuiteAArm::TL_COAL_KEY, tbl, k, tau));
                assert_parity("TL_COAL_MORSEL", ref, run_suitea_arm(pool4, SuiteAArm::TL_COAL_MORSEL, tbl, k, tau));
            }
        }
    }

    // 3. Q3 __float128 oracle & negative-control test
    {
        ThreadPool pool2(2);
        auto d = gen_q3_synth_prec("st_q3_ns", 1790000000000000000LL, 20000000LL, 50000LL, true, 1500, 400, 7);
        auto orc = compute_q3_float128_oracle(d, pool2);
        auto [ms1, sh128] = run_q3_ramp_prec<f128>(d, true, pool2);
        auto [ms2, un64] = run_q3_ramp_prec<double>(d, false, pool2);
        (void)ms1; (void)ms2;
        f128 max_r_128 = 0.0; double max_r_u64 = 0.0;
        for (size_t i = 0; i < orc.size(); ++i) {
            if (abs_f128(orc[i]) > static_cast<f128>(1e-12)) {
                max_r_128 = std::max(max_r_128, abs_f128(sh128[i] - orc[i]) / abs_f128(orc[i]));
                max_r_u64 = std::max(max_r_u64, std::abs(un64[i] - static_cast<double>(orc[i])) / std::abs(static_cast<double>(orc[i])));
            }
        }
        if (max_r_128 > static_cast<f128>(1e-18)) throw std::runtime_error("Shifted_Float128 Q3 exceeded 1e-18!");
        if (max_r_u64 < 1e-1) throw std::runtime_error("Negative control expected Unshifted_FP64 Q3 failure at ns scale!");
    }

    // 4. Dynamic O(K) reverse-Fenwick linear rebuild & parity vs LazyScan
    {
        for (size_t K = 1; K <= 400; K += (K < 32 ? 1 : 31)) {
            BlockFenwick1D bf;
            std::vector<long double> rsw(K + 1, 0.0L), rswz(K + 1, 0.0L);
            for (size_t b = 0; b < K; ++b) {
                BlockFenwick1D::Block blk;
                int64_t zz = static_cast<int64_t>(b * 13 + 7);
                double ww = static_cast<double>(b + 1);
                blk.items.push_back({zz, static_cast<uint32_t>(b), ww});
                blk.sw = static_cast<long double>(ww);
                blk.swz = blk.sw * static_cast<long double>(zz);
                bf.blks.push_back(std::move(blk));
                for (size_t i = b + 1; i > 0; i -= i & (~i + 1)) {
                    rsw[i] += bf.blks[b].sw; rswz[i] += bf.blks[b].swz;
                }
            }
            bf.rebuild_meta();
            for (size_t i = 1; i <= K; ++i) {
                if (bf.rbit_sw[i] != rsw[i] || bf.rbit_swz[i] != rswz[i]) throw std::runtime_error("O(K) linear rebuild mismatch!");
            }
        }
        auto wl = gen_dyn_wl("st_dyn", 2500, 3000, 4, 24.0, 0.4, 555);
        DynamicFenwickRampEngine e1; e1.init(wl.init_S);
        DynamicLazyScanEngine e2; e2.init(wl.init_S);
        DynamicHintEngine e3; e3.init_from_all(wl.init_S, wl.ops);
        std::vector<double> q1, q2, q3;
        run_dyn_engine(e1, wl.ops, &q1); run_dyn_engine(e2, wl.ops, &q2); run_dyn_engine(e3, wl.ops, &q3);
        for (size_t i = 0; i < q2.size(); ++i) {
            double r1 = std::abs(q1[i] - q2[i]) / (1.0 + std::abs(q2[i]));
            double r3 = std::abs(q3[i] - q2[i]) / (1.0 + std::abs(q2[i]));
            if (r1 > 1e-8 || r3 > 1e-8) throw std::runtime_error("Dynamic multi-engine parity mismatch!");
        }
    }

    std::cout << "[SELF-TEST] PASS: Fubini Q2/Q4 counterexamples + 20x8 Timeline/Ramp trials + Q3 Float128 oracle & neg ctrl + O(K) linear Fenwick.\n";
    return 0;
}

static double median3(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "Missing mode\n"; return 2; }
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    if (mode == "timeline") {
        // Usage: timeline <threads> <bin_path> <ds_name> <tau_ex> <tau_cn> <is_global_p1:0|1>
        if (argc < 8) return 2;
        int th = std::stoi(argv[2]);
        auto tbl = load_binary(argv[3]);
        std::string ds = argv[4];
        int64_t tau_ex = std::stoll(argv[5]);
        int64_t tau_cn = std::stoll(argv[6]);
        bool is_p1 = (std::stoi(argv[7]) != 0);
        ThreadPool pool(th);

        std::vector<SuiteAArm> q13_arms = is_p1
            ? std::vector<SuiteAArm>{SuiteAArm::RAMP_MORSEL, SuiteAArm::RAMP_COAL_MORSEL, SuiteAArm::TL_UNCOAL_MORSEL, SuiteAArm::TL_COAL_MORSEL}
            : std::vector<SuiteAArm>{SuiteAArm::RAMP_KEY, SuiteAArm::RAMP_COAL_KEY, SuiteAArm::TL_UNCOAL_KEY, SuiteAArm::TL_COAL_KEY};
        std::vector<SuiteAArm> q4_arms = is_p1
            ? std::vector<SuiteAArm>{SuiteAArm::RAMP_MORSEL, SuiteAArm::RAMP_COAL_MORSEL}
            : std::vector<SuiteAArm>{SuiteAArm::RAMP_KEY, SuiteAArm::RAMP_COAL_KEY};

        struct QSpec { std::string name; QueryKind kind; int64_t tau; const std::vector<SuiteAArm>* arms; };
        std::vector<QSpec> specs = {
            {"Q1_PRORATA", QueryKind::PRO_RATA_WEIGHTED, 0, &q13_arms},
            {"Q2_EXCESS_TAU", QueryKind::PRO_RATA_WEIGHTED, tau_ex, &q13_arms},
            {"Q3_REL_UNCERTAIN", QueryKind::REL_UNCERTAIN_RD, 0, &q13_arms},
            {"Q4_DUR_COUNT", QueryKind::DURATION_COUNT, tau_cn, &q4_arms},
        };
        for (const auto& sp : specs) {
            const auto& arms = *sp.arms;
            const size_t K = arms.size();
            std::vector<RampOutcome> refs(K);
            for (size_t i = 0; i < K; ++i) {
                refs[i] = run_suitea_arm(pool, arms[i], tbl, sp.kind, sp.tau);
                if (i > 0) assert_parity(ds + "_" + sp.name + "_" + suitea_arm_str(arms[i]), refs[0], refs[i]);
            }
            std::vector<std::vector<double>> ms(K), p1(K), p2(K), p3(K);
            for (int rep = 0; rep < 3; ++rep) {
                for (size_t off = 0; off < K; ++off) {
                    size_t ai = (off + static_cast<size_t>(rep)) % K;
                    auto o = run_suitea_arm(pool, arms[ai], tbl, sp.kind, sp.tau);
                    assert_parity(ds + "_" + sp.name + "_" + suitea_arm_str(arms[ai]) + "_r" + std::to_string(rep), refs[0], o);
                    ms[ai].push_back(o.elapsed_ms); p1[ai].push_back(o.p1_part_ms);
                    p2[ai].push_back(o.p2_build_ms); p3[ai].push_back(o.p3_probe_ms);
                }
            }
            for (size_t ai = 0; ai < K; ++ai) {
                std::cout << std::fixed << std::setprecision(3)
                          << "{\"suite\":\"A_Timeline_Duality\",\"dataset\":\"" << ds << "\""
                          << ",\"workload\":\"" << sp.name << "\",\"threads\":" << th
                          << ",\"arm\":\"" << suitea_arm_str(arms[ai]) << "\""
                          << ",\"ms\":" << median3(ms[ai])
                          << ",\"p1_ms\":" << median3(p1[ai])
                          << ",\"p2_ms\":" << median3(p2[ai])
                          << ",\"p3_ms\":" << median3(p3[ai])
                          << ",\"idx_mb\":" << std::setprecision(2) << (static_cast<double>(refs[ai].index_bytes) / (1024.0 * 1024.0))
                          << ",\"uniq_bp\":" << refs[ai].unique_breakpoints
                          << ",\"active_q\":" << refs[ai].active_queries
                          << ",\"count_sum\":" << refs[ai].count_sum
                          << ",\"total_agg\":" << std::setprecision(4) << refs[ai].total_agg
                          << ",\"rss_mb\":" << std::setprecision(1) << peak_rss_mb()
                          << "}\n";
            }
        }
        return 0;
    }

    if (mode == "q3prec_real") {
        // Usage: q3prec_real <threads> <bin_path> <ds_name> <max_q>
        if (argc < 6) return 2;
        int th = std::stoi(argv[2]);
        auto tbl = load_binary(argv[3]);
        std::string ds = argv[4];
        size_t max_q = static_cast<size_t>(std::stoull(argv[5]));
        ThreadPool pool(th);
        auto d = sample_q3_from_table(ds, tbl, max_q);
        auto oracle = compute_q3_float128_oracle(d, pool);
        { auto [ms, got] = run_q3_ramp_prec<double>(d, false, pool); emit_q3_prec_row("Real", ds, "Unshifted_FP64", oracle, got, ms); }
        { auto [ms, got] = run_q3_ramp_prec<long double>(d, false, pool); emit_q3_prec_row("Real", ds, "Unshifted_FP80", oracle, got, ms); }
        { auto [ms, got] = run_q3_ramp_prec<double>(d, true, pool); emit_q3_prec_row("Real", ds, "Shifted_FP64", oracle, got, ms); }
        { auto [ms, got] = run_q3_ramp_prec<long double>(d, true, pool); emit_q3_prec_row("Real", ds, "Shifted_FP80", oracle, got, ms); }
        { auto [ms, got] = run_q3_ramp_prec<f128>(d, true, pool); emit_q3_prec_row("Real", ds, "Shifted_Float128", oracle, got, ms); }
        return 0;
    }

    if (mode == "q3prec_synth") {
        // Usage: q3prec_synth <threads>
        int th = (argc >= 3) ? std::stoi(argv[2]) : 16;
        ThreadPool pool(th);
        struct Reg { std::string name; int64_t base_ts; int64_t span; int64_t max_len; bool cancel; uint32_t bursts; };
        std::vector<Reg> regs = {
            {"Q3_Millis_1e12_Pos",      1790000000000LL,       200000LL,            20000LL,  false, 0},
            {"Q3_Nanos_1e18_Pos",       1790000000000000000LL, 20000000LL,          200000LL, false, 0},
            {"Q3_Span_20Min_Nanos_Pos", 1790000000000000000LL, 1200000000000LL,     20000LL,  false, 16},
            {"Q3_Span_1Hour_Nanos_Can", 1790000000000000000LL, 3600000000000LL,     5000LL,   true,  16},
            {"Q3_Span_1Year_Nanos_Pos", 1790000000000000000LL, 31536000000000000LL, 500000LL, false, 16},
            {"Q3_Span_1Year_Nanos_Can", 1790000000000000000LL, 31536000000000000LL, 500000LL, true,  16},
        };
        for (size_t i = 0; i < regs.size(); ++i) {
            const auto& r = regs[i];
            auto d = gen_q3_synth_prec(r.name, r.base_ts, r.span, r.max_len, r.cancel, 200000, 10000, 9001 + i, r.bursts);
            auto oracle = compute_q3_float128_oracle(d, pool);
            { auto [ms, got] = run_q3_ramp_prec<double>(d, false, pool); emit_q3_prec_row("Synth", r.name, "Unshifted_FP64", oracle, got, ms); }
            { auto [ms, got] = run_q3_ramp_prec<long double>(d, false, pool); emit_q3_prec_row("Synth", r.name, "Unshifted_FP80", oracle, got, ms); }
            { auto [ms, got] = run_q3_ramp_prec<double>(d, true, pool); emit_q3_prec_row("Synth", r.name, "Shifted_FP64", oracle, got, ms); }
            { auto [ms, got] = run_q3_ramp_prec<long double>(d, true, pool); emit_q3_prec_row("Synth", r.name, "Shifted_FP80", oracle, got, ms); }
            { auto [ms, got] = run_q3_ramp_prec<f128>(d, true, pool); emit_q3_prec_row("Synth", r.name, "Shifted_Float128", oracle, got, ms); }
        }
        return 0;
    }

    if (mode == "dynscale") {
        // Usage: dynscale
        struct Conf { std::string ds; int64_t parts; double k; };
        std::vector<Conf> confs = {
            {"Balanced_Dense64", 64, 128.0},
            {"SinglePart_P1",    1,  512.0},
        };
        std::vector<size_t> sizes = {200000, 500000, 1000000, 2000000};
        std::vector<double> wfs = {0.10, 0.50};

        for (const auto& cf : confs) {
            for (size_t n0 : sizes) {
                for (double wf : wfs) {
                    auto wl = gen_dyn_wl(cf.ds, n0, 20000, cf.parts, cf.k, wf, 3027 + n0);
                    // Short 400-op parity check against exact scalar LazyScan across all engines
                    {
                        std::vector<DynOp> short_ops(wl.ops.begin(), wl.ops.begin() + 400);
                        DynamicFenwickRampEngine e1; e1.init(wl.init_S);
                        BatchRebuildEngine e2; e2.init(wl.init_S);
                        DynamicHintEngine e3; e3.init_from_all(wl.init_S, short_ops);
                        DynamicLazyScanEngine e4; e4.init(wl.init_S);
                        std::vector<double> q1, q2, q3, q4;
                        run_dyn_engine(e1, short_ops, &q1, 60000.0);
                        run_dyn_engine(e2, short_ops, &q2, 60000.0);
                        run_dyn_engine(e3, short_ops, &q3, 60000.0);
                        run_dyn_engine(e4, short_ops, &q4, 60000.0);
                        for (size_t qi = 0; qi < q4.size(); ++qi) {
                            double r1 = std::abs(q1[qi] - q4[qi]) / (1.0 + std::abs(q4[qi]));
                            double r2 = std::abs(q2[qi] - q4[qi]) / (1.0 + std::abs(q4[qi]));
                            double r3 = std::abs(q3[qi] - q4[qi]) / (1.0 + std::abs(q4[qi]));
                            if (r1 > 1e-8 || r2 > 1e-8 || r3 > 1e-8) throw std::runtime_error("DynScale prefix parity fail!");
                        }
                    }

                    auto bench_dyn_arm = [&](const std::string& arm, int which) {
                        std::vector<double> ms_v, thr_v;
                        double last_agg = 0.0; uint64_t last_act = 0; bool any_to = false;
                        for (int rep = 0; rep < 3; ++rep) {
                            double dt = 0.0, agg = 0.0, thr = 0.0; uint64_t act = 0;
                            if (which == 0) {
                                BatchRebuildEngine e; e.init(wl.init_S);
                                std::tie(dt, agg, act, thr) = run_dyn_engine(e, wl.ops, nullptr, 12000.0);
                            } else if (which == 1) {
                                DynamicFenwickRampEngine e; e.init(wl.init_S);
                                std::tie(dt, agg, act, thr) = run_dyn_engine(e, wl.ops, nullptr, 12000.0);
                            } else if (which == 2) {
                                DynamicHintEngine e; e.init_from_all(wl.init_S, wl.ops);
                                std::tie(dt, agg, act, thr) = run_dyn_engine(e, wl.ops, nullptr, 12000.0);
                            } else {
                                DynamicLazyScanEngine e; e.init(wl.init_S);
                                std::tie(dt, agg, act, thr) = run_dyn_engine(e, wl.ops, nullptr, 12000.0);
                            }
                            if (dt < 0.0) { any_to = true; ms_v.push_back(-dt); thr_v.push_back(0.0); break; }
                            ms_v.push_back(dt); thr_v.push_back(thr); last_agg = agg; last_act = act;
                        }
                        std::cout << std::fixed << std::setprecision(2)
                                  << "{\"suite\":\"C_Dyn_Scale\",\"dataset\":\"" << cf.ds << "\""
                                  << ",\"n0\":" << n0 << ",\"parts\":" << cf.parts
                                  << ",\"write_frac\":" << wf << ",\"arm\":\"" << arm << "\""
                                  << ",\"timeout\":" << (any_to ? 1 : 0)
                                  << ",\"ms\":" << median3(ms_v)
                                  << ",\"ops_per_sec\":" << std::setprecision(1) << median3(thr_v)
                                  << ",\"active_q\":" << last_act
                                  << ",\"total_agg\":" << std::setprecision(2) << last_agg
                                  << "}\n";
                    };
                    bench_dyn_arm("Static_Ramp_BatchRebuild", 0);
                    bench_dyn_arm("Dynamic_BlockFenwick_Ramp", 1);
                    bench_dyn_arm("Dynamic_HINT_Incremental", 2);
                    bench_dyn_arm("Dynamic_LazyScan", 3);
                }
            }
        }
        return 0;
    }

    return 2;
}
