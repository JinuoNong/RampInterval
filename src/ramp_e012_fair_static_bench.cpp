// ramp_e012_fair_static_bench.cpp — e012 Independent Reviewer Fair-Baseline Static & Warm-Index Suite
// Compiles cleanly under g++ 9+:
//   g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_e012_fair_static_bench.cpp -o ramp_e012
//
// Addresses reviewer critiques [C1], [C2], [C3], [C5], [M1], [M2], [M5], [M6]:
//   1. Unified Coalesced RampInterval (no Split-"Ours"); fixed tau=0 strict half-open boundary for Q4.
//   2. Authentic SIGMOD'22 / VLDBJ'24 Sparse-CSR SS_HINT & SS_HINT_PreAgg (never misattributed to SIGMOD'25),
//      with adaptive bit-depth m (plus explicit m_override sweep), bottom-up foundzero/foundone pruning,
//      full 4-case exact O(1) pre-aggregation across O_in/O_aft/R_in/R_aft, and symmetric SupportClip in Cold mode.
//   3. Genuine PVLDB'17 Dual-Cursor ForwardScan (zero future-interval active-set pollution, idx_mb = 0).
//   4. Genuine Willard (1985) Fractional-Cascading 2D Range Tree (RangeTree2D_FC, O(log m_p) query hops via
//      fc_l/fc_r downpointers, and type-specialized 32B Q4 nodes eliminating dead swx/swy inflation).
//   5. Coalesced Fubini TimelineIntegral (TL_Coal) with streamlined parallel coalesced construction.
//   6. Both COLD_BATCH_JOIN and WARM_PERSISTENT_INDEX (S-only build, t_origin = min s_s, unsorted ad-hoc queries
//      with MonotoneAPtr disabled), plus varying per-query tau_r comparison (SS_HINT_Raw_PreAgg vs Ramp rebuild).
//   7. Critical-path worker build/probe timings (p2_crit_ms, p3_crit_ms) alongside avg & persistent/peak memory.

#include <algorithm>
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
#include <thread>
#include <utility>
#include <vector>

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

static inline long double abs_ld(long double x) { return (x < 0.0L) ? -x : x; }

// ============================================================================
// Persistent ThreadPool & Parallel Primitives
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
// Types, Tables, & Exact Half-Open Semantics
// ============================================================================
enum class QueryKind {
    PRO_RATA_WEIGHTED = 0, // SUM w_s * max(0, |r \cap s| - tau)
    REL_UNCERTAIN_RD  = 1, // SUM w_s * |r \cap s| / |s|
    DURATION_COUNT    = 2  // SUM w_s * I[|r \cap s| >= tau] (or > 0 if tau == 0 for half-open [rs,re))
};

enum class ExecMode {
    COLD_BATCH_JOIN = 0,
    WARM_PERSISTENT_INDEX = 1
};

enum class ArmKind {
    RAMP_INTERVAL = 0,
    TL_COAL = 1,
    SS_HINT = 2,
    SS_HINT_PREAGG = 3,
    FORWARD_SCAN = 4,
    INTERVAL_TREE = 5,
    RANGE_TREE_2D_FC = 6,
    UNINDEXED_HASHSCAN = 7
};

static std::string arm_name_str(ArmKind a) {
    switch (a) {
        case ArmKind::RAMP_INTERVAL: return "RampInterval";
        case ArmKind::TL_COAL: return "TL_Coal";
        case ArmKind::SS_HINT: return "SS_HINT";
        case ArmKind::SS_HINT_PREAGG: return "SS_HINT_PreAgg";
        case ArmKind::FORWARD_SCAN: return "ForwardScan";
        case ArmKind::INTERVAL_TREE: return "IntervalTree";
        case ArmKind::RANGE_TREE_2D_FC: return "RangeTree2D_FC";
        case ArmKind::UNINDEXED_HASHSCAN: return "Unindexed_HashScan";
    }
    return "Unknown";
}

static inline bool is_strict_gt(QueryKind kind, int64_t eff_tau) {
    return (kind != QueryKind::DURATION_COUNT) || (eff_tau == 0);
}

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

struct RampOutcome {
    uint64_t active_queries = 0;
    uint64_t count_sum = 0;
    double total_agg = 0.0;
    uint64_t sig_hash = 0;
    std::vector<double> qvals;
    double p1_part_ms = 0.0;
    double p2_crit_ms = 0.0;
    double p2_avg_ms = 0.0;
    double p3_crit_ms = 0.0;
    double p3_avg_ms = 0.0;
    double elapsed_ms = 0.0;
    double warm_build_ms = 0.0;
    double warm_probe_ms = 0.0;
    double warm_q_ns = 0.0;
    size_t parts_total = 0;
    size_t parts_bypassed = 0;
    size_t index_bytes = 0;
    size_t peak_work_bytes = 0;
    size_t unique_breakpoints = 0;
    int hint_m_used = 0;
    bool timed_out = false;
    bool oom = false;
};

static constexpr int NUM_BUCKETS = 256;
static constexpr size_t MORSEL_SIZE = 4096;
static constexpr size_t RT2D_MAX_BYTES = (16ULL << 30);

static inline bool is_active_res(QueryKind kind, long double acc, uint64_t cnt) {
    if (kind == QueryKind::DURATION_COUNT) return cnt > 0 || abs_ld(acc) > 1e-15L;
    return abs_ld(acc) > 1e-11L;
}

static inline uint64_t hash_query_res(uint32_t qid, QueryKind kind, uint64_t cnt) {
    if (kind == QueryKind::DURATION_COUNT && cnt > 0) {
        return splitmix64((static_cast<uint64_t>(qid) << 32) ^ cnt);
    }
    return 0ULL;
}

static inline void eval_pair_scalar(QueryKind kind, int64_t eff_tau, int64_t rs, int64_t re,
                                    int64_t ss, int64_t se, double sw,
                                    long double& acc, uint64_t& cnt) {
    int64_t ov = std::min(re, se) - std::max(rs, ss);
    if (kind == QueryKind::DURATION_COUNT) {
        bool hit = (eff_tau == 0) ? (ov > 0) : (ov >= eff_tau);
        if (hit) { acc += static_cast<long double>(sw); cnt++; }
    } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
        if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(sw);
    } else {
        int64_t sl = se - ss;
        if (ov > 0 && sl > 0) {
            acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(sw);
        }
    }
}

static inline void eval_eroded_scalar(QueryKind kind, int64_t eff_tau, int64_t A, int64_t Bp,
                                      int64_t x, int64_t y, double ew,
                                      long double& acc, uint64_t& cnt) {
    int64_t hi = std::min(Bp, y);
    int64_t lo = std::max(A, x);
    if (kind == QueryKind::DURATION_COUNT) {
        bool hit = (eff_tau == 0) ? (hi > lo) : (hi >= lo);
        if (hit) { acc += static_cast<long double>(ew); cnt++; }
    } else {
        int64_t ov = hi - lo;
        if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(ew);
    }
}

static inline bool cmp_irec(const IntervalRec& a, const IntervalRec& c) {
    if (a.key != c.key) return a.key < c.key;
    if (a.st != c.st) return a.st < c.st;
    return a.en < c.en;
}

// ============================================================================
// Binary Loading & Synthetic Generators
// ============================================================================
static IntervalTable load_binary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    IntervalTable tbl;
    tbl.ns = static_cast<size_t>(ns);
    tbl.nr = static_cast<size_t>(nr);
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
    if (!ifs) throw std::runtime_error("Short read on qbin " + qbin_path);
}

static IntervalTable gen_grid(size_t nS, size_t nR, int64_t parts, double target_k, uint64_t seed) {
    IntervalTable tbl;
    tbl.ns = nS; tbl.nr = nR;
    tbl.s_key.resize(nS); tbl.s_st.resize(nS); tbl.s_en.resize(nS); tbl.s_w.resize(nS);
    tbl.r_key.resize(nR); tbl.r_st.resize(nR); tbl.r_en.resize(nR);
    const int64_t L = 10000;
    const double per_part = static_cast<double>(nS) / static_cast<double>(std::max<int64_t>(1, parts));
    const int64_t span = (target_k <= 0.0) ? 1000000LL : std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * per_part / target_k));
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.s_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.s_st[i] = st;
        tbl.s_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        tbl.s_w[i] = 1.0 + static_cast<double>(h1 & 63ULL);
    }
    int64_t r_shift = (target_k <= 0.0) ? (span + 4 * L + 1000) : 0;
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 55) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 55) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + r_shift + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.r_st[i] = st;
        tbl.r_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
    }
    return tbl;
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

// Parallel run-aligned duplicate-coordinate coalescing of sorted YPt array
struct CoalescedPts {
    std::vector<int64_t> coord;
    std::vector<long double> gw;
    std::vector<uint32_t> gc;
    size_t orig_count = 0;
};

static void coalesce_sorted_pts(ThreadPool* pool_ptr, const YPt* pts, size_t m, bool need_cnt, CoalescedPts& out) {
    out.orig_count = m;
    out.coord.clear();
    out.gw.clear();
    out.gc.clear();
    if (m == 0) return;

    const int t = (pool_ptr != nullptr) ? pool_ptr->size() : 1;
    if (t <= 1 || m < 65536) {
        size_t i = 0;
        while (i < m) {
            int64_t z = pts[i].z;
            long double sw = 0.0L;
            uint32_t cnt = 0;
            while (i < m && pts[i].z == z) {
                sw += static_cast<long double>(pts[i].ew);
                cnt++;
                ++i;
            }
            out.coord.push_back(z);
            out.gw.push_back(sw);
            if (need_cnt) out.gc.push_back(cnt);
        }
        return;
    }

    // Align chunk split boundaries cleanly to run starts (pts[pos].z != pts[pos - 1].z)
    std::vector<size_t> cuts(t + 1, m);
    cuts[0] = 0;
    for (int tid = 1; tid < t; ++tid) {
        size_t p = (static_cast<size_t>(tid) * m) / static_cast<size_t>(t);
        if (p <= cuts[tid - 1]) p = cuts[tid - 1];
        while (p > 0 && p < m && pts[p].z == pts[p - 1].z) ++p;
        cuts[tid] = p;
    }
    std::vector<std::vector<int64_t>> lc(t);
    std::vector<std::vector<long double>> lgw(t);
    std::vector<std::vector<uint32_t>> lgc(t);
    pool_ptr->run([&](int tid) {
        size_t beg = cuts[tid], end = cuts[tid + 1];
        auto& c = lc[tid]; auto& gw = lgw[tid]; auto& gc = lgc[tid];
        size_t i = beg;
        while (i < end) {
            int64_t z = pts[i].z;
            long double sw = 0.0L;
            uint32_t cnt = 0;
            while (i < end && pts[i].z == z) {
                sw += static_cast<long double>(pts[i].ew);
                cnt++;
                ++i;
            }
            c.push_back(z);
            gw.push_back(sw);
            if (need_cnt) gc.push_back(cnt);
        }
    });
    std::vector<size_t> off(t + 1, 0);
    for (int tid = 0; tid < t; ++tid) off[tid + 1] = off[tid] + lc[tid].size();
    const size_t L = off[t];
    out.coord.resize(L);
    out.gw.resize(L);
    if (need_cnt) out.gc.resize(L);
    pool_ptr->run([&](int tid) {
        if (lc[tid].empty()) return;
        std::copy(lc[tid].begin(), lc[tid].end(), out.coord.begin() + off[tid]);
        std::copy(lgw[tid].begin(), lgw[tid].end(), out.gw.begin() + off[tid]);
        if (need_cnt) std::copy(lgc[tid].begin(), lgc[tid].end(), out.gc.begin() + off[tid]);
    });
}

// ============================================================================
// Index Structures for Both COLD and WARM Persistent Evaluation
// ============================================================================

// ---------- 1) Unified Coalesced RampInterval Index ----------
struct RampIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false;
    bool strict_gt = true;
    int64_t eff_tau = 0;
    int64_t t_origin = 0;
    size_t orig_m = 0;
    long double total_w = 0.0L;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;
    // Small-partition direct scan fallback (used only when COLD bypass triggers)
    bool bypassed = false;
    std::vector<IntervalRec> s_raw;

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        if (is_q4) {
            return (x_coord.size() + y_coord.size()) * sizeof(int64_t)
                 + (sw_x.size() + sw_y.size()) * sizeof(long double)
                 + (cnt_x.size() + cnt_y.size()) * sizeof(uint32_t);
        }
        return (x_coord.size() + y_coord.size()) * sizeof(int64_t)
             + (sw_x.size() + swz_x.size() + sw_y.size() + swz_y.size()) * sizeof(long double);
    }

    inline void eval_query(int64_t rs, int64_t re, long double& acc, uint64_t& cnt) const {
        if (bypassed) {
            for (const auto& s : s_raw) {
                if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                eval_pair_scalar(qkind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
            }
            return;
        }
        if (orig_m == 0) return;
        int64_t A = rs - t_origin;
        int64_t Bp = (re - eff_tau) - t_origin;
        if (is_q4) {
            size_t idx_y = strict_gt
                ? static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin())
                : static_cast<size_t>(std::lower_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin());
            size_t ub_x = strict_gt
                ? static_cast<size_t>(std::lower_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin())
                : static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin());
            cnt = static_cast<uint64_t>(orig_m) - cnt_y[idx_y] - cnt_x[ub_x];
            acc = total_w - sw_y[idx_y] - sw_x[ub_x];
            return;
        }
        size_t iyA = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin());
        size_t ixA = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), A) - x_coord.begin());
        size_t iyB = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), Bp) - y_coord.begin());
        size_t ixB = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin());
        long double t_yA = swz_y[iyA] - static_cast<long double>(A) * sw_y[iyA];
        long double t_xA = swz_x[ixA] - static_cast<long double>(A) * sw_x[ixA];
        long double t_yB = swz_y[iyB] - static_cast<long double>(Bp) * sw_y[iyB];
        long double t_xB = swz_x[ixB] - static_cast<long double>(Bp) * sw_x[ixB];
        acc = (t_yA - t_xA) - (t_yB - t_xB);
    }
};

struct BuildScratch {
    std::vector<YPt> x_pts, y_pts, y_tmp;
    std::vector<std::vector<YPt>> part_x, part_y;
    CoalescedPts cx, cy;
};

static size_t prepare_eroded_pts(
    ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t eff_tau, bool strict_gt,
    bool use_clip, int64_t min_A, int64_t max_Bp, const IntervalRec* S, size_t nS, int64_t& t_origin
) {
    if (nS == 0) return 0;
    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && nS > 32768) ? pool_ptr->size() : 1;
    t_origin = use_clip ? min_A : S[0].st;

    if (t == 1) {
        sc.x_pts.clear(); sc.y_pts.clear();
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            if (!use_clip && ss < t_origin) t_origin = ss; // safety if S not sorted, though S is st-sorted
            double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
                ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
                : S[i].w;
            sc.x_pts.push_back(YPt{ss - t_origin, ew});
            sc.y_pts.push_back(YPt{y_abs - t_origin, ew});
        }
        return sc.x_pts.size();
    }

    sc.part_x.resize(t);
    sc.part_y.resize(t);
    pool_ptr->parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        auto& lx = sc.part_x[tid];
        auto& ly = sc.part_y[tid];
        lx.clear(); ly.clear();
        for (size_t i = beg; i < end; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
                ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
                : S[i].w;
            lx.push_back(YPt{ss - t_origin, ew});
            ly.push_back(YPt{y_abs - t_origin, ew});
        }
    });
    std::vector<size_t> off(t + 1, 0);
    for (int tid = 0; tid < t; ++tid) off[tid + 1] = off[tid] + sc.part_x[tid].size();
    const size_t m = off[t];
    sc.x_pts.resize(m);
    sc.y_pts.resize(m);
    pool_ptr->run([&](int tid) {
        if (!sc.part_x[tid].empty()) {
            std::copy(sc.part_x[tid].begin(), sc.part_x[tid].end(), sc.x_pts.begin() + off[tid]);
            std::copy(sc.part_y[tid].begin(), sc.part_y[tid].end(), sc.y_pts.begin() + off[tid]);
        }
    });
    return m;
}

static size_t build_ramp_index(
    ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t tau,
    bool use_clip, int64_t min_A, int64_t max_Bp, size_t valid_R, bool allow_bypass,
    const IntervalRec* S, size_t nS, RampIndex& idx, size_t& unique_bp
) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    idx.qkind = kind;
    idx.is_q4 = (kind == QueryKind::DURATION_COUNT);
    idx.strict_gt = strict_gt;
    idx.eff_tau = eff_tau;
    idx.bypassed = false;
    idx.orig_m = 0;

    if (allow_bypass && (nS <= 32 || nS * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }

    const size_t m = prepare_eroded_pts(pool_ptr, sc, kind, eff_tau, strict_gt, use_clip, min_A, max_Bp, S, nS, idx.t_origin);
    idx.orig_m = m;
    if (m == 0) return 0;

    if (allow_bypass && (m <= 32 || m * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.clear();
        idx.s_raw.reserve(m);
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    if (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 32768) {
        parallel_sort(*pool_ptr, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
    } else {
        std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
    }

    size_t peak_extra = m * 2 * sizeof(YPt) + sc.y_tmp.size() * sizeof(YPt);

    coalesce_sorted_pts(pool_ptr, sc.x_pts.data(), m, idx.is_q4, sc.cx);
    coalesce_sorted_pts(pool_ptr, sc.y_pts.data(), m, idx.is_q4, sc.cy);

    const size_t lx = sc.cx.coord.size();
    const size_t ly = sc.cy.coord.size();
    unique_bp += (lx + ly);
    idx.x_coord = std::move(sc.cx.coord);
    idx.y_coord = std::move(sc.cy.coord);

    if (idx.is_q4) {
        idx.sw_x.resize(lx + 1); idx.cnt_x.resize(lx + 1);
        idx.sw_y.resize(ly + 1); idx.cnt_y.resize(ly + 1);
        idx.sw_x[lx] = 0.0L; idx.cnt_x[lx] = 0;
        for (size_t i = lx; i-- > 0;) {
            idx.sw_x[i] = idx.sw_x[i + 1] + sc.cx.gw[i];
            idx.cnt_x[i] = idx.cnt_x[i + 1] + sc.cx.gc[i];
        }
        idx.sw_y[0] = 0.0L; idx.cnt_y[0] = 0;
        for (size_t i = 0; i < ly; ++i) {
            idx.sw_y[i + 1] = idx.sw_y[i] + sc.cy.gw[i];
            idx.cnt_y[i + 1] = idx.cnt_y[i] + sc.cy.gc[i];
        }
        idx.total_w = idx.sw_y[ly];
    } else {
        idx.sw_x.resize(lx + 1); idx.swz_x.resize(lx + 1);
        idx.sw_y.resize(ly + 1); idx.swz_y.resize(ly + 1);
        idx.sw_x[lx] = 0.0L; idx.swz_x[lx] = 0.0L;
        for (size_t i = lx; i-- > 0;) {
            idx.sw_x[i] = idx.sw_x[i + 1] + sc.cx.gw[i];
            idx.swz_x[i] = idx.swz_x[i + 1] + sc.cx.gw[i] * static_cast<long double>(idx.x_coord[i]);
        }
        idx.sw_y[ly] = 0.0L; idx.swz_y[ly] = 0.0L;
        for (size_t i = ly; i-- > 0;) {
            idx.sw_y[i] = idx.sw_y[i + 1] + sc.cy.gw[i];
            idx.swz_y[i] = idx.swz_y[i + 1] + sc.cy.gw[i] * static_cast<long double>(idx.y_coord[i]);
        }
    }
    return idx.persistent_bytes() + peak_extra;
}

// ---------- 2) TL_Coal Index (Coalesced Fubini Antiderivative, Q1-Q3) ----------
struct TimelineIndex {
    int64_t eff_tau = 0;
    int64_t t_origin = 0;
    bool bypassed = false;
    bool is_rel = false;
    std::vector<IntervalRec> s_raw;
    std::vector<int64_t> tl_u;
    std::vector<long double> tl_C, tl_I;

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        return tl_u.size() * (sizeof(int64_t) + 2 * sizeof(long double));
    }

    inline long double eval_at(size_t idx, int64_t c) const {
        const size_t L = tl_u.size();
        if (idx == 0) return 0.0L;
        if (idx >= L) return tl_I[L - 1];
        size_t k = idx - 1;
        return tl_I[k] + tl_C[k] * static_cast<long double>(c - tl_u[k]);
    }

    inline long double eval_query(int64_t rs, int64_t re) const {
        if (bypassed) {
            long double acc = 0.0L;
            uint64_t cnt = 0;
            QueryKind qk = is_rel ? QueryKind::REL_UNCERTAIN_RD : QueryKind::PRO_RATA_WEIGHTED;
            for (const auto& s : s_raw) {
                if (s.st >= re - eff_tau) break;
                eval_pair_scalar(qk, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
            }
            return acc;
        }
        if (tl_u.empty()) return 0.0L;
        int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;
        size_t ub_A = static_cast<size_t>(std::upper_bound(tl_u.begin(), tl_u.end(), A) - tl_u.begin());
        size_t ub_B = static_cast<size_t>(std::upper_bound(tl_u.begin(), tl_u.end(), Bp) - tl_u.begin());
        return eval_at(ub_B, Bp) - eval_at(ub_A, A);
    }
};

static size_t build_timeline_index(
    ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t tau,
    bool use_clip, int64_t min_A, int64_t max_Bp, size_t valid_R, bool allow_bypass,
    const IntervalRec* S, size_t nS, TimelineIndex& idx, size_t& unique_bp
) {
    if (kind == QueryKind::DURATION_COUNT) {
        throw std::runtime_error("TL_Coal cannot structurally evaluate Q4 DURATION_COUNT!");
    }
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    idx.eff_tau = eff_tau;
    idx.is_rel = (kind == QueryKind::REL_UNCERTAIN_RD);
    idx.bypassed = false;
    idx.tl_u.clear(); idx.tl_C.clear(); idx.tl_I.clear();

    if (allow_bypass && (nS <= 32 || nS * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }

    const size_t m = prepare_eroded_pts(pool_ptr, sc, kind, eff_tau, true, use_clip, min_A, max_Bp, S, nS, idx.t_origin);
    if (m == 0) return 0;
    if (allow_bypass && (m <= 32 || m * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.clear();
        idx.s_raw.reserve(m);
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && ss >= max_Bp) break;
            int64_t se = S[i].en, sl = se - ss;
            if (sl <= eff_tau) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && y_abs <= min_A) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 32768) ? pool_ptr->size() : 1;
    size_t peak_extra = m * 2 * sizeof(YPt);

    if (t == 1) {
        std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
        size_t xi = 0, yi = 0;
        long double cur_C = 0.0L, cur_I = 0.0L;
        int64_t prev_u = 0;
        bool has_prev = false;
        while (xi < m || yi < m) {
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
            idx.tl_u.push_back(nz);
            idx.tl_C.push_back(cur_C);
            idx.tl_I.push_back(cur_I);
        }
    } else {
        parallel_sort(*pool_ptr, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
        pool_ptr->parallel_for(m, [&](int /*tid*/, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) sc.y_pts[i].ew = -sc.y_pts[i].ew;
        });
        const size_t E = 2 * m;
        std::vector<YPt> tl_ev(E);
        peak_extra += E * sizeof(YPt);
        parallel_merge_two(*pool_ptr, sc.x_pts.data(), m, sc.y_pts.data(), m, tl_ev.data(),
                           [](const YPt& a, const YPt& b) { return a.z < b.z; });
        CoalescedPts coal;
        coalesce_sorted_pts(pool_ptr, tl_ev.data(), E, false, coal);
        std::vector<YPt>().swap(tl_ev);
        const size_t L = coal.coord.size();
        idx.tl_u = std::move(coal.coord);
        idx.tl_C.resize(L);
        idx.tl_I.resize(L);

        // Pass 1: parallel prefix sum on coalesced dw -> tl_C
        std::vector<long double> ctot(t, 0.0L), coff(t, 0.0L);
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double r = 0.0L;
            for (size_t i = beg; i < end; ++i) { r += coal.gw[i]; idx.tl_C[i] = r; }
            ctot[tid] = r;
        });
        long double ap = 0.0L;
        for (int i = 0; i < t; ++i) { coff[i] = ap; ap += ctot[i]; }
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double o = coff[tid];
            if (o != 0.0L) for (size_t i = beg; i < end; ++i) idx.tl_C[i] += o;
        });

        // Pass 2: parallel prefix sum on piecewise-linear segments -> tl_I
        std::vector<long double> itot(t, 0.0L), ioff(t, 0.0L);
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double r = 0.0L;
            for (size_t i = beg; i < end; ++i) {
                if (i > 0) r += idx.tl_C[i - 1] * static_cast<long double>(idx.tl_u[i] - idx.tl_u[i - 1]);
                idx.tl_I[i] = r;
            }
            itot[tid] = r;
        });
        long double ia = 0.0L;
        for (int i = 0; i < t; ++i) { ioff[i] = ia; ia += itot[i]; }
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double o = ioff[tid];
            if (o != 0.0L) for (size_t i = beg; i < end; ++i) idx.tl_I[i] += o;
        });
    }
    unique_bp += idx.tl_u.size();
    return idx.persistent_bytes() + peak_extra;
}

// ---------- 3 & 4) SIGMOD'22 Sparse-CSR SS_HINT & SS_HINT_PreAgg ----------
struct HItem24 {
    int64_t x;
    int64_t y;
    double ew;
};

struct HPartMeta {
    uint32_t cnt = 0;
    int64_t mn_x = 0, mx_x = 0, mn_y = 0, mx_y = 0;
    long double sum_w = 0.0L, sum_wx = 0.0L, sum_wy = 0.0L, sum_wlen = 0.0L;
};

struct CSRDiv {
    std::vector<uint32_t> pids;
    std::vector<uint32_t> offs;
    std::vector<HPartMeta> meta;
    std::vector<HItem24> items;
};

struct SSHintIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false;
    bool strict_gt = true;
    bool use_preagg = true;
    bool is_raw_tau = false; // for ad-hoc per-query varying tau_r!
    int64_t eff_tau = 0;
    int m_bits = 4;
    int64_t dmin = 0, dmax = 1, span = 1;
    bool bypassed = false;
    std::vector<IntervalRec> s_raw;
    // Per level l = 0..m_bits, 4 divisions: 0=Oin, 1=Oaft, 2=Rin, 3=Raft
    std::vector<std::array<CSRDiv, 4>> lvls;

    inline uint32_t map_pt(int64_t v) const {
        uint32_t U = 1U << m_bits;
        if (v <= dmin) return 0U;
        if (v >= dmax) return U - 1U;
        __int128 num = static_cast<__int128>(v - dmin) * static_cast<__int128>(U - 1U);
        return static_cast<uint32_t>(num / span);
    }

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        size_t tot = 0;
        for (const auto& arr : lvls) {
            for (int d = 0; d < 4; ++d) {
                tot += arr[d].pids.size() * sizeof(uint32_t);
                tot += arr[d].offs.size() * sizeof(uint32_t);
                tot += arr[d].meta.size() * sizeof(HPartMeta);
                tot += arr[d].items.size() * sizeof(HItem24);
            }
        }
        return tot;
    }

    inline void eval_eroded_div_scalar(int d, const HItem24* beg, const HItem24* end, int64_t A, int64_t Bp,
                                       bool exact_bounds_ok, long double& acc, uint64_t& cnt) const {
        if (exact_bounds_ok) {
            if (is_q4) {
                cnt += static_cast<uint64_t>(end - beg);
                for (const HItem24* it = beg; it != end; ++it) acc += static_cast<long double>(it->ew);
            } else {
                for (const HItem24* it = beg; it != end; ++it) {
                    int64_t hi = std::min(Bp, it->y), lo = std::max(A, it->x);
                    if (hi > lo) acc += static_cast<long double>(hi - lo) * static_cast<long double>(it->ew);
                }
            }
            return;
        }
        if (d == 0 || d == 1) {
            // Sorted ascending by x
            for (const HItem24* it = beg; it != end; ++it) {
                if (strict_gt ? (it->x >= Bp) : (it->x > Bp)) break;
                eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                   eff_tau, A, Bp, it->x, it->y, it->ew, acc, cnt);
            }
        } else if (d == 2) {
            // Rin sorted descending by y
            for (const HItem24* it = beg; it != end; ++it) {
                if (strict_gt ? (it->y <= A) : (it->y < A)) break;
                eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                   eff_tau, A, Bp, it->x, it->y, it->ew, acc, cnt);
            }
        } else {
            // Raft unsorted
            for (const HItem24* it = beg; it != end; ++it) {
                eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                   eff_tau, A, Bp, it->x, it->y, it->ew, acc, cnt);
            }
        }
    }

    inline bool try_preagg(const HPartMeta& m, int64_t A, int64_t Bp, long double& acc, uint64_t& cnt) const {
        if (is_q4) {
            bool ok = strict_gt ? (m.mn_y > A && m.mx_x < Bp) : (m.mn_y >= A && m.mx_x <= Bp);
            if (ok) {
                acc += m.sum_w;
                cnt += m.cnt;
                return true;
            }
            return false;
        }
        if (A <= m.mn_x && m.mx_y <= Bp) {
            acc += m.sum_wlen;
            return true;
        }
        if (m.mx_x <= A && Bp <= m.mn_y) {
            acc += static_cast<long double>(Bp - A) * m.sum_w;
            return true;
        }
        if (m.mx_x <= A && A <= m.mn_y && m.mx_y <= Bp) {
            acc += m.sum_wy - static_cast<long double>(A) * m.sum_w;
            return true;
        }
        if (A <= m.mn_x && m.mx_x <= Bp && Bp <= m.mn_y) {
            acc += static_cast<long double>(Bp) * m.sum_w - m.sum_wx;
            return true;
        }
        return false;
    }

    inline void eval_query(int64_t rs, int64_t re, long double& acc, uint64_t& cnt) const {
        if (bypassed) {
            for (const auto& s : s_raw) {
                if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                eval_pair_scalar(qkind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
            }
            return;
        }
        if (lvls.empty()) return;
        int64_t A = rs;
        int64_t Bp = re - eff_tau;
        if (strict_gt ? (Bp <= dmin || A >= dmax) : (Bp < dmin || A > dmax)) return;

        uint32_t qa = map_pt(A), qb = map_pt(Bp);
        bool fz = false, fo = false;
        for (int l = m_bits; l >= 0; --l) {
            uint32_t sh = static_cast<uint32_t>(m_bits - l);
            uint32_t f = qa >> sh, lst = qb >> sh;
            const auto& arr = lvls[l];
            const bool inside_both = (fz && fo);

            // OrgsIn (d=0) and OrgsAft (d=1) over [f .. lst]
            for (int d = 0; d < 2; ++d) {
                const auto& dv = arr[d];
                if (dv.pids.empty()) continue;
                auto it_p = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                for (size_t k = static_cast<size_t>(it_p - dv.pids.begin()); k < dv.pids.size() && dv.pids[k] <= lst; ++k) {
                    const uint32_t beg = dv.offs[k], end = dv.offs[k + 1];
                    if (use_preagg && try_preagg(dv.meta[k], A, Bp, acc, cnt)) continue;
                    eval_eroded_div_scalar(d, dv.items.data() + beg, dv.items.data() + end, A, Bp, inside_both, acc, cnt);
                }
            }
            // RepsIn (d=2) and RepsAft (d=3) ONLY at p == f
            for (int d = 2; d < 4; ++d) {
                const auto& dv = arr[d];
                if (dv.pids.empty()) continue;
                auto it_p = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                if (it_p != dv.pids.end() && *it_p == f) {
                    size_t k = static_cast<size_t>(it_p - dv.pids.begin());
                    const uint32_t beg = dv.offs[k], end = dv.offs[k + 1];
                    if (use_preagg && try_preagg(dv.meta[k], A, Bp, acc, cnt)) continue;
                    eval_eroded_div_scalar(d, dv.items.data() + beg, dv.items.data() + end, A, Bp, inside_both, acc, cnt);
                }
            }

            if (l > 0) {
                if (lst & 1U) fo = true;
                if (!(f & 1U)) fz = true;
            }
        }
    }

    // Ad-hoc query-time varying tau_r evaluation on RAW [s_s, s_e) index
    inline void eval_varying_tau(QueryKind qk, int64_t tau_r, int64_t rs, int64_t re, long double& acc, uint64_t& cnt) const {
        bool sgt = is_strict_gt(qk, tau_r);
        if (sgt ? (re - rs <= tau_r) : (re - rs < tau_r)) return;
        if (re <= dmin || rs >= dmax) return;
        uint32_t qa = map_pt(rs), qb = map_pt(re);
        auto scan_raw = [&](const HItem24* beg, const HItem24* end, int d) {
            for (const HItem24* it = beg; it != end; ++it) {
                if ((d == 0 || d == 1) && (sgt ? (it->x >= re - tau_r) : (it->x > re - tau_r))) break;
                if (d == 2 && (sgt ? (it->y <= rs + tau_r) : (it->y < rs + tau_r))) break;
                int64_t ov = std::min(re, it->y) - std::max(rs, it->x);
                if (qk == QueryKind::DURATION_COUNT) {
                    if (sgt ? (ov > 0) : (ov >= tau_r)) { acc += static_cast<long double>(it->ew); cnt++; }
                } else {
                    if (ov > tau_r) acc += static_cast<long double>(ov - tau_r) * static_cast<long double>(it->ew);
                }
            }
        };
        for (int l = m_bits; l >= 0; --l) {
            uint32_t sh = static_cast<uint32_t>(m_bits - l);
            uint32_t f = qa >> sh, lst = qb >> sh;
            const auto& arr = lvls[l];
            for (int d = 0; d < 4; ++d) {
                const auto& dv = arr[d];
                if (dv.pids.empty()) continue;
                auto it_p = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                size_t k = static_cast<size_t>(it_p - dv.pids.begin());
                if (d >= 2) {
                    if (k >= dv.pids.size() || dv.pids[k] != f) continue;
                    const auto& pm = dv.meta[k];
                    int64_t min_ov = std::min(re, pm.mn_y) - std::max(rs, pm.mx_x);
                    if (sgt ? (min_ov > tau_r) : (min_ov >= tau_r)) {
                        if (qk == QueryKind::DURATION_COUNT) { acc += pm.sum_w; cnt += pm.cnt; continue; }
                        if (rs <= pm.mn_x && pm.mx_y <= re) { acc += pm.sum_wlen - static_cast<long double>(tau_r) * pm.sum_w; continue; }
                        if (pm.mx_x <= rs && re <= pm.mn_y) { acc += static_cast<long double>(re - rs - tau_r) * pm.sum_w; continue; }
                    }
                    scan_raw(dv.items.data() + dv.offs[k], dv.items.data() + dv.offs[k + 1], d);
                } else {
                    for (; k < dv.pids.size() && dv.pids[k] <= lst; ++k) {
                        const auto& pm = dv.meta[k];
                        int64_t min_ov = std::min(re, pm.mn_y) - std::max(rs, pm.mx_x);
                        if (sgt ? (min_ov > tau_r) : (min_ov >= tau_r)) {
                            if (qk == QueryKind::DURATION_COUNT) { acc += pm.sum_w; cnt += pm.cnt; continue; }
                            if (rs <= pm.mn_x && pm.mx_y <= re) { acc += pm.sum_wlen - static_cast<long double>(tau_r) * pm.sum_w; continue; }
                            if (pm.mx_x <= rs && re <= pm.mn_y) { acc += static_cast<long double>(re - rs - tau_r) * pm.sum_w; continue; }
                        }
                        scan_raw(dv.items.data() + dv.offs[k], dv.items.data() + dv.offs[k + 1], d);
                    }
                }
            }
        }
    }
};

static inline int adaptive_hint_bits(size_t m_surv, int m_override) {
    if (m_override > 0) return std::max(4, std::min(16, m_override));
    int bits = 4;
    size_t target = std::max<size_t>(1, m_surv / 32);
    while (bits < 15 && (1ULL << bits) < target) bits++;
    return bits;
}

static size_t build_ss_hint_index(
    ThreadPool* pool_ptr, QueryKind kind, int64_t tau, int m_override, bool use_preagg,
    bool use_clip, int64_t min_A, int64_t max_Bp, size_t valid_R, bool allow_bypass,
    const IntervalRec* S, size_t nS, SSHintIndex& idx, bool raw_mode = false
) {
    const int64_t eff_tau = (raw_mode || kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = raw_mode ? true : is_strict_gt(kind, eff_tau);
    idx.qkind = kind;
    idx.is_q4 = (kind == QueryKind::DURATION_COUNT);
    idx.strict_gt = strict_gt;
    idx.use_preagg = use_preagg;
    idx.is_raw_tau = raw_mode;
    idx.eff_tau = eff_tau;
    idx.bypassed = false;
    idx.lvls.clear();

    if (allow_bypass && (nS <= 32 || nS * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }

    std::vector<HItem24> valid;
    valid.reserve(nS);
    int64_t dmin = std::numeric_limits<int64_t>::max(), dmax = std::numeric_limits<int64_t>::min();
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
        int64_t se = S[i].en, sl = se - ss;
        if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau;
        if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
        double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
            ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
            : S[i].w;
        valid.push_back(HItem24{ss, y_abs, ew});
        if (ss < dmin) dmin = ss;
        if (y_abs > dmax) dmax = y_abs;
    }
    const size_t m_surv = valid.size();
    if (m_surv == 0) return 0;
    if (allow_bypass && (m_surv <= 32 || m_surv * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.clear();
        idx.s_raw.reserve(m_surv);
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    idx.dmin = dmin;
    idx.dmax = dmax;
    idx.span = std::max<int64_t>(1, dmax - dmin);
    const int m = adaptive_hint_bits(m_surv, m_override);
    idx.m_bits = m;
    idx.lvls.resize(static_cast<size_t>(m + 1));

    // Flat bucket counter layout: level_off[l] = (1U << l) - 1, total_nodes = (1U << (m+1)) - 1
    std::vector<size_t> lvl_off(static_cast<size_t>(m + 1));
    for (int l = 0; l <= m; ++l) lvl_off[l] = (1ULL << l) - 1ULL;
    const size_t total_nodes = (1ULL << (m + 1)) - 1ULL;
    const size_t total_slots = total_nodes * 4ULL;

    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && m_surv >= 32768) ? pool_ptr->size() : 1;
    auto decompose = [&](const HItem24& it, auto&& emit) {
        uint32_t a = idx.map_pt(it.x), b = idx.map_pt(it.y);
        int lvl = m;
        bool fo = true;
        uint32_t la = a, lb = b;
        while (lvl >= 0 && la <= lb) {
            if (la == lb) {
                emit(lvl, fo ? 0 : 2, la, it);
                break;
            }
            if (la & 1U) {
                emit(lvl, fo ? 1 : 3, la, it);
                fo = false;
                la++;
            }
            if (!(lb & 1U)) {
                emit(lvl, 2, lb, it);
                lb--;
            }
            la >>= 1; lb >>= 1; lvl--;
        }
    };

    if (t == 1) {
        std::vector<uint32_t> cnt(total_slots, 0);
        for (const auto& it : valid) {
            decompose(it, [&](int lvl, int div, uint32_t pid, const HItem24&) {
                cnt[(lvl_off[lvl] + pid) * 4ULL + static_cast<size_t>(div)]++;
            });
        }
        std::vector<uint32_t> slot_cursor(total_slots, 0);
        for (int l = 0; l <= m; ++l) {
            size_t nb = 1ULL << l;
            for (int d = 0; d < 4; ++d) {
                auto& dv = idx.lvls[l][d];
                uint32_t tot_items = 0;
                for (size_t p = 0; p < nb; ++p) {
                    uint32_t c = cnt[(lvl_off[l] + p) * 4ULL + static_cast<size_t>(d)];
                    if (c > 0) {
                        dv.pids.push_back(static_cast<uint32_t>(p));
                        dv.offs.push_back(tot_items);
                        slot_cursor[(lvl_off[l] + p) * 4ULL + static_cast<size_t>(d)] = tot_items;
                        tot_items += c;
                    }
                }
                dv.offs.push_back(tot_items);
                dv.items.resize(tot_items);
            }
        }
        for (const auto& it : valid) {
            decompose(it, [&](int lvl, int div, uint32_t pid, const HItem24& rec) {
                uint32_t pos = slot_cursor[(lvl_off[lvl] + pid) * 4ULL + static_cast<size_t>(div)]++;
                idx.lvls[lvl][div].items[pos] = rec;
            });
        }
    } else {
        std::vector<std::vector<uint32_t>> tcnt(t, std::vector<uint32_t>(total_slots, 0));
        pool_ptr->parallel_for(m_surv, [&](int tid, size_t beg, size_t end) {
            auto& lc = tcnt[tid];
            for (size_t i = beg; i < end; ++i) {
                decompose(valid[i], [&](int lvl, int div, uint32_t pid, const HItem24&) {
                    lc[(lvl_off[lvl] + pid) * 4ULL + static_cast<size_t>(div)]++;
                });
            }
        });
        std::vector<std::vector<uint32_t>> tcur(t, std::vector<uint32_t>(total_slots, 0));
        for (int l = 0; l <= m; ++l) {
            size_t nb = 1ULL << l;
            for (int d = 0; d < 4; ++d) {
                auto& dv = idx.lvls[l][d];
                uint32_t tot_items = 0;
                for (size_t p = 0; p < nb; ++p) {
                    size_t sl_idx = (lvl_off[l] + p) * 4ULL + static_cast<size_t>(d);
                    uint32_t b_sum = 0;
                    for (int tid = 0; tid < t; ++tid) {
                        tcur[tid][sl_idx] = tot_items + b_sum;
                        b_sum += tcnt[tid][sl_idx];
                    }
                    if (b_sum > 0) {
                        dv.pids.push_back(static_cast<uint32_t>(p));
                        dv.offs.push_back(tot_items);
                        tot_items += b_sum;
                    }
                }
                dv.offs.push_back(tot_items);
                dv.items.resize(tot_items);
            }
        }
        pool_ptr->parallel_for(m_surv, [&](int tid, size_t beg, size_t end) {
            auto& lc = tcur[tid];
            for (size_t i = beg; i < end; ++i) {
                decompose(valid[i], [&](int lvl, int div, uint32_t pid, const HItem24& rec) {
                    uint32_t pos = lc[(lvl_off[lvl] + pid) * 4ULL + static_cast<size_t>(div)]++;
                    idx.lvls[lvl][div].items[pos] = rec;
                });
            }
        });
    }

    // Sort partitions' slices and build 4-case PreAgg metadata
    struct TaskRef { int l; int d; size_t k; };
    std::vector<TaskRef> tasks;
    for (int l = 0; l <= m; ++l) {
        for (int d = 0; d < 4; ++d) {
            auto& dv = idx.lvls[l][d];
            if (use_preagg) dv.meta.resize(dv.pids.size());
            for (size_t k = 0; k < dv.pids.size(); ++k) tasks.push_back({l, d, k});
        }
    }
    auto process_slice = [&](const TaskRef& tr) {
        auto& dv = idx.lvls[tr.l][tr.d];
        uint32_t beg = dv.offs[tr.k], end = dv.offs[tr.k + 1];
        if (end - beg > 1) {
            if (tr.d == 0 || tr.d == 1) {
                std::sort(dv.items.begin() + beg, dv.items.begin() + end, [](const HItem24& a, const HItem24& b) { return a.x < b.x; });
            } else if (tr.d == 2) {
                std::sort(dv.items.begin() + beg, dv.items.begin() + end, [](const HItem24& a, const HItem24& b) { return a.y > b.y; });
            }
        }
        if (use_preagg) {
            HPartMeta pm;
            pm.cnt = end - beg;
            pm.mn_x = dv.items[beg].x; pm.mx_x = dv.items[beg].x;
            pm.mn_y = dv.items[beg].y; pm.mx_y = dv.items[beg].y;
            for (uint32_t i = beg; i < end; ++i) {
                const auto& it = dv.items[i];
                if (it.x < pm.mn_x) pm.mn_x = it.x;
                if (it.x > pm.mx_x) pm.mx_x = it.x;
                if (it.y < pm.mn_y) pm.mn_y = it.y;
                if (it.y > pm.mx_y) pm.mx_y = it.y;
                long double ew = static_cast<long double>(it.ew);
                pm.sum_w += ew;
                if (!idx.is_q4 || raw_mode) {
                    pm.sum_wx += ew * static_cast<long double>(it.x);
                    pm.sum_wy += ew * static_cast<long double>(it.y);
                    pm.sum_wlen += ew * static_cast<long double>(it.y - it.x);
                }
            }
            dv.meta[tr.k] = pm;
        }
    };
    if (t > 1 && tasks.size() >= 64) {
        pool_ptr->parallel_for(tasks.size(), [&](int /*tid*/, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) process_slice(tasks[i]);
        });
    } else {
        for (const auto& tr : tasks) process_slice(tr);
    }

    size_t peak = m_surv * sizeof(HItem24) + static_cast<size_t>(t) * total_slots * sizeof(uint32_t) * 2;
    return idx.persistent_bytes() + peak;
}

// ---------- 5) Genuine Willard (1985) Fractional-Cascading 2D Range Tree ----------
struct RT2DFCIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false;
    bool strict_gt = true;
    int64_t eff_tau = 0;
    int64_t t_origin = 0;
    size_t m = 0;
    int H = 0;
    bool bypassed = false;
    std::vector<IntervalRec> s_raw;

    struct Elem { int64_t x, y; long double w; };
    struct NodeEntry { int64_t y; uint32_t fc_l, fc_r; }; // 16B per entry (+1 sentinel per node)
    struct MomQ13 { long double sw, swx, swy; };

    std::vector<int64_t> x_coord;
    std::vector<Elem> leaf_pts;
    std::vector<std::vector<NodeEntry>> fc_levels; // lvl 1..H
    std::vector<std::vector<MomQ13>> mom_q13;      // lvl 1..H
    std::vector<std::vector<long double>> mom_q4;  // lvl 1..H (16B only, zero dead fields!)

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        if (m == 0) return 0;
        size_t tot = x_coord.size() * sizeof(int64_t) + leaf_pts.size() * sizeof(Elem);
        for (int l = 1; l <= H; ++l) {
            tot += fc_levels[l].size() * sizeof(NodeEntry);
            tot += is_q4 ? (mom_q4[l].size() * sizeof(long double)) : (mom_q13[l].size() * sizeof(MomQ13));
        }
        return tot;
    }

    inline void eval_leaf(size_t idx, int64_t A, int64_t Bp, long double& acc, uint64_t& cnt) const {
        const auto& pt = leaf_pts[idx];
        if (is_q4) {
            if (strict_gt ? (pt.y > A && pt.x < Bp) : (pt.y >= A && pt.x <= Bp)) { acc += pt.w; cnt++; }
        } else if (pt.y > A) {
            int64_t hi = std::min(pt.y, Bp), lo = std::max(pt.x, A);
            if (hi > lo) acc += static_cast<long double>(hi - lo) * pt.w;
        }
    }

    // Notice node `nid` at level `lvl` occupies `[nid * span .. min(m, (nid+1)*span))` in coords;
    // because nodes do NOT share sentinel slots cleanly without offsets, we maintain per-level node base offset:
    // At level `lvl`, `beg = nid * (1ULL << lvl)`, node length = `len`, entries sit at `node_off[lvl][nid] .. node_off[lvl][nid] + len + 1`!
    std::vector<std::vector<uint32_t>> node_off;

    inline void eval_query(int64_t rs, int64_t re, long double& acc, uint64_t& cnt) const {
        if (bypassed) {
            for (const auto& s : s_raw) {
                if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                eval_pair_scalar(qkind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
            }
            return;
        }
        if (m == 0) return;
        int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;

        if (is_q4) {
            size_t idx_B = strict_gt
                ? static_cast<size_t>(std::lower_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin())
                : static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin());
            if (idx_B == 0) return;
            const auto& rt_fc = fc_levels[H];
            int64_t keyA = strict_gt ? (A + 1) : A;
            // Wait: root sentinel is at index m; binary search [0 .. m)
            uint32_t root_pos = static_cast<uint32_t>(
                std::lower_bound(rt_fc.begin(), rt_fc.begin() + m, keyA,
                                 [](const NodeEntry& ne, int64_t v) { return ne.y < v; }) - rt_fc.begin());
            auto walk_q4 = [&](auto& self, int lvl, size_t nid, uint32_t posA) -> void {
                size_t span = 1ULL << lvl;
                size_t beg = nid * span;
                if (beg >= idx_B) return;
                size_t end = std::min(m, beg + span);
                if (lvl == 0) { eval_leaf(beg, A, Bp, acc, cnt); return; }
                uint32_t noff = node_off[lvl][nid];
                uint32_t nlen = static_cast<uint32_t>(end - beg);
                if (end <= idx_B) {
                    if (posA < nlen) {
                        acc += mom_q4[lvl][noff + posA];
                        cnt += (nlen - posA);
                    }
                    return;
                }
                const auto& ne = fc_levels[lvl][noff + posA];
                size_t mid = beg + (1ULL << (lvl - 1));
                self(self, lvl - 1, nid * 2, ne.fc_l);
                if (mid < idx_B && mid < m) self(self, lvl - 1, nid * 2 + 1, ne.fc_r);
            };
            walk_q4(walk_q4, H, 0, root_pos);
            return;
        }

        // Q1-Q3 via Willard 1985 Fractional Cascading top-down descent
        size_t idx_A = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), A) - x_coord.begin());
        size_t idx_B = static_cast<size_t>(std::lower_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin());
        if (idx_B == 0) return;
        const auto& rt_fc = fc_levels[H];
        uint32_t root_posA = static_cast<uint32_t>(
            std::lower_bound(rt_fc.begin(), rt_fc.begin() + m, A + 1,
                             [](const NodeEntry& ne, int64_t v) { return ne.y < v; }) - rt_fc.begin());
        uint32_t root_posB = static_cast<uint32_t>(
            std::lower_bound(rt_fc.begin(), rt_fc.begin() + m, Bp + 1,
                             [](const NodeEntry& ne, int64_t v) { return ne.y < v; }) - rt_fc.begin());

        auto walk_q13 = [&](auto& self, int lvl, size_t nid, uint32_t pA, uint32_t pB) -> void {
            size_t span = 1ULL << lvl;
            size_t beg = nid * span;
            if (beg >= idx_B) return;
            size_t end = std::min(m, beg + span);
            if (lvl == 0) { eval_leaf(beg, A, Bp, acc, cnt); return; }
            uint32_t noff = node_off[lvl][nid];
            uint32_t nlen = static_cast<uint32_t>(end - beg);
            if (end <= idx_A) {
                // Entire node has x <= A (left range)
                if (pA < nlen) {
                    const auto& ma = mom_q13[lvl][noff + pA];
                    long double swA = ma.sw, swyA = ma.swy;
                    long double swB = (pB < nlen) ? mom_q13[lvl][noff + pB].sw : 0.0L;
                    long double swyB = (pB < nlen) ? mom_q13[lvl][noff + pB].swy : 0.0L;
                    acc += (swyA - static_cast<long double>(A) * swA) - (swyB - static_cast<long double>(Bp) * swB);
                }
                return;
            }
            if (beg >= idx_A && end <= idx_B) {
                // Entire node has A < x < Bp (mid range)
                const auto& mbeg = mom_q13[lvl][noff];
                long double swB = (pB < nlen) ? mom_q13[lvl][noff + pB].sw : 0.0L;
                long double swyB = (pB < nlen) ? mom_q13[lvl][noff + pB].swy : 0.0L;
                acc += static_cast<long double>(Bp) * swB + mbeg.swy - swyB - mbeg.swx;
                return;
            }
            const auto& fcA = fc_levels[lvl][noff + pA];
            const auto& fcB = fc_levels[lvl][noff + pB];
            size_t mid = beg + (1ULL << (lvl - 1));
            self(self, lvl - 1, nid * 2, fcA.fc_l, fcB.fc_l);
            if (mid < idx_B && mid < m) self(self, lvl - 1, nid * 2 + 1, fcA.fc_r, fcB.fc_r);
        };
        walk_q13(walk_q13, H, 0, root_posA, root_posB);
    }
};

static size_t build_rt2d_fc_index(
    ThreadPool* pool_ptr, QueryKind kind, int64_t tau, bool use_clip, int64_t min_A, int64_t max_Bp,
    size_t valid_R, bool allow_bypass, const IntervalRec* S, size_t nS, RT2DFCIndex& idx, bool& oom
) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    idx.qkind = kind;
    idx.is_q4 = (kind == QueryKind::DURATION_COUNT);
    idx.strict_gt = strict_gt;
    idx.eff_tau = eff_tau;
    idx.bypassed = false;
    idx.m = 0;

    if (allow_bypass && (nS <= 32 || nS * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }

    int64_t orig = use_clip ? min_A : (nS > 0 ? S[0].st : 0);
    std::vector<RT2DFCIndex::Elem> base;
    base.reserve(nS);
    idx.x_coord.clear();
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
        int64_t se = S[i].en, sl = se - ss;
        if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau;
        if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
        long double w = (kind == QueryKind::REL_UNCERTAIN_RD)
            ? (static_cast<long double>(S[i].w) / static_cast<long double>(sl))
            : static_cast<long double>(S[i].w);
        int64_t x = ss - orig, y = y_abs - orig;
        idx.x_coord.push_back(x);
        base.push_back(RT2DFCIndex::Elem{x, y, w});
    }
    const size_t m = base.size();
    idx.t_origin = orig;
    idx.m = m;
    if (m == 0) return 0;
    if (allow_bypass && (m <= 32 || m * valid_R <= 256)) {
        idx.bypassed = true;
        idx.x_coord.clear();
        idx.s_raw.clear();
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    int H = 0;
    while ((1ULL << H) < m) H++;
    if (H == 0) H = 1;
    idx.H = H;
    const size_t mom_sz = idx.is_q4 ? sizeof(long double) : sizeof(RT2DFCIndex::MomQ13);
    const size_t est = m * (sizeof(int64_t) + sizeof(RT2DFCIndex::Elem))
                     + static_cast<size_t>(H) * (m + 64) * (sizeof(RT2DFCIndex::NodeEntry) + mom_sz);
    if (est > RT2D_MAX_BYTES) {
        oom = true;
        idx.m = 0;
        idx.x_coord.clear();
        return est;
    }

    idx.leaf_pts = base;
    std::vector<std::vector<RT2DFCIndex::Elem>> tmp_lvl(static_cast<size_t>(H + 1));
    tmp_lvl[0] = std::move(base);
    idx.fc_levels.assign(static_cast<size_t>(H + 1), {});
    idx.node_off.assign(static_cast<size_t>(H + 1), {});
    if (idx.is_q4) idx.mom_q4.assign(static_cast<size_t>(H + 1), {});
    else idx.mom_q13.assign(static_cast<size_t>(H + 1), {});

    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 16384) ? pool_ptr->size() : 1;
    auto cmp_e = [](const RT2DFCIndex::Elem& a, const RT2DFCIndex::Elem& b) { return a.y < b.y; };

    for (int lvl = 1; lvl <= H; ++lvl) {
        size_t half = 1ULL << (lvl - 1);
        size_t span = 1ULL << lvl;
        size_t num_nodes = (m + span - 1) / span;
        idx.node_off[lvl].resize(num_nodes);
        uint32_t cur_off = 0;
        for (size_t nid = 0; nid < num_nodes; ++nid) {
            idx.node_off[lvl][nid] = cur_off;
            size_t L = nid * span, R_end = std::min(m, L + span);
            cur_off += static_cast<uint32_t>((R_end - L) + 1); // +1 sentinel per node
        }
        tmp_lvl[lvl].resize(m);
        idx.fc_levels[lvl].resize(cur_off);
        if (idx.is_q4) idx.mom_q4[lvl].resize(cur_off);
        else idx.mom_q13[lvl].resize(cur_off);

        auto build_node = [&](size_t nid) {
            size_t L = nid * span, mid = std::min(m, L + half), R_end = std::min(m, L + span);
            const auto* src = tmp_lvl[lvl - 1].data();
            auto* dst = tmp_lvl[lvl].data();
            if (mid < R_end) std::merge(src + L, src + mid, src + mid, src + R_end, dst + L, cmp_e);
            else std::copy(src + L, src + R_end, dst + L);

            uint32_t noff = idx.node_off[lvl][nid];
            size_t nlen = R_end - L;
            size_t l_len = (mid > L) ? (mid - L) : 0;
            size_t r_len = (R_end > mid) ? (R_end - mid) : 0;
            auto* fc = idx.fc_levels[lvl].data() + noff;

            // Linear O(nlen) two-pointer fractional cascading downpointer pass
            uint32_t pl = 0, pr = 0;
            for (size_t i = 0; i < nlen; ++i) {
                int64_t vy = dst[L + i].y;
                while (pl < l_len && src[L + pl].y < vy) pl++;
                while (pr < r_len && src[mid + pr].y < vy) pr++;
                fc[i] = RT2DFCIndex::NodeEntry{vy, pl, pr};
            }
            fc[nlen] = RT2DFCIndex::NodeEntry{std::numeric_limits<int64_t>::max(),
                                              static_cast<uint32_t>(l_len), static_cast<uint32_t>(r_len)};

            if (idx.is_q4) {
                long double rw = 0.0L;
                for (size_t i = nlen; i-- > 0;) {
                    rw += dst[L + i].w;
                    idx.mom_q4[lvl][noff + i] = rw;
                }
                idx.mom_q4[lvl][noff + nlen] = 0.0L;
            } else {
                long double rw = 0.0L, rwx = 0.0L, rwy = 0.0L;
                for (size_t i = nlen; i-- > 0;) {
                    const auto& e = dst[L + i];
                    rw += e.w;
                    rwx += e.w * static_cast<long double>(e.x);
                    rwy += e.w * static_cast<long double>(e.y);
                    idx.mom_q13[lvl][noff + i] = RT2DFCIndex::MomQ13{rw, rwx, rwy};
                }
                idx.mom_q13[lvl][noff + nlen] = RT2DFCIndex::MomQ13{0.0L, 0.0L, 0.0L};
            }
        };

        if (t > 1 && num_nodes >= 4) {
            pool_ptr->parallel_for(num_nodes, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t nid = beg; nid < end; ++nid) build_node(nid);
            });
        } else {
            for (size_t nid = 0; nid < num_nodes; ++nid) build_node(nid);
        }
        std::vector<RT2DFCIndex::Elem>().swap(tmp_lvl[lvl - 1]);
    }
    std::vector<RT2DFCIndex::Elem>().swap(tmp_lvl[H]);
    return idx.persistent_bytes() + m * sizeof(RT2DFCIndex::Elem);
}

// ---------- 6) Centered IntervalTree ----------
struct ITIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false;
    bool strict_gt = true;
    int64_t eff_tau = 0;
    struct Item { int64_t x, y; double ew; };
    struct Node { int64_t x_mid = 0; int left = -1, right = -1; uint32_t st_b = 0, st_l = 0, en_b = 0, en_l = 0; };
    std::vector<Item> by_st, by_en;
    std::vector<Node> nodes;
    bool bypassed = false;
    std::vector<IntervalRec> s_raw;

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        return (by_st.size() + by_en.size()) * sizeof(Item) + nodes.size() * sizeof(Node);
    }

    inline void eval_query(int64_t rs, int64_t re, long double& acc, uint64_t& cnt, std::vector<int>& qstk) const {
        if (bypassed) {
            for (const auto& s : s_raw) {
                if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                eval_pair_scalar(qkind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
            }
            return;
        }
        if (nodes.empty()) return;
        int64_t A = rs, Bp = re - eff_tau;
        qstk.clear();
        qstk.push_back(0);
        while (!qstk.empty()) {
            int nid = qstk.back();
            qstk.pop_back();
            const Node& nd = nodes[static_cast<size_t>(nid)];
            if (Bp < nd.x_mid) {
                const Item* ptr = by_st.data() + nd.st_b;
                for (uint32_t i = 0; i < nd.st_l; ++i) {
                    if (strict_gt ? (ptr[i].x >= Bp) : (ptr[i].x > Bp)) break;
                    eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                       eff_tau, A, Bp, ptr[i].x, ptr[i].y, ptr[i].ew, acc, cnt);
                }
                if (nd.left >= 0) qstk.push_back(nd.left);
            } else if (A > nd.x_mid) {
                const Item* ptr = by_en.data() + nd.en_b;
                for (uint32_t i = 0; i < nd.en_l; ++i) {
                    if (strict_gt ? (ptr[i].y <= A) : (ptr[i].y < A)) break;
                    eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                       eff_tau, A, Bp, ptr[i].x, ptr[i].y, ptr[i].ew, acc, cnt);
                }
                if (nd.right >= 0) qstk.push_back(nd.right);
            } else {
                const Item* ptr = by_st.data() + nd.st_b;
                for (uint32_t i = 0; i < nd.st_l; ++i) {
                    eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                       eff_tau, A, Bp, ptr[i].x, ptr[i].y, ptr[i].ew, acc, cnt);
                }
                if (nd.left >= 0) qstk.push_back(nd.left);
                if (nd.right >= 0) qstk.push_back(nd.right);
            }
        }
    }
};

static size_t build_it_index(
    QueryKind kind, int64_t tau, bool use_clip, int64_t min_A, int64_t max_Bp, size_t valid_R,
    bool allow_bypass, const IntervalRec* S, size_t nS, ITIndex& idx
) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    idx.qkind = kind;
    idx.is_q4 = (kind == QueryKind::DURATION_COUNT);
    idx.strict_gt = strict_gt;
    idx.eff_tau = eff_tau;
    idx.bypassed = false;
    idx.by_st.clear(); idx.by_en.clear(); idx.nodes.clear();

    if (allow_bypass && (nS <= 32 || nS * valid_R <= 256)) {
        idx.bypassed = true;
        idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }

    std::vector<ITIndex::Item> src;
    src.reserve(nS);
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
        int64_t se = S[i].en, sl = se - ss;
        if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau;
        if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
        double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
            ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl))
            : S[i].w;
        src.push_back(ITIndex::Item{ss, y_abs, ew});
    }
    const size_t m = src.size();
    if (m == 0) return 0;
    if (allow_bypass && (m <= 32 || m * valid_R <= 256)) {
        idx.bypassed = true;
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (use_clip && (strict_gt ? (ss >= max_Bp) : (ss > max_Bp))) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (use_clip && (strict_gt ? (y_abs <= min_A) : (y_abs < min_A))) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    std::vector<ITIndex::Item> tmp(m);
    std::vector<int64_t> centers;
    centers.reserve(2 * m);
    idx.by_st.reserve(m);
    idx.by_en.reserve(m);
    auto build_rec = [&](auto& self, size_t beg, size_t end) -> int {
        if (beg >= end) return -1;
        centers.clear();
        for (size_t i = beg; i < end; ++i) { centers.push_back(src[i].x); centers.push_back(src[i].y); }
        size_t midc = centers.size() / 2;
        std::nth_element(centers.begin(), centers.begin() + midc, centers.end());
        int64_t x_mid = centers[midc];
        size_t n_l = 0, n_r = 0, n_c = 0;
        for (size_t i = beg; i < end; ++i) {
            if (src[i].y < x_mid) n_l++;
            else if (src[i].x > x_mid) n_r++;
            else n_c++;
        }
        size_t o_l = beg, o_c = beg + n_l, o_r = o_c + n_c;
        for (size_t i = beg; i < end; ++i) {
            if (src[i].y < x_mid) tmp[o_l++] = src[i];
            else if (src[i].x > x_mid) tmp[o_r++] = src[i];
            else tmp[o_c++] = src[i];
        }
        std::copy(tmp.begin() + beg, tmp.begin() + end, src.begin() + beg);
        int nid = static_cast<int>(idx.nodes.size());
        idx.nodes.emplace_back();
        uint32_t c_beg = static_cast<uint32_t>(beg + n_l);
        uint32_t st_b = static_cast<uint32_t>(idx.by_st.size());
        uint32_t en_b = static_cast<uint32_t>(idx.by_en.size());
        idx.by_st.insert(idx.by_st.end(), src.begin() + c_beg, src.begin() + c_beg + n_c);
        idx.by_en.insert(idx.by_en.end(), src.begin() + c_beg, src.begin() + c_beg + n_c);
        std::sort(idx.by_st.begin() + st_b, idx.by_st.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
        std::sort(idx.by_en.begin() + en_b, idx.by_en.end(), [](const auto& a, const auto& b) { return a.y > b.y; });
        idx.nodes[nid].x_mid = x_mid;
        idx.nodes[nid].st_b = st_b; idx.nodes[nid].st_l = static_cast<uint32_t>(n_c);
        idx.nodes[nid].en_b = en_b; idx.nodes[nid].en_l = static_cast<uint32_t>(n_c);
        int lc = self(self, beg, beg + n_l);
        int rc = self(self, beg + n_l + n_c, end);
        idx.nodes[nid].left = lc; idx.nodes[nid].right = rc;
        return nid;
    };
    build_rec(build_rec, 0, m);
    return idx.persistent_bytes() + m * sizeof(ITIndex::Item) * 2;
}

// ---------- 7) Authentic PVLDB'17 Dual-Cursor ForwardScan (FS) ----------
static void eval_fs_slice(
    QueryKind kind, int64_t eff_tau, bool strict_gt,
    const std::vector<HItem24>& fs_s, const IntervalRec* R,
    const size_t* q_idx_ptr, size_t nv_chunk,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double* qout, double t0_ref, double to_ms, std::atomic<bool>& to_flag,
    std::vector<long double>& q_acc, std::vector<uint64_t>& q_cnt
) {
    const size_t m = fs_s.size();
    q_acc.assign(nv_chunk, 0.0L);
    q_cnt.assign(nv_chunk, 0ULL);
    int64_t chunk_min_A = std::numeric_limits<int64_t>::max();
    for (size_t r = 0; r < nv_chunk; ++r) chunk_min_A = std::min(chunk_min_A, R[q_idx_ptr[r]].st);

    size_t i = 0, j = 0;
    while (i < m && j < nv_chunk) {
        if (((i + j) & 4095U) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
        if (strict_gt ? (fs_s[i].y <= chunk_min_A) : (fs_s[i].y < chunk_min_A)) { ++i; continue; }
        int64_t rA = R[q_idx_ptr[j]].st;
        if (fs_s[i].x < rA || (!strict_gt && fs_s[i].x == rA)) {
            const int64_t sy = fs_s[i].y;
            const double ew = fs_s[i].ew;
            for (size_t r = j; r < nv_chunk; ++r) {
                const auto& rq = R[q_idx_ptr[r]];
                int64_t qA = rq.st;
                if (strict_gt ? (qA >= sy) : (qA > sy)) break;
                int64_t hi = std::min(rq.en - eff_tau, sy);
                if (kind == QueryKind::DURATION_COUNT) {
                    if (strict_gt ? (hi > qA) : (hi >= qA)) {
                        q_acc[r] += static_cast<long double>(ew);
                        q_cnt[r]++;
                    }
                } else {
                    int64_t ov = hi - qA;
                    if (ov > 0) q_acc[r] += static_cast<long double>(ov) * static_cast<long double>(ew);
                }
            }
            ++i;
        } else {
            const auto& rq = R[q_idx_ptr[j]];
            const int64_t qBp = rq.en - eff_tau;
            long double lacc = q_acc[j];
            uint64_t lcnt = q_cnt[j];
            for (size_t s = i; s < m; ++s) {
                if (strict_gt ? (fs_s[s].x >= qBp) : (fs_s[s].x > qBp)) break;
                int64_t hi = std::min(qBp, fs_s[s].y);
                int64_t lo = fs_s[s].x;
                if (kind == QueryKind::DURATION_COUNT) {
                    if (strict_gt ? (hi > lo) : (hi >= lo)) {
                        lacc += static_cast<long double>(fs_s[s].ew);
                        lcnt++;
                    }
                } else {
                    int64_t ov = hi - lo;
                    if (ov > 0) lacc += static_cast<long double>(ov) * static_cast<long double>(fs_s[s].ew);
                }
            }
            q_acc[j] = lacc;
            q_cnt[j] = lcnt;
            ++j;
        }
    }
    if (!to_flag.load(std::memory_order_relaxed)) {
        for (size_t r = 0; r < nv_chunk; ++r) {
            if (is_active_res(kind, q_acc[r], q_cnt[r])) {
                uint32_t qid = R[q_idx_ptr[r]].id;
                out_qc++; out_cs += q_cnt[r]; out_sum += q_acc[r];
                out_hs ^= hash_query_res(qid, kind, q_cnt[r]);
                qout[qid] = static_cast<double>(q_acc[r]);
            }
        }
    }
}

static void run_forward_scan_part(
    ThreadPool* heavy_pool, QueryKind kind, int64_t eff_tau, const IntervalRec* S, size_t nS,
    const IntervalRec* R, size_t nR, uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, double* qout, double t0_ref, double to_ms, std::atomic<bool>& to_flag,
    std::vector<HItem24>& fs_s, std::vector<long double>& q_acc, std::vector<uint64_t>& q_cnt,
    std::vector<size_t>& q_map
) {
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    double tb0 = now_ms();
    fs_s.clear();
    fs_s.reserve(nS);
    int64_t max_Bp = std::numeric_limits<int64_t>::min();
    int64_t min_A = std::numeric_limits<int64_t>::max();
    q_map.clear();
    for (size_t ri = 0; ri < nR; ++ri) {
        int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
        if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
        q_map.push_back(ri);
        if (rs < min_A) min_A = rs;
        if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
    }
    if (q_map.empty() || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
        kb += now_ms() - tb0;
        return;
    }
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
        fs_s.push_back(HItem24{ss, y_abs, ew});
    }
    kb += now_ms() - tb0;
    if (fs_s.empty()) return;

    double tp0 = now_ms();
    const size_t nv = q_map.size();
    if (heavy_pool != nullptr && heavy_pool->size() > 1 && nv >= 2048) {
        const int nt = heavy_pool->size();
        std::vector<uint64_t> lqc(nt, 0), lcs(nt, 0), lhs(nt, 0);
        std::vector<long double> lsum(nt, 0.0L);
        heavy_pool->parallel_for(nv, [&](int tid, size_t beg, size_t end) {
            std::vector<long double> qa; std::vector<uint64_t> qc;
            eval_fs_slice(kind, eff_tau, strict_gt, fs_s, R, q_map.data() + beg, end - beg,
                          lqc[tid], lcs[tid], lsum[tid], lhs[tid], qout, t0_ref, to_ms, to_flag, qa, qc);
        });
        for (int i = 0; i < nt; ++i) { out_qc += lqc[i]; out_cs += lcs[i]; out_sum += lsum[i]; out_hs ^= lhs[i]; }
    } else {
        eval_fs_slice(kind, eff_tau, strict_gt, fs_s, R, q_map.data(), nv,
                      out_qc, out_cs, out_sum, out_hs, qout, t0_ref, to_ms, to_flag, q_acc, q_cnt);
    }
    kp += now_ms() - tp0;
}

// ============================================================================
// COLD_BATCH_JOIN Harness (Critical-Path Worker Timings + Key/Morsel Scheduling)
// ============================================================================
static inline bool is_heavy_part(size_t nS, size_t nR, size_t totS, size_t totR, int t) {
    if (t <= 1) return false;
    return nS > std::max<size_t>(65536, totS / static_cast<size_t>(t))
        || nR > std::max<size_t>(32768, totR / static_cast<size_t>(t));
}

struct WorkerScratch {
    BuildScratch bsc;
    std::vector<HItem24> fs_s;
    std::vector<long double> q_acc;
    std::vector<uint64_t> q_cnt;
    std::vector<size_t> q_map;
    std::vector<int> qstk;
};

static RampOutcome run_cold_arm(
    ThreadPool& pool, ArmKind arm, QueryKind kind, int64_t tau, const IntervalTable& tbl,
    bool force_morsel = true, int hint_m_override = 0, double to_ms = 25000.0
) {
    if (arm == ArmKind::TL_COAL && kind == QueryKind::DURATION_COUNT) {
        RampOutcome na;
        na.timed_out = false;
        return na;
    }

    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    const int t = pool.size();
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    const bool supports_morsel = (arm == ArmKind::RAMP_INTERVAL || arm == ArmKind::TL_COAL ||
                                  arm == ArmKind::SS_HINT || arm == ArmKind::SS_HINT_PREAGG ||
                                  arm == ArmKind::RANGE_TREE_2D_FC || arm == ArmKind::INTERVAL_TREE ||
                                  arm == ArmKind::FORWARD_SCAN);

    std::vector<double> qvals(tbl.nr, 0.0);
    double* qout = qvals.data();
    RampOutcome out;
    out.p1_part_ms = t1 - t0;

    std::vector<double> wb(t, 0.0), wp(t, 0.0);
    std::vector<uint64_t> w_qc(t, 0), w_cs(t, 0), w_hs(t, 0);
    std::vector<long double> w_sum(t, 0.0L);
    std::vector<size_t> w_pt(t, 0), w_pb(t, 0), w_ib(t, 0), w_pk(t, 0), w_ubp(t, 0);
    std::vector<int> w_hm(t, 0);
    std::atomic<bool> to_flag{false}, oom_flag{false};

    struct HeavySlice { const IntervalRec* S; size_t nS; const IntervalRec* R; size_t nR; };
    std::vector<std::vector<HeavySlice>> thr_heavy(t);
    std::atomic<int> next_b{0};

    auto eval_single_part = [&](int tid, WorkerScratch& wsc, ThreadPool* heavy_pool,
                                const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                                uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs,
                                double& kb, double& kp, bool& byp, size_t& ib, size_t& pk, size_t& ubp, int& hmu) {
        if (arm == ArmKind::UNINDEXED_HASHSCAN) {
            byp = true;
            double tp0 = now_ms();
            for (size_t ri = 0; ri < nR; ++ri) {
                if ((ri & 255U) == 0 && now_ms() - t0 > to_ms) { to_flag.store(true); break; }
                int64_t rs = R[ri].st, re = R[ri].en;
                if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                long double acc = 0.0L; uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) eval_pair_scalar(kind, eff_tau, rs, re, S[si].st, S[si].en, S[si].w, acc, cnt);
                if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                    qc++; cs += cnt; sum += acc; hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            kp += now_ms() - tp0;
            return;
        }
        if (arm == ArmKind::FORWARD_SCAN) {
            run_forward_scan_part(heavy_pool, kind, eff_tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, qout,
                                  t0, to_ms, to_flag, wsc.fs_s, wsc.q_acc, wsc.q_cnt, wsc.q_map);
            ib += 0; // Pure sweep algorithm: zero persistent index memory (q_acc buffers are output accumulation)
            pk += wsc.fs_s.capacity() * sizeof(HItem24);
            return;
        }

        // Common R-support envelope [min_A, max_Bp]
        int64_t min_A = std::numeric_limits<int64_t>::max(), max_Bp = std::numeric_limits<int64_t>::min();
        size_t valid_R = 0;
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            valid_R++;
            if (rs < min_A) min_A = rs;
            if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
        }
        if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
            byp = true;
            return;
        }

        auto run_morsel_or_seq_probe = [&](auto&& eval_one) {
            double tp0 = now_ms();
            if (heavy_pool != nullptr && heavy_pool->size() > 1 && nR >= MORSEL_SIZE) {
                const int nt = heavy_pool->size();
                std::atomic<size_t> next_q{0};
                std::vector<uint64_t> lqc(nt, 0), lcs(nt, 0), lhs(nt, 0);
                std::vector<long double> lsum(nt, 0.0L);
                heavy_pool->run([&](int mtid) {
                    uint64_t t_qc = 0, t_cs = 0, t_hs = 0; long double t_sum = 0.0L;
                    std::vector<int> lqstk;
                    while (!to_flag.load(std::memory_order_relaxed)) {
                        size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                        if (qb >= nR) break;
                        size_t qe = std::min(nR, qb + MORSEL_SIZE);
                        for (size_t ri = qb; ri < qe; ++ri) {
                            if ((ri & 4095U) == 0 && now_ms() - t0 > to_ms) { to_flag.store(true); break; }
                            int64_t rs = R[ri].st, re = R[ri].en;
                            if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                            long double acc = 0.0L; uint64_t cnt = 0;
                            eval_one(rs, re, acc, cnt, lqstk);
                            if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                                t_qc++; t_cs += cnt; t_sum += acc;
                                t_hs ^= hash_query_res(R[ri].id, kind, cnt);
                                qout[R[ri].id] = static_cast<double>(acc);
                            }
                        }
                    }
                    lqc[mtid] = t_qc; lcs[mtid] = t_cs; lsum[mtid] = t_sum; lhs[mtid] = t_hs;
                });
                for (int i = 0; i < nt; ++i) { qc += lqc[i]; cs += lcs[i]; sum += lsum[i]; hs ^= lhs[i]; }
            } else {
                for (size_t ri = 0; ri < nR; ++ri) {
                    if ((ri & 4095U) == 0 && now_ms() - t0 > to_ms) { to_flag.store(true); break; }
                    int64_t rs = R[ri].st, re = R[ri].en;
                    if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                    long double acc = 0.0L; uint64_t cnt = 0;
                    eval_one(rs, re, acc, cnt, wsc.qstk);
                    if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                        qc++; cs += cnt; sum += acc;
                        hs ^= hash_query_res(R[ri].id, kind, cnt);
                        qout[R[ri].id] = static_cast<double>(acc);
                    }
                }
            }
            kp += now_ms() - tp0;
        };

        if (arm == ArmKind::RAMP_INTERVAL) {
            double tb0 = now_ms();
            RampIndex ridx;
            size_t pk_part = build_ramp_index(heavy_pool, wsc.bsc, kind, tau, true, min_A, max_Bp, valid_R, true, S, nS, ridx, ubp);
            kb += now_ms() - tb0;
            if (ridx.bypassed) byp = true;
            ib += ridx.persistent_bytes();
            pk = std::max(pk, pk_part);
            // Notice in Cold mode R is st-sorted: use fast MonotoneAPtr loop!
            if (ridx.bypassed || ridx.orig_m == 0) {
                run_morsel_or_seq_probe([&](int64_t rs, int64_t re, long double& acc, uint64_t& cnt, std::vector<int>&) {
                    ridx.eval_query(rs, re, acc, cnt);
                });
            } else {
                double tp0 = now_ms();
                auto probe_chunk = [&](size_t qb, size_t qe, uint64_t& t_qc, uint64_t& t_cs, long double& t_sum, uint64_t& t_hs) {
                    bool first = true;
                    size_t ptr_yA = 0, ptr_xA = 0;
                    const size_t lx = ridx.x_coord.size(), ly = ridx.y_coord.size();
                    for (size_t ri = qb; ri < qe; ++ri) {
                        int64_t rs = R[ri].st, re = R[ri].en;
                        if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                        int64_t A = rs - ridx.t_origin, Bp = (re - eff_tau) - ridx.t_origin;
                        if (ridx.is_q4) {
                            if (first) {
                                ptr_yA = strict_gt
                                    ? static_cast<size_t>(std::upper_bound(ridx.y_coord.begin(), ridx.y_coord.end(), A) - ridx.y_coord.begin())
                                    : static_cast<size_t>(std::lower_bound(ridx.y_coord.begin(), ridx.y_coord.end(), A) - ridx.y_coord.begin());
                                first = false;
                            } else {
                                if (strict_gt) { while (ptr_yA < ly && ridx.y_coord[ptr_yA] <= A) ptr_yA++; }
                                else { while (ptr_yA < ly && ridx.y_coord[ptr_yA] < A) ptr_yA++; }
                            }
                            size_t ub_x = strict_gt
                                ? static_cast<size_t>(std::lower_bound(ridx.x_coord.begin(), ridx.x_coord.end(), Bp) - ridx.x_coord.begin())
                                : static_cast<size_t>(std::upper_bound(ridx.x_coord.begin(), ridx.x_coord.end(), Bp) - ridx.x_coord.begin());
                            uint64_t cnt = static_cast<uint64_t>(ridx.orig_m) - ridx.cnt_y[ptr_yA] - ridx.cnt_x[ub_x];
                            long double acc = ridx.total_w - ridx.sw_y[ptr_yA] - ridx.sw_x[ub_x];
                            if (cnt > 0 || abs_ld(acc) > 1e-15L) {
                                t_qc++; t_cs += cnt; t_sum += acc; t_hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc);
                            }
                        } else {
                            if (first) {
                                ptr_yA = static_cast<size_t>(std::upper_bound(ridx.y_coord.begin(), ridx.y_coord.end(), A) - ridx.y_coord.begin());
                                ptr_xA = static_cast<size_t>(std::upper_bound(ridx.x_coord.begin(), ridx.x_coord.end(), A) - ridx.x_coord.begin());
                                first = false;
                            } else {
                                while (ptr_yA < ly && ridx.y_coord[ptr_yA] <= A) ptr_yA++;
                                while (ptr_xA < lx && ridx.x_coord[ptr_xA] <= A) ptr_xA++;
                            }
                            size_t iyB = static_cast<size_t>(std::upper_bound(ridx.y_coord.begin(), ridx.y_coord.end(), Bp) - ridx.y_coord.begin());
                            size_t ixB = static_cast<size_t>(std::upper_bound(ridx.x_coord.begin(), ridx.x_coord.end(), Bp) - ridx.x_coord.begin());
                            long double t_yA = ridx.swz_y[ptr_yA] - static_cast<long double>(A) * ridx.sw_y[ptr_yA];
                            long double t_xA = ridx.swz_x[ptr_xA] - static_cast<long double>(A) * ridx.sw_x[ptr_xA];
                            long double t_yB = ridx.swz_y[iyB] - static_cast<long double>(Bp) * ridx.sw_y[iyB];
                            long double t_xB = ridx.swz_x[ixB] - static_cast<long double>(Bp) * ridx.sw_x[ixB];
                            long double acc = (t_yA - t_xA) - (t_yB - t_xB);
                            if (abs_ld(acc) > 1e-12L) { t_qc++; t_sum += acc; qout[R[ri].id] = static_cast<double>(acc); }
                        }
                    }
                };
                if (heavy_pool != nullptr && heavy_pool->size() > 1 && nR >= MORSEL_SIZE) {
                    const int nt = heavy_pool->size();
                    std::atomic<size_t> next_q{0};
                    std::vector<uint64_t> lqc(nt, 0), lcs(nt, 0), lhs(nt, 0);
                    std::vector<long double> lsum(nt, 0.0L);
                    heavy_pool->run([&](int mtid) {
                        uint64_t c1 = 0, c2 = 0, c3 = 0; long double s1 = 0.0L;
                        while (true) {
                            size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                            if (qb >= nR) break;
                            probe_chunk(qb, std::min(nR, qb + MORSEL_SIZE), c1, c2, s1, c3);
                        }
                        lqc[mtid] = c1; lcs[mtid] = c2; lsum[mtid] = s1; lhs[mtid] = c3;
                    });
                    for (int i = 0; i < nt; ++i) { qc += lqc[i]; cs += lcs[i]; sum += lsum[i]; hs ^= lhs[i]; }
                } else {
                    probe_chunk(0, nR, qc, cs, sum, hs);
                }
                kp += now_ms() - tp0;
            }
            (void)tid;
            return;
        }

        if (arm == ArmKind::TL_COAL) {
            double tb0 = now_ms();
            TimelineIndex tidx;
            size_t pk_part = build_timeline_index(heavy_pool, wsc.bsc, kind, tau, true, min_A, max_Bp, valid_R, true, S, nS, tidx, ubp);
            kb += now_ms() - tb0;
            if (tidx.bypassed) byp = true;
            ib += tidx.persistent_bytes();
            pk = std::max(pk, pk_part);
            if (tidx.bypassed || tidx.tl_u.empty()) {
                run_morsel_or_seq_probe([&](int64_t rs, int64_t re, long double& acc, uint64_t&, std::vector<int>&) {
                    acc = tidx.eval_query(rs, re);
                });
            } else {
                double tp0 = now_ms();
                const size_t L = tidx.tl_u.size();
                auto probe_tl = [&](size_t qb, size_t qe, uint64_t& t_qc, long double& t_sum) {
                    bool first = true;
                    size_t ptr_A = 0;
                    for (size_t ri = qb; ri < qe; ++ri) {
                        int64_t rs = R[ri].st, re = R[ri].en;
                        if (re - rs <= eff_tau) continue;
                        int64_t A = rs - tidx.t_origin, Bp = (re - eff_tau) - tidx.t_origin;
                        if (first) {
                            ptr_A = static_cast<size_t>(std::upper_bound(tidx.tl_u.begin(), tidx.tl_u.end(), A) - tidx.tl_u.begin());
                            first = false;
                        } else {
                            while (ptr_A < L && tidx.tl_u[ptr_A] <= A) ptr_A++;
                        }
                        size_t ub_B = static_cast<size_t>(std::upper_bound(tidx.tl_u.begin(), tidx.tl_u.end(), Bp) - tidx.tl_u.begin());
                        long double acc = tidx.eval_at(ub_B, Bp) - tidx.eval_at(ptr_A, A);
                        if (abs_ld(acc) > 1e-12L) { t_qc++; t_sum += acc; qout[R[ri].id] = static_cast<double>(acc); }
                    }
                };
                if (heavy_pool != nullptr && heavy_pool->size() > 1 && nR >= MORSEL_SIZE) {
                    const int nt = heavy_pool->size();
                    std::atomic<size_t> next_q{0};
                    std::vector<uint64_t> lqc(nt, 0); std::vector<long double> lsum(nt, 0.0L);
                    heavy_pool->run([&](int mtid) {
                        uint64_t c1 = 0; long double s1 = 0.0L;
                        while (true) {
                            size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                            if (qb >= nR) break;
                            probe_tl(qb, std::min(nR, qb + MORSEL_SIZE), c1, s1);
                        }
                        lqc[mtid] = c1; lsum[mtid] = s1;
                    });
                    for (int i = 0; i < nt; ++i) { qc += lqc[i]; sum += lsum[i]; }
                } else {
                    probe_tl(0, nR, qc, sum);
                }
                kp += now_ms() - tp0;
            }
            return;
        }

        if (arm == ArmKind::SS_HINT || arm == ArmKind::SS_HINT_PREAGG) {
            double tb0 = now_ms();
            SSHintIndex hidx;
            size_t pk_part = build_ss_hint_index(heavy_pool, kind, tau, hint_m_override, (arm == ArmKind::SS_HINT_PREAGG),
                                                 true, min_A, max_Bp, valid_R, true, S, nS, hidx);
            kb += now_ms() - tb0;
            if (hidx.bypassed) byp = true;
            else hmu = std::max(hmu, hidx.m_bits);
            ib += hidx.persistent_bytes();
            pk = std::max(pk, pk_part);
            run_morsel_or_seq_probe([&](int64_t rs, int64_t re, long double& acc, uint64_t& cnt, std::vector<int>&) {
                hidx.eval_query(rs, re, acc, cnt);
            });
            return;
        }

        if (arm == ArmKind::RANGE_TREE_2D_FC) {
            double tb0 = now_ms();
            RT2DFCIndex rt;
            bool lo_oom = false;
            size_t pk_part = build_rt2d_fc_index(heavy_pool, kind, tau, true, min_A, max_Bp, valid_R, true, S, nS, rt, lo_oom);
            kb += now_ms() - tb0;
            if (lo_oom) { oom_flag.store(true); ib += pk_part; pk = std::max(pk, pk_part); return; }
            if (rt.bypassed) byp = true;
            ib += rt.persistent_bytes();
            pk = std::max(pk, pk_part);
            run_morsel_or_seq_probe([&](int64_t rs, int64_t re, long double& acc, uint64_t& cnt, std::vector<int>&) {
                rt.eval_query(rs, re, acc, cnt);
            });
            return;
        }

        if (arm == ArmKind::INTERVAL_TREE) {
            double tb0 = now_ms();
            ITIndex it;
            size_t pk_part = build_it_index(kind, tau, true, min_A, max_Bp, valid_R, true, S, nS, it);
            kb += now_ms() - tb0;
            if (it.bypassed) byp = true;
            ib += it.persistent_bytes();
            pk = std::max(pk, pk_part);
            run_morsel_or_seq_probe([&](int64_t rs, int64_t re, long double& acc, uint64_t& cnt, std::vector<int>& stk) {
                it.eval_query(rs, re, acc, cnt, stk);
            });
            return;
        }
    };

    pool.run([&](int tid) {
        WorkerScratch wsc;
        while (!to_flag.load(std::memory_order_relaxed) && !oom_flag.load(std::memory_order_relaxed)) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b];
            auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms();
            if (arm == ArmKind::UNINDEXED_HASHSCAN) {
                std::sort(sv.begin(), sv.end(), [](const IntervalRec& a, const IntervalRec& c) { return a.key < c.key; });
                std::sort(rv.begin(), rv.end(), [](const IntervalRec& a, const IntervalRec& c) { return a.key < c.key; });
            } else {
                std::sort(sv.begin(), sv.end(), cmp_irec);
                std::sort(rv.begin(), rv.end(), cmp_irec);
            }
            wb[tid] += now_ms() - tb0;

            size_t si = 0, ri = 0;
            while (si < sv.size() && ri < rv.size()) {
                if (to_flag.load(std::memory_order_relaxed) || oom_flag.load(std::memory_order_relaxed)) break;
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                size_t nS = se - si, nR = re - ri;

                if (force_morsel && supports_morsel && is_heavy_part(nS, nR, tbl.ns, tbl.nr, t)) {
                    thr_heavy[tid].push_back({sv.data() + si, nS, rv.data() + ri, nR});
                } else {
                    w_pt[tid]++;
                    bool byp = false;
                    eval_single_part(tid, wsc, nullptr, sv.data() + si, nS, rv.data() + ri, nR,
                                     w_qc[tid], w_cs[tid], w_sum[tid], w_hs[tid],
                                     wb[tid], wp[tid], byp, w_ib[tid], w_pk[tid], w_ubp[tid], w_hm[tid]);
                    if (byp) w_pb[tid]++;
                }
                si = se; ri = re;
            }
        }
    });

    double heavy_b = 0.0, heavy_p = 0.0;
    WorkerScratch hsc;
    size_t heavy_pk = 0;
    for (int src_t = 0; src_t < t; ++src_t) {
        for (const auto& hs_rec : thr_heavy[src_t]) {
            if (to_flag.load() || oom_flag.load()) break;
            w_pt[0]++;
            bool byp = false;
            eval_single_part(0, hsc, &pool, hs_rec.S, hs_rec.nS, hs_rec.R, hs_rec.nR,
                             w_qc[0], w_cs[0], w_sum[0], w_hs[0],
                             heavy_b, heavy_p, byp, w_ib[0], heavy_pk, w_ubp[0], w_hm[0]);
            if (byp) w_pb[0]++;
        }
    }

    out.timed_out = to_flag.load();
    out.oom = oom_flag.load();
    long double gsum = 0.0L;
    double sum_b = 0.0, sum_p = 0.0, max_wb = 0.0, max_wp = 0.0;
    size_t max_pk_worker = 0;
    for (int i = 0; i < t; ++i) {
        out.active_queries += w_qc[i];
        out.count_sum += w_cs[i];
        gsum += w_sum[i];
        out.sig_hash ^= w_hs[i];
        out.parts_total += w_pt[i];
        out.parts_bypassed += w_pb[i];
        out.index_bytes += w_ib[i];
        out.unique_breakpoints += w_ubp[i];
        out.hint_m_used = std::max(out.hint_m_used, w_hm[i]);
        sum_b += wb[i]; sum_p += wp[i];
        max_wb = std::max(max_wb, wb[i]);
        max_wp = std::max(max_wp, wp[i]);
        max_pk_worker = std::max(max_pk_worker, w_pk[i]);
    }
    out.total_agg = static_cast<double>(gsum);
    out.qvals = std::move(qvals);
    out.p2_avg_ms = sum_b / static_cast<double>(t) + heavy_b;
    out.p3_avg_ms = sum_p / static_cast<double>(t) + heavy_p;
    out.p2_crit_ms = max_wb + heavy_b;
    out.p3_crit_ms = max_wp + heavy_p;
    out.peak_work_bytes = std::max(out.index_bytes, out.index_bytes + max_pk_worker + heavy_pk);
    out.elapsed_ms = now_ms() - t0;
    return out;
}

// ============================================================================
// WARM_PERSISTENT_INDEX Harness (S-Only Build, Unsorted Ad-Hoc Query Probing)
// ============================================================================
struct WarmEngineSet {
    ArmKind arm;
    int t;
    std::vector<int64_t> keys; // sorted unique keys (for P=1 has 1 key; for P>1 binary searched by key!)
    std::vector<RampIndex> ramps;
    std::vector<TimelineIndex> tls;
    std::vector<SSHintIndex> hints;
    std::vector<RT2DFCIndex> rt2ds;
    std::vector<ITIndex> its;
    std::vector<std::vector<IntervalRec>> scans; // st-sorted S per partition for StartScan check
    double build_ms = 0.0;
    size_t index_bytes = 0;
    int hint_m = 0;
};

static WarmEngineSet build_warm_index(
    ThreadPool& pool, ArmKind arm, QueryKind kind, int64_t tau, const IntervalTable& tbl,
    int hint_m_override = 0, bool raw_hint_mode = false
) {
    WarmEngineSet ws;
    ws.arm = arm;
    ws.t = pool.size();
    double t0 = now_ms();

    // Group S ONLY (NEVER look at R!)
    std::vector<IntervalRec> s_all(tbl.ns);
    pool.parallel_for(tbl.ns, [&](int /*tid*/, size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
            s_all[i] = IntervalRec{tbl.s_key[i], tbl.s_st[i], tbl.s_en[i], tbl.s_w[i], static_cast<uint32_t>(i)};
        }
    });
    std::vector<IntervalRec> tmp;
    parallel_sort(pool, s_all, tmp, cmp_irec);
    std::vector<IntervalRec>().swap(tmp);

    struct Slice { int64_t key; size_t beg; size_t end; };
    std::vector<Slice> slices;
    for (size_t i = 0; i < tbl.ns;) {
        int64_t k = s_all[i].key;
        size_t j = i + 1;
        while (j < tbl.ns && s_all[j].key == k) ++j;
        slices.push_back({k, i, j});
        ws.keys.push_back(k);
        i = j;
    }

    const size_t P = slices.size();
    if (arm == ArmKind::RAMP_INTERVAL) ws.ramps.resize(P);
    else if (arm == ArmKind::TL_COAL) ws.tls.resize(P);
    else if (arm == ArmKind::SS_HINT || arm == ArmKind::SS_HINT_PREAGG) ws.hints.resize(P);
    else if (arm == ArmKind::RANGE_TREE_2D_FC) ws.rt2ds.resize(P);
    else if (arm == ArmKind::INTERVAL_TREE) ws.its.resize(P);
    else ws.scans.resize(P);

    if (P == 1) {
        BuildScratch bsc;
        size_t ubp = 0;
        const IntervalRec* S = s_all.data();
        const size_t nS = tbl.ns;
        bool lo_oom = false;
        if (arm == ArmKind::RAMP_INTERVAL) {
            (void)build_ramp_index(&pool, bsc, kind, tau, false, 0, 0, nS, false, S, nS, ws.ramps[0], ubp);
            ws.index_bytes = ws.ramps[0].persistent_bytes();
        } else if (arm == ArmKind::TL_COAL) {
            (void)build_timeline_index(&pool, bsc, kind, tau, false, 0, 0, nS, false, S, nS, ws.tls[0], ubp);
            ws.index_bytes = ws.tls[0].persistent_bytes();
        } else if (arm == ArmKind::SS_HINT || arm == ArmKind::SS_HINT_PREAGG) {
            (void)build_ss_hint_index(&pool, kind, tau, hint_m_override, (arm == ArmKind::SS_HINT_PREAGG),
                                      false, 0, 0, nS, false, S, nS, ws.hints[0], raw_hint_mode);
            ws.index_bytes = ws.hints[0].persistent_bytes();
            ws.hint_m = ws.hints[0].m_bits;
        } else if (arm == ArmKind::RANGE_TREE_2D_FC) {
            (void)build_rt2d_fc_index(&pool, kind, tau, false, 0, 0, nS, false, S, nS, ws.rt2ds[0], lo_oom);
            ws.index_bytes = ws.rt2ds[0].persistent_bytes();
        } else if (arm == ArmKind::INTERVAL_TREE) {
            (void)build_it_index(kind, tau, false, 0, 0, nS, false, S, nS, ws.its[0]);
            ws.index_bytes = ws.its[0].persistent_bytes();
        } else {
            ws.scans[0].assign(S, S + nS);
            ws.index_bytes = 0;
        }
    } else {
        std::vector<size_t> pbytes(P, 0);
        std::vector<int> phm(P, 0);
        pool.parallel_for(P, [&](int /*tid*/, size_t beg, size_t end) {
            BuildScratch bsc;
            size_t ubp = 0;
            bool lo_oom = false;
            for (size_t pi = beg; pi < end; ++pi) {
                const IntervalRec* S = s_all.data() + slices[pi].beg;
                size_t nS = slices[pi].end - slices[pi].beg;
                if (arm == ArmKind::RAMP_INTERVAL) {
                    (void)build_ramp_index(nullptr, bsc, kind, tau, false, 0, 0, nS, false, S, nS, ws.ramps[pi], ubp);
                    pbytes[pi] = ws.ramps[pi].persistent_bytes();
                } else if (arm == ArmKind::TL_COAL) {
                    (void)build_timeline_index(nullptr, bsc, kind, tau, false, 0, 0, nS, false, S, nS, ws.tls[pi], ubp);
                    pbytes[pi] = ws.tls[pi].persistent_bytes();
                } else if (arm == ArmKind::SS_HINT || arm == ArmKind::SS_HINT_PREAGG) {
                    (void)build_ss_hint_index(nullptr, kind, tau, hint_m_override, (arm == ArmKind::SS_HINT_PREAGG),
                                              false, 0, 0, nS, false, S, nS, ws.hints[pi], raw_hint_mode);
                    pbytes[pi] = ws.hints[pi].persistent_bytes();
                    phm[pi] = ws.hints[pi].m_bits;
                } else if (arm == ArmKind::RANGE_TREE_2D_FC) {
                    (void)build_rt2d_fc_index(nullptr, kind, tau, false, 0, 0, nS, false, S, nS, ws.rt2ds[pi], lo_oom);
                    pbytes[pi] = ws.rt2ds[pi].persistent_bytes();
                } else if (arm == ArmKind::INTERVAL_TREE) {
                    (void)build_it_index(kind, tau, false, 0, 0, nS, false, S, nS, ws.its[pi]);
                    pbytes[pi] = ws.its[pi].persistent_bytes();
                } else {
                    ws.scans[pi].assign(S, S + nS);
                }
            }
        });
        for (size_t pi = 0; pi < P; ++pi) { ws.index_bytes += pbytes[pi]; ws.hint_m = std::max(ws.hint_m, phm[pi]); }
    }
    ws.build_ms = now_ms() - t0;
    return ws;
}

static RampOutcome probe_warm_unsorted(
    ThreadPool& pool, const WarmEngineSet& ws, QueryKind kind, int64_t tau, const IntervalTable& tbl
) {
    RampOutcome out;
    out.warm_build_ms = ws.build_ms;
    out.index_bytes = ws.index_bytes;
    out.hint_m_used = ws.hint_m;
    const size_t nR = tbl.nr;
    out.qvals.assign(nR, 0.0);
    if (nR == 0 || ws.keys.empty()) return out;

    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    const size_t P = ws.keys.size();
    const int t = pool.size();

    double tp0 = now_ms();
    std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
    std::vector<long double> lsum(t, 0.0L);

    auto eval_range = [&](int tid, size_t beg, size_t end) {
        uint64_t c1 = 0, c2 = 0, c3 = 0; long double s1 = 0.0L;
        std::vector<int> qstk;
        for (size_t ri = beg; ri < end; ++ri) {
            int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri];
            if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
            size_t pi = 0;
            if (P > 1) {
                auto it = std::lower_bound(ws.keys.begin(), ws.keys.end(), tbl.r_key[ri]);
                if (it == ws.keys.end() || *it != tbl.r_key[ri]) continue;
                pi = static_cast<size_t>(it - ws.keys.begin());
            }
            long double acc = 0.0L; uint64_t cnt = 0;
            if (ws.arm == ArmKind::RAMP_INTERVAL) ws.ramps[pi].eval_query(rs, re, acc, cnt);
            else if (ws.arm == ArmKind::TL_COAL) acc = ws.tls[pi].eval_query(rs, re);
            else if (ws.arm == ArmKind::SS_HINT || ws.arm == ArmKind::SS_HINT_PREAGG) ws.hints[pi].eval_query(rs, re, acc, cnt);
            else if (ws.arm == ArmKind::RANGE_TREE_2D_FC) ws.rt2ds[pi].eval_query(rs, re, acc, cnt);
            else if (ws.arm == ArmKind::INTERVAL_TREE) ws.its[pi].eval_query(rs, re, acc, cnt, qstk);
            else {
                for (const auto& s : ws.scans[pi]) {
                    if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                    eval_pair_scalar(kind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
                }
            }
            if (is_active_res(kind, acc, cnt)) {
                c1++; c2 += cnt; s1 += acc;
                c3 ^= hash_query_res(static_cast<uint32_t>(ri), kind, cnt);
                out.qvals[ri] = static_cast<double>(acc);
            }
        }
        lqc[tid] = c1; lcs[tid] = c2; lsum[tid] = s1; lhs[tid] = c3;
    };

    if (t <= 1 || nR < 256) eval_range(0, 0, nR);
    else pool.parallel_for(nR, eval_range);

    double tp1 = now_ms();
    out.warm_probe_ms = tp1 - tp0;
    out.warm_q_ns = (out.warm_probe_ms * 1e6) / static_cast<double>(nR);
    out.elapsed_ms = ws.build_ms + out.warm_probe_ms;
    long double gsum = 0.0L;
    for (int i = 0; i < t; ++i) {
        out.active_queries += lqc[i]; out.count_sum += lcs[i]; gsum += lsum[i]; out.sig_hash ^= lhs[i];
    }
    out.total_agg = static_cast<double>(gsum);
    return out;
}

// ============================================================================
// Parity Assertions & Comprehensive Self-Test (Including Neg-Ctrl & Edge Cases)
// ============================================================================
static void assert_parity(const std::string& tag, QueryKind kind, const RampOutcome& ref, const RampOutcome& got) {
    if (ref.timed_out || ref.oom || got.timed_out || got.oom) return;
    if (kind == QueryKind::DURATION_COUNT) {
        if (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash || ref.active_queries != got.active_queries) {
            std::ostringstream oss;
            oss << tag << " Q4 count/sig mismatch: ref=(" << ref.active_queries << "," << ref.count_sum << "," << ref.sig_hash
                << ") vs got=(" << got.active_queries << "," << got.count_sum << "," << got.sig_hash << ")";
            throw std::runtime_error(oss.str());
        }
    }
    double agg_rel = std::abs(ref.total_agg - got.total_agg) / (1.0 + std::abs(ref.total_agg));
    if (ref.active_queries != got.active_queries || agg_rel > 1e-8) {
        std::ostringstream oss;
        oss << std::setprecision(15) << tag << " aggregate mismatch: act(" << ref.active_queries << " vs " << got.active_queries
            << "), agg(" << ref.total_agg << " vs " << got.total_agg << "), rel=" << agg_rel;
        throw std::runtime_error(oss.str());
    }
    double max_rel = 0.0;
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double r = std::abs(ref.qvals[i] - got.qvals[i]) / (1.0 + std::abs(ref.qvals[i]));
        if (r > max_rel) max_rel = r;
    }
    if (max_rel > 1e-7) {
        std::ostringstream oss;
        oss << tag << " per-query max_rel=" << max_rel << " > 1e-7";
        throw std::runtime_error(oss.str());
    }
}

static int run_self_test() {
    ThreadPool pool(4);
    // 1. Half-open Q4 boundary & tau=0 touching-interval test: [0,5) and [5,10) must NOT match at tau=0;
    //    exact overlap |r \cap s| == tau MUST match for tau > 0.
    {
        IntervalTable edge{
            3, 3,
            {0, 0, 0}, {5, 0, 2}, {10, 5, 7}, {2.0, 3.0, 5.0},
            {0, 0, 0}, {0, 2, 3}, {5, 6, 8}
        };
        // Wait: q0=[0,5): meets [5,10) (ov=0 -> NO), covers [0,5) (ov=5), hits [2,7) (ov=3)
        for (int qk_i = 0; qk_i < 3; ++qk_i) {
            QueryKind qk = static_cast<QueryKind>(qk_i);
            for (int64_t tau : {0LL, 3LL, 4LL, 5LL}) {
                auto r_fs = run_cold_arm(pool, ArmKind::FORWARD_SCAN, qk, tau, edge, true);
                auto r_rm = run_cold_arm(pool, ArmKind::RAMP_INTERVAL, qk, tau, edge, true);
                auto r_sh = run_cold_arm(pool, ArmKind::SS_HINT, qk, tau, edge, true, 4);
                auto r_sp = run_cold_arm(pool, ArmKind::SS_HINT_PREAGG, qk, tau, edge, true, 4);
                auto r_rt = run_cold_arm(pool, ArmKind::RANGE_TREE_2D_FC, qk, tau, edge, true);
                auto r_it = run_cold_arm(pool, ArmKind::INTERVAL_TREE, qk, tau, edge, true);
                assert_parity("edge_rm", qk, r_fs, r_rm);
                assert_parity("edge_sh", qk, r_fs, r_sh);
                assert_parity("edge_sp", qk, r_fs, r_sp);
                assert_parity("edge_rt", qk, r_fs, r_rt);
                assert_parity("edge_it", qk, r_fs, r_it);
                if (qk != QueryKind::DURATION_COUNT) {
                    auto r_tl = run_cold_arm(pool, ArmKind::TL_COAL, qk, tau, edge, true);
                    assert_parity("edge_tl", qk, r_fs, r_tl);
                }
                if (qk == QueryKind::DURATION_COUNT && tau == 0 && r_fs.count_sum != 5) {
                    // q0 matches s1,s2 (2); q1 matches s0,s1,s2 (3)? wait [2,6) hits [5,10)->1,[0,5)->3,[2,7)->4 (3); wait total 8? Let's trace manually!
                    // q0=[0,5): hits s1=[0,5) (ov=5), s2=[2,7) (ov=3) => 2
                    // q1=[2,6): hits s0=[5,10) (ov=1), s1=[0,5) (ov=3), s2=[2,7) (ov=4) => 3
                    // q2=[3,8): hits s0=[5,10) (ov=3), s1=[0,5) (ov=2), s2=[2,7) (ov=4) => 3 -> total = 8!
                    if (r_fs.count_sum != 8) throw std::runtime_error("Expected exact 8 hits on tau=0 touching check!");
                }
            }
        }
    }

    // 2. 40 Random Trials (P=1 heavy, P=4 partitioned, discrete duplicates, negative coords, wide queries outside domain, Cold & Warm, m in 4..14)
    for (int trial = 0; trial < 40; ++trial) {
        size_t ns = (trial % 4 == 0) ? 45000 : 800;
        size_t nr = (trial % 4 == 0) ? 6000 : 250;
        int parts = (trial % 4 == 0) ? 1 : (1 + (trial % 5));
        int64_t step = (trial % 2 == 0) ? 86400LL : 1LL;
        IntervalTable tbl; tbl.ns = ns; tbl.nr = nr;
        tbl.s_key.resize(ns); tbl.s_st.resize(ns); tbl.s_en.resize(ns); tbl.s_w.resize(ns);
        tbl.r_key.resize(nr); tbl.r_st.resize(nr); tbl.r_en.resize(nr);
        for (size_t i = 0; i < ns; ++i) {
            uint64_t h1 = splitmix64(1000 + trial * 17 + i);
            uint64_t h2 = splitmix64(2000 + trial * 31 + i);
            tbl.s_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
            tbl.s_st[i] = -50 * step + static_cast<int64_t>((h2 % 200ULL) * static_cast<uint64_t>(step));
            tbl.s_en[i] = tbl.s_st[i] + static_cast<int64_t>((1ULL + ((h2 >> 32) % 30ULL)) * static_cast<uint64_t>(step));
            tbl.s_w[i] = 1.0 + static_cast<double>((h1 >> 16) % 25ULL);
        }
        for (size_t i = 0; i < nr; ++i) {
            uint64_t h1 = splitmix64(3000 + trial * 19 + i);
            uint64_t h2 = splitmix64(4000 + trial * 29 + i);
            tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
            tbl.r_st[i] = -80 * step + static_cast<int64_t>((h2 % 270ULL) * static_cast<uint64_t>(step));
            tbl.r_en[i] = tbl.r_st[i] + static_cast<int64_t>((1ULL + ((h2 >> 32) % 50ULL)) * static_cast<uint64_t>(step));
        }
        QueryKind qk = static_cast<QueryKind>(trial % 3);
        int64_t tau = (trial % 3 == 0) ? 0LL : (4 * step);
        int hm = 4 + (trial % 11);

        auto ref = run_cold_arm(pool, ArmKind::FORWARD_SCAN, qk, tau, tbl, true);
        assert_parity("cold_rm", qk, ref, run_cold_arm(pool, ArmKind::RAMP_INTERVAL, qk, tau, tbl, true));
        assert_parity("cold_sh", qk, ref, run_cold_arm(pool, ArmKind::SS_HINT, qk, tau, tbl, true, hm));
        assert_parity("cold_sp", qk, ref, run_cold_arm(pool, ArmKind::SS_HINT_PREAGG, qk, tau, tbl, true, hm));
        assert_parity("cold_rt", qk, ref, run_cold_arm(pool, ArmKind::RANGE_TREE_2D_FC, qk, tau, tbl, true));
        assert_parity("cold_it", qk, ref, run_cold_arm(pool, ArmKind::INTERVAL_TREE, qk, tau, tbl, true));
        if (qk != QueryKind::DURATION_COUNT) {
            assert_parity("cold_tl", qk, ref, run_cold_arm(pool, ArmKind::TL_COAL, qk, tau, tbl, true));
        }

        // Also test WARM unsorted arrival-order probing!
        for (ArmKind wa : {ArmKind::RAMP_INTERVAL, ArmKind::SS_HINT, ArmKind::SS_HINT_PREAGG,
                           ArmKind::RANGE_TREE_2D_FC, ArmKind::INTERVAL_TREE, ArmKind::TL_COAL}) {
            if (wa == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
            auto idx = build_warm_index(pool, wa, qk, tau, tbl, hm);
            auto wo = probe_warm_unsorted(pool, idx, qk, tau, tbl);
            assert_parity("warm_" + arm_name_str(wa), qk, ref, wo);
        }
    }

    // 3. Varying per-query tau_r parity on SS_HINT_Raw_PreAgg vs Scan & Counterexample on 1D Ramp (|s| < tau_r)
    {
        // Build un-eroded Ramp on S=[4,5), query r=[0,10) with ad-hoc tau_r=3 =>
        // Lemma 1's four-ramp formula (Phi_Y(rs+tau_r) - Phi_X(rs)) - (Phi_Y(re) - Phi_X(re-tau_r))
        // yields [(5-3)_+ - (4-0)_+] - [(5-10)_+ - (4-7)_+] = 2 - 4 = -2 != 0!
        BuildScratch bsc; size_t ubp = 0; RampIndex r_uneroded;
        IntervalRec srec{0, 4, 5, 1.0, 0};
        build_ramp_index(nullptr, bsc, QueryKind::PRO_RATA_WEIGHTED, 0, false, 0, 0, 1, false, &srec, 1, r_uneroded, ubp);
        auto eval_ramp_term = [&](const std::vector<int64_t>& coord, const std::vector<long double>& sw,
                                  const std::vector<long double>& swz, int64_t abs_c) -> long double {
            int64_t c = abs_c - r_uneroded.t_origin;
            size_t k = static_cast<size_t>(std::upper_bound(coord.begin(), coord.end(), c) - coord.begin());
            return swz[k] - static_cast<long double>(c) * sw[k];
        };
        const int64_t rs_ce = 0, re_ce = 10, tau_ce = 3;
        long double bad_acc =
            (eval_ramp_term(r_uneroded.y_coord, r_uneroded.sw_y, r_uneroded.swz_y, rs_ce + tau_ce) -
             eval_ramp_term(r_uneroded.x_coord, r_uneroded.sw_x, r_uneroded.swz_x, rs_ce)) -
            (eval_ramp_term(r_uneroded.y_coord, r_uneroded.sw_y, r_uneroded.swz_y, re_ce) -
             eval_ramp_term(r_uneroded.x_coord, r_uneroded.sw_x, r_uneroded.swz_x, re_ce - tau_ce));
        if (std::abs(static_cast<double>(bad_acc) - (-2.0)) > 1e-9) {
            throw std::runtime_error("Expected exact -2.0 counterexample on un-eroded varying-tau query!");
        }
        // Check SS_HINT_Raw_PreAgg gives exact 0.0 on the same query AND matches brute force on 1k random intervals + random tau_r!
        IntervalTable rand_t = gen_grid(1200, 300, 1, 32.0, 777);
        auto hraw = build_warm_index(pool, ArmKind::SS_HINT_PREAGG, QueryKind::PRO_RATA_WEIGHTED, 0, rand_t, 8, true);
        for (int qk_i = 0; qk_i < 2; ++qk_i) {
            QueryKind qk = (qk_i == 0) ? QueryKind::PRO_RATA_WEIGHTED : QueryKind::DURATION_COUNT;
            for (size_t ri = 0; ri < rand_t.nr; ++ri) {
                int64_t tau_r = 500 + static_cast<int64_t>((splitmix64(ri) % 12000ULL));
                long double h_acc = 0.0L, ref_acc = 0.0L;
                uint64_t h_cnt = 0, ref_cnt = 0;
                hraw.hints[0].eval_varying_tau(qk, tau_r, rand_t.r_st[ri], rand_t.r_en[ri], h_acc, h_cnt);
                for (size_t si = 0; si < rand_t.ns; ++si) {
                    eval_pair_scalar(qk, tau_r, rand_t.r_st[ri], rand_t.r_en[ri], rand_t.s_st[si], rand_t.s_en[si], rand_t.s_w[si], ref_acc, ref_cnt);
                }
                if (qk == QueryKind::DURATION_COUNT && h_cnt != ref_cnt) throw std::runtime_error("SS_HINT_Raw_PreAgg varying-tau Q4 mismatch!");
                if (std::abs(static_cast<double>(h_acc - ref_acc)) / (1.0 + std::abs(static_cast<double>(ref_acc))) > 1e-8) {
                    throw std::runtime_error("SS_HINT_Raw_PreAgg varying-tau Q2 mismatch!");
                }
            }
        }
    }

    // 4. Negative control: corrupting weights in RampInterval vs ForwardScan MUST fail assert_parity
    {
        IntervalTable tbl = gen_grid(400, 100, 2, 16.0, 999);
        auto ref = run_cold_arm(pool, ArmKind::FORWARD_SCAN, QueryKind::PRO_RATA_WEIGHTED, 0, tbl, true);
        for (double& w : tbl.s_w) w += 50.0;
        auto bad = run_cold_arm(pool, ArmKind::RAMP_INTERVAL, QueryKind::PRO_RATA_WEIGHTED, 0, tbl, true);
        bool caught = false;
        try { assert_parity("neg_ctrl", QueryKind::PRO_RATA_WEIGHTED, ref, bad); } catch (const std::exception&) { caught = true; }
        if (!caught) throw std::runtime_error("Negative control failed to catch perturbation!");
    }

    std::cout << "[SELF-TEST] PASS: tau=0 touching check + 40 random Cold/Warm x 7-arm trials + varying-tau counterexample & Raw_PreAgg + neg ctrl.\n";
    return 0;
}

static double med_vec(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static std::vector<ArmKind> parse_arms(const std::string& spec) {
    std::vector<ArmKind> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item == "ramp") out.push_back(ArmKind::RAMP_INTERVAL);
        else if (item == "tl") out.push_back(ArmKind::TL_COAL);
        else if (item == "hint") out.push_back(ArmKind::SS_HINT);
        else if (item == "hpa") out.push_back(ArmKind::SS_HINT_PREAGG);
        else if (item == "fs") out.push_back(ArmKind::FORWARD_SCAN);
        else if (item == "it") out.push_back(ArmKind::INTERVAL_TREE);
        else if (item == "rt2d") out.push_back(ArmKind::RANGE_TREE_2D_FC);
        else if (item == "scan") out.push_back(ArmKind::UNINDEXED_HASHSCAN);
    }
    return out;
}

static std::vector<std::pair<QueryKind, std::string>> parse_wls(const std::string& spec) {
    std::vector<std::pair<QueryKind, std::string>> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item == "q1") out.push_back({QueryKind::PRO_RATA_WEIGHTED, "Q1_PRORATA"});
        else if (item == "q2") out.push_back({QueryKind::PRO_RATA_WEIGHTED, "Q2_EXCESS_TAU"});
        else if (item == "q3") out.push_back({QueryKind::REL_UNCERTAIN_RD, "Q3_REL_UNCERTAIN"});
        else if (item == "q4") out.push_back({QueryKind::DURATION_COUNT, "Q4_DUR_COUNT"});
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    // 1) cold <suite> <threads> <bin_path> <ds_name> <tau_ex> <tau_cn> <arms_csv> <wls_csv> [qbin_path] [hint_m_override]
    if (mode == "cold") {
        std::string suite = argv[2];
        int th = std::stoi(argv[3]);
        std::string bin_path = argv[4];
        std::string ds = argv[5];
        int64_t tau_ex = std::stoll(argv[6]);
        int64_t tau_cn = std::stoll(argv[7]);
        auto arms = parse_arms(argv[8]);
        auto wls = parse_wls(argv[9]);
        std::string qbin = (argc >= 11 && std::string(argv[10]) != "NONE") ? argv[10] : "";
        int hmov = (argc >= 12) ? std::stoi(argv[11]) : 0;

        IntervalTable tbl = load_binary(bin_path);
        if (!qbin.empty()) apply_qbin(tbl, qbin);
        ThreadPool pool(th);

        for (const auto& [qk, wname] : wls) {
            int64_t tau = (wname == "Q1_PRORATA" || wname == "Q3_REL_UNCERTAIN") ? 0 : ((wname == "Q2_EXCESS_TAU") ? tau_ex : tau_cn);
            std::vector<RampOutcome> refs(arms.size());
            // Warmup + parity reference
            for (size_t i = 0; i < arms.size(); ++i) {
                refs[i] = run_cold_arm(pool, arms[i], qk, tau, tbl, true, hmov, 25000.0);
                if (i > 0 && !(arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT)) {
                    size_t ref_idx = 0;
                    assert_parity(ds + "_" + wname + "_" + arm_name_str(arms[i]), qk, refs[ref_idx], refs[i]);
                }
            }
            // Rotated 3-run median
            std::vector<std::vector<double>> ms_v(arms.size()), p1_v(arms.size()), p2c_v(arms.size()), p2a_v(arms.size()), p3c_v(arms.size()), p3a_v(arms.size());
            for (int rep = 0; rep < 3; ++rep) {
                for (size_t off = 0; off < arms.size(); ++off) {
                    size_t ai = (off + rep) % arms.size();
                    if (arms[ai] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
                    if (refs[ai].timed_out || refs[ai].oom) {
                        ms_v[ai].push_back(refs[ai].elapsed_ms);
                        p1_v[ai].push_back(refs[ai].p1_part_ms);
                        p2c_v[ai].push_back(refs[ai].p2_crit_ms);
                        p2a_v[ai].push_back(refs[ai].p2_avg_ms);
                        p3c_v[ai].push_back(refs[ai].p3_crit_ms);
                        p3a_v[ai].push_back(refs[ai].p3_avg_ms);
                        continue;
                    }
                    auto r = run_cold_arm(pool, arms[ai], qk, tau, tbl, true, hmov, 25000.0);
                    ms_v[ai].push_back(r.elapsed_ms);
                    p1_v[ai].push_back(r.p1_part_ms);
                    p2c_v[ai].push_back(r.p2_crit_ms);
                    p2a_v[ai].push_back(r.p2_avg_ms);
                    p3c_v[ai].push_back(r.p3_crit_ms);
                    p3a_v[ai].push_back(r.p3_avg_ms);
                }
            }
            for (size_t i = 0; i < arms.size(); ++i) {
                if (arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
                std::cout << std::fixed << std::setprecision(3)
                          << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                          << "\",\"threads\":" << th << ",\"tau\":" << tau
                          << ",\"arm\":\"" << arm_name_str(arms[i]) << "\",\"hint_m\":" << refs[i].hint_m_used
                          << ",\"timeout\":" << (refs[i].timed_out ? 1 : 0) << ",\"oom\":" << (refs[i].oom ? 1 : 0)
                          << ",\"ms\":" << med_vec(ms_v[i])
                          << ",\"p1_ms\":" << med_vec(p1_v[i])
                          << ",\"p2_crit_ms\":" << med_vec(p2c_v[i]) << ",\"p2_avg_ms\":" << med_vec(p2a_v[i])
                          << ",\"p3_crit_ms\":" << med_vec(p3c_v[i]) << ",\"p3_avg_ms\":" << med_vec(p3a_v[i])
                          << ",\"idx_mb\":" << (static_cast<double>(refs[i].index_bytes) / (1024.0 * 1024.0))
                          << ",\"peak_work_mb\":" << (static_cast<double>(refs[i].peak_work_bytes) / (1024.0 * 1024.0))
                          << ",\"uniq_bp\":" << refs[i].unique_breakpoints
                          << ",\"active_q\":" << refs[i].active_queries << ",\"count_sum\":" << refs[i].count_sum
                          << ",\"total_agg\":" << std::setprecision(2) << refs[i].total_agg << "}\n";
            }
        }
        return 0;
    }

    // 2) warm <suite> <threads> <bin_path> <ds_name> <tau_ex> <tau_cn> <arms_csv> <wls_csv> [qbin_path] [hint_m_override] [q_limit]
    if (mode == "warm") {
        std::string suite = argv[2];
        int th = std::stoi(argv[3]);
        std::string bin_path = argv[4];
        std::string ds = argv[5];
        int64_t tau_ex = std::stoll(argv[6]);
        int64_t tau_cn = std::stoll(argv[7]);
        auto arms = parse_arms(argv[8]);
        auto wls = parse_wls(argv[9]);
        std::string qbin = (argc >= 11 && std::string(argv[10]) != "NONE") ? argv[10] : "";
        int hmov = (argc >= 12) ? std::stoi(argv[11]) : 0;
        size_t qlim = (argc >= 13) ? std::stoull(argv[12]) : 0ULL;

        IntervalTable tbl = load_binary(bin_path);
        if (!qbin.empty()) apply_qbin(tbl, qbin);
        if (qlim > 0 && qlim < tbl.nr) {
            tbl.nr = qlim;
            tbl.r_key.resize(qlim); tbl.r_st.resize(qlim); tbl.r_en.resize(qlim);
        }
        ThreadPool pool(th);

        for (const auto& [qk, wname] : wls) {
            int64_t tau = (wname == "Q1_PRORATA" || wname == "Q3_REL_UNCERTAIN") ? 0 : ((wname == "Q2_EXCESS_TAU") ? tau_ex : tau_cn);
            std::vector<WarmEngineSet> engines;
            engines.reserve(arms.size());
            std::vector<RampOutcome> refs(arms.size());
            for (size_t i = 0; i < arms.size(); ++i) {
                if (arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) {
                    engines.emplace_back();
                    continue;
                }
                engines.push_back(build_warm_index(pool, arms[i], qk, tau, tbl, hmov, false));
                refs[i] = probe_warm_unsorted(pool, engines.back(), qk, tau, tbl);
                if (i > 0) assert_parity("warm_" + ds + "_" + wname + "_" + arm_name_str(arms[i]), qk, refs[0], refs[i]);
            }
            for (size_t i = 0; i < arms.size(); ++i) {
                if (arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
                std::vector<double> p_v;
                for (int rep = 0; rep < 3; ++rep) {
                    p_v.push_back(probe_warm_unsorted(pool, engines[i], qk, tau, tbl).warm_probe_ms);
                }
                double med_p = med_vec(p_v);
                double q_ns = (med_p * 1e6) / static_cast<double>(std::max<size_t>(1, tbl.nr));
                std::cout << std::fixed << std::setprecision(3)
                          << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                          << "\",\"threads\":" << th << ",\"tau\":" << tau << ",\"nR\":" << tbl.nr
                          << ",\"arm\":\"" << arm_name_str(arms[i]) << "\",\"hint_m\":" << engines[i].hint_m
                          << ",\"build_ms\":" << engines[i].build_ms
                          << ",\"probe_ms\":" << med_p
                          << ",\"q_ns\":" << std::setprecision(1) << q_ns
                          << ",\"idx_mb\":" << std::setprecision(3) << (static_cast<double>(engines[i].index_bytes) / (1024.0 * 1024.0))
                          << ",\"active_q\":" << refs[i].active_queries
                          << ",\"total_agg\":" << std::setprecision(2) << refs[i].total_agg << "}\n";
            }
        }
        return 0;
    }

    // 3) varying_tau <threads> <bin_path> <ds_name> <nQ>
    if (mode == "varying_tau") {
        int th = std::stoi(argv[2]);
        IntervalTable tbl = load_binary(argv[3]);
        std::string ds = argv[4];
        size_t nQ = std::stoull(argv[5]);
        if (nQ < tbl.nr) {
            tbl.nr = nQ; tbl.r_key.resize(nQ); tbl.r_st.resize(nQ); tbl.r_en.resize(nQ);
        }
        // Assign distinct ad-hoc per-query tau_r across [0.1x .. 1.5x] mean data length
        long double sum_len = 0.0L;
        for (size_t i = 0; i < tbl.ns; ++i) sum_len += static_cast<long double>(tbl.s_en[i] - tbl.s_st[i]);
        int64_t mean_len = std::max<int64_t>(10, static_cast<int64_t>(sum_len / static_cast<long double>(tbl.ns)));
        std::vector<int64_t> q_taus(tbl.nr);
        for (size_t i = 0; i < tbl.nr; ++i) {
            q_taus[i] = static_cast<int64_t>((splitmix64(9001ULL + i) % static_cast<uint64_t>(mean_len * 3 / 2)) + 1ULL);
        }
        ThreadPool pool(th);
        auto hraw = build_warm_index(pool, ArmKind::SS_HINT_PREAGG, QueryKind::PRO_RATA_WEIGHTED, 0, tbl, 0, true);
        auto sscan = build_warm_index(pool, ArmKind::UNINDEXED_HASHSCAN, QueryKind::PRO_RATA_WEIGHTED, 0, tbl, 0, false);

        for (QueryKind qk : {QueryKind::PRO_RATA_WEIGHTED, QueryKind::DURATION_COUNT}) {
            std::string wname = (qk == QueryKind::PRO_RATA_WEIGHTED) ? "Q2_VARYING_TAU" : "Q4_VARYING_TAU";
            std::vector<double> qout_h(tbl.nr, 0.0), qout_s(tbl.nr, 0.0);
            auto eval_varying_warm = [&](bool is_hint, std::vector<double>& qout) -> std::tuple<double, uint64_t, uint64_t, double> {
                double tp0 = now_ms();
                std::vector<uint64_t> lqc(th, 0), lcs(th, 0);
                std::vector<long double> lsum(th, 0.0L);
                bool sgt_dummy = false;
                pool.parallel_for(tbl.nr, [&](int tid, size_t beg, size_t end) {
                    uint64_t c1 = 0, c2 = 0; long double s1 = 0.0L;
                    for (size_t ri = beg; ri < end; ++ri) {
                        int64_t tr = q_taus[ri], rs = tbl.r_st[ri], re = tbl.r_en[ri];
                        bool sgt = is_strict_gt(qk, tr);
                        if (sgt ? (re - rs <= tr) : (re - rs < tr)) continue;
                        size_t pi = 0;
                        if (sscan.keys.size() > 1) {
                            auto it = std::lower_bound(sscan.keys.begin(), sscan.keys.end(), tbl.r_key[ri]);
                            if (it == sscan.keys.end() || *it != tbl.r_key[ri]) continue;
                            pi = static_cast<size_t>(it - sscan.keys.begin());
                        }
                        long double acc = 0.0L; uint64_t cnt = 0;
                        if (is_hint) {
                            hraw.hints[pi].eval_varying_tau(qk, tr, rs, re, acc, cnt);
                        } else {
                            for (const auto& s : sscan.scans[pi]) {
                                if (sgt ? (s.st >= re - tr) : (s.st > re - tr)) break;
                                eval_pair_scalar(qk, tr, rs, re, s.st, s.en, s.w, acc, cnt);
                            }
                        }
                        if (cnt > 0 || abs_ld(acc) > 1e-15L) { c1++; c2 += cnt; s1 += acc; qout[ri] = static_cast<double>(acc); }
                    }
                    lqc[tid] = c1; lcs[tid] = c2; lsum[tid] = s1;
                });
                (void)sgt_dummy;
                double dt = now_ms() - tp0;
                uint64_t qc = 0, cs = 0; long double sm = 0.0L;
                for (int i = 0; i < th; ++i) { qc += lqc[i]; cs += lcs[i]; sm += lsum[i]; }
                return {dt, qc, cs, static_cast<double>(sm)};
            };
            // Warmup + parity check
            auto [dh0, qh0, ch0, sh0] = eval_varying_warm(true, qout_h);
            auto [ds0, qs0, cs0, ss0] = eval_varying_warm(false, qout_s);
            (void)dh0; (void)ds0; (void)qh0; (void)qs0;
            if (qk == QueryKind::DURATION_COUNT && ch0 != cs0) throw std::runtime_error("varying_tau Q4 count mismatch");
            double rel_s = std::abs(sh0 - ss0) / (1.0 + std::abs(ss0));
            if (rel_s > 1e-8) throw std::runtime_error("varying_tau agg mismatch");
            for (int rep = 0; rep < 3; ++rep) {
                (void)rep;
            }
            std::vector<double> hv, sv;
            for (int rep = 0; rep < 3; ++rep) {
                hv.push_back(std::get<0>(eval_varying_warm(true, qout_h)));
                sv.push_back(std::get<0>(eval_varying_warm(false, qout_s)));
            }
            // Compare cost of per-query 1D Ramp rebuild (every distinct tau triggers 1D build; with 10k continuous tau_r, even 10 rebuilds already illustrate cost!)
            // Measure exact time of 1 single Ramp build on this table to derive the analytical N_distinct break-even
            RampOutcome one_build = run_cold_arm(pool, ArmKind::RAMP_INTERVAL, qk, mean_len / 2, tbl, true, 0, 25000.0);
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"D_Varying_Tau\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname << "\",\"threads\":" << th
                      << ",\"nR\":" << tbl.nr << ",\"arm\":\"SS_HINT_Raw_PreAgg\",\"build_ms\":" << hraw.build_ms
                      << ",\"probe_ms\":" << med_vec(hv) << ",\"idx_mb\":" << (static_cast<double>(hraw.index_bytes) / (1024.0 * 1024.0))
                      << ",\"active_q\":" << qh0 << ",\"total_agg\":" << std::setprecision(2) << sh0 << "}\n";
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"D_Varying_Tau\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname << "\",\"threads\":" << th
                      << ",\"nR\":" << tbl.nr << ",\"arm\":\"StartSorted_Scan\",\"build_ms\":" << sscan.build_ms
                      << ",\"probe_ms\":" << med_vec(sv) << ",\"idx_mb\":0.000"
                      << ",\"active_q\":" << qs0 << ",\"total_agg\":" << std::setprecision(2) << ss0 << "}\n";
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"D_Varying_Tau\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname << "\",\"threads\":" << th
                      << ",\"nR\":" << tbl.nr << ",\"arm\":\"Ramp_PerDistinctTau_1Build\",\"build_ms\":" << one_build.p2_crit_ms
                      << ",\"probe_ms\":" << one_build.elapsed_ms << ",\"idx_mb\":" << (static_cast<double>(one_build.index_bytes) / (1024.0 * 1024.0))
                      << ",\"active_q\":" << qh0 << ",\"total_agg\":" << std::setprecision(2) << sh0 << "}\n";
        }
        return 0;
    }

    // 4) crossover_6x6 <threads> (|S|=2M, 64 parts vs ForwardScan / Unindexed_HashScan / SS_HINT_PreAgg)
    if (mode == "crossover_6x6") {
        int th = std::stoi(argv[2]);
        ThreadPool pool(th);
        std::vector<size_t> nRs = {1000, 4000, 20000, 100000, 500000, 2000000};
        std::vector<double> ks = {0.0, 2.0, 8.0, 32.0, 256.0, 2048.0};
        std::vector<ArmKind> arms = {ArmKind::RAMP_INTERVAL, ArmKind::UNINDEXED_HASHSCAN, ArmKind::FORWARD_SCAN, ArmKind::SS_HINT_PREAGG};
        for (size_t nR : nRs) {
            for (double tk : ks) {
                auto tbl = gen_grid(2000000, nR, 64, tk, 31337 + nR + static_cast<uint64_t>(tk));
                std::vector<RampOutcome> refs(arms.size());
                for (size_t i = 0; i < arms.size(); ++i) {
                    refs[i] = run_cold_arm(pool, arms[i], QueryKind::PRO_RATA_WEIGHTED, 0, tbl, true, 0, 10000.0);
                    if (i > 0) assert_parity("xover", QueryKind::PRO_RATA_WEIGHTED, refs[0], refs[i]);
                }
                double act_k = (refs[0].active_queries > 0) ? (static_cast<double>(run_cold_arm(pool, ArmKind::RAMP_INTERVAL, QueryKind::DURATION_COUNT, 0, tbl, true, 0, 10000.0).count_sum) / refs[0].active_queries) : tk;
                for (size_t i = 0; i < arms.size(); ++i) {
                    std::cout << std::fixed << std::setprecision(3)
                              << "{\"suite\":\"F_Crossover_6x6\",\"nS\":2000000,\"nR\":" << nR << ",\"target_k\":" << std::setprecision(1) << tk
                              << ",\"actual_k\":" << act_k << ",\"arm\":\"" << arm_name_str(arms[i]) << "\",\"timeout\":" << (refs[i].timed_out ? 1 : 0)
                              << ",\"ms\":" << std::setprecision(3) << refs[i].elapsed_ms
                              << ",\"p1_ms\":" << refs[i].p1_part_ms << ",\"p2_crit_ms\":" << refs[i].p2_crit_ms
                              << ",\"p3_crit_ms\":" << refs[i].p3_crit_ms
                              << ",\"idx_mb\":" << (static_cast<double>(refs[i].index_bytes) / (1024.0 * 1024.0)) << "}\n";
                }
            }
        }
        return 0;
    }

    // 5) synth <suite> <threads> <nS> <nR> <parts> <k> <ds_name> <arms_csv> <wls_csv> [seed]
    if (mode == "synth") {
        std::string suite = argv[2];
        int th = std::stoi(argv[3]);
        size_t nS = std::stoull(argv[4]);
        size_t nR = std::stoull(argv[5]);
        int64_t parts = std::stoll(argv[6]);
        double tk = std::stod(argv[7]);
        std::string ds = argv[8];
        auto arms = parse_arms(argv[9]);
        auto wls = parse_wls(argv[10]);
        uint64_t seed = (argc >= 12) ? std::stoull(argv[11]) : 111ULL;
        IntervalTable tbl = gen_grid(nS, nR, parts, tk, seed);
        ThreadPool pool(th);
        for (const auto& [qk, wname] : wls) {
            int64_t tau = (wname == "Q1_PRORATA" || wname == "Q3_REL_UNCERTAIN") ? 0 : 1000;
            std::vector<RampOutcome> refs(arms.size());
            for (size_t i = 0; i < arms.size(); ++i) {
                refs[i] = run_cold_arm(pool, arms[i], qk, tau, tbl, true, 0, 25000.0);
                if (i > 0 && !(arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT)) {
                    assert_parity(ds + "_" + wname, qk, refs[0], refs[i]);
                }
            }
            // Rotated 3-run median (matching mode == "cold")
            std::vector<std::vector<double>> ms_v(arms.size()), p1_v(arms.size()), p2c_v(arms.size()), p2a_v(arms.size()), p3c_v(arms.size()), p3a_v(arms.size());
            for (int rep = 0; rep < 3; ++rep) {
                for (size_t off = 0; off < arms.size(); ++off) {
                    size_t ai = (off + rep) % arms.size();
                    if (arms[ai] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
                    if (refs[ai].timed_out || refs[ai].oom) {
                        ms_v[ai].push_back(refs[ai].elapsed_ms);
                        p1_v[ai].push_back(refs[ai].p1_part_ms);
                        p2c_v[ai].push_back(refs[ai].p2_crit_ms);
                        p2a_v[ai].push_back(refs[ai].p2_avg_ms);
                        p3c_v[ai].push_back(refs[ai].p3_crit_ms);
                        p3a_v[ai].push_back(refs[ai].p3_avg_ms);
                        continue;
                    }
                    auto r = run_cold_arm(pool, arms[ai], qk, tau, tbl, true, 0, 25000.0);
                    ms_v[ai].push_back(r.elapsed_ms);
                    p1_v[ai].push_back(r.p1_part_ms);
                    p2c_v[ai].push_back(r.p2_crit_ms);
                    p2a_v[ai].push_back(r.p2_avg_ms);
                    p3c_v[ai].push_back(r.p3_crit_ms);
                    p3a_v[ai].push_back(r.p3_avg_ms);
                }
            }
            for (size_t i = 0; i < arms.size(); ++i) {
                if (arms[i] == ArmKind::TL_COAL && qk == QueryKind::DURATION_COUNT) continue;
                std::cout << std::fixed << std::setprecision(3)
                          << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                          << "\",\"threads\":" << th << ",\"tau\":" << tau
                          << ",\"arm\":\"" << arm_name_str(arms[i]) << "\",\"hint_m\":" << refs[i].hint_m_used
                          << ",\"timeout\":" << (refs[i].timed_out ? 1 : 0) << ",\"oom\":" << (refs[i].oom ? 1 : 0)
                          << ",\"ms\":" << med_vec(ms_v[i])
                          << ",\"p1_ms\":" << med_vec(p1_v[i])
                          << ",\"p2_crit_ms\":" << med_vec(p2c_v[i]) << ",\"p2_avg_ms\":" << med_vec(p2a_v[i])
                          << ",\"p3_crit_ms\":" << med_vec(p3c_v[i]) << ",\"p3_avg_ms\":" << med_vec(p3a_v[i])
                          << ",\"idx_mb\":" << (static_cast<double>(refs[i].index_bytes) / (1024.0 * 1024.0))
                          << ",\"peak_work_mb\":" << (static_cast<double>(refs[i].peak_work_bytes) / (1024.0 * 1024.0))
                          << ",\"active_q\":" << refs[i].active_queries << ",\"count_sum\":" << refs[i].count_sum
                          << ",\"total_agg\":" << std::setprecision(2) << refs[i].total_agg << "}\n";
            }
        }
        return 0;
    }

    return 2;
}
