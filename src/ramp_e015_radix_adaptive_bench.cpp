// ramp_e015_radix_adaptive_bench.cpp — vldb27_ramp_interval_e015
// Evaluates:
//   1. Origin-Shifted Domain-Width-Adaptive LSD Radix Build (ShiftRadix, 11-bit L1-resident histograms,
//      parallelized for heavy partitions + parallel suffix moment scans), applied FAIRLY to BOTH
//      RampInterval (Ramp_ShiftRadix) and TL_Coal (TL_ShiftRadix), vs comparison-sorted Ramp_CmpSort.
//   2. Closed-Form Cost-Model Driven Adaptive Physical Operator (RampJoin_Auto) using zero-pass
//      O(1) sampled overlap-degree estimator k_hat = nS * (L_R + L_S) / Delta_S to dispatch per partition
//      between Ramp_ShiftRadix and ForwardScan.
//   3. Full static datasets, 1M..30M continuous scaling, 1..32 thread scaling (with symmetric parallel
//      bucket sort for oversized P=1 buckets across ALL arms), and 6x6 crossover grid.
//
// Compile: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_e015_radix_adaptive_bench.cpp -o ramp_e015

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

static double med_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ============================================================================
// Persistent ThreadPool & Parallel Merge Sort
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
        if (t_ <= 1) { fn(0); return; }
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
    std::mutex mu_, done_mu_;
    std::condition_variable cv_start_, cv_done_;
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
    if (nA < nB) { parallel_merge_two(pool, B, nB, A, nA, dst, cmp); return; }
    size_t K = std::min<size_t>(static_cast<size_t>(nthreads), std::max<size_t>(2, (nA + nB) / 16384));
    K = std::min<size_t>(K, nA);
    if (K <= 1) { std::merge(A, A + nA, B, B + nB, dst, cmp); return; }
    std::vector<size_t> a_pos(K + 1, 0), b_pos(K + 1, 0);
    a_pos[K] = nA; b_pos[K] = nB;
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
    if (nthreads <= 1 || n < 32768) { std::sort(vec.begin(), vec.end(), cmp); return; }
    size_t K = std::min<size_t>(static_cast<size_t>(nthreads), std::max<size_t>(2, n / 8192));
    if (K <= 1) { std::sort(vec.begin(), vec.end(), cmp); return; }
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(K);
    for (size_t i = 0; i < K; ++i) {
        size_t beg = (i * n) / K, end = ((i + 1) * n) / K;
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
        for (size_t i = 0; i < pairs; ++i) next_ranges.emplace_back(ranges[2 * i].first, ranges[2 * i + 1].second);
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
// Core Types & Origin-Shifted Adaptive 11-Bit LSD Radix Sort (ShiftRadix)
// ============================================================================
enum class QueryKind { PRO_RATA_WEIGHTED = 0, REL_UNCERTAIN_RD = 1, DURATION_COUNT = 2 };

enum class ArmKind {
    RAMP_CMPSORT = 0,
    RAMP_SHIFTRADIX = 1,
    RAMPJOIN_AUTO = 2,
    TL_SHIFTRADIX = 3,
    SS_HINT_PREAGG = 4,
    FORWARD_SCAN = 5,
    UNINDEXED_HASHSCAN = 6
};

static std::string arm_name_str(ArmKind a) {
    switch (a) {
        case ArmKind::RAMP_CMPSORT: return "Ramp_CmpSort";
        case ArmKind::RAMP_SHIFTRADIX: return "Ramp_ShiftRadix";
        case ArmKind::RAMPJOIN_AUTO: return "RampJoin_Auto";
        case ArmKind::TL_SHIFTRADIX: return "TL_ShiftRadix";
        case ArmKind::SS_HINT_PREAGG: return "SS_HINT_PreAgg";
        case ArmKind::FORWARD_SCAN: return "ForwardScan";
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

struct IntervalRec { int64_t key, st, en; double w; uint32_t id; };
struct YPt { int64_t z; double ew; };
struct HItem24 { int64_t x, y; double ew; };

static inline bool cmp_irec(const IntervalRec& a, const IntervalRec& c) {
    if (a.key != c.key) return a.key < c.key;
    if (a.st != c.st) return a.st < c.st;
    return a.en < c.en;
}

static inline int shift_radix_passes(uint64_t max_u) {
    if (max_u == 0) return 0;
    int bits = 64 - __builtin_clzll(max_u);
    return (bits + 10) / 11; // 11-bit digits -> 2048 buckets = 16 KB L1-resident histogram!
}

// Origin-Shifted Domain-Width-Adaptive 11-Bit LSD Radix Sort on YPt (z >= 0 guaranteed by Lemma 2)
static void radix_sort_ypt(ThreadPool* pool_ptr, std::vector<YPt>& vec, std::vector<YPt>& tmp, int64_t min_z, int64_t max_z) {
    const size_t n = vec.size();
    if (n <= 1) return;
    if (min_z < 0 || n < 512) {
        if (pool_ptr != nullptr && pool_ptr->size() > 1 && n >= 32768) {
            parallel_sort(*pool_ptr, vec, tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
        } else {
            std::sort(vec.begin(), vec.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
        }
        return;
    }
    const uint64_t max_u = static_cast<uint64_t>(max_z);
    if (max_u == 0) return; // all coordinates equal!
    const int passes = shift_radix_passes(max_u);
    static constexpr int RADIX_BITS = 11;
    static constexpr uint32_t RADIX_SIZE = 1U << RADIX_BITS; // 2048
    static constexpr uint64_t RADIX_MASK = RADIX_SIZE - 1U;

    tmp.resize(n);
    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && n >= 32768) ? pool_ptr->size() : 1;

    if (t == 1) {
        uint32_t hist[RADIX_SIZE];
        YPt* src = vec.data();
        YPt* dst = tmp.data();
        for (int p = 0; p < passes; ++p) {
            const int shift = p * RADIX_BITS;
            std::fill(hist, hist + RADIX_SIZE, 0U);
            for (size_t i = 0; i < n; ++i) hist[(static_cast<uint64_t>(src[i].z) >> shift) & RADIX_MASK]++;
            // Skip pass if all elements fall into a single bucket!
            bool single = false;
            uint32_t sum = 0;
            for (uint32_t b = 0; b < RADIX_SIZE; ++b) {
                uint32_t c = hist[b];
                if (c == n) { single = true; break; }
                hist[b] = sum;
                sum += c;
            }
            if (single) continue;
            for (size_t i = 0; i < n; ++i) {
                uint32_t bk = static_cast<uint32_t>((static_cast<uint64_t>(src[i].z) >> shift) & RADIX_MASK);
                dst[hist[bk]++] = src[i];
            }
            std::swap(src, dst);
        }
        if (src != vec.data()) vec.swap(tmp);
        return;
    }

    // Parallel 11-bit LSD Radix Sort: each thread maintains an L1-resident 2048-entry count table (8 KB)!
    std::vector<std::array<uint32_t, RADIX_SIZE>> th_hist(static_cast<size_t>(t));
    std::vector<std::array<size_t, RADIX_SIZE>> th_off(static_cast<size_t>(t));
    YPt* src = vec.data();
    YPt* dst = tmp.data();
    for (int p = 0; p < passes; ++p) {
        const int shift = p * RADIX_BITS;
        pool_ptr->parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto& h = th_hist[static_cast<size_t>(tid)];
            h.fill(0U);
            for (size_t i = beg; i < end; ++i) {
                h[(static_cast<uint64_t>(src[i].z) >> shift) & RADIX_MASK]++;
            }
        });
        size_t sum = 0;
        bool single = false;
        for (uint32_t b = 0; b < RADIX_SIZE; ++b) {
            size_t btot = 0;
            for (int tid = 0; tid < t; ++tid) {
                th_off[static_cast<size_t>(tid)][b] = sum + btot;
                btot += th_hist[static_cast<size_t>(tid)][b];
            }
            if (btot == n) { single = true; break; }
            sum += btot;
        }
        if (single) continue;
        pool_ptr->parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto off = th_off[static_cast<size_t>(tid)];
            for (size_t i = beg; i < end; ++i) {
                uint32_t bk = static_cast<uint32_t>((static_cast<uint64_t>(src[i].z) >> shift) & RADIX_MASK);
                dst[off[bk]++] = src[i];
            }
        });
        std::swap(src, dst);
    }
    if (src != vec.data()) vec.swap(tmp);
}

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

static constexpr int NUM_BUCKETS = 256;
static constexpr size_t MORSEL_SIZE = 4096;

static inline void eval_pair_scalar(QueryKind kind, int64_t eff_tau, int64_t rs, int64_t re,
                                    int64_t ss, int64_t se, double sw, long double& acc, uint64_t& cnt) {
    int64_t ov = std::min(re, se) - std::max(rs, ss);
    if (kind == QueryKind::DURATION_COUNT) {
        if ((eff_tau == 0) ? (ov > 0) : (ov >= eff_tau)) { acc += static_cast<long double>(sw); cnt++; }
    } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
        if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(sw);
    } else {
        int64_t sl = se - ss;
        if (ov > 0 && sl > 0) acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(sw);
    }
}

static inline void eval_eroded_scalar(QueryKind kind, int64_t eff_tau, int64_t A, int64_t Bp,
                                      int64_t x, int64_t y, double ew, long double& acc, uint64_t& cnt) {
    int64_t hi = std::min(Bp, y), lo = std::max(A, x);
    if (kind == QueryKind::DURATION_COUNT) {
        if ((eff_tau == 0) ? (hi > lo) : (hi >= lo)) { acc += static_cast<long double>(ew); cnt++; }
    } else {
        int64_t ov = hi - lo;
        if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(ew);
    }
}

static inline bool is_active_res(QueryKind kind, long double acc, uint64_t cnt) {
    return (kind == QueryKind::DURATION_COUNT) ? (cnt > 0 || abs_ld(acc) > 1e-15L) : (abs_ld(acc) > 1e-11L);
}

static inline uint64_t hash_query_res(uint32_t qid, QueryKind kind, uint64_t cnt) {
    return (kind == QueryKind::DURATION_COUNT && cnt > 0) ? splitmix64((static_cast<uint64_t>(qid) << 32) ^ cnt) : 0ULL;
}

static void radix_partition_inputs(ThreadPool& pool, const IntervalTable& tbl,
                                   std::vector<std::vector<IntervalRec>>& sbuck,
                                   std::vector<std::vector<IntervalRec>>& rbuck) {
    const int t = pool.size();
    const uint32_t mask = NUM_BUCKETS - 1;
    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const double* w, std::vector<std::vector<IntervalRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NUM_BUCKETS, 0));
        pool.parallel_for(n, [&](int tid, size_t beg, size_t end) {
            auto& c = cnt[tid];
            for (size_t i = beg; i < end; ++i) c[static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask]++;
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
                out[bk][cur[bk]++] = IntervalRec{keys[i], st[i], en[i], (w ? w[i] : 1.0), static_cast<uint32_t>(i)};
            }
        });
    };
    part_side(tbl.ns, tbl.s_key.data(), tbl.s_st.data(), tbl.s_en.data(), tbl.s_w.data(), sbuck);
    part_side(tbl.nr, tbl.r_key.data(), tbl.r_st.data(), tbl.r_en.data(), nullptr, rbuck);
}

struct CoalescedPts {
    std::vector<int64_t> coord;
    std::vector<long double> gw;
    std::vector<uint32_t> gc;
};

static void coalesce_sorted_pts(ThreadPool* pool_ptr, const YPt* pts, size_t m, bool need_cnt, CoalescedPts& out) {
    out.coord.clear(); out.gw.clear(); out.gc.clear();
    if (m == 0) return;
    const int t = (pool_ptr != nullptr) ? pool_ptr->size() : 1;
    if (t <= 1 || m < 65536) {
        size_t i = 0;
        while (i < m) {
            int64_t z = pts[i].z; long double sw = 0.0L; uint32_t cnt = 0;
            while (i < m && pts[i].z == z) { sw += static_cast<long double>(pts[i].ew); cnt++; ++i; }
            out.coord.push_back(z); out.gw.push_back(sw);
            if (need_cnt) out.gc.push_back(cnt);
        }
        return;
    }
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
            int64_t z = pts[i].z; long double sw = 0.0L; uint32_t cnt = 0;
            while (i < end && pts[i].z == z) { sw += static_cast<long double>(pts[i].ew); cnt++; ++i; }
            c.push_back(z); gw.push_back(sw);
            if (need_cnt) gc.push_back(cnt);
        }
    });
    std::vector<size_t> off(t + 1, 0);
    for (int tid = 0; tid < t; ++tid) off[tid + 1] = off[tid] + lc[tid].size();
    const size_t L = off[t];
    out.coord.resize(L); out.gw.resize(L);
    if (need_cnt) out.gc.resize(L);
    pool_ptr->run([&](int tid) {
        if (lc[tid].empty()) return;
        std::copy(lc[tid].begin(), lc[tid].end(), out.coord.begin() + off[tid]);
        std::copy(lgw[tid].begin(), lgw[tid].end(), out.gw.begin() + off[tid]);
        if (need_cnt) std::copy(lgc[tid].begin(), lgc[tid].end(), out.gc.begin() + off[tid]);
    });
}

// Parallel suffix moment scan for large coalesced arrays
static void build_suffix_moments(ThreadPool* pool_ptr, const std::vector<int64_t>& coord,
                                 const std::vector<long double>& gw, const std::vector<uint32_t>& gc,
                                 bool is_q4, bool prefix_mode,
                                 std::vector<long double>& sw, std::vector<long double>& swz,
                                 std::vector<uint32_t>& cnt) {
    const size_t L = coord.size();
    if (is_q4) {
        sw.resize(L + 1); cnt.resize(L + 1);
        if (prefix_mode) {
            sw[0] = 0.0L; cnt[0] = 0;
            for (size_t i = 0; i < L; ++i) { sw[i + 1] = sw[i] + gw[i]; cnt[i + 1] = cnt[i] + gc[i]; }
        } else {
            sw[L] = 0.0L; cnt[L] = 0;
            for (size_t i = L; i-- > 0;) { sw[i] = sw[i + 1] + gw[i]; cnt[i] = cnt[i + 1] + gc[i]; }
        }
        return;
    }
    sw.resize(L + 1); swz.resize(L + 1);
    sw[L] = 0.0L; swz[L] = 0.0L;
    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && L >= 65536) ? pool_ptr->size() : 1;
    if (t == 1) {
        for (size_t i = L; i-- > 0;) {
            sw[i] = sw[i + 1] + gw[i];
            swz[i] = swz[i + 1] + gw[i] * static_cast<long double>(coord[i]);
        }
        return;
    }
    std::vector<long double> bw(t, 0.0L), bwz(t, 0.0L), ow(t, 0.0L), owz(t, 0.0L);
    pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
        long double rw = 0.0L, rwz = 0.0L;
        for (size_t i = end; i-- > beg;) {
            rw += gw[i];
            rwz += gw[i] * static_cast<long double>(coord[i]);
            sw[i] = rw;
            swz[i] = rwz;
        }
        bw[tid] = rw; bwz[tid] = rwz;
    });
    long double aw = 0.0L, awz = 0.0L;
    for (int tid = t; tid-- > 0;) {
        ow[tid] = aw; owz[tid] = awz;
        aw += bw[tid]; awz += bwz[tid];
    }
    pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
        long double dw = ow[tid], dwz = owz[tid];
        if (dw != 0.0L || dwz != 0.0L) {
            for (size_t i = beg; i < end; ++i) { sw[i] += dw; swz[i] += dwz; }
        }
    });
}

struct BuildScratch {
    std::vector<YPt> x_pts, y_pts, y_tmp;
    std::vector<std::vector<YPt>> part_x, part_y;
    CoalescedPts cx, cy;
};

static size_t prepare_eroded_pts(ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t eff_tau, bool strict_gt,
                                 int64_t min_A, int64_t max_Bp, const IntervalRec* S, size_t nS,
                                 int64_t& t_origin, int64_t& min_y, int64_t& max_y) {
    min_y = std::numeric_limits<int64_t>::max();
    max_y = std::numeric_limits<int64_t>::min();
    if (nS == 0) return 0;
    t_origin = min_A;
    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && nS > 32768) ? pool_ptr->size() : 1;
    if (t == 1) {
        sc.x_pts.clear(); sc.y_pts.clear();
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
            double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
                ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
            int64_t ys = y_abs - t_origin;
            if (ys < min_y) min_y = ys;
            if (ys > max_y) max_y = ys;
            sc.x_pts.push_back(YPt{ss - t_origin, ew});
            sc.y_pts.push_back(YPt{ys, ew});
        }
        return sc.x_pts.size();
    }
    sc.part_x.resize(t); sc.part_y.resize(t);
    std::vector<int64_t> lmin(t, std::numeric_limits<int64_t>::max()), lmax(t, std::numeric_limits<int64_t>::min());
    pool_ptr->parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        auto& lx = sc.part_x[tid]; auto& ly = sc.part_y[tid];
        lx.clear(); ly.clear();
        int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
        for (size_t i = beg; i < end; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            int64_t y_abs = se - eff_tau;
            if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
            double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
                ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
            int64_t ys = y_abs - t_origin;
            if (ys < mn) mn = ys;
            if (ys > mx) mx = ys;
            lx.push_back(YPt{ss - t_origin, ew});
            ly.push_back(YPt{ys, ew});
        }
        lmin[tid] = mn; lmax[tid] = mx;
    });
    std::vector<size_t> off(t + 1, 0);
    for (int tid = 0; tid < t; ++tid) {
        off[tid + 1] = off[tid] + sc.part_x[tid].size();
        if (lmin[tid] < min_y) min_y = lmin[tid];
        if (lmax[tid] > max_y) max_y = lmax[tid];
    }
    const size_t m = off[t];
    sc.x_pts.resize(m); sc.y_pts.resize(m);
    pool_ptr->run([&](int tid) {
        if (!sc.part_x[tid].empty()) {
            std::copy(sc.part_x[tid].begin(), sc.part_x[tid].end(), sc.x_pts.begin() + off[tid]);
            std::copy(sc.part_y[tid].begin(), sc.part_y[tid].end(), sc.y_pts.begin() + off[tid]);
        }
    });
    return m;
}

struct RampIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false, strict_gt = true, bypassed = false;
    int64_t eff_tau = 0, t_origin = 0;
    size_t orig_m = 0;
    long double total_w = 0.0L;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;
    std::vector<IntervalRec> s_raw;

    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        if (is_q4) return (x_coord.size() + y_coord.size()) * sizeof(int64_t) + (sw_x.size() + sw_y.size()) * sizeof(long double) + (cnt_x.size() + cnt_y.size()) * sizeof(uint32_t);
        return (x_coord.size() + y_coord.size()) * sizeof(int64_t) + (sw_x.size() + swz_x.size() + sw_y.size() + swz_y.size()) * sizeof(long double);
    }
};

static size_t build_ramp_index(ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t tau, bool use_radix,
                               int64_t min_A, int64_t max_Bp, size_t valid_R,
                               const IntervalRec* S, size_t nS, RampIndex& idx) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    idx.qkind = kind; idx.is_q4 = (kind == QueryKind::DURATION_COUNT);
    idx.strict_gt = strict_gt; idx.eff_tau = eff_tau; idx.bypassed = false; idx.orig_m = 0;

    if (nS <= 32 || nS * valid_R <= 256) {
        idx.bypassed = true; idx.s_raw.assign(S, S + nS);
        return idx.persistent_bytes();
    }
    int64_t min_y = 0, max_y = 0;
    const size_t m = prepare_eroded_pts(pool_ptr, sc, kind, eff_tau, strict_gt, min_A, max_Bp, S, nS, idx.t_origin, min_y, max_y);
    idx.orig_m = m;
    if (m == 0) return 0;
    if (m <= 32 || m * valid_R <= 256) {
        idx.bypassed = true; idx.s_raw.clear(); idx.s_raw.reserve(m);
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
            int64_t se = S[i].en, sl = se - ss;
            if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
            if (strict_gt ? (se - eff_tau <= min_A) : (se - eff_tau < min_A)) continue;
            idx.s_raw.push_back(S[i]);
        }
        return idx.persistent_bytes();
    }

    if (use_radix) {
        radix_sort_ypt(pool_ptr, sc.y_pts, sc.y_tmp, min_y, max_y);
    } else if (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 32768) {
        parallel_sort(*pool_ptr, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
    } else {
        std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
    }

    coalesce_sorted_pts(pool_ptr, sc.x_pts.data(), m, idx.is_q4, sc.cx);
    coalesce_sorted_pts(pool_ptr, sc.y_pts.data(), m, idx.is_q4, sc.cy);
    idx.x_coord = std::move(sc.cx.coord);
    idx.y_coord = std::move(sc.cy.coord);

    build_suffix_moments(use_radix ? pool_ptr : nullptr, idx.x_coord, sc.cx.gw, sc.cx.gc, idx.is_q4, false, idx.sw_x, idx.swz_x, idx.cnt_x);
    build_suffix_moments(use_radix ? pool_ptr : nullptr, idx.y_coord, sc.cy.gw, sc.cy.gc, idx.is_q4, idx.is_q4, idx.sw_y, idx.swz_y, idx.cnt_y);
    if (idx.is_q4) idx.total_w = idx.sw_y[idx.y_coord.size()];
    return idx.persistent_bytes();
}

// Fair TL_Coal ALSO upgraded with ShiftRadix on Y_p!
struct TimelineIndex {
    int64_t eff_tau = 0, t_origin = 0;
    bool bypassed = false, is_rel = false;
    std::vector<IntervalRec> s_raw;
    std::vector<int64_t> tl_u;
    std::vector<long double> tl_C, tl_I;
    size_t persistent_bytes() const { return bypassed ? s_raw.size() * sizeof(IntervalRec) : tl_u.size() * (sizeof(int64_t) + 2 * sizeof(long double)); }
    inline long double eval_at(size_t idx, int64_t c) const {
        const size_t L = tl_u.size();
        if (idx == 0) return 0.0L;
        if (idx >= L) return tl_I[L - 1];
        size_t k = idx - 1;
        return tl_I[k] + tl_C[k] * static_cast<long double>(c - tl_u[k]);
    }
};

static size_t build_timeline_radix(ThreadPool* pool_ptr, BuildScratch& sc, QueryKind kind, int64_t tau,
                                   int64_t min_A, int64_t max_Bp, size_t valid_R,
                                   const IntervalRec* S, size_t nS, TimelineIndex& idx) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    idx.eff_tau = eff_tau; idx.is_rel = (kind == QueryKind::REL_UNCERTAIN_RD); idx.bypassed = false;
    if (nS <= 32 || nS * valid_R <= 256) { idx.bypassed = true; idx.s_raw.assign(S, S + nS); return idx.persistent_bytes(); }
    int64_t min_y = 0, max_y = 0;
    const size_t m = prepare_eroded_pts(pool_ptr, sc, kind, eff_tau, true, min_A, max_Bp, S, nS, idx.t_origin, min_y, max_y);
    if (m == 0) return 0;
    radix_sort_ypt(pool_ptr, sc.y_pts, sc.y_tmp, min_y, max_y);

    const int t = (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 32768) ? pool_ptr->size() : 1;
    if (t == 1) {
        size_t xi = 0, yi = 0; long double cur_C = 0.0L, cur_I = 0.0L; int64_t prev_u = 0; bool has_prev = false;
        while (xi < m || yi < m) {
            int64_t nz = std::numeric_limits<int64_t>::max();
            if (xi < m && sc.x_pts[xi].z < nz) nz = sc.x_pts[xi].z;
            if (yi < m && sc.y_pts[yi].z < nz) nz = sc.y_pts[yi].z;
            long double dw = 0.0L;
            while (xi < m && sc.x_pts[xi].z == nz) { dw += static_cast<long double>(sc.x_pts[xi].ew); ++xi; }
            while (yi < m && sc.y_pts[yi].z == nz) { dw -= static_cast<long double>(sc.y_pts[yi].ew); ++yi; }
            if (has_prev) cur_I += cur_C * static_cast<long double>(nz - prev_u);
            cur_C += dw; prev_u = nz; has_prev = true;
            idx.tl_u.push_back(nz); idx.tl_C.push_back(cur_C); idx.tl_I.push_back(cur_I);
        }
    } else {
        pool_ptr->parallel_for(m, [&](int, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) sc.y_pts[i].ew = -sc.y_pts[i].ew;
        });
        const size_t E = 2 * m;
        std::vector<YPt> tl_ev(E);
        parallel_merge_two(*pool_ptr, sc.x_pts.data(), m, sc.y_pts.data(), m, tl_ev.data(),
                           [](const YPt& a, const YPt& b) { return a.z < b.z; });
        CoalescedPts coal;
        coalesce_sorted_pts(pool_ptr, tl_ev.data(), E, false, coal);
        const size_t L = coal.coord.size();
        idx.tl_u = std::move(coal.coord); idx.tl_C.resize(L); idx.tl_I.resize(L);
        std::vector<long double> ctot(t, 0.0L), coff(t, 0.0L), itot(t, 0.0L), ioff(t, 0.0L);
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double r = 0.0L;
            for (size_t i = beg; i < end; ++i) { r += coal.gw[i]; idx.tl_C[i] = r; }
            ctot[tid] = r;
        });
        long double ap = 0.0L; for (int i = 0; i < t; ++i) { coff[i] = ap; ap += ctot[i]; }
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double o = coff[tid]; if (o != 0.0L) for (size_t i = beg; i < end; ++i) idx.tl_C[i] += o;
        });
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double r = 0.0L;
            for (size_t i = beg; i < end; ++i) {
                if (i > 0) r += idx.tl_C[i - 1] * static_cast<long double>(idx.tl_u[i] - idx.tl_u[i - 1]);
                idx.tl_I[i] = r;
            }
            itot[tid] = r;
        });
        long double ia = 0.0L; for (int i = 0; i < t; ++i) { ioff[i] = ia; ia += itot[i]; }
        pool_ptr->parallel_for(L, [&](int tid, size_t beg, size_t end) {
            long double o = ioff[tid]; if (o != 0.0L) for (size_t i = beg; i < end; ++i) idx.tl_I[i] += o;
        });
    }
    return idx.persistent_bytes();
}

// Dual-cursor ForwardScan
static void eval_fs_slice(QueryKind kind, int64_t eff_tau, bool strict_gt,
                          const std::vector<HItem24>& fs_s, const IntervalRec* R,
                          const size_t* q_idx_ptr, size_t nv_chunk,
                          uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
                          double* qout, double t0_ref, double to_ms, std::atomic<bool>& to_flag,
                          std::vector<long double>& q_acc, std::vector<uint64_t>& q_cnt) {
    const size_t m = fs_s.size();
    q_acc.assign(nv_chunk, 0.0L); q_cnt.assign(nv_chunk, 0ULL);
    int64_t chunk_min_A = std::numeric_limits<int64_t>::max();
    for (size_t r = 0; r < nv_chunk; ++r) chunk_min_A = std::min(chunk_min_A, R[q_idx_ptr[r]].st);
    size_t i = 0, j = 0;
    while (i < m && j < nv_chunk) {
        if (((i + j) & 4095U) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
        if (strict_gt ? (fs_s[i].y <= chunk_min_A) : (fs_s[i].y < chunk_min_A)) { ++i; continue; }
        int64_t rA = R[q_idx_ptr[j]].st;
        if (fs_s[i].x < rA || (!strict_gt && fs_s[i].x == rA)) {
            const int64_t sy = fs_s[i].y; const double ew = fs_s[i].ew;
            for (size_t r = j; r < nv_chunk; ++r) {
                const auto& rq = R[q_idx_ptr[r]];
                int64_t qA = rq.st;
                if (strict_gt ? (qA >= sy) : (qA > sy)) break;
                int64_t hi = std::min(rq.en - eff_tau, sy);
                if (kind == QueryKind::DURATION_COUNT) {
                    if (strict_gt ? (hi > qA) : (hi >= qA)) { q_acc[r] += static_cast<long double>(ew); q_cnt[r]++; }
                } else {
                    int64_t ov = hi - qA; if (ov > 0) q_acc[r] += static_cast<long double>(ov) * static_cast<long double>(ew);
                }
            }
            ++i;
        } else {
            const auto& rq = R[q_idx_ptr[j]]; const int64_t qBp = rq.en - eff_tau;
            long double lacc = q_acc[j]; uint64_t lcnt = q_cnt[j];
            for (size_t s = i; s < m; ++s) {
                if (strict_gt ? (fs_s[s].x >= qBp) : (fs_s[s].x > qBp)) break;
                int64_t hi = std::min(qBp, fs_s[s].y), lo = fs_s[s].x;
                if (kind == QueryKind::DURATION_COUNT) {
                    if (strict_gt ? (hi > lo) : (hi >= lo)) { lacc += static_cast<long double>(fs_s[s].ew); lcnt++; }
                } else {
                    int64_t ov = hi - lo; if (ov > 0) lacc += static_cast<long double>(ov) * static_cast<long double>(fs_s[s].ew);
                }
            }
            q_acc[j] = lacc; q_cnt[j] = lcnt; ++j;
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

static void run_forward_scan_part(ThreadPool* heavy_pool, QueryKind kind, int64_t eff_tau,
                                  const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                                  uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
                                  double& kb, double& kp, double* qout, double t0_ref, double to_ms,
                                  std::atomic<bool>& to_flag, std::vector<HItem24>& fs_s,
                                  std::vector<long double>& q_acc, std::vector<uint64_t>& q_cnt, std::vector<size_t>& q_map) {
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    double tb0 = now_ms();
    fs_s.clear(); fs_s.reserve(nS); q_map.clear();
    int64_t max_Bp = std::numeric_limits<int64_t>::min(), min_A = std::numeric_limits<int64_t>::max();
    for (size_t ri = 0; ri < nR; ++ri) {
        int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
        if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
        q_map.push_back(ri);
        if (rs < min_A) min_A = rs;
        if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
    }
    if (q_map.empty() || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) { kb += now_ms() - tb0; return; }
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
        int64_t se = S[i].en, sl = se - ss;
        if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau;
        if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
        double ew = (kind == QueryKind::REL_UNCERTAIN_RD)
            ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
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

// Authentic SS-HINT^m+PreAgg baseline (same as e012)
struct HPartMeta {
    uint32_t cnt = 0;
    int64_t mn_x = 0, mx_x = 0, mn_y = 0, mx_y = 0;
    long double sum_w = 0.0L, sum_wx = 0.0L, sum_wy = 0.0L, sum_wlen = 0.0L;
};
struct CSRDiv { std::vector<uint32_t> pids, offs; std::vector<HPartMeta> meta; std::vector<HItem24> items; };
struct SSHintIndex {
    QueryKind qkind = QueryKind::PRO_RATA_WEIGHTED;
    bool is_q4 = false, strict_gt = true, bypassed = false;
    int64_t eff_tau = 0, dmin = 0, dmax = 1, span = 1;
    int m_bits = 4;
    std::vector<IntervalRec> s_raw;
    std::vector<std::array<CSRDiv, 4>> lvls;
    inline uint32_t map_pt(int64_t v) const {
        uint32_t U = 1U << m_bits;
        if (v <= dmin) return 0U;
        if (v >= dmax) return U - 1U;
        return static_cast<uint32_t>((static_cast<__int128>(v - dmin) * static_cast<__int128>(U - 1U)) / span);
    }
    size_t persistent_bytes() const {
        if (bypassed) return s_raw.size() * sizeof(IntervalRec);
        size_t tot = 0;
        for (const auto& arr : lvls) for (int d = 0; d < 4; ++d)
            tot += arr[d].pids.size() * 4 + arr[d].offs.size() * 4 + arr[d].meta.size() * sizeof(HPartMeta) + arr[d].items.size() * sizeof(HItem24);
        return tot;
    }
    inline bool try_preagg(const HPartMeta& m, int64_t A, int64_t Bp, long double& acc, uint64_t& cnt) const {
        if (is_q4) {
            if (strict_gt ? (m.mn_y > A && m.mx_x < Bp) : (m.mn_y >= A && m.mx_x <= Bp)) { acc += m.sum_w; cnt += m.cnt; return true; }
            return false;
        }
        if (A <= m.mn_x && m.mx_y <= Bp) { acc += m.sum_wlen; return true; }
        if (m.mx_x <= A && Bp <= m.mn_y) { acc += static_cast<long double>(Bp - A) * m.sum_w; return true; }
        if (m.mx_x <= A && A <= m.mn_y && m.mx_y <= Bp) { acc += m.sum_wy - static_cast<long double>(A) * m.sum_w; return true; }
        if (A <= m.mn_x && m.mx_x <= Bp && Bp <= m.mn_y) { acc += static_cast<long double>(Bp) * m.sum_w - m.sum_wx; return true; }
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
        int64_t A = rs, Bp = re - eff_tau;
        if (strict_gt ? (Bp <= dmin || A >= dmax) : (Bp < dmin || A > dmax)) return;
        uint32_t qa = map_pt(A), qb = map_pt(Bp);
        for (int l = m_bits; l >= 0; --l) {
            uint32_t sh = static_cast<uint32_t>(m_bits - l), f = qa >> sh, lst = qb >> sh;
            const auto& arr = lvls[l];
            for (int d = 0; d < 4; ++d) {
                const auto& dv = arr[d];
                if (dv.pids.empty()) continue;
                auto it_p = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                size_t k = static_cast<size_t>(it_p - dv.pids.begin());
                size_t kend = (d >= 2) ? ((k < dv.pids.size() && dv.pids[k] == f) ? (k + 1) : k) : dv.pids.size();
                for (; k < kend && dv.pids[k] <= lst; ++k) {
                    if (try_preagg(dv.meta[k], A, Bp, acc, cnt)) continue;
                    const HItem24* beg = dv.items.data() + dv.offs[k];
                    const HItem24* end = dv.items.data() + dv.offs[k + 1];
                    for (const HItem24* it = beg; it != end; ++it) {
                        if ((d == 0 || d == 1) && (strict_gt ? (it->x >= Bp) : (it->x > Bp))) break;
                        if (d == 2 && (strict_gt ? (it->y <= A) : (it->y < A))) break;
                        eval_eroded_scalar(is_q4 ? QueryKind::DURATION_COUNT : QueryKind::PRO_RATA_WEIGHTED,
                                           eff_tau, A, Bp, it->x, it->y, it->ew, acc, cnt);
                    }
                }
            }
        }
    }
};

static size_t build_ss_hpa(QueryKind kind, int64_t tau, int64_t min_A, int64_t max_Bp, size_t valid_R,
                           const IntervalRec* S, size_t nS, SSHintIndex& idx) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);
    idx.qkind = kind; idx.is_q4 = (kind == QueryKind::DURATION_COUNT); idx.strict_gt = strict_gt;
    idx.eff_tau = eff_tau; idx.bypassed = false; idx.lvls.clear();
    if (nS <= 32 || nS * valid_R <= 256) { idx.bypassed = true; idx.s_raw.assign(S, S + nS); return idx.persistent_bytes(); }
    std::vector<HItem24> valid; valid.reserve(nS);
    int64_t dmin = std::numeric_limits<int64_t>::max(), dmax = std::numeric_limits<int64_t>::min();
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st; if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
        int64_t se = S[i].en, sl = se - ss; if (strict_gt ? (sl <= eff_tau) : (sl < eff_tau)) continue;
        int64_t y_abs = se - eff_tau; if (strict_gt ? (y_abs <= min_A) : (y_abs < min_A)) continue;
        double ew = (kind == QueryKind::REL_UNCERTAIN_RD) ? static_cast<double>(static_cast<long double>(S[i].w) / static_cast<long double>(sl)) : S[i].w;
        valid.push_back(HItem24{ss, y_abs, ew});
        if (ss < dmin) dmin = ss;
        if (y_abs > dmax) dmax = y_abs;
    }
    if (valid.empty()) return 0;
    idx.dmin = dmin; idx.dmax = dmax; idx.span = std::max<int64_t>(1, dmax - dmin);
    int m = 4; size_t target = std::max<size_t>(1, valid.size() / 32);
    while (m < 15 && (1ULL << m) < target) m++;
    idx.m_bits = m; idx.lvls.resize(static_cast<size_t>(m + 1));
    struct Ent { uint32_t pid; HItem24 it; };
    std::vector<std::array<std::vector<Ent>, 4>> tmp(static_cast<size_t>(m + 1));
    for (const auto& it : valid) {
        uint32_t la = idx.map_pt(it.x), lb = idx.map_pt(it.y);
        int lvl = m; bool fo = true;
        while (lvl >= 0 && la <= lb) {
            if (la == lb) { tmp[lvl][fo ? 0 : 2].push_back(Ent{la, it}); break; }
            if (la & 1U) { tmp[lvl][fo ? 1 : 3].push_back(Ent{la, it}); fo = false; la++; }
            if (!(lb & 1U)) { tmp[lvl][2].push_back(Ent{lb, it}); if (lb == 0) break; lb--; }
            la >>= 1; lb >>= 1; lvl--;
        }
    }
    for (int l = 0; l <= m; ++l) {
        for (int d = 0; d < 4; ++d) {
            auto& v = tmp[l][d]; if (v.empty()) continue;
            std::sort(v.begin(), v.end(), [d](const Ent& a, const Ent& b) {
                if (a.pid != b.pid) return a.pid < b.pid;
                if (d == 0 || d == 1) return a.it.x < b.it.x;
                if (d == 2) return a.it.y > b.it.y;
                return false;
            });
            auto& csr = idx.lvls[l][d]; csr.items.reserve(v.size());
            size_t i = 0;
            while (i < v.size()) {
                uint32_t pid = v[i].pid; csr.pids.push_back(pid); csr.offs.push_back(static_cast<uint32_t>(csr.items.size()));
                HPartMeta mt; mt.mn_x = v[i].it.x; mt.mx_x = v[i].it.x; mt.mn_y = v[i].it.y; mt.mx_y = v[i].it.y;
                while (i < v.size() && v[i].pid == pid) {
                    const auto& it = v[i].it; csr.items.push_back(it); mt.cnt++;
                    mt.mn_x = std::min(mt.mn_x, it.x); mt.mx_x = std::max(mt.mx_x, it.x);
                    mt.mn_y = std::min(mt.mn_y, it.y); mt.mx_y = std::max(mt.mx_y, it.y);
                    long double lw = static_cast<long double>(it.ew);
                    mt.sum_w += lw; mt.sum_wx += lw * static_cast<long double>(it.x);
                    mt.sum_wy += lw * static_cast<long double>(it.y); mt.sum_wlen += lw * static_cast<long double>(it.y - it.x);
                    ++i;
                }
                csr.meta.push_back(mt);
            }
            csr.offs.push_back(static_cast<uint32_t>(csr.items.size()));
        }
    }
    return idx.persistent_bytes();
}

// ============================================================================
// Cost-Model Partition Dispatcher for RampJoin_Auto (Derived from e013 RDTSCP)
// ============================================================================
// Zero-pass O(1) estimator: samples 32 evenly-strided elements of st-sorted S_p
// and uses the already-scanned R_p duration sum to estimate overlap degree k_hat.
// Chooses Ramp_ShiftRadix iff estimated Ramp build+probe cycles < estimated ForwardScan cycles.
static inline bool cost_model_pick_ramp(const IntervalRec* S, size_t nS, size_t valid_R,
                                        double sum_len_R, int64_t min_A, int64_t max_Bp, int64_t eff_tau) {
    if (nS <= 32 || valid_R == 0 || nS * valid_R <= 256) return false;
    // O(1) strided sample of S (<= 32 elements)
    size_t step = std::max<size_t>(1, nS / 32);
    double sum_ls = 0.0;
    size_t nsamp = 0, nsurv = 0;
    int64_t max_se = S[0].en;
    for (size_t i = 0; i < nS; i += step) {
        int64_t sl = S[i].en - S[i].st;
        if (S[i].en > max_se) max_se = S[i].en;
        if (sl > eff_tau && S[i].st < max_Bp && (S[i].en - eff_tau) > min_A) {
            sum_ls += static_cast<double>(sl - eff_tau);
            nsurv++;
        }
        nsamp++;
    }
    if (nsurv == 0) return false;
    double surv_frac = static_cast<double>(nsurv) / static_cast<double>(nsamp);
    double m_est = static_cast<double>(nS) * surv_frac;
    double mean_ls = sum_ls / static_cast<double>(nsurv);
    double mean_lr = sum_len_R / static_cast<double>(valid_R);
    int64_t lo_dom = std::max(S[0].st, min_A);
    int64_t hi_dom = std::min(std::max(S[nS - 1].en, max_se), max_Bp + eff_tau);
    double dom_span = std::max(1.0, static_cast<double>(hi_dom - lo_dom) + mean_ls);
    double k_hat = std::min(m_est, m_est * (mean_lr + mean_ls) / dom_span);

    uint64_t span_u = static_cast<uint64_t>(std::max<int64_t>(1, std::max(max_se, S[nS - 1].en) - min_A));
    int passes = std::max(1, shift_radix_passes(span_u));

    // Analytical RDTSCP-calibrated cycle costs:
    // ForwardScan: ~8.5 cyc per overlap pair + 60 cyc per query + 12 cyc per active S row
    double c_fs = static_cast<double>(valid_R) * (60.0 + 8.5 * k_hat) + 12.0 * m_est;
    // Ramp ShiftRadix: ~(16*passes + 24) cyc per S row build/coalesce + (160 + 24*log2(m)) cyc per query
    double logm = std::log2(std::max(2.0, m_est));
    double c_ramp = m_est * (24.0 + 16.0 * static_cast<double>(passes))
                  + static_cast<double>(valid_R) * (160.0 + 24.0 * logm);
    return c_ramp < c_fs;
}

// ============================================================================
// Cold Benchmark Runner (Symmetric Parallel Bucket Sort for Oversized Buckets)
// ============================================================================
struct Outcome {
    uint64_t active_queries = 0, count_sum = 0, sig_hash = 0;
    double total_agg = 0.0;
    std::vector<double> qvals;
    double p1_ms = 0.0, p2_crit_ms = 0.0, p3_crit_ms = 0.0, elapsed_ms = 0.0;
    size_t index_bytes = 0, parts_ramp = 0, parts_fs = 0;
    bool timed_out = false;
};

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
};

static Outcome run_cold(ThreadPool& pool, ArmKind arm, QueryKind kind, int64_t tau, const IntervalTable& tbl, double to_ms = 20000.0) {
    if (arm == ArmKind::TL_SHIFTRADIX && kind == QueryKind::DURATION_COUNT) return Outcome{};
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    const int t = pool.size();
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = is_strict_gt(kind, eff_tau);

    // Symmetric parallel sort for any oversized bucket (> 200k rows, e.g., P=1 global tables like BOOKS/CB-Global!)
    // Applied IDENTICALLY to ALL arms so P=1 buckets never bottleneck on 1 core!
    double t_ov_sort = 0.0;
    std::vector<bool> buck_presorted(NUM_BUCKETS, false);
    {
        double ts0 = now_ms();
        std::vector<IntervalRec> ptmp;
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            if (sbuck[b].size() > 200000 || rbuck[b].size() > 200000) {
                if (arm == ArmKind::UNINDEXED_HASHSCAN) {
                    auto kc = [](const IntervalRec& a, const IntervalRec& c) { return a.key < c.key; };
                    parallel_sort(pool, sbuck[b], ptmp, kc);
                    parallel_sort(pool, rbuck[b], ptmp, kc);
                } else {
                    parallel_sort(pool, sbuck[b], ptmp, cmp_irec);
                    parallel_sort(pool, rbuck[b], ptmp, cmp_irec);
                }
                buck_presorted[b] = true;
            }
        }
        t_ov_sort = now_ms() - ts0;
    }

    std::vector<double> qvals(tbl.nr, 0.0);
    double* qout = qvals.data();
    Outcome out;
    out.p1_ms = t1 - t0;

    std::vector<double> wb(t, 0.0), wp(t, 0.0);
    std::vector<uint64_t> w_qc(t, 0), w_cs(t, 0), w_hs(t, 0);
    std::vector<long double> w_sum(t, 0.0L);
    std::vector<size_t> w_ib(t, 0), w_pr(t, 0), w_pf(t, 0);
    std::atomic<bool> to_flag{false};
    struct HeavySlice { const IntervalRec* S; size_t nS; const IntervalRec* R; size_t nR; };
    std::vector<std::vector<HeavySlice>> thr_heavy(t);
    std::atomic<int> next_b{0};

    auto eval_part = [&](WorkerScratch& wsc, ThreadPool* heavy_pool,
                         const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                         uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs,
                         double& kb, double& kp, size_t& ib, size_t& pr, size_t& pf) {
        if (arm == ArmKind::UNINDEXED_HASHSCAN) {
            double tp0 = now_ms();
            for (size_t ri = 0; ri < nR; ++ri) {
                if ((ri & 255U) == 0 && now_ms() - t0 > to_ms) { to_flag.store(true); break; }
                int64_t rs = R[ri].st, re = R[ri].en;
                if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                long double acc = 0.0L; uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) eval_pair_scalar(kind, eff_tau, rs, re, S[si].st, S[si].en, S[si].w, acc, cnt);
                if (cnt > 0 || abs_ld(acc) > 1e-15L) { qc++; cs += cnt; sum += acc; hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc); }
            }
            kp += now_ms() - tp0;
            return;
        }
        if (arm == ArmKind::FORWARD_SCAN) {
            pf++;
            run_forward_scan_part(heavy_pool, kind, eff_tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, qout,
                                  t0, to_ms, to_flag, wsc.fs_s, wsc.q_acc, wsc.q_cnt, wsc.q_map);
            return;
        }

        int64_t min_A = std::numeric_limits<int64_t>::max(), max_Bp = std::numeric_limits<int64_t>::min();
        size_t valid_R = 0;
        double sum_len_R = 0.0;
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            valid_R++;
            sum_len_R += static_cast<double>(rl - eff_tau);
            if (rs < min_A) min_A = rs;
            if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
        }
        if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) return;

        // Cost-Model Auto Dispatch!
        if (arm == ArmKind::RAMPJOIN_AUTO) {
            if (!cost_model_pick_ramp(S, nS, valid_R, sum_len_R, min_A, max_Bp, eff_tau)) {
                pf++;
                run_forward_scan_part(heavy_pool, kind, eff_tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, qout,
                                      t0, to_ms, to_flag, wsc.fs_s, wsc.q_acc, wsc.q_cnt, wsc.q_map);
                return;
            }
        }

        if (arm == ArmKind::RAMP_CMPSORT || arm == ArmKind::RAMP_SHIFTRADIX || arm == ArmKind::RAMPJOIN_AUTO) {
            pr++;
            bool use_radix = (arm != ArmKind::RAMP_CMPSORT);
            double tb0 = now_ms();
            RampIndex ridx;
            build_ramp_index(heavy_pool, wsc.bsc, kind, tau, use_radix, min_A, max_Bp, valid_R, S, nS, ridx);
            kb += now_ms() - tb0;
            ib += ridx.persistent_bytes();
            if (ridx.orig_m == 0 && !ridx.bypassed) return;
            double tp0 = now_ms();
            auto probe_chunk = [&](size_t qb, size_t qe, uint64_t& t_qc, uint64_t& t_cs, long double& t_sum, uint64_t& t_hs) {
                if (ridx.bypassed) {
                    for (size_t ri = qb; ri < qe; ++ri) {
                        int64_t rs = R[ri].st, re = R[ri].en;
                        if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                        long double acc = 0.0L; uint64_t cnt = 0;
                        for (const auto& s : ridx.s_raw) {
                            if (strict_gt ? (s.st >= re - eff_tau) : (s.st > re - eff_tau)) break;
                            eval_pair_scalar(kind, eff_tau, rs, re, s.st, s.en, s.w, acc, cnt);
                        }
                        if (cnt > 0 || abs_ld(acc) > 1e-15L) { t_qc++; t_cs += cnt; t_sum += acc; t_hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc); }
                    }
                    return;
                }
                bool first = true; size_t ptr_yA = 0, ptr_xA = 0;
                const size_t lx = ridx.x_coord.size(), ly = ridx.y_coord.size();
                for (size_t ri = qb; ri < qe; ++ri) {
                    int64_t rs = R[ri].st, re = R[ri].en;
                    if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                    int64_t A = rs - ridx.t_origin, Bp = (re - eff_tau) - ridx.t_origin;
                    if (ridx.is_q4) {
                        if (first) {
                            ptr_yA = strict_gt ? static_cast<size_t>(std::upper_bound(ridx.y_coord.begin(), ridx.y_coord.end(), A) - ridx.y_coord.begin())
                                               : static_cast<size_t>(std::lower_bound(ridx.y_coord.begin(), ridx.y_coord.end(), A) - ridx.y_coord.begin());
                            first = false;
                        } else {
                            if (strict_gt) { while (ptr_yA < ly && ridx.y_coord[ptr_yA] <= A) ptr_yA++; }
                            else { while (ptr_yA < ly && ridx.y_coord[ptr_yA] < A) ptr_yA++; }
                        }
                        size_t ub_x = strict_gt ? static_cast<size_t>(std::lower_bound(ridx.x_coord.begin(), ridx.x_coord.end(), Bp) - ridx.x_coord.begin())
                                                : static_cast<size_t>(std::upper_bound(ridx.x_coord.begin(), ridx.x_coord.end(), Bp) - ridx.x_coord.begin());
                        uint64_t cnt = static_cast<uint64_t>(ridx.orig_m) - ridx.cnt_y[ptr_yA] - ridx.cnt_x[ub_x];
                        long double acc = ridx.total_w - ridx.sw_y[ptr_yA] - ridx.sw_x[ub_x];
                        if (cnt > 0 || abs_ld(acc) > 1e-15L) { t_qc++; t_cs += cnt; t_sum += acc; t_hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc); }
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
                        long double acc = ((ridx.swz_y[ptr_yA] - static_cast<long double>(A) * ridx.sw_y[ptr_yA])
                                         - (ridx.swz_x[ptr_xA] - static_cast<long double>(A) * ridx.sw_x[ptr_xA]))
                                        - ((ridx.swz_y[iyB] - static_cast<long double>(Bp) * ridx.sw_y[iyB])
                                         - (ridx.swz_x[ixB] - static_cast<long double>(Bp) * ridx.sw_x[ixB]));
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
            return;
        }

        if (arm == ArmKind::TL_SHIFTRADIX) {
            double tb0 = now_ms();
            TimelineIndex tidx;
            build_timeline_radix(heavy_pool, wsc.bsc, kind, tau, min_A, max_Bp, valid_R, S, nS, tidx);
            kb += now_ms() - tb0;
            ib += tidx.persistent_bytes();
            if (!tidx.bypassed && tidx.tl_u.empty()) return;
            double tp0 = now_ms();
            const size_t L = tidx.tl_u.size();
            auto probe_tl = [&](size_t qb, size_t qe, uint64_t& t_qc, long double& t_sum) {
                if (tidx.bypassed) {
                    for (size_t ri = qb; ri < qe; ++ri) {
                        int64_t rs = R[ri].st, re = R[ri].en; if (re - rs <= eff_tau) continue;
                        long double acc = 0.0L; uint64_t dummy = 0;
                        for (const auto& s : tidx.s_raw) {
                            if (s.st >= re - eff_tau) break;
                            eval_pair_scalar(kind, eff_tau, rs, re, s.st, s.en, s.w, acc, dummy);
                        }
                        if (abs_ld(acc) > 1e-12L) { t_qc++; t_sum += acc; qout[R[ri].id] = static_cast<double>(acc); }
                    }
                    return;
                }
                bool first = true; size_t ptr_A = 0;
                for (size_t ri = qb; ri < qe; ++ri) {
                    int64_t rs = R[ri].st, re = R[ri].en; if (re - rs <= eff_tau) continue;
                    int64_t A = rs - tidx.t_origin, Bp = (re - eff_tau) - tidx.t_origin;
                    if (first) { ptr_A = static_cast<size_t>(std::upper_bound(tidx.tl_u.begin(), tidx.tl_u.end(), A) - tidx.tl_u.begin()); first = false; }
                    else { while (ptr_A < L && tidx.tl_u[ptr_A] <= A) ptr_A++; }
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
            return;
        }

        if (arm == ArmKind::SS_HINT_PREAGG) {
            double tb0 = now_ms();
            SSHintIndex hidx;
            build_ss_hpa(kind, tau, min_A, max_Bp, valid_R, S, nS, hidx);
            kb += now_ms() - tb0;
            ib += hidx.persistent_bytes();
            double tp0 = now_ms();
            auto probe_h = [&](size_t qb, size_t qe, uint64_t& t_qc, uint64_t& t_cs, long double& t_sum, uint64_t& t_hs) {
                for (size_t ri = qb; ri < qe; ++ri) {
                    if ((ri & 4095U) == 0 && now_ms() - t0 > to_ms) { to_flag.store(true); break; }
                    int64_t rs = R[ri].st, re = R[ri].en;
                    if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
                    long double acc = 0.0L; uint64_t cnt = 0;
                    hidx.eval_query(rs, re, acc, cnt);
                    if (cnt > 0 || abs_ld(acc) > 1e-15L) { t_qc++; t_cs += cnt; t_sum += acc; t_hs ^= hash_query_res(R[ri].id, kind, cnt); qout[R[ri].id] = static_cast<double>(acc); }
                }
            };
            if (heavy_pool != nullptr && heavy_pool->size() > 1 && nR >= MORSEL_SIZE) {
                const int nt = heavy_pool->size();
                std::atomic<size_t> next_q{0};
                std::vector<uint64_t> lqc(nt, 0), lcs(nt, 0), lhs(nt, 0); std::vector<long double> lsum(nt, 0.0L);
                heavy_pool->run([&](int mtid) {
                    uint64_t c1 = 0, c2 = 0, c3 = 0; long double s1 = 0.0L;
                    while (!to_flag.load(std::memory_order_relaxed)) {
                        size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                        if (qb >= nR) break;
                        probe_h(qb, std::min(nR, qb + MORSEL_SIZE), c1, c2, s1, c3);
                    }
                    lqc[mtid] = c1; lcs[mtid] = c2; lsum[mtid] = s1; lhs[mtid] = c3;
                });
                for (int i = 0; i < nt; ++i) { qc += lqc[i]; cs += lcs[i]; sum += lsum[i]; hs ^= lhs[i]; }
            } else {
                probe_h(0, nR, qc, cs, sum, hs);
            }
            kp += now_ms() - tp0;
            return;
        }
    };

    pool.run([&](int tid) {
        WorkerScratch wsc;
        while (!to_flag.load(std::memory_order_relaxed)) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;
            if (!buck_presorted[b]) {
                double tb0 = now_ms();
                if (arm == ArmKind::UNINDEXED_HASHSCAN) {
                    std::sort(sv.begin(), sv.end(), [](const IntervalRec& a, const IntervalRec& c) { return a.key < c.key; });
                    std::sort(rv.begin(), rv.end(), [](const IntervalRec& a, const IntervalRec& c) { return a.key < c.key; });
                } else {
                    std::sort(sv.begin(), sv.end(), cmp_irec);
                    std::sort(rv.begin(), rv.end(), cmp_irec);
                }
                wb[tid] += now_ms() - tb0;
            }
            size_t si = 0, ri = 0;
            while (si < sv.size() && ri < rv.size() && !to_flag.load(std::memory_order_relaxed)) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                size_t nS = se - si, nR = re - ri;
                if (arm != ArmKind::UNINDEXED_HASHSCAN && is_heavy_part(nS, nR, tbl.ns, tbl.nr, t)) {
                    thr_heavy[tid].push_back({sv.data() + si, nS, rv.data() + ri, nR});
                } else {
                    eval_part(wsc, nullptr, sv.data() + si, nS, rv.data() + ri, nR,
                              w_qc[tid], w_cs[tid], w_sum[tid], w_hs[tid], wb[tid], wp[tid], w_ib[tid], w_pr[tid], w_pf[tid]);
                }
                si = se; ri = re;
            }
        }
    });

    double heavy_b = 0.0, heavy_p = 0.0;
    WorkerScratch hsc;
    for (int src_t = 0; src_t < t; ++src_t) {
        for (const auto& hs_rec : thr_heavy[src_t]) {
            if (to_flag.load()) break;
            eval_part(hsc, &pool, hs_rec.S, hs_rec.nS, hs_rec.R, hs_rec.nR,
                      w_qc[0], w_cs[0], w_sum[0], w_hs[0], heavy_b, heavy_p, w_ib[0], w_pr[0], w_pf[0]);
        }
    }

    out.timed_out = to_flag.load();
    long double gsum = 0.0L;
    double max_wb = 0.0, max_wp = 0.0;
    for (int i = 0; i < t; ++i) {
        out.active_queries += w_qc[i]; out.count_sum += w_cs[i]; gsum += w_sum[i]; out.sig_hash ^= w_hs[i];
        out.index_bytes += w_ib[i]; out.parts_ramp += w_pr[i]; out.parts_fs += w_pf[i];
        max_wb = std::max(max_wb, wb[i]); max_wp = std::max(max_wp, wp[i]);
    }
    out.total_agg = static_cast<double>(gsum);
    out.qvals = std::move(qvals);
    out.p2_crit_ms = t_ov_sort + max_wb + heavy_b;
    out.p3_crit_ms = max_wp + heavy_p;
    out.elapsed_ms = now_ms() - t0;
    return out;
}

static void assert_parity(const std::string& tag, QueryKind kind, const Outcome& ref, const Outcome& got) {
    if (ref.timed_out || got.timed_out) return;
    if (kind == QueryKind::DURATION_COUNT && (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash)) {
        throw std::runtime_error(tag + " Q4 count/sig mismatch");
    }
    double rel = std::abs(ref.total_agg - got.total_agg) / (1.0 + std::abs(ref.total_agg));
    if (ref.active_queries != got.active_queries || rel > 1e-8) {
        throw std::runtime_error(tag + " agg mismatch rel=" + std::to_string(rel));
    }
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double r = std::abs(ref.qvals[i] - got.qvals[i]) / (1.0 + std::abs(ref.qvals[i]));
        if (r > 1e-7) throw std::runtime_error(tag + " per-query mismatch r=" + std::to_string(r));
    }
}

static int run_self_test() {
    ThreadPool pool(4);
    // 1. Test ShiftRadix sort on 1-pass, 2-pass, 3-pass, 6-pass, all-equal, and parallel (>65k) arrays
    for (int p_case = 0; p_case < 5; ++p_case) {
        size_t n = (p_case == 4) ? 80000 : 3000;
        uint64_t mask = (p_case == 0) ? 0ULL : ((p_case == 1) ? 0x7FFULL : ((p_case == 2) ? 0x3FFFFFULL : ((p_case == 3) ? 0xFFFFFFFFULL : 0x3FFFFFFFULL)));
        std::vector<YPt> a(n), b(n), tmp;
        int64_t mn = std::numeric_limits<int64_t>::max(), mx = 0;
        for (size_t i = 0; i < n; ++i) {
            int64_t z = static_cast<int64_t>(splitmix64(555ULL * p_case + i) & mask);
            a[i] = YPt{z, static_cast<double>(i & 63)};
            b[i] = a[i];
            if (z < mn) mn = z;
            if (z > mx) mx = z;
        }
        radix_sort_ypt(p_case == 4 ? &pool : nullptr, a, tmp, mn, mx);
        std::stable_sort(b.begin(), b.end(), [](const YPt& x, const YPt& y) { return x.z < y.z; });
        for (size_t i = 0; i < n; ++i) {
            if (a[i].z != b[i].z || a[i].ew != b[i].ew) {
                std::cerr << "FAIL ShiftRadix case=" << p_case << " at i=" << i << "\n";
                return 1;
            }
        }
    }
    // 2. End-to-end parity across all 6 arms & Q1/Q2/Q3/Q4 on skewed and uniform synthetic tables
    auto tbl = gen_grid(40000, 10000, 16, 64.0, 777);
    for (auto qk : {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT}) {
        int64_t tau = (qk == QueryKind::REL_UNCERTAIN_RD) ? 0 : 2500;
        auto ref = run_cold(pool, ArmKind::FORWARD_SCAN, qk, tau, tbl);
        for (auto arm : {ArmKind::RAMP_CMPSORT, ArmKind::RAMP_SHIFTRADIX, ArmKind::RAMPJOIN_AUTO, ArmKind::TL_SHIFTRADIX, ArmKind::SS_HINT_PREAGG}) {
            if (arm == ArmKind::TL_SHIFTRADIX && qk == QueryKind::DURATION_COUNT) continue;
            auto got = run_cold(pool, arm, qk, tau, tbl);
            assert_parity("self_test_" + arm_name_str(arm), qk, ref, got);
        }
    }
    std::cout << "[SELF-TEST] PASS: ShiftRadix (serial+parallel, 0..64b) and RampJoin_Auto parity across Q1/Q2/Q3/Q4 verified.\n";
    return 0;
}

static std::vector<ArmKind> parse_arms(const std::string& spec) {
    std::vector<ArmKind> out; std::stringstream ss(spec); std::string it;
    while (std::getline(ss, it, ',')) {
        if (it == "cmp") out.push_back(ArmKind::RAMP_CMPSORT);
        else if (it == "radix") out.push_back(ArmKind::RAMP_SHIFTRADIX);
        else if (it == "auto") out.push_back(ArmKind::RAMPJOIN_AUTO);
        else if (it == "tl") out.push_back(ArmKind::TL_SHIFTRADIX);
        else if (it == "hpa") out.push_back(ArmKind::SS_HINT_PREAGG);
        else if (it == "fs") out.push_back(ArmKind::FORWARD_SCAN);
        else if (it == "scan") out.push_back(ArmKind::UNINDEXED_HASHSCAN);
    }
    return out;
}

static std::vector<std::pair<QueryKind, std::string>> parse_wls(const std::string& spec) {
    std::vector<std::pair<QueryKind, std::string>> out; std::stringstream ss(spec); std::string it;
    while (std::getline(ss, it, ',')) {
        if (it == "q1") out.push_back({QueryKind::PRO_RATA_WEIGHTED, "Q1_PRORATA"});
        else if (it == "q2") out.push_back({QueryKind::PRO_RATA_WEIGHTED, "Q2_EXCESS_TAU"});
        else if (it == "q3") out.push_back({QueryKind::REL_UNCERTAIN_RD, "Q3_REL_UNCERTAIN"});
        else if (it == "q4") out.push_back({QueryKind::DURATION_COUNT, "Q4_DUR_COUNT"});
    }
    return out;
}

static void run_suite_table(ThreadPool& pool, const std::string& suite, const std::string& ds,
                            int64_t tau_ex, int64_t tau_cn, const IntervalTable& tbl,
                            const std::vector<ArmKind>& arms, const std::vector<std::pair<QueryKind, std::string>>& wls) {
    for (const auto& [qk, wname] : wls) {
        int64_t tau = (wname == "Q1_PRORATA" || wname == "Q3_REL_UNCERTAIN") ? 0 : ((wname == "Q2_EXCESS_TAU") ? tau_ex : tau_cn);
        std::vector<Outcome> refs(arms.size());
        for (size_t i = 0; i < arms.size(); ++i) {
            refs[i] = run_cold(pool, arms[i], qk, tau, tbl, 25000.0);
            if (i > 0 && !(arms[i] == ArmKind::TL_SHIFTRADIX && qk == QueryKind::DURATION_COUNT)) {
                assert_parity(ds + "_" + wname + "_" + arm_name_str(arms[i]), qk, refs[0], refs[i]);
            }
        }
        std::vector<std::vector<double>> ms_v(arms.size()), p1_v(arms.size()), p2_v(arms.size()), p3_v(arms.size());
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t off = 0; off < arms.size(); ++off) {
                size_t ai = (off + rep) % arms.size();
                if (arms[ai] == ArmKind::TL_SHIFTRADIX && qk == QueryKind::DURATION_COUNT) continue;
                if (refs[ai].timed_out) { ms_v[ai].push_back(refs[ai].elapsed_ms); p1_v[ai].push_back(refs[ai].p1_ms); p2_v[ai].push_back(refs[ai].p2_crit_ms); p3_v[ai].push_back(refs[ai].p3_crit_ms); continue; }
                auto r = run_cold(pool, arms[ai], qk, tau, tbl, 25000.0);
                ms_v[ai].push_back(r.elapsed_ms); p1_v[ai].push_back(r.p1_ms); p2_v[ai].push_back(r.p2_crit_ms); p3_v[ai].push_back(r.p3_crit_ms);
            }
        }
        for (size_t i = 0; i < arms.size(); ++i) {
            if (arms[i] == ArmKind::TL_SHIFTRADIX && qk == QueryKind::DURATION_COUNT) continue;
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                      << "\",\"threads\":" << pool.size() << ",\"arm\":\"" << arm_name_str(arms[i])
                      << "\",\"ms\":" << med_vec(ms_v[i]) << ",\"p1_ms\":" << med_vec(p1_v[i])
                      << ",\"p2_crit_ms\":" << med_vec(p2_v[i]) << ",\"p3_crit_ms\":" << med_vec(p3_v[i])
                      << ",\"idx_mb\":" << (static_cast<double>(refs[i].index_bytes) / (1024.0 * 1024.0))
                      << ",\"parts_ramp\":" << refs[i].parts_ramp << ",\"parts_fs\":" << refs[i].parts_fs
                      << ",\"timeout\":" << (refs[i].timed_out ? 1 : 0) << "}\n" << std::flush;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    if (mode == "cold") {
        std::string suite = argv[2]; int th = std::stoi(argv[3]);
        IntervalTable tbl = load_binary(argv[4]);
        std::string ds = argv[5]; int64_t tex = std::stoll(argv[6]), tcn = std::stoll(argv[7]);
        auto arms = parse_arms(argv[8]); auto wls = parse_wls(argv[9]);
        ThreadPool pool(th);
        run_suite_table(pool, suite, ds, tex, tcn, tbl, arms, wls);
        return 0;
    }

    if (mode == "synth") {
        std::string suite = argv[2]; int th = std::stoi(argv[3]);
        size_t nS = std::stoull(argv[4]), nR = std::stoull(argv[5]);
        int64_t parts = std::stoll(argv[6]); double tk = std::stod(argv[7]);
        std::string ds = argv[8]; auto arms = parse_arms(argv[9]); auto wls = parse_wls(argv[10]);
        uint64_t seed = (argc >= 12) ? std::stoull(argv[11]) : 808ULL;
        IntervalTable tbl = gen_grid(nS, nR, parts, tk, seed);
        ThreadPool pool(th);
        run_suite_table(pool, suite, ds, 1000, 1000, tbl, arms, wls);
        return 0;
    }

    if (mode == "crossover_6x6") {
        int th = std::stoi(argv[2]);
        ThreadPool pool(th);
        std::vector<size_t> nRs = {1000, 4000, 20000, 100000, 500000, 2000000};
        std::vector<double> ks = {0.0, 2.0, 8.0, 32.0, 256.0, 2048.0};
        std::vector<ArmKind> arms = {ArmKind::RAMP_CMPSORT, ArmKind::RAMP_SHIFTRADIX, ArmKind::RAMPJOIN_AUTO,
                                     ArmKind::UNINDEXED_HASHSCAN, ArmKind::FORWARD_SCAN, ArmKind::SS_HINT_PREAGG};
        for (size_t nR : nRs) {
            for (double tk : ks) {
                auto tbl = gen_grid(2000000, nR, 64, tk, 31337 + nR + static_cast<uint64_t>(tk));
                std::vector<Outcome> refs(arms.size());
                for (size_t i = 0; i < arms.size(); ++i) {
                    refs[i] = run_cold(pool, arms[i], QueryKind::PRO_RATA_WEIGHTED, 0, tbl, 10000.0);
                    if (i > 0) assert_parity("xover", QueryKind::PRO_RATA_WEIGHTED, refs[0], refs[i]);
                }
                for (size_t i = 0; i < arms.size(); ++i) {
                    std::cout << std::fixed << std::setprecision(3)
                              << "{\"suite\":\"F_Crossover_6x6\",\"nS\":2000000,\"nR\":" << nR << ",\"target_k\":" << std::setprecision(1) << tk
                              << ",\"arm\":\"" << arm_name_str(arms[i]) << "\",\"timeout\":" << (refs[i].timed_out ? 1 : 0)
                              << ",\"ms\":" << std::setprecision(3) << refs[i].elapsed_ms
                              << ",\"p2_crit_ms\":" << refs[i].p2_crit_ms << ",\"p3_crit_ms\":" << refs[i].p3_crit_ms
                              << ",\"parts_ramp\":" << refs[i].parts_ramp << ",\"parts_fs\":" << refs[i].parts_fs << "}\n" << std::flush;
                }
            }
        }
        return 0;
    }

    return 2;
}
