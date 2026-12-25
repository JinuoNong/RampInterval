// ramp_e013_prec_cyc_dyn_bench.cpp — e013 Reviewer-Fix Precision, Instrumented Cycles/LOO, & Dynamic Re-Anchoring
// Compiles cleanly under g++ 9+:
//   g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_e013_prec_cyc_dyn_bench.cpp -o ramp_e013
//
// Addresses reviewer critiques [C4], [M3], [M4], and LOO [C5]:
//   Suite A: Unified 16t 200k x 10k Q1 (vs __int128) & Q3 (vs __float128) precision across 16B YPt64 vs 32B YPt80/128,
//            plus canonical real-workload Q1 accumulator/footprint tradeoff (ClickBench, TPC-H, AARHUS-BOOKS).
//   Suite B: Truly comparator-instrumented 1t RDTSCP memory-touch attribution (64 partitions, m_p=15,625) on
//            RampInterval vs Sparse-CSR SS_HINT_PreAgg vs PVLDB'17 ForwardScan; plus 16t Leave-One-Out ablation (-Coal included).
//   Suite C: Dynamic BlockFenwick (B=128, O(K) reverse-Fenwick linear rebuild + O(K) sliding-window origin re-anchoring),
//            SIGMOD'22 Sec 4.4 Hybrid Static+Delta HINT (SS_HINT_Hybrid_Delta), Dynamic_HINT_Inc, BatchRebuild, LazyScan,
//            with exact dynamic memory reporting (dyn_mb incl. unordered_map overhead), Q1 & Q4 scaling, and drift verification.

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
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <x86intrin.h>

namespace {

__extension__ typedef __float128 f128;
using i128 = __int128;

static inline long double abs_ld(long double x) { return (x < 0.0L) ? -x : x; }
static inline f128 abs_f128(f128 x) { return (x < static_cast<f128>(0.0)) ? -x : x; }

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline uint64_t rdtscp_now() {
    unsigned aux = 0;
    return __rdtscp(&aux);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

template <typename T>
static inline size_t umap_mem_bytes(const T& m) {
    // libstdc++ _Hashtable node: next* (8) + payload (~sizeof(value_type)) + malloc header (~16) aligned
    return m.bucket_count() * sizeof(void*)
         + m.size() * (sizeof(typename T::value_type) + 16);
}

// ============================================================================
// Persistent ThreadPool
// ============================================================================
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
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    int size() const { return t_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (t_ <= 1) { fn(0); return; }
        std::function<void(int)> task(std::forward<Fn>(fn));
        { std::lock_guard<std::mutex> lk(mu_); cur_fn_ = &task; pending_.store(t_, std::memory_order_release); gen_++; }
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
    std::mutex mu_; std::condition_variable cv_start_;
    std::mutex done_mu_; std::condition_variable cv_done_;
    std::function<void(int)>* cur_fn_ = nullptr;
    std::atomic<int> pending_{0};
    uint64_t gen_ = 0;
    bool stop_ = false;
};

struct IntervalTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

struct IntervalRec { int64_t key, st, en; double w; uint32_t id; };

static IntervalTable load_binary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    IntervalTable tbl; tbl.ns = ns; tbl.nr = nr;
    tbl.s_key.resize(ns); tbl.s_st.resize(ns); tbl.s_en.resize(ns); tbl.s_w.resize(ns);
    tbl.r_key.resize(nr); tbl.r_st.resize(nr); tbl.r_en.resize(nr);
    ifs.read(reinterpret_cast<char*>(tbl.s_key.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_st.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_en.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.s_w.data()), ns * sizeof(double));
    ifs.read(reinterpret_cast<char*>(tbl.r_key.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_st.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(tbl.r_en.data()), nr * sizeof(int64_t));
    return tbl;
}

static IntervalTable gen_grid(size_t nS, size_t nR, int64_t parts, double target_k, uint64_t seed) {
    IntervalTable tbl; tbl.ns = nS; tbl.nr = nR;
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
        tbl.s_st[i] = st; tbl.s_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        tbl.s_w[i] = 1.0 + static_cast<double>(h1 & 63ULL);
    }
    int64_t r_shift = (target_k <= 0.0) ? (span + 4 * L + 1000) : 0;
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 55) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 55) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + r_shift + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        tbl.r_st[i] = st; tbl.r_en[i] = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
    }
    return tbl;
}

static constexpr int NUM_BUCKETS = 256;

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
                double wv = (w != nullptr) ? w[i] : 1.0;
                out[bk][cur[bk]++] = IntervalRec{keys[i], st[i], en[i], wv, static_cast<uint32_t>(i)};
            }
        });
    };
    part_side(tbl.ns, tbl.s_key.data(), tbl.s_st.data(), tbl.s_en.data(), tbl.s_w.data(), sbuck);
    part_side(tbl.nr, tbl.r_key.data(), tbl.r_st.data(), tbl.r_en.data(), nullptr, rbuck);
}

// ============================================================================
// Suite A: Unified 16t 200k x 10k Precision (Q1 vs __int128, Q3 vs __float128)
//          + Real-Data Accumulator / Memory Tradeoff
// ============================================================================
struct PrecDataset {
    std::string name;
    size_t ns = 0, nr = 0;
    int64_t parts = 16;
    std::vector<int64_t> s_key, s_st, s_en, s_w_int;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

static PrecDataset gen_prec_200kx10k(const std::string& name, int64_t base_ts, int64_t span,
                                      int64_t max_len, bool cancel, uint32_t bursts, uint64_t seed) {
    PrecDataset d;
    d.name = name; d.ns = 200000; d.nr = 10000; d.parts = 16;
    d.s_key.resize(d.ns); d.s_st.resize(d.ns); d.s_en.resize(d.ns); d.s_w_int.resize(d.ns); d.s_w.resize(d.ns);
    d.r_key.resize(d.nr); d.r_st.resize(d.nr); d.r_en.resize(d.nr);
    int64_t bw = std::max<int64_t>(max_len * 200LL, 1000LL);
    for (size_t i = 0; i < d.ns; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        d.s_key[i] = static_cast<int64_t>(i % 16ULL);
        int64_t st = (bursts > 1)
            ? (base_ts + static_cast<int64_t>((static_cast<i128>(span - bw) * static_cast<i128>((i / 16ULL) % bursts)) / static_cast<i128>(bursts - 1)) + static_cast<int64_t>(h1 % static_cast<uint64_t>(bw)))
            : (base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span)));
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.s_st[i] = st; d.s_en[i] = st + len;
        int64_t mag = 1 + static_cast<int64_t>((h1 >> 32) % 1000ULL);
        int64_t wi = (cancel && (i & 1)) ? -mag : mag;
        d.s_w_int[i] = wi;
        d.s_w[i] = static_cast<double>(wi);
    }
    for (size_t i = 0; i < d.nr; ++i) {
        uint64_t h1 = splitmix64((seed + 17) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 17) ^ (i * 0xbf58476d1ce4e5b9ULL));
        d.r_key[i] = static_cast<int64_t>(i % 16ULL);
        int64_t st = (bursts > 1)
            ? (base_ts + static_cast<int64_t>((static_cast<i128>(span - bw) * static_cast<i128>((i / 16ULL) % bursts)) / static_cast<i128>(bursts - 1)) + static_cast<int64_t>(h1 % static_cast<uint64_t>(bw)))
            : (base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span)));
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.r_st[i] = st; d.r_en[i] = st + len;
    }
    return d;
}

static PrecDataset sample_prec_from_table(const std::string& name, const IntervalTable& tbl, size_t max_q) {
    PrecDataset d; d.name = name; d.ns = tbl.ns;
    d.s_key = tbl.s_key; d.s_st = tbl.s_st; d.s_en = tbl.s_en; d.s_w = tbl.s_w;
    d.s_w_int.resize(d.ns);
    for (size_t i = 0; i < d.ns; ++i) d.s_w_int[i] = static_cast<int64_t>(std::llround(tbl.s_w[i]));
    size_t stride = std::max<size_t>(1, tbl.nr / max_q);
    for (size_t i = 0; i < tbl.nr && d.r_key.size() < max_q; i += stride) {
        d.r_key.push_back(tbl.r_key[i]); d.r_st.push_back(tbl.r_st[i]); d.r_en.push_back(tbl.r_en[i]);
    }
    d.nr = d.r_key.size();
    return d;
}

static std::vector<i128> compute_q1_int128_oracle(const PrecDataset& d, ThreadPool& pool) {
    struct IV { int64_t st, en, w; };
    struct QR { int64_t st, en; size_t id; };
    std::unordered_map<int64_t, std::vector<IV>> Sp;
    std::unordered_map<int64_t, std::vector<QR>> Rp;
    for (size_t i = 0; i < d.ns; ++i) if (d.s_en[i] > d.s_st[i]) Sp[d.s_key[i]].push_back({d.s_st[i], d.s_en[i], d.s_w_int[i]});
    for (size_t i = 0; i < d.nr; ++i) if (d.r_en[i] > d.r_st[i]) Rp[d.r_key[i]].push_back({d.r_st[i], d.r_en[i], i});
    std::vector<int64_t> keys;
    for (const auto& kv : Rp) if (Sp.count(kv.first)) keys.push_back(kv.first);

    std::vector<i128> out(d.nr, 0);
    std::atomic<size_t> nk{0};
    pool.run([&](int /*tid*/) {
        std::vector<size_t> active;
        while (true) {
            size_t ki = nk.fetch_add(1, std::memory_order_relaxed);
            if (ki >= keys.size()) break;
            auto& sv = Sp[keys[ki]];
            auto& rv = Rp[keys[ki]];
            std::sort(sv.begin(), sv.end(), [](const IV& a, const IV& b) { return a.st < b.st; });
            std::sort(rv.begin(), rv.end(), [](const QR& a, const QR& b) { return a.st < b.st; });
            active.clear(); size_t sp = 0;
            for (const auto& q : rv) {
                size_t w = 0;
                for (size_t a : active) if (sv[a].en > q.st) active[w++] = a;
                active.resize(w);
                while (sp < sv.size() && sv[sp].st < q.en) {
                    if (sv[sp].en > q.st) active.push_back(sp);
                    ++sp;
                }
                i128 acc = 0;
                for (size_t a : active) {
                    int64_t ov = std::min(q.en, sv[a].en) - std::max(q.st, sv[a].st);
                    if (ov > 0) acc += static_cast<i128>(ov) * static_cast<i128>(sv[a].w);
                }
                out[q.id] = acc;
            }
        }
    });
    return out;
}

static std::vector<f128> compute_q3_f128_oracle(const PrecDataset& d, ThreadPool& pool) {
    struct IV { int64_t st, en; f128 ew; };
    struct QR { int64_t st, en; size_t id; };
    std::unordered_map<int64_t, std::vector<IV>> Sp;
    std::unordered_map<int64_t, std::vector<QR>> Rp;
    for (size_t i = 0; i < d.ns; ++i) {
        int64_t sl = d.s_en[i] - d.s_st[i];
        if (sl > 0) Sp[d.s_key[i]].push_back({d.s_st[i], d.s_en[i], static_cast<f128>(d.s_w[i]) / static_cast<f128>(sl)});
    }
    for (size_t i = 0; i < d.nr; ++i) if (d.r_en[i] > d.r_st[i]) Rp[d.r_key[i]].push_back({d.r_st[i], d.r_en[i], i});
    std::vector<int64_t> keys;
    for (const auto& kv : Rp) if (Sp.count(kv.first)) keys.push_back(kv.first);

    std::vector<f128> out(d.nr, static_cast<f128>(0.0));
    std::atomic<size_t> nk{0};
    pool.run([&](int /*tid*/) {
        std::vector<size_t> active;
        while (true) {
            size_t ki = nk.fetch_add(1, std::memory_order_relaxed);
            if (ki >= keys.size()) break;
            auto& sv = Sp[keys[ki]];
            auto& rv = Rp[keys[ki]];
            std::sort(sv.begin(), sv.end(), [](const IV& a, const IV& b) { return a.st < b.st; });
            std::sort(rv.begin(), rv.end(), [](const QR& a, const QR& b) { return a.st < b.st; });
            active.clear(); size_t sp = 0;
            for (const auto& q : rv) {
                size_t w = 0;
                for (size_t a : active) if (sv[a].en > q.st) active[w++] = a;
                active.resize(w);
                while (sp < sv.size() && sv[sp].st < q.en) {
                    if (sv[sp].en > q.st) active.push_back(sp);
                    ++sp;
                }
                f128 acc = static_cast<f128>(0.0);
                for (size_t a : active) {
                    int64_t ov = std::min(q.en, sv[a].en) - std::max(q.st, sv[a].st);
                    if (ov > 0) acc += static_cast<f128>(ov) * sv[a].ew;
                }
                out[q.id] = acc;
            }
        }
    });
    return out;
}

template <typename WStorageT, typename AccT>
static std::pair<double, std::vector<AccT>> run_prec_ramp(const PrecDataset& d, bool is_q3, bool use_shift, ThreadPool& pool) {
    struct IV { int64_t st, en; double w; };
    struct QR { int64_t st, en; size_t id; };
    std::unordered_map<int64_t, std::vector<IV>> Sp;
    std::unordered_map<int64_t, std::vector<QR>> Rp;
    for (size_t i = 0; i < d.ns; ++i) if (d.s_en[i] > d.s_st[i]) Sp[d.s_key[i]].push_back({d.s_st[i], d.s_en[i], d.s_w[i]});
    for (size_t i = 0; i < d.nr; ++i) if (d.r_en[i] > d.r_st[i]) Rp[d.r_key[i]].push_back({d.r_st[i], d.r_en[i], i});
    std::vector<int64_t> keys;
    for (const auto& kv : Rp) if (Sp.count(kv.first)) keys.push_back(kv.first);

    double t0 = now_ms();
    std::vector<AccT> out(d.nr, static_cast<AccT>(0));
    std::atomic<size_t> nk{0};
    pool.run([&](int /*tid*/) {
        struct Pt { int64_t z; WStorageT ew; };
        while (true) {
            size_t ki = nk.fetch_add(1, std::memory_order_relaxed);
            if (ki >= keys.size()) break;
            const auto& sv = Sp[keys[ki]];
            const auto& rv = Rp[keys[ki]];
            size_t m = sv.size();
            int64_t origin = 0;
            if (use_shift) {
                origin = rv[0].st;
                for (const auto& q : rv) origin = std::min(origin, q.st);
            }
            std::vector<Pt> xp(m), yp(m);
            for (size_t i = 0; i < m; ++i) {
                int64_t sl = sv[i].en - sv[i].st;
                WStorageT ew = is_q3
                    ? static_cast<WStorageT>(static_cast<AccT>(sv[i].w) / static_cast<AccT>(sl))
                    : static_cast<WStorageT>(sv[i].w);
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
                AccT wx = static_cast<AccT>(xp[i].ew), wy = static_cast<AccT>(yp[i].ew);
                swx[i] = swx[i + 1] + wx; swzx[i] = swzx[i + 1] + wx * static_cast<AccT>(xc[i]);
                swy[i] = swy[i + 1] + wy; swzy[i] = swzy[i + 1] + wy * static_cast<AccT>(yc[i]);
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

template <typename GotT>
static void emit_prec_q1_row(const PrecDataset& d, const std::string& arm, const std::vector<i128>& orc,
                             const std::vector<GotT>& got, double ms, int th) {
    f128 max_rel = static_cast<f128>(0.0);
    size_t bad = 0;
    for (size_t i = 0; i < orc.size(); ++i) {
        f128 ref = static_cast<f128>(orc[i]);
        f128 val = static_cast<f128>(got[i]);
        f128 rel = abs_f128(val - ref) / (abs_f128(ref) > static_cast<f128>(1.0) ? abs_f128(ref) : static_cast<f128>(1.0));
        if (rel > max_rel) max_rel = rel;
        if (rel > static_cast<f128>(1e-6)) bad++;
    }
    double pct = 100.0 * static_cast<double>(bad) / static_cast<double>(orc.size());
    std::cout << "{\"suite\":\"A_Prec_200kx10k\",\"query\":\"Q1_PRORATA\",\"dataset\":\"" << d.name
              << "\",\"nS\":" << d.ns << ",\"nR\":" << d.nr << ",\"threads\":" << th
              << ",\"arm\":\"" << arm << "\",\"yp_bytes\":" << (arm == "Shifted_FP64" || arm == "Unshifted_FP64" ? 16 : 32)
              << ",\"ms\":" << std::fixed << std::setprecision(2) << ms
              << ",\"corrupted_pct\":" << pct
              << ",\"max_rel_err\":" << std::scientific << std::setprecision(3) << static_cast<double>(max_rel) << "}\n";
}

template <typename GotT>
static void emit_prec_q3_row(const PrecDataset& d, const std::string& arm, int yp_bytes, const std::vector<f128>& orc,
                             const std::vector<GotT>& got, double ms, int th) {
    f128 max_rel = static_cast<f128>(0.0);
    size_t bad = 0;
    for (size_t i = 0; i < orc.size(); ++i) {
        f128 ref = orc[i];
        f128 val = static_cast<f128>(got[i]);
        f128 abs_e = abs_f128(val - ref);
        f128 rel = (abs_f128(ref) > static_cast<f128>(1e-15))
            ? (abs_e / abs_f128(ref))
            : ((abs_e > static_cast<f128>(1e-12)) ? abs_e : static_cast<f128>(0.0));
        if (rel > max_rel) max_rel = rel;
        if (rel > static_cast<f128>(1e-6)) bad++;
    }
    double pct = 100.0 * static_cast<double>(bad) / static_cast<double>(orc.size());
    std::cout << "{\"suite\":\"A_Prec_200kx10k\",\"query\":\"Q3_REL_UNCERTAIN\",\"dataset\":\"" << d.name
              << "\",\"nS\":" << d.ns << ",\"nR\":" << d.nr << ",\"threads\":" << th
              << ",\"arm\":\"" << arm << "\",\"yp_bytes\":" << yp_bytes
              << ",\"ms\":" << std::fixed << std::setprecision(2) << ms
              << ",\"corrupted_pct\":" << pct
              << ",\"max_rel_err\":" << std::scientific << std::setprecision(3) << static_cast<double>(max_rel) << "}\n";
}

template <typename AccT>
static std::pair<double, double> run_real_q1_footprint(const IntervalTable& tbl, bool scale_cents, ThreadPool& pool,
                                                       std::vector<i128>& q_out_i128, std::vector<long double>& q_out_ld, bool is_int128) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    const int t = pool.size();
    q_out_i128.assign(tbl.nr, 0);
    q_out_ld.assign(tbl.nr, 0.0L);
    std::atomic<int> next_b{0};
    std::vector<size_t> b_bytes(NUM_BUCKETS, 0);

    pool.run([&](int /*tid*/) {
        struct YP { int64_t z; i128 w; };
        std::vector<IntervalRec> s_act;
        std::vector<YP> yp;
        std::vector<int64_t> xc, yc;
        std::vector<AccT> swx, swzx, swy, swzy;
        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;
            auto cmp = [](const IntervalRec& a, const IntervalRec& c) {
                return (a.key != c.key) ? a.key < c.key : (a.st < c.st);
            };
            std::sort(sv.begin(), sv.end(), cmp);
            std::sort(rv.begin(), rv.end(), cmp);
            size_t si = 0, ri = 0, ib = 0;
            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                const IntervalRec* S = sv.data() + si; size_t nS = se - si;
                const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

                int64_t min_A = std::numeric_limits<int64_t>::max(), max_Bp = std::numeric_limits<int64_t>::min();
                for (size_t i = 0; i < nR; ++i) {
                    if (R[i].en > R[i].st) { min_A = std::min(min_A, R[i].st); max_Bp = std::max(max_Bp, R[i].en); }
                }
                if (min_A > max_Bp || S[0].st >= max_Bp) { si = se; ri = re; continue; }

                int64_t orig = min_A;
                s_act.clear(); yp.clear();
                for (size_t i = 0; i < nS; ++i) {
                    if (S[i].st >= max_Bp) break;
                    if (S[i].en <= S[i].st || S[i].en <= min_A) continue;
                    i128 iw = scale_cents ? static_cast<i128>(std::llround(S[i].w * 100.0)) : static_cast<i128>(std::llround(S[i].w));
                    IntervalRec rrec = S[i]; rrec.w = static_cast<double>(iw);
                    s_act.push_back(rrec);
                    yp.push_back({S[i].en - orig, iw});
                }
                size_t m = s_act.size();
                if (m == 0) { si = se; ri = re; continue; }
                std::sort(yp.begin(), yp.end(), [](const YP& a, const YP& c) { return a.z < c.z; });
                xc.resize(m); yc.resize(m);
                swx.resize(m + 1); swzx.resize(m + 1); swy.resize(m + 1); swzy.resize(m + 1);
                swx[m] = AccT(0); swzx[m] = AccT(0); swy[m] = AccT(0); swzy[m] = AccT(0);
                for (size_t i = m; i-- > 0;) {
                    int64_t xz = s_act[i].st - orig; AccT xw = static_cast<AccT>(std::llround(s_act[i].w));
                    xc[i] = xz; swx[i] = swx[i + 1] + xw; swzx[i] = swzx[i + 1] + xw * static_cast<AccT>(xz);
                    int64_t yz = yp[i].z; AccT yw = static_cast<AccT>(yp[i].w);
                    yc[i] = yz; swy[i] = swy[i + 1] + yw; swzy[i] = swzy[i + 1] + yw * static_cast<AccT>(yz);
                }
                ib += m * (2 * sizeof(int64_t) + 4 * sizeof(AccT));
                size_t p_yA = 0, p_xA = 0;
                for (size_t r = 0; r < nR; ++r) {
                    if (R[r].en <= R[r].st) continue;
                    int64_t A = R[r].st - orig, Bp = R[r].en - orig;
                    while (p_yA < m && yc[p_yA] <= A) p_yA++;
                    while (p_xA < m && xc[p_xA] <= A) p_xA++;
                    size_t iyB = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), Bp) - yc.begin());
                    size_t ixB = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), Bp) - xc.begin());
                    AccT val = (swzy[p_yA] - static_cast<AccT>(A) * swy[p_yA]) - (swzx[p_xA] - static_cast<AccT>(A) * swx[p_xA])
                             - ((swzy[iyB] - static_cast<AccT>(Bp) * swy[iyB]) - (swzx[ixB] - static_cast<AccT>(Bp) * swx[ixB]));
                    if (is_int128) q_out_i128[R[r].id] = static_cast<i128>(val);
                    else q_out_ld[R[r].id] = static_cast<long double>(val);
                }
                si = se; ri = re;
            }
            b_bytes[b] = ib;
        }
    });
    (void)t;
    double dt = now_ms() - t0;
    size_t tot_b = 0;
    for (size_t x : b_bytes) tot_b += x;
    return {dt, static_cast<double>(tot_b) / (1024.0 * 1024.0)};
}

// ============================================================================
// Suite B: Truly Comparator-Instrumented 1t RDTSCP Cycles (64 Parts) + Canonical LOO
// ============================================================================
struct InstOutcome {
    double ms = 0.0, p1_ms = 0.0, p2_ms = 0.0, p3_ms = 0.0;
    uint64_t touched = 0, build_cyc = 0, probe_cyc = 0, active_q = 0, count_sum = 0;
    double total_agg = 0.0;
};

static InstOutcome run_inst_ramp(const IntervalTable& tbl, int nthreads,
                                 bool use_coal, bool use_clip, bool use_16b, bool use_mono, bool use_byp) {
    ThreadPool pool(nthreads);
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    const int t = pool.size();
    std::vector<uint64_t> w_qc(t, 0), w_tch(t, 0), w_bc(t, 0), w_pc(t, 0);
    std::vector<long double> w_sum(t, 0.0L);
    std::vector<double> w_b(t, 0.0), w_p(t, 0.0);
    std::atomic<int> next_b{0};

    pool.run([&](int tid) {
        struct YP { int64_t z; double w; };
        struct LYP { int64_t z; long double w; long double wz; };
        std::vector<IntervalRec> s_act;
        std::vector<YP> yp;
        std::vector<int64_t> xc, yc;
        std::vector<long double> swx, swzx, swy, swzy;
        uint64_t lqc = 0, ltch = 0, lbc = 0, lpc = 0;
        long double lsum = 0.0L;
        double lb = 0.0, lp = 0.0;

        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
            std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
            std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
            lb += now_ms() - tb0; lbc += rdtscp_now() - bc0;

            size_t si = 0, ri = 0;
            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                const IntervalRec* S = sv.data() + si; size_t nS = se - si;
                const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

                int64_t min_A = std::numeric_limits<int64_t>::max(), max_Bp = std::numeric_limits<int64_t>::min();
                size_t valid_R = 0;
                for (size_t r = 0; r < nR; ++r) {
                    if (R[r].en <= R[r].st) continue;
                    valid_R++; min_A = std::min(min_A, R[r].st); max_Bp = std::max(max_Bp, R[r].en);
                }
                if (valid_R == 0 || (use_clip && S[0].st >= max_Bp)) { si = se; ri = re; continue; }

                if (use_byp && (nS <= 32 || nS * valid_R <= 256)) {
                    double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                    for (size_t r = 0; r < nR; ++r) {
                        int64_t rs = R[r].st, rv_e = R[r].en;
                        if (rv_e <= rs) continue;
                        long double acc = 0.0L;
                        for (size_t s = 0; s < nS; ++s) {
                            if (S[s].st >= rv_e) break;
                            ltch++;
                            int64_t ov = std::min(rv_e, S[s].en) - std::max(rs, S[s].st);
                            if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(S[s].w);
                        }
                        if (abs_ld(acc) > 1e-11L) { lqc++; lsum += acc; }
                    }
                    lp += now_ms() - tp0; lpc += rdtscp_now() - pc0;
                    si = se; ri = re; continue;
                }

                double tb1 = now_ms(); uint64_t bc1 = rdtscp_now();
                int64_t orig = use_clip ? min_A : S[0].st;
                size_t lx = 0, ly = 0;
                if (use_16b) {
                    s_act.clear(); yp.clear();
                    for (size_t i = 0; i < nS; ++i) {
                        if (use_clip && S[i].st >= max_Bp) break;
                        if (S[i].en <= S[i].st) continue;
                        if (use_clip && S[i].en <= min_A) continue;
                        s_act.push_back(S[i]);
                        yp.push_back({S[i].en - orig, S[i].w});
                    }
                    size_t m = s_act.size();
                    if (m == 0) { lb += now_ms() - tb1; lbc += rdtscp_now() - bc1; si = se; ri = re; continue; }
                    if (use_byp && (m <= 32 || m * valid_R <= 256)) {
                        lb += now_ms() - tb1; lbc += rdtscp_now() - bc1;
                        double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                        for (size_t r = 0; r < nR; ++r) {
                            int64_t rs = R[r].st, rv_e = R[r].en; if (rv_e <= rs) continue;
                            long double acc = 0.0L;
                            for (size_t s = 0; s < m; ++s) {
                                if (s_act[s].st >= rv_e) break;
                                ltch++;
                                int64_t ov = std::min(rv_e, s_act[s].en) - std::max(rs, s_act[s].st);
                                if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s_act[s].w);
                            }
                            if (abs_ld(acc) > 1e-11L) { lqc++; lsum += acc; }
                        }
                        lp += now_ms() - tp0; lpc += rdtscp_now() - pc0;
                        si = se; ri = re; continue;
                    }
                    std::sort(yp.begin(), yp.end(), [](const YP& a, const YP& c) { return a.z < c.z; });
                    if (use_coal) {
                        xc.clear(); yc.clear();
                        std::vector<long double> xgw, ygw;
                        for (size_t i = 0; i < m;) {
                            int64_t z = s_act[i].st - orig; long double sw = 0.0L;
                            while (i < m && s_act[i].st - orig == z) { sw += static_cast<long double>(s_act[i].w); ++i; }
                            xc.push_back(z); xgw.push_back(sw);
                        }
                        for (size_t i = 0; i < m;) {
                            int64_t z = yp[i].z; long double sw = 0.0L;
                            while (i < m && yp[i].z == z) { sw += static_cast<long double>(yp[i].w); ++i; }
                            yc.push_back(z); ygw.push_back(sw);
                        }
                        lx = xc.size(); ly = yc.size();
                        swx.resize(lx + 1); swzx.resize(lx + 1); swy.resize(ly + 1); swzy.resize(ly + 1);
                        swx[lx] = 0.0L; swzx[lx] = 0.0L;
                        for (size_t i = lx; i-- > 0;) { swx[i] = swx[i + 1] + xgw[i]; swzx[i] = swzx[i + 1] + xgw[i] * xc[i]; }
                        swy[ly] = 0.0L; swzy[ly] = 0.0L;
                        for (size_t i = ly; i-- > 0;) { swy[i] = swy[i + 1] + ygw[i]; swzy[i] = swzy[i + 1] + ygw[i] * yc[i]; }
                    } else {
                        lx = m; ly = m; xc.resize(m); yc.resize(m);
                        swx.resize(m + 1); swzx.resize(m + 1); swy.resize(m + 1); swzy.resize(m + 1);
                        swx[m] = 0.0L; swzx[m] = 0.0L; swy[m] = 0.0L; swzy[m] = 0.0L;
                        for (size_t i = m; i-- > 0;) {
                            int64_t xz = s_act[i].st - orig; long double xw = static_cast<long double>(s_act[i].w);
                            xc[i] = xz; swx[i] = swx[i + 1] + xw; swzx[i] = swzx[i + 1] + xw * xz;
                            int64_t yz = yp[i].z; long double yw = static_cast<long double>(yp[i].w);
                            yc[i] = yz; swy[i] = swy[i + 1] + yw; swzy[i] = swzy[i + 1] + yw * yz;
                        }
                    }
                } else {
                    // -Compact16B ablation: fresh per-partition 48B LYP allocations & double-sort
                    std::vector<LYP> mx, my;
                    for (size_t i = 0; i < nS; ++i) {
                        if (use_clip && S[i].st >= max_Bp) break;
                        if (S[i].en <= S[i].st || (use_clip && S[i].en <= min_A)) continue;
                        long double w = static_cast<long double>(S[i].w);
                        int64_t xz = S[i].st - orig, yz = S[i].en - orig;
                        mx.push_back({xz, w, w * xz}); my.push_back({yz, w, w * yz});
                    }
                    size_t m = mx.size();
                    if (m == 0) { lb += now_ms() - tb1; lbc += rdtscp_now() - bc1; si = se; ri = re; continue; }
                    std::sort(my.begin(), my.end(), [](const LYP& a, const LYP& c) { return a.z < c.z; });
                    lx = m; ly = m; xc.resize(m); yc.resize(m);
                    swx.assign(m + 1, 0.0L); swzx.assign(m + 1, 0.0L); swy.assign(m + 1, 0.0L); swzy.assign(m + 1, 0.0L);
                    for (size_t i = m; i-- > 0;) {
                        xc[i] = mx[i].z; yc[i] = my[i].z;
                        swx[i] = swx[i + 1] + mx[i].w; swzx[i] = swzx[i + 1] + mx[i].wz;
                        swy[i] = swy[i + 1] + my[i].w; swzy[i] = swzy[i + 1] + my[i].wz;
                    }
                }
                lb += now_ms() - tb1; lbc += rdtscp_now() - bc1;

                double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                size_t pyA = 0, pxA = 0;
                uint64_t real_cmps = 0;
                auto cmp_up = [&](int64_t val, int64_t elem) -> bool { real_cmps++; return val < elem; };
                bool first = true;
                for (size_t r = 0; r < nR; ++r) {
                    int64_t rs = R[r].st, rv_e = R[r].en;
                    if (rv_e <= rs) continue;
                    int64_t A = rs - orig, Bp = rv_e - orig;
                    size_t iyA, ixA;
                    if (use_mono) {
                        if (first) {
                            iyA = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), A, cmp_up) - yc.begin());
                            ixA = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), A, cmp_up) - xc.begin());
                            pyA = iyA; pxA = ixA; first = false;
                        } else {
                            while (pyA < ly) { real_cmps++; if (yc[pyA] <= A) pyA++; else break; }
                            while (pxA < lx) { real_cmps++; if (xc[pxA] <= A) pxA++; else break; }
                            iyA = pyA; ixA = pxA;
                        }
                    } else {
                        iyA = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), A, cmp_up) - yc.begin());
                        ixA = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), A, cmp_up) - xc.begin());
                    }
                    size_t iyB = static_cast<size_t>(std::upper_bound(yc.begin(), yc.end(), Bp, cmp_up) - yc.begin());
                    size_t ixB = static_cast<size_t>(std::upper_bound(xc.begin(), xc.end(), Bp, cmp_up) - xc.begin());
                    real_cmps += 8; // 8 suffix array reads (sw, swz at A and Bp on X and Y)
                    long double acc = (swzy[iyA] - static_cast<long double>(A) * swy[iyA]) - (swzx[ixA] - static_cast<long double>(A) * swx[ixA])
                                    - ((swzy[iyB] - static_cast<long double>(Bp) * swy[iyB]) - (swzx[ixB] - static_cast<long double>(Bp) * swx[ixB]));
                    if (abs_ld(acc) > 1e-11L) { lqc++; lsum += acc; }
                }
                ltch += real_cmps;
                lp += now_ms() - tp0; lpc += rdtscp_now() - pc0;
                si = se; ri = re;
            }
        }
        w_qc[tid] = lqc; w_sum[tid] = lsum; w_tch[tid] = ltch; w_bc[tid] = lbc; w_pc[tid] = lpc;
        w_b[tid] = lb; w_p[tid] = lp;
    });

    InstOutcome out;
    long double gs = 0.0L; double mb = 0.0, mp = 0.0;
    for (int i = 0; i < t; ++i) {
        out.active_q += w_qc[i]; gs += w_sum[i]; out.touched += w_tch[i];
        out.build_cyc += w_bc[i]; out.probe_cyc += w_pc[i];
        mb = std::max(mb, w_b[i]); mp = std::max(mp, w_p[i]);
    }
    out.total_agg = static_cast<double>(gs);
    out.p1_ms = t1 - t0; out.p2_ms = mb; out.p3_ms = mp; out.ms = now_ms() - t0;
    return out;
}

static InstOutcome run_inst_hint_preagg(const IntervalTable& tbl) {
    ThreadPool pool(1);
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    struct HItem { int64_t x, y; double w; };
    struct HMeta { uint32_t cnt = 0; int64_t mn_x = 0, mx_x = 0, mn_y = 0, mx_y = 0; long double sw = 0.0L, swx = 0.0L, swy = 0.0L, swl = 0.0L; };
    struct CSRDiv { std::vector<uint32_t> pids, offs; std::vector<HMeta> meta; std::vector<HItem> items; };

    uint64_t qc = 0, tch = 0, bc = 0, pc = 0;
    long double gsum = 0.0L;
    double bms = 0.0, pms = 0.0;

    for (int b = 0; b < NUM_BUCKETS; ++b) {
        auto& sv = sbuck[b]; auto& rv = rbuck[b];
        if (sv.empty() || rv.empty()) continue;
        double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
        std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
        std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
        bms += now_ms() - tb0; bc += rdtscp_now() - bc0;

        size_t si = 0, ri = 0;
        while (si < sv.size() && ri < rv.size()) {
            int64_t ks = sv[si].key, kr = rv[ri].key;
            if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
            if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
            size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
            size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
            const IntervalRec* S = sv.data() + si; size_t nS = se - si;
            const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

            double tb1 = now_ms(); uint64_t bc1 = rdtscp_now();
            int64_t dmin = S[0].st, dmax = S[0].en;
            for (size_t i = 0; i < nS; ++i) { dmin = std::min(dmin, S[i].st); dmax = std::max(dmax, S[i].en); }
            int64_t span = std::max<int64_t>(1, dmax - dmin);
            int m = 4; size_t tgt = std::max<size_t>(1, nS / 32); while (m < 15 && (1ULL << m) < tgt) m++;
            uint32_t U = 1U << m;
            auto map_pt = [&](int64_t v) -> uint32_t {
                if (v <= dmin) return 0U;
                if (v >= dmax) return U - 1U;
                return static_cast<uint32_t>((static_cast<i128>(v - dmin) * (U - 1U)) / span);
            };
            std::vector<std::array<CSRDiv, 4>> lvls(m + 1);
            std::vector<size_t> loff(m + 1);
            for (int l = 0; l <= m; ++l) loff[l] = (1ULL << l) - 1ULL;
            size_t tot_slots = ((1ULL << (m + 1)) - 1ULL) * 4ULL;
            std::vector<uint32_t> cnt(tot_slots, 0), cur(tot_slots, 0);
            auto decomp = [&](const HItem& it, auto&& em) {
                uint32_t la = map_pt(it.x), lb_u = map_pt(it.y);
                int lvl = m; bool foundone = false, foundzero = false;
                while (lvl >= 0 && la <= lb_u) {
                    if (la == lb_u) { em(lvl, (foundone ? 2 : 0) + (foundzero ? 1 : 0), la, it); break; }
                    if (la & 1U) { em(lvl, (foundone ? 2 : 0) + 1, la, it); foundone = true; la++; }
                    if (!(lb_u & 1U)) { em(lvl, 2 + (foundzero ? 1 : 0), lb_u, it); foundzero = true; if (lb_u == 0) break; lb_u--; }
                    la >>= 1; lb_u >>= 1; lvl--;
                }
            };
            for (size_t i = 0; i < nS; ++i) {
                if (S[i].en <= S[i].st) continue;
                decomp({S[i].st, S[i].en, S[i].w}, [&](int l, int d, uint32_t p, const HItem&) { cnt[(loff[l] + p) * 4 + d]++; });
            }
            for (int l = 0; l <= m; ++l) {
                size_t nb = 1ULL << l;
                for (int d = 0; d < 4; ++d) {
                    auto& dv = lvls[l][d]; uint32_t tot = 0;
                    for (size_t p = 0; p < nb; ++p) {
                        uint32_t c = cnt[(loff[l] + p) * 4 + d];
                        if (c > 0) { dv.pids.push_back(static_cast<uint32_t>(p)); dv.offs.push_back(tot); cur[(loff[l] + p) * 4 + d] = tot; tot += c; }
                    }
                    dv.offs.push_back(tot); dv.items.resize(tot);
                }
            }
            for (size_t i = 0; i < nS; ++i) {
                if (S[i].en <= S[i].st) continue;
                HItem hi{S[i].st, S[i].en, S[i].w};
                decomp(hi, [&](int l, int d, uint32_t p, const HItem& r) { lvls[l][d].items[cur[(loff[l] + p) * 4 + d]++] = r; });
            }
            for (int l = 0; l <= m; ++l) for (int d = 0; d < 4; ++d) {
                auto& dv = lvls[l][d]; dv.meta.resize(dv.pids.size());
                for (size_t k = 0; k < dv.pids.size(); ++k) {
                    uint32_t bg = dv.offs[k], ed = dv.offs[k + 1];
                    if (d < 2) std::sort(dv.items.begin() + bg, dv.items.begin() + ed, [](const HItem& a, const HItem& c) { return a.x < c.x; });
                    else if (d == 2) std::sort(dv.items.begin() + bg, dv.items.begin() + ed, [](const HItem& a, const HItem& c) { return a.y > c.y; });
                    HMeta pm; pm.cnt = ed - bg; pm.mn_x = dv.items[bg].x; pm.mx_x = pm.mn_x; pm.mn_y = dv.items[bg].y; pm.mx_y = pm.mn_y;
                    for (uint32_t i = bg; i < ed; ++i) {
                        const auto& it = dv.items[i];
                        pm.mn_x = std::min(pm.mn_x, it.x); pm.mx_x = std::max(pm.mx_x, it.x);
                        pm.mn_y = std::min(pm.mn_y, it.y); pm.mx_y = std::max(pm.mx_y, it.y);
                        long double ew = static_cast<long double>(it.w);
                        pm.sw += ew; pm.swx += ew * it.x; pm.swy += ew * it.y; pm.swl += ew * (it.y - it.x);
                    }
                    dv.meta[k] = pm;
                }
            }
            bms += now_ms() - tb1; bc += rdtscp_now() - bc1;

            double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
            auto lb_pid = [&](const std::vector<uint32_t>& pids, uint32_t tgt_p) -> size_t {
                return static_cast<size_t>(std::lower_bound(pids.begin(), pids.end(), tgt_p, [&](uint32_t elem, uint32_t val) {
                    tch++; return elem < val;
                }) - pids.begin());
            };
            auto eval_meta_or_scan = [&](int d, const CSRDiv& dv, size_t k, int64_t A, int64_t Bp, bool inside_both, long double& acc) {
                tch++; // PartitionMeta inspection
                const auto& pm = dv.meta[k];
                if (A <= pm.mn_x && pm.mx_y <= Bp) { acc += pm.swl; return; }
                if (pm.mx_x <= A && Bp <= pm.mn_y) { acc += static_cast<long double>(Bp - A) * pm.sw; return; }
                if (pm.mx_x <= A && A <= pm.mn_y && pm.mx_y <= Bp) { acc += pm.swy - static_cast<long double>(A) * pm.sw; return; }
                if (A <= pm.mn_x && pm.mx_x <= Bp && Bp <= pm.mn_y) { acc += static_cast<long double>(Bp) * pm.sw - pm.swx; return; }
                uint32_t bg = dv.offs[k], ed = dv.offs[k + 1];
                for (uint32_t i = bg; i < ed; ++i) {
                    tch++;
                    const auto& it = dv.items[i];
                    if (!inside_both) {
                        if ((d == 0 || d == 1) && it.x >= Bp) break;
                        if (d == 2 && it.y <= A) break;
                    }
                    int64_t ov = std::min(Bp, it.y) - std::max(A, it.x);
                    if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(it.w);
                }
            };

            for (size_t r = 0; r < nR; ++r) {
                int64_t rs = R[r].st, re_v = R[r].en;
                if (re_v <= rs) continue;
                uint32_t qa = map_pt(rs), qb = map_pt(re_v);
                long double acc = 0.0L; bool fz = false, fo = false;
                for (int l = m; l >= 0; --l) {
                    uint32_t f = qa >> (m - l), lst = qb >> (m - l);
                    for (int d = 0; d < 2; ++d) {
                        const auto& dv = lvls[l][d]; if (dv.pids.empty()) continue;
                        for (size_t k = lb_pid(dv.pids, f); k < dv.pids.size() && dv.pids[k] <= lst; ++k) {
                            eval_meta_or_scan(d, dv, k, rs, re_v, fz && fo, acc);
                        }
                    }
                    for (int d = 2; d < 4; ++d) {
                        const auto& dv = lvls[l][d]; if (dv.pids.empty()) continue;
                        size_t k = lb_pid(dv.pids, f);
                        if (k < dv.pids.size() && dv.pids[k] == f) eval_meta_or_scan(d, dv, k, rs, re_v, fz && fo, acc);
                    }
                    if (l > 0) { if (lst & 1U) fo = true; if (!(f & 1U)) fz = true; }
                }
                if (abs_ld(acc) > 1e-11L) { qc++; gsum += acc; }
            }
            pms += now_ms() - tp0; pc += rdtscp_now() - pc0;
            si = se; ri = re;
        }
    }
    InstOutcome out; out.ms = now_ms() - t0; out.p1_ms = t1 - t0; out.p2_ms = bms; out.p3_ms = pms;
    out.touched = tch; out.build_cyc = bc; out.probe_cyc = pc; out.active_q = qc; out.total_agg = static_cast<double>(gsum);
    return out;
}

static InstOutcome run_inst_forward_scan(const IntervalTable& tbl) {
    ThreadPool pool(1);
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);
    double t1 = now_ms();

    uint64_t qc = 0, tch = 0, bc = 0, pc = 0;
    long double gsum = 0.0L;
    double bms = 0.0, pms = 0.0;
    std::vector<long double> qacc;

    for (int b = 0; b < NUM_BUCKETS; ++b) {
        auto& sv = sbuck[b]; auto& rv = rbuck[b];
        if (sv.empty() || rv.empty()) continue;
        double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
        std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
        std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
        bms += now_ms() - tb0; bc += rdtscp_now() - bc0;

        size_t si = 0, ri = 0;
        while (si < sv.size() && ri < rv.size()) {
            int64_t ks = sv[si].key, kr = rv[ri].key;
            if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
            if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
            size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
            size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
            const IntervalRec* S = sv.data() + si; size_t nS = se - si;
            const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

            double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
            qacc.assign(nR, 0.0L);
            size_t i = 0, j = 0;
            while (i < nS && j < nR) {
                if (R[j].en <= R[j].st) { ++j; continue; }
                if (S[i].en <= S[i].st) { ++i; continue; }
                tch++;
                if (S[i].st < R[j].st) {
                    int64_t sen = S[i].en; double sw = S[i].w;
                    for (size_t r = j; r < nR; ++r) {
                        tch++;
                        if (R[r].st >= sen) break;
                        int64_t ov = std::min(R[r].en, sen) - R[r].st;
                        if (ov > 0) qacc[r] += static_cast<long double>(ov) * static_cast<long double>(sw);
                    }
                    ++i;
                } else {
                    int64_t ren = R[j].en; long double lacc = qacc[j];
                    for (size_t s = i; s < nS; ++s) {
                        tch++;
                        if (S[s].st >= ren) break;
                        int64_t ov = std::min(ren, S[s].en) - S[s].st;
                        if (ov > 0) lacc += static_cast<long double>(ov) * static_cast<long double>(S[s].w);
                    }
                    qacc[j] = lacc; ++j;
                }
            }
            for (size_t r = 0; r < nR; ++r) if (abs_ld(qacc[r]) > 1e-11L) { qc++; gsum += qacc[r]; }
            pms += now_ms() - tp0; pc += rdtscp_now() - pc0;
            si = se; ri = re;
        }
    }
    InstOutcome out; out.ms = now_ms() - t0; out.p1_ms = t1 - t0; out.p2_ms = bms; out.p3_ms = pms;
    out.touched = tch; out.build_cyc = bc; out.probe_cyc = pc; out.active_q = qc; out.total_agg = static_cast<double>(gsum);
    return out;
}

// ============================================================================
// Suite C: Dynamic BlockFenwick (with O(K) Origin Re-Anchoring + Q1/Q4 + Exact Memory)
//          vs SS_HINT_Hybrid_Delta (SIGMOD'22 Sec 4.4), Dynamic_HINT_Inc, BatchRebuild, LazyScan
// ============================================================================
struct DynOp { uint8_t type; uint32_t id; int64_t key, st, en; double w; }; // 0=INS, 1=DEL, 2=QRY
struct RawIv { uint32_t id; int64_t key, st, en; double w; };
struct DynWL { std::string name; double write_frac; int64_t tau; bool is_q4; std::vector<RawIv> init_S; std::vector<DynOp> ops; };

template <typename AccT = long double>
struct BlockFenwick1D {
    static constexpr size_t SPLIT_THRESH = 256;
    struct Item {
        int64_t raw_z;
        uint32_t id;
        double w;
        bool operator<(const Item& o) const { return (raw_z != o.raw_z) ? (raw_z < o.raw_z) : (id < o.id); }
    };
    struct KeyTag {
        int64_t raw_z;
        uint32_t id;
        bool operator<(const KeyTag& o) const { return (raw_z != o.raw_z) ? (raw_z < o.raw_z) : (id < o.id); }
    };
    struct Block {
        std::vector<Item> items;
        AccT sw = AccT(0);
        AccT swz_rel = AccT(0); // sum w * (raw_z - t_origin), shifted cleanly by O(K) reanchor!
    };

    int64_t t_origin = 0;
    std::vector<Block> blks;
    std::vector<int64_t> max_raw_z;
    std::vector<KeyTag> max_key;
    std::vector<AccT> rbit_sw, rbit_swz;
    std::vector<uint32_t> rbit_cnt;

    size_t mem_bytes() const {
        size_t tot = blks.capacity() * sizeof(Block)
                   + max_raw_z.capacity() * sizeof(int64_t) + max_key.capacity() * sizeof(KeyTag)
                   + (rbit_sw.capacity() + rbit_swz.capacity()) * sizeof(AccT) + rbit_cnt.capacity() * sizeof(uint32_t);
        for (const auto& b : blks) tot += b.items.capacity() * sizeof(Item);
        return tot;
    }

    void rebuild_meta() {
        size_t K = blks.size();
        max_raw_z.resize(K); max_key.resize(K);
        rbit_sw.assign(K + 1, AccT(0)); rbit_swz.assign(K + 1, AccT(0)); rbit_cnt.assign(K + 1, 0U);
        for (size_t b = 0; b < K; ++b) {
            const auto& back = blks[b].items.back();
            max_raw_z[b] = back.raw_z;
            max_key[b] = {back.raw_z, back.id};
            rbit_sw[b + 1] = blks[b].sw;
            rbit_swz[b + 1] = blks[b].swz_rel;
            rbit_cnt[b + 1] = static_cast<uint32_t>(blks[b].items.size());
        }
        for (size_t i = K; i >= 1; --i) {
            size_t p = i - (i & (~i + 1));
            if (p >= 1) {
                rbit_sw[p] += rbit_sw[i];
                rbit_swz[p] += rbit_swz[i];
                rbit_cnt[p] += rbit_cnt[i];
            }
        }
    }

    // O(K) algebraic origin re-anchoring: ZERO element scans!
    void reanchor(int64_t new_origin) {
        int64_t delta = new_origin - t_origin;
        if (delta == 0) return;
        t_origin = new_origin;
        if (blks.empty()) return;
        AccT d_acc = static_cast<AccT>(delta);
        for (auto& b : blks) b.swz_rel -= d_acc * b.sw;
        rebuild_meta();
    }

    void rbit_add(size_t b, AccT dw, AccT dwz, int32_t dc) {
        size_t i = b + 1;
        while (i > 0) {
            rbit_sw[i] += dw; rbit_swz[i] += dwz;
            rbit_cnt[i] = static_cast<uint32_t>(static_cast<int64_t>(rbit_cnt[i]) + dc);
            i -= i & (~i + 1);
        }
    }

    std::tuple<AccT, AccT, uint64_t> rbit_suffix(size_t b) const {
        AccT sw = AccT(0), swz = AccT(0); uint64_t cnt = 0;
        size_t K = blks.size(), i = b + 1;
        while (i <= K) {
            sw += rbit_sw[i]; swz += rbit_swz[i]; cnt += rbit_cnt[i];
            i += i & (~i + 1);
        }
        return {sw, swz, cnt};
    }

    void insert(int64_t raw_z, uint32_t id, double w) {
        Item it{raw_z, id, w};
        AccT aw = static_cast<AccT>(w);
        AccT awz = aw * static_cast<AccT>(raw_z - t_origin);
        if (blks.empty()) {
            Block nb; nb.items.push_back(it); nb.sw = aw; nb.swz_rel = awz;
            blks.push_back(std::move(nb)); rebuild_meta(); return;
        }
        KeyTag kt{raw_z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b == blks.size()) b = blks.size() - 1;
        auto& blk = blks[b];
        blk.items.insert(std::lower_bound(blk.items.begin(), blk.items.end(), it), it);
        blk.sw += aw; blk.swz_rel += awz;
        if (blk.items.size() > SPLIT_THRESH) {
            size_t half = blk.items.size() / 2;
            Block right;
            right.items.assign(blk.items.begin() + static_cast<std::ptrdiff_t>(half), blk.items.end());
            blk.items.resize(half);
            blk.sw = AccT(0); blk.swz_rel = AccT(0);
            for (const auto& x : blk.items) { AccT xw = static_cast<AccT>(x.w); blk.sw += xw; blk.swz_rel += xw * static_cast<AccT>(x.raw_z - t_origin); }
            for (const auto& x : right.items) { AccT xw = static_cast<AccT>(x.w); right.sw += xw; right.swz_rel += xw * static_cast<AccT>(x.raw_z - t_origin); }
            blks.insert(blks.begin() + static_cast<std::ptrdiff_t>(b + 1), std::move(right));
            rebuild_meta();
        } else {
            max_raw_z[b] = blk.items.back().raw_z;
            max_key[b] = {blk.items.back().raw_z, blk.items.back().id};
            rbit_add(b, aw, awz, 1);
        }
    }

    void erase(int64_t raw_z, uint32_t id) {
        if (blks.empty()) return;
        KeyTag kt{raw_z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b >= blks.size()) return;
        auto& blk = blks[b];
        Item probe{raw_z, id, 0.0};
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), probe);
        if (pos == blk.items.end() || pos->raw_z != raw_z || pos->id != id) return;
        AccT aw = static_cast<AccT>(pos->w);
        AccT awz = aw * static_cast<AccT>(pos->raw_z - t_origin);
        blk.items.erase(pos);
        if (blk.items.empty()) { blks.erase(blks.begin() + static_cast<std::ptrdiff_t>(b)); rebuild_meta(); return; }
        blk.sw -= aw; blk.swz_rel -= awz;
        max_raw_z[b] = blk.items.back().raw_z;
        max_key[b] = {blk.items.back().raw_z, blk.items.back().id};
        rbit_add(b, -aw, -awz, -1);
    }

    // Strict > t suffix ramp
    AccT eval_ramp(int64_t t_abs) const {
        if (blks.empty()) return AccT(0);
        size_t b = static_cast<size_t>(std::upper_bound(max_raw_z.begin(), max_raw_z.end(), t_abs) - max_raw_z.begin());
        if (b == blks.size()) return AccT(0);
        const auto& items = blks[b].items;
        Item probe{t_abs, std::numeric_limits<uint32_t>::max(), 0.0};
        size_t idx = static_cast<size_t>(std::upper_bound(items.begin(), items.end(), probe) - items.begin());
        AccT sw = AccT(0), swz = AccT(0);
        for (size_t i = idx; i < items.size(); ++i) {
            AccT lw = static_cast<AccT>(items[i].w);
            sw += lw;
            swz += lw * static_cast<AccT>(items[i].raw_z - t_origin);
        }
        if (b + 1 < blks.size()) {
            auto [s1, s2, c1] = rbit_suffix(b + 1);
            (void)c1;
            sw += s1; swz += s2;
        }
        return swz - static_cast<AccT>(t_abs - t_origin) * sw;
    }

    // Suffix weight & count strictly > t (inclusive_ge=false) or >= t (inclusive_ge=true)
    std::pair<AccT, uint64_t> eval_suffix_wcnt(int64_t t_abs, bool inclusive_ge) const {
        if (blks.empty()) return {AccT(0), 0};
        size_t b = inclusive_ge
            ? static_cast<size_t>(std::lower_bound(max_raw_z.begin(), max_raw_z.end(), t_abs) - max_raw_z.begin())
            : static_cast<size_t>(std::upper_bound(max_raw_z.begin(), max_raw_z.end(), t_abs) - max_raw_z.begin());
        if (b == blks.size()) return {AccT(0), 0};
        const auto& items = blks[b].items;
        Item probe{t_abs, inclusive_ge ? 0U : std::numeric_limits<uint32_t>::max(), 0.0};
        size_t idx = inclusive_ge
            ? static_cast<size_t>(std::lower_bound(items.begin(), items.end(), probe) - items.begin())
            : static_cast<size_t>(std::upper_bound(items.begin(), items.end(), probe) - items.begin());
        AccT sw = AccT(0); uint64_t cnt = 0;
        for (size_t i = idx; i < items.size(); ++i) { sw += static_cast<AccT>(items[i].w); cnt++; }
        if (b + 1 < blks.size()) {
            auto [s1, s2, c1] = rbit_suffix(b + 1);
            (void)s2;
            sw += s1; cnt += c1;
        }
        return {sw, cnt};
    }
};

template <typename AccT = long double>
struct DynamicFenwickEngine {
    bool is_q4 = false;
    int64_t tau = 0;
    bool enable_reanchor = true;
    int64_t reanchor_thresh = (1LL << 42); // ~4.4e12 (triggered when drift exceeds safe window margin)
    size_t reanchor_count = 0;

    struct Part {
        bool has_orig = false;
        int64_t t_origin = 0;
        AccT total_w = AccT(0);
        uint64_t total_cnt = 0;
        std::unordered_map<uint32_t, RawIv> live;
        BlockFenwick1D<AccT> X, Y;
    };
    std::unordered_map<int64_t, Part> parts;

    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) {
            tot += umap_mem_bytes(kv.second.live) + kv.second.X.mem_bytes() + kv.second.Y.mem_bytes();
        }
        return tot;
    }

    void init(const std::vector<RawIv>& S0, bool q4_mode, int64_t t_val, bool reanchor_on = true, int64_t rthresh = (1LL << 42)) {
        parts.clear();
        is_q4 = q4_mode; tau = t_val; enable_reanchor = reanchor_on; reanchor_thresh = rthresh; reanchor_count = 0;
        std::unordered_map<int64_t, std::vector<RawIv>> grp;
        for (const auto& iv : S0) {
            int64_t len = iv.en - iv.st;
            if (is_q4 ? (tau > 0 ? len >= tau : len > 0) : (len > tau)) grp[iv.key].push_back(iv);
        }
        for (const auto& kv : grp) {
            auto& p = parts[kv.first];
            int64_t orig = kv.second[0].st;
            for (const auto& iv : kv.second) orig = std::min(orig, iv.st);
            p.t_origin = orig; p.has_orig = true;
            p.X.t_origin = orig; p.Y.t_origin = orig;
            for (const auto& iv : kv.second) {
                p.live[iv.id] = iv;
                p.total_w += static_cast<AccT>(iv.w);
                p.total_cnt++;
                p.X.insert(iv.st, iv.id, iv.w);
                p.Y.insert(iv.en - tau, iv.id, iv.w);
            }
        }
    }

    void insert(const RawIv& iv) {
        int64_t len = iv.en - iv.st;
        if (is_q4 ? (tau > 0 ? len < tau : len <= 0) : (len <= tau)) return;
        auto& p = parts[iv.key];
        int64_t y_abs = iv.en - tau;
        if (!p.has_orig) {
            p.t_origin = iv.st; p.has_orig = true; p.X.t_origin = iv.st; p.Y.t_origin = iv.st;
        } else if (enable_reanchor && !p.X.blks.empty()) {
            int64_t new_orig = p.X.blks.front().items.front().raw_z;
            int64_t live_span = p.X.blks.back().items.back().raw_z - new_orig;
            i128 d1 = static_cast<i128>(iv.st) - static_cast<i128>(p.t_origin);
            i128 d2 = static_cast<i128>(y_abs) - static_cast<i128>(p.t_origin);
            if ((d1 > reanchor_thresh || -d1 > reanchor_thresh || d2 > reanchor_thresh || -d2 > reanchor_thresh) &&
                live_span <= reanchor_thresh && new_orig != p.t_origin) {
                p.t_origin = new_orig;
                p.X.reanchor(new_orig);
                p.Y.reanchor(new_orig);
                reanchor_count++;
            }
        }
        p.live[iv.id] = iv;
        p.total_w += static_cast<AccT>(iv.w);
        p.total_cnt++;
        p.X.insert(iv.st, iv.id, iv.w);
        p.Y.insert(y_abs, iv.id, iv.w);
    }

    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key);
        if (it == parts.end()) return;
        auto& p = it->second;
        auto lit = p.live.find(id);
        if (lit == p.live.end()) return;
        p.total_w -= static_cast<AccT>(lit->second.w);
        p.total_cnt--;
        p.X.erase(lit->second.st, id);
        p.Y.erase(lit->second.en - tau, id);
        p.live.erase(lit);
    }

    std::pair<double, uint64_t> query(int64_t key, int64_t rs, int64_t re) const {
        if (is_q4 ? (tau > 0 ? re - rs < tau : re <= rs) : (re - rs <= tau)) return {0.0, 0};
        auto it = parts.find(key);
        if (it == parts.end() || it->second.live.empty()) return {0.0, 0};
        const auto& p = it->second;
        int64_t Bp = re - tau;
        if (is_q4) {
            bool sgt = (tau == 0);
            auto [yw, ycnt] = p.Y.eval_suffix_wcnt(rs, !sgt); // matches on Y: >= rs (if tau>0), > rs (if tau==0)
            auto [xw, xcnt] = p.X.eval_suffix_wcnt(Bp, sgt);  // fails right: >= Bp (if tau==0), > Bp (if tau>0)
            AccT fail_left_w = p.total_w - yw;
            uint64_t fail_left_c = p.total_cnt - ycnt;
            AccT ans = yw - xw; (void)fail_left_w;
            uint64_t c = p.total_cnt - fail_left_c - xcnt;
            return {static_cast<double>(ans), c};
        }
        AccT rA = p.Y.eval_ramp(rs) - p.X.eval_ramp(rs);
        AccT rB = p.Y.eval_ramp(Bp) - p.X.eval_ramp(Bp);
        return {static_cast<double>(rA - rB), 0ULL};
    }
};

// SIGMOD'22 Sec. 4.4 Hybrid Dynamic SS_HINT + Delta Baseline (SS_HINT_Hybrid_Delta)
struct DynamicSSHINTDeltaEngine {
    static constexpr int M = 10;
    bool is_q4 = false;
    int64_t tau = 0;

    struct BaseItem { int64_t x, y; double w; uint32_t id; };
    struct BaseMeta {
        int64_t mn_x = 0, mx_x = 0, mn_y = 0, mx_y = 0;
        long double sum_w = 0.0L, sum_wx = 0.0L, sum_wy = 0.0L, sum_wlen = 0.0L;
        uint32_t alive_cnt = 0;
    };
    struct SlotLoc { uint8_t is_base; uint8_t lv; uint8_t div; uint32_t p_idx; uint32_t item_idx; };
    struct CSRDiv {
        std::vector<uint32_t> pids, offs;
        std::vector<BaseMeta> meta;
        std::vector<BaseItem> items;
    };
    struct DeltaBucket { std::vector<BaseItem> vec; long double sw = 0.0L, swl = 0.0L; };

    struct Part {
        int64_t dmin = 0, dmax = 1, span = 1;
        int m_bits = 8;
        // Static base CSR (populated once at init, tombstoned on erase!)
        std::vector<std::array<CSRDiv, 4>> base_lvls;
        std::unordered_map<uint32_t, uint8_t> dead_base;
        std::unordered_map<uint32_t, std::vector<SlotLoc>> base_slots;
        // Delta incremental buckets for new inserts (swap-remove on delta erase)
        std::vector<std::vector<DeltaBucket>> d_oin, d_oaft, d_rin, d_raft;
        std::unordered_map<uint32_t, std::vector<SlotLoc>> delta_slots;
    };
    std::unordered_map<int64_t, Part> parts;

    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) {
            const auto& p = kv.second;
            tot += umap_mem_bytes(p.dead_base) + umap_mem_bytes(p.base_slots) + umap_mem_bytes(p.delta_slots);
            for (const auto& arr : p.base_lvls) for (int d = 0; d < 4; ++d) {
                tot += arr[d].pids.capacity() * sizeof(uint32_t) + arr[d].offs.capacity() * sizeof(uint32_t)
                     + arr[d].meta.capacity() * sizeof(BaseMeta) + arr[d].items.capacity() * sizeof(BaseItem);
            }
            for (const auto* dv : {&p.d_oin, &p.d_oaft, &p.d_rin, &p.d_raft}) {
                tot += dv->capacity() * sizeof(std::vector<DeltaBucket>);
                for (const auto& row : *dv) {
                    tot += row.capacity() * sizeof(DeltaBucket);
                    for (const auto& b : row) tot += b.vec.capacity() * sizeof(BaseItem);
                }
            }
        }
        return tot;
    }

    static inline uint32_t qmap(int64_t v, int64_t mn, int64_t sp, int m) {
        uint32_t U = 1U << m;
        if (v <= mn) return 0U;
        if (v >= mn + sp) return U - 1U;
        return static_cast<uint32_t>((static_cast<i128>(v - mn) * (U - 1U)) / sp);
    }

    void init(const std::vector<RawIv>& S0, const std::vector<DynOp>& ops, bool q4_mode, int64_t t_val) {
        parts.clear(); is_q4 = q4_mode; tau = t_val;
        std::unordered_map<int64_t, std::vector<RawIv>> grp;
        std::unordered_map<int64_t, std::pair<int64_t, int64_t>> dom;
        for (const auto& iv : S0) {
            int64_t len = iv.en - iv.st;
            if (is_q4 ? (tau > 0 ? len >= tau : len > 0) : (len > tau)) {
                grp[iv.key].push_back(iv);
                auto it = dom.find(iv.key);
                if (it == dom.end()) dom[iv.key] = {iv.st, iv.en - tau};
                else { it->second.first = std::min(it->second.first, iv.st); it->second.second = std::max(it->second.second, iv.en - tau); }
            }
        }
        for (const auto& op : ops) {
            if (op.type == 0) {
                auto it = dom.find(op.key);
                if (it == dom.end()) dom[op.key] = {op.st, op.en - tau};
                else { it->second.first = std::min(it->second.first, op.st); it->second.second = std::max(it->second.second, op.en - tau); }
            }
        }

        for (const auto& dk : dom) {
            int64_t key = dk.first;
            auto& p = parts[key];
            p.dmin = dk.second.first; p.dmax = std::max(p.dmin + 1, dk.second.second);
            p.span = std::max<int64_t>(1, p.dmax - p.dmin);
            const auto& vec = grp[key];
            size_t nS = vec.size();
            int mb = 4; size_t tgt = std::max<size_t>(1, nS / 32); while (mb < 13 && (1ULL << mb) < tgt) mb++;
            p.m_bits = mb;
            p.base_lvls.resize(static_cast<size_t>(mb + 1));

            p.d_oin.resize(M + 1); p.d_oaft.resize(M + 1); p.d_rin.resize(M + 1); p.d_raft.resize(M + 1);
            for (int l = 0; l <= M; ++l) {
                size_t nb = 1ULL << l;
                p.d_oin[l].resize(nb); p.d_oaft[l].resize(nb); p.d_rin[l].resize(nb); p.d_raft[l].resize(nb);
            }
            if (vec.empty()) continue;

            // Build sparse CSR over S0 base intervals
            std::vector<size_t> loff(mb + 1);
            for (int l = 0; l <= mb; ++l) loff[l] = (1ULL << l) - 1ULL;
            size_t tot_slots = ((1ULL << (mb + 1)) - 1ULL) * 4ULL;
            std::vector<uint32_t> cnt(tot_slots, 0), cur(tot_slots, 0);
            auto decomp = [&](const BaseItem& it, auto&& em) {
                uint32_t la = qmap(it.x, p.dmin, p.span, mb), lb_u = qmap(it.y, p.dmin, p.span, mb);
                int lvl = mb; bool foundone = false, foundzero = false;
                while (lvl >= 0 && la <= lb_u) {
                    if (la == lb_u) { em(lvl, (foundone ? 2 : 0) + (foundzero ? 1 : 0), la, it); break; }
                    if (la & 1U) { em(lvl, (foundone ? 2 : 0) + 1, la, it); foundone = true; la++; }
                    if (!(lb_u & 1U)) { em(lvl, 2 + (foundzero ? 1 : 0), lb_u, it); foundzero = true; if (lb_u == 0) break; lb_u--; }
                    la >>= 1; lb_u >>= 1; lvl--;
                }
            };
            for (const auto& iv : vec) {
                decomp({iv.st, iv.en - tau, iv.w, iv.id}, [&](int l, int d, uint32_t pid, const BaseItem&) {
                    cnt[(loff[l] + pid) * 4 + d]++;
                });
            }
            std::vector<uint32_t> pid_map(tot_slots, 0);
            for (int l = 0; l <= mb; ++l) {
                size_t nb = 1ULL << l;
                for (int d = 0; d < 4; ++d) {
                    auto& dv = p.base_lvls[l][d]; uint32_t tot = 0;
                    for (size_t pid = 0; pid < nb; ++pid) {
                        uint32_t c = cnt[(loff[l] + pid) * 4 + d];
                        if (c > 0) {
                            pid_map[(loff[l] + pid) * 4 + d] = static_cast<uint32_t>(dv.pids.size());
                            dv.pids.push_back(static_cast<uint32_t>(pid)); dv.offs.push_back(tot);
                            cur[(loff[l] + pid) * 4 + d] = tot; tot += c;
                        }
                    }
                    dv.offs.push_back(tot); dv.items.resize(tot);
                }
            }
            for (const auto& iv : vec) {
                BaseItem bi{iv.st, iv.en - tau, iv.w, iv.id};
                decomp(bi, [&](int l, int d, uint32_t pid, const BaseItem& r) {
                    size_t sl = (loff[l] + pid) * 4 + d;
                    uint32_t ipos = cur[sl]++;
                    p.base_lvls[l][d].items[ipos] = r;
                });
            }
            for (int l = 0; l <= mb; ++l) for (int d = 0; d < 4; ++d) {
                auto& dv = p.base_lvls[l][d]; dv.meta.resize(dv.pids.size());
                for (size_t k = 0; k < dv.pids.size(); ++k) {
                    uint32_t bg = dv.offs[k], ed = dv.offs[k + 1];
                    if (d < 2) std::sort(dv.items.begin() + bg, dv.items.begin() + ed, [](const BaseItem& a, const BaseItem& c) { return a.x < c.x; });
                    else if (d == 2) std::sort(dv.items.begin() + bg, dv.items.begin() + ed, [](const BaseItem& a, const BaseItem& c) { return a.y > c.y; });
                    BaseMeta pm; pm.alive_cnt = ed - bg; pm.mn_x = dv.items[bg].x; pm.mx_x = pm.mn_x; pm.mn_y = dv.items[bg].y; pm.mx_y = pm.mn_y;
                    for (uint32_t i = bg; i < ed; ++i) {
                        const auto& bi = dv.items[i];
                        pm.mn_x = std::min(pm.mn_x, bi.x); pm.mx_x = std::max(pm.mx_x, bi.x);
                        pm.mn_y = std::min(pm.mn_y, bi.y); pm.mx_y = std::max(pm.mx_y, bi.y);
                        long double lw = static_cast<long double>(bi.w);
                        pm.sum_w += lw; pm.sum_wx += lw * bi.x; pm.sum_wy += lw * bi.y; pm.sum_wlen += lw * (bi.y - bi.x);
                        p.base_slots[bi.id].push_back({1, static_cast<uint8_t>(l), static_cast<uint8_t>(d), static_cast<uint32_t>(k), i});
                    }
                    dv.meta[k] = pm;
                }
            }
        }
    }

    void insert(const RawIv& iv) {
        int64_t len = iv.en - iv.st;
        if (is_q4 ? (tau > 0 ? len < tau : len <= 0) : (len <= tau)) return;
        auto it = parts.find(iv.key);
        if (it == parts.end()) return;
        auto& p = it->second;
        BaseItem bi{iv.st, iv.en - tau, iv.w, iv.id};
        uint32_t la = qmap(bi.x, p.dmin, p.span, M), lb_u = qmap(bi.y, p.dmin, p.span, M);
        int lvl = M; bool foundone = false, foundzero = false;
        auto push = [&](int lv, int div, uint32_t bid) {
            DeltaBucket& db = (div == 0) ? p.d_oin[lv][bid] : ((div == 1) ? p.d_oaft[lv][bid] : ((div == 2) ? p.d_rin[lv][bid] : p.d_raft[lv][bid]));
            uint32_t idx = static_cast<uint32_t>(db.vec.size());
            db.vec.push_back(bi);
            db.sw += static_cast<long double>(bi.w);
            db.swl += static_cast<long double>(bi.w) * static_cast<long double>(bi.y - bi.x);
            p.delta_slots[bi.id].push_back({0, static_cast<uint8_t>(lv), static_cast<uint8_t>(div), bid, idx});
        };
        while (lvl >= 0 && la <= lb_u) {
            if (la == lb_u) { push(lvl, (foundone ? 2 : 0) + (foundzero ? 1 : 0), la); break; }
            if (la & 1U) { push(lvl, (foundone ? 2 : 0) + 1, la); foundone = true; la++; }
            if (!(lb_u & 1U)) { push(lvl, 2 + (foundzero ? 1 : 0), lb_u); foundzero = true; if (lb_u == 0) break; lb_u--; }
            la >>= 1; lb_u >>= 1; lvl--;
        }
    }

    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second;
        auto bit = p.base_slots.find(id);
        if (bit != p.base_slots.end()) {
            p.dead_base[id] = 1;
            for (const auto& sl : bit->second) {
                auto& dv = p.base_lvls[sl.lv][sl.div];
                const auto& bi = dv.items[sl.item_idx];
                auto& pm = dv.meta[sl.p_idx];
                long double lw = static_cast<long double>(bi.w);
                pm.alive_cnt--;
                pm.sum_w -= lw; pm.sum_wx -= lw * bi.x; pm.sum_wy -= lw * bi.y; pm.sum_wlen -= lw * (bi.y - bi.x);
            }
            p.base_slots.erase(bit);
            return;
        }
        auto dit = p.delta_slots.find(id);
        if (dit == p.delta_slots.end()) return;
        auto slots = std::move(dit->second);
        p.delta_slots.erase(dit);
        for (const auto& sl : slots) {
            DeltaBucket& db = (sl.div == 0) ? p.d_oin[sl.lv][sl.p_idx] : ((sl.div == 1) ? p.d_oaft[sl.lv][sl.p_idx]
                            : ((sl.div == 2) ? p.d_rin[sl.lv][sl.p_idx] : p.d_raft[sl.lv][sl.p_idx]));
            size_t idx = sl.item_idx, last = db.vec.size() - 1;
            BaseItem vic = db.vec[idx];
            db.sw -= static_cast<long double>(vic.w);
            db.swl -= static_cast<long double>(vic.w) * static_cast<long double>(vic.y - vic.x);
            if (idx != last) {
                BaseItem mv = db.vec[last]; db.vec[idx] = mv;
                auto mit = p.delta_slots.find(mv.id);
                if (mit != p.delta_slots.end()) for (auto& msl : mit->second) {
                    if (msl.lv == sl.lv && msl.div == sl.div && msl.p_idx == sl.p_idx && msl.item_idx == last) { msl.item_idx = static_cast<uint32_t>(idx); break; }
                }
            }
            db.vec.pop_back();
        }
    }

    std::pair<double, uint64_t> query(int64_t key, int64_t rs, int64_t re) const {
        if (is_q4 ? (tau > 0 ? re - rs < tau : re <= rs) : (re - rs <= tau)) return {0.0, 0};
        auto it = parts.find(key); if (it == parts.end()) return {0.0, 0};
        const auto& p = it->second;
        int64_t A = rs, Bp = re - tau;
        bool sgt = (!is_q4 || tau == 0);
        long double acc = 0.0L; uint64_t cnt = 0;

        // 1) Base CSR with exact maintained PreAgg (skipping tombstones on boundary fallback!)
        if (!p.base_lvls.empty()) {
            uint32_t qa = qmap(A, p.dmin, p.span, p.m_bits), qb = qmap(Bp, p.dmin, p.span, p.m_bits);
            for (int l = p.m_bits; l >= 0; --l) {
                uint32_t sh = static_cast<uint32_t>(p.m_bits - l);
                uint32_t f = qa >> sh, lst = qb >> sh;
                for (int d = 0; d < 4; ++d) {
                    const auto& dv = p.base_lvls[l][d]; if (dv.pids.empty()) continue;
                    auto itp = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                    size_t k = static_cast<size_t>(itp - dv.pids.begin());
                    for (; k < dv.pids.size() && ((d < 2) ? (dv.pids[k] <= lst) : (dv.pids[k] == f)); ++k) {
                        const auto& pm = dv.meta[k];
                        if (pm.alive_cnt == 0) continue;
                        if (is_q4) {
                            if (sgt ? (pm.mn_y > A && pm.mx_x < Bp) : (pm.mn_y >= A && pm.mx_x <= Bp)) { acc += pm.sum_w; cnt += pm.alive_cnt; continue; }
                        } else {
                            if (A <= pm.mn_x && pm.mx_y <= Bp) { acc += pm.sum_wlen; continue; }
                            if (pm.mx_x <= A && Bp <= pm.mn_y) { acc += static_cast<long double>(Bp - A) * pm.sum_w; continue; }
                            if (pm.mx_x <= A && A <= pm.mn_y && pm.mx_y <= Bp) { acc += pm.sum_wy - static_cast<long double>(A) * pm.sum_w; continue; }
                            if (A <= pm.mn_x && pm.mx_x <= Bp && Bp <= pm.mn_y) { acc += static_cast<long double>(Bp) * pm.sum_w - pm.sum_wx; continue; }
                        }
                        for (uint32_t i = dv.offs[k]; i < dv.offs[k + 1]; ++i) {
                            const auto& bi = dv.items[i];
                            if ((d == 0 || d == 1) && (sgt ? (bi.x >= Bp) : (bi.x > Bp))) break;
                            if (d == 2 && (sgt ? (bi.y <= A) : (bi.y < A))) break;
                            if (p.dead_base.count(bi.id)) continue;
                            int64_t hi = std::min(Bp, bi.y), lo = std::max(A, bi.x);
                            if (is_q4) { if (sgt ? (hi > lo) : (hi >= lo)) { acc += static_cast<long double>(bi.w); cnt++; } }
                            else { if (hi > lo) acc += static_cast<long double>(hi - lo) * static_cast<long double>(bi.w); }
                        }
                    }
                }
            }
        }
        // 2) Delta incremental buckets
        if (!p.delta_slots.empty()) {
            uint32_t qa = qmap(A, p.dmin, p.span, M), qb = qmap(Bp, p.dmin, p.span, M);
            auto scan_db = [&](const DeltaBucket& db) {
                for (const auto& bi : db.vec) {
                    int64_t hi = std::min(Bp, bi.y), lo = std::max(A, bi.x);
                    if (is_q4) { if (sgt ? (hi > lo) : (hi >= lo)) { acc += static_cast<long double>(bi.w); cnt++; } }
                    else { if (hi > lo) acc += static_cast<long double>(hi - lo) * static_cast<long double>(bi.w); }
                }
            };
            for (int lv = 0; lv <= M; ++lv) {
                uint32_t sh = static_cast<uint32_t>(M - lv), f = qa >> sh, lst = qb >> sh;
                for (uint32_t bid = f; bid <= lst; ++bid) {
                    if (bid > f && bid < lst && !p.d_oin[lv][bid].vec.empty() && !is_q4) acc += p.d_oin[lv][bid].swl;
                    else scan_db(p.d_oin[lv][bid]);
                    scan_db(p.d_oaft[lv][bid]);
                }
                scan_db(p.d_rin[lv][f]);
                scan_db(p.d_raft[lv][f]);
            }
        }
        return {static_cast<double>(acc), cnt};
    }
};

struct DynamicHintIncEngine {
    static constexpr int M = 10;
    bool is_q4 = false; int64_t tau = 0;
    struct Item { int64_t x, y; double w; uint32_t id; };
    struct Bucket { std::vector<Item> vec; long double sw = 0.0L, swl = 0.0L; };
    struct SlotRef { uint8_t lv, kind; uint16_t bid; uint32_t idx; };
    struct Part {
        int64_t dom_lo = 0, dom_hi = 1; uint64_t span = 1;
        std::vector<std::vector<Bucket>> o_in, o_out, r_in, r_out;
        std::unordered_map<uint32_t, std::vector<SlotRef>> id_slots;
    };
    std::unordered_map<int64_t, Part> parts;

    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) {
            const auto& p = kv.second; tot += umap_mem_bytes(p.id_slots);
            for (const auto* dv : {&p.o_in, &p.o_out, &p.r_in, &p.r_out}) {
                tot += dv->capacity() * sizeof(std::vector<Bucket>);
                for (const auto& row : *dv) {
                    tot += row.capacity() * sizeof(Bucket);
                    for (const auto& b : row) tot += b.vec.capacity() * sizeof(Item);
                }
            }
        }
        return tot;
    }

    static inline uint32_t to_q(const Part& p, int64_t v) {
        if (v <= p.dom_lo) return 0U;
        if (v >= p.dom_hi) return (1U << M) - 1U;
        return static_cast<uint32_t>((static_cast<i128>(v - p.dom_lo) * ((1U << M) - 1U)) / static_cast<i128>(p.span));
    }
    void init(const std::vector<RawIv>& S0, const std::vector<DynOp>& ops, bool q4_mode, int64_t t_val) {
        parts.clear(); is_q4 = q4_mode; tau = t_val;
        std::unordered_map<int64_t, std::pair<int64_t, int64_t>> dom;
        auto add_d = [&](int64_t k, int64_t a, int64_t b) {
            auto it = dom.find(k); if (it == dom.end()) dom[k] = {a, b};
            else { it->second.first = std::min(it->second.first, a); it->second.second = std::max(it->second.second, b); }
        };
        for (const auto& iv : S0) add_d(iv.key, iv.st, iv.en - tau);
        for (const auto& op : ops) if (op.type == 0) add_d(op.key, op.st, op.en - tau);
        for (const auto& kv : dom) {
            auto& p = parts[kv.first];
            p.dom_lo = kv.second.first; p.dom_hi = std::max(p.dom_lo + 1, kv.second.second);
            p.span = static_cast<uint64_t>(p.dom_hi - p.dom_lo);
            p.o_in.resize(M + 1); p.o_out.resize(M + 1); p.r_in.resize(M + 1); p.r_out.resize(M + 1);
            for (int l = 0; l <= M; ++l) {
                size_t nb = 1ULL << l;
                p.o_in[l].resize(nb); p.o_out[l].resize(nb); p.r_in[l].resize(nb); p.r_out[l].resize(nb);
            }
        }
        for (const auto& iv : S0) insert(iv);
    }
    void insert(const RawIv& iv) {
        int64_t len = iv.en - iv.st;
        if (is_q4 ? (tau > 0 ? len < tau : len <= 0) : (len <= tau)) return;
        auto itp = parts.find(iv.key); if (itp == parts.end()) return;
        auto& p = itp->second;
        Item it{iv.st, iv.en - tau, iv.w, iv.id};
        uint32_t l = to_q(p, it.x), r = to_q(p, it.y);
        uint32_t b_l = l, b_r = r; int lv = M; bool foundone = false, foundzero = false;
        auto push = [&](uint8_t k, uint16_t bid) {
            Bucket& bk = (k == 0) ? p.o_in[lv][bid] : ((k == 1) ? p.o_out[lv][bid] : ((k == 2) ? p.r_in[lv][bid] : p.r_out[lv][bid]));
            uint32_t idx = static_cast<uint32_t>(bk.vec.size());
            bk.vec.push_back(it); bk.sw += static_cast<long double>(it.w);
            bk.swl += static_cast<long double>(it.w) * static_cast<long double>(it.y - it.x);
            p.id_slots[it.id].push_back({static_cast<uint8_t>(lv), k, bid, idx});
        };
        while (lv >= 0 && b_l <= b_r) {
            if (b_l == b_r) { push(static_cast<uint8_t>((foundone ? 2 : 0) + (foundzero ? 1 : 0)), static_cast<uint16_t>(b_l)); break; }
            if (b_l & 1U) { push(static_cast<uint8_t>((foundone ? 2 : 0) + 1), static_cast<uint16_t>(b_l)); foundone = true; ++b_l; }
            if (!(b_r & 1U)) { push(static_cast<uint8_t>(2 + (foundzero ? 1 : 0)), static_cast<uint16_t>(b_r)); foundzero = true; if (b_r == 0) break; --b_r; }
            b_l >>= 1U; b_r >>= 1U; --lv;
        }
    }
    void erase(int64_t key, uint32_t id) {
        auto itp = parts.find(key); if (itp == parts.end()) return;
        auto& p = itp->second; auto sit = p.id_slots.find(id); if (sit == p.id_slots.end()) return;
        auto slots = std::move(sit->second); p.id_slots.erase(sit);
        for (const auto& sr : slots) {
            Bucket& bk = (sr.kind == 0) ? p.o_in[sr.lv][sr.bid] : ((sr.kind == 1) ? p.o_out[sr.lv][sr.bid]
                       : ((sr.kind == 2) ? p.r_in[sr.lv][sr.bid] : p.r_out[sr.lv][sr.bid]));
            size_t idx = sr.idx, last = bk.vec.size() - 1;
            Item v = bk.vec[idx];
            bk.sw -= static_cast<long double>(v.w); bk.swl -= static_cast<long double>(v.w) * static_cast<long double>(v.y - v.x);
            if (idx != last) {
                Item mv = bk.vec[last]; bk.vec[idx] = mv;
                auto mit = p.id_slots.find(mv.id);
                if (mit != p.id_slots.end()) for (auto& m : mit->second) {
                    if (m.lv == sr.lv && m.kind == sr.kind && m.bid == sr.bid && m.idx == last) { m.idx = static_cast<uint32_t>(idx); break; }
                }
            }
            bk.vec.pop_back();
        }
    }
    std::pair<double, uint64_t> query(int64_t key, int64_t rs, int64_t re) const {
        if (is_q4 ? (tau > 0 ? re - rs < tau : re <= rs) : (re - rs <= tau)) return {0.0, 0};
        auto itp = parts.find(key); if (itp == parts.end()) return {0.0, 0};
        const auto& p = itp->second;
        int64_t A = rs, Bp = re - tau; bool sgt = (!is_q4 || tau == 0);
        uint32_t ql = to_q(p, A), qr = to_q(p, Bp); if (ql > qr) std::swap(ql, qr);
        long double acc = 0.0L; uint64_t cnt = 0;
        auto scan_b = [&](const Bucket& bk) {
            for (const auto& s : bk.vec) {
                int64_t hi = std::min(Bp, s.y), lo = std::max(A, s.x);
                if (is_q4) { if (sgt ? (hi > lo) : (hi >= lo)) { acc += static_cast<long double>(s.w); cnt++; } }
                else { if (hi > lo) acc += static_cast<long double>(hi - lo) * static_cast<long double>(s.w); }
            }
        };
        for (int lv = 0; lv <= M; ++lv) {
            uint32_t sh = static_cast<uint32_t>(M - lv), f = ql >> sh, l = qr >> sh;
            for (uint32_t b = f; b <= l; ++b) {
                uint32_t qblo = b << sh, qbhi = ((b + 1U) << sh) - 1U;
                if (b > f && b < l && ql < qblo && qbhi < qr) {
                    if (is_q4) { acc += p.o_in[lv][b].sw; cnt += p.o_in[lv][b].vec.size(); }
                    else acc += p.o_in[lv][b].swl;
                } else scan_b(p.o_in[lv][b]);
                scan_b(p.o_out[lv][b]);
            }
            scan_b(p.r_in[lv][f]); scan_b(p.r_out[lv][f]);
        }
        return {static_cast<double>(acc), cnt};
    }
};

struct DynamicLazyScanEngine {
    bool is_q4 = false; int64_t tau = 0;
    struct Part { std::vector<RawIv> live; std::unordered_map<uint32_t, size_t> pos; };
    std::unordered_map<int64_t, Part> parts;
    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) tot += umap_mem_bytes(kv.second.pos) + kv.second.live.capacity() * sizeof(RawIv);
        return tot;
    }
    void init(const std::vector<RawIv>& S0, bool q4_mode, int64_t t_val) {
        parts.clear(); is_q4 = q4_mode; tau = t_val;
        for (const auto& iv : S0) insert(iv);
    }
    void insert(const RawIv& iv) {
        int64_t len = iv.en - iv.st;
        if (is_q4 ? (tau > 0 ? len < tau : len <= 0) : (len <= tau)) return;
        auto& p = parts[iv.key]; p.pos[iv.id] = p.live.size(); p.live.push_back(iv);
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second; auto pit = p.pos.find(id); if (pit == p.pos.end()) return;
        size_t idx = pit->second, last = p.live.size() - 1;
        if (idx != last) { p.live[idx] = p.live[last]; p.pos[p.live[idx].id] = idx; }
        p.live.pop_back(); p.pos.erase(pit);
    }
    std::pair<double, uint64_t> query(int64_t key, int64_t rs, int64_t re) const {
        if (is_q4 ? (tau > 0 ? re - rs < tau : re <= rs) : (re - rs <= tau)) return {0.0, 0};
        auto it = parts.find(key); if (it == parts.end()) return {0.0, 0};
        bool sgt = (!is_q4 || tau == 0); int64_t Bp = re - tau;
        long double acc = 0.0L; uint64_t cnt = 0;
        for (const auto& s : it->second.live) {
            int64_t hi = std::min(Bp, s.en - tau), lo = std::max(rs, s.st);
            if (is_q4) { if (sgt ? (hi > lo) : (hi >= lo)) { acc += static_cast<long double>(s.w); cnt++; } }
            else { if (hi > lo) acc += static_cast<long double>(hi - lo) * static_cast<long double>(s.w); }
        }
        return {static_cast<double>(acc), cnt};
    }
};

struct BatchRebuildEngine {
    bool is_q4 = false; int64_t tau = 0;
    struct Part {
        std::vector<RawIv> live; std::unordered_map<uint32_t, size_t> pos;
        bool dirty = true; int64_t t_origin = 0; long double tot_w = 0.0L; size_t m_valid = 0;
        std::vector<int64_t> xc, yc;
        std::vector<long double> swx, swzx, swy, swzy;
        std::vector<uint32_t> cx, cy;
    };
    std::unordered_map<int64_t, Part> parts;
    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) {
            const auto& p = kv.second;
            tot += umap_mem_bytes(p.pos) + p.live.capacity() * sizeof(RawIv)
                 + (p.xc.capacity() + p.yc.capacity()) * sizeof(int64_t)
                 + (p.swx.capacity() + p.swzx.capacity() + p.swy.capacity() + p.swzy.capacity()) * sizeof(long double)
                 + (p.cx.capacity() + p.cy.capacity()) * sizeof(uint32_t);
        }
        return tot;
    }
    void init(const std::vector<RawIv>& S0, bool q4_mode, int64_t t_val) {
        parts.clear(); is_q4 = q4_mode; tau = t_val;
        for (const auto& iv : S0) insert(iv);
    }
    void insert(const RawIv& iv) {
        int64_t len = iv.en - iv.st;
        if (is_q4 ? (tau > 0 ? len < tau : len <= 0) : (len <= tau)) return;
        auto& p = parts[iv.key]; p.pos[iv.id] = p.live.size(); p.live.push_back(iv); p.dirty = true;
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key); if (it == parts.end()) return;
        auto& p = it->second; auto pit = p.pos.find(id); if (pit == p.pos.end()) return;
        size_t idx = pit->second, last = p.live.size() - 1;
        if (idx != last) { p.live[idx] = p.live[last]; p.pos[p.live[idx].id] = idx; }
        p.live.pop_back(); p.pos.erase(pit); p.dirty = true;
    }
    void rebuild(Part& p) {
        p.dirty = false; size_t m = p.live.size(); p.m_valid = m;
        if (m == 0) { p.xc.clear(); p.yc.clear(); p.tot_w = 0.0L; return; }
        int64_t orig = p.live[0].st; for (const auto& iv : p.live) orig = std::min(orig, iv.st);
        p.t_origin = orig;
        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp(m), yp(m);
        for (size_t i = 0; i < m; ++i) { xp[i] = {p.live[i].st - orig, p.live[i].w}; yp[i] = {(p.live[i].en - tau) - orig, p.live[i].w}; }
        std::sort(xp.begin(), xp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
        std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
        p.xc.resize(m); p.yc.resize(m); p.swx.resize(m + 1); p.swy.resize(m + 1);
        p.swx[m] = 0.0L;
        if (is_q4) {
            p.swy[0] = 0.0L; p.cx.resize(m + 1); p.cy.resize(m + 1); p.cx[m] = 0; p.cy[0] = 0; p.tot_w = 0.0L;
            for (size_t i = m; i-- > 0;) { p.xc[i] = xp[i].z; p.swx[i] = p.swx[i + 1] + xp[i].w; p.cx[i] = p.cx[i + 1] + 1; }
            for (size_t i = 0; i < m; ++i) { p.yc[i] = yp[i].z; p.swy[i + 1] = p.swy[i] + yp[i].w; p.cy[i + 1] = p.cy[i] + 1; }
            p.tot_w = p.swy[m];
        } else {
            p.swzx.resize(m + 1); p.swzy.resize(m + 1); p.swzx[m] = 0.0L; p.swy[m] = 0.0L; p.swzy[m] = 0.0L;
            for (size_t i = m; i-- > 0;) {
                p.xc[i] = xp[i].z; p.swx[i] = p.swx[i + 1] + xp[i].w; p.swzx[i] = p.swzx[i + 1] + xp[i].w * static_cast<long double>(xp[i].z);
                p.yc[i] = yp[i].z; p.swy[i] = p.swy[i + 1] + yp[i].w; p.swzy[i] = p.swzy[i + 1] + yp[i].w * static_cast<long double>(yp[i].z);
            }
        }
    }
    std::pair<double, uint64_t> query(int64_t key, int64_t rs, int64_t re) {
        if (is_q4 ? (tau > 0 ? re - rs < tau : re <= rs) : (re - rs <= tau)) return {0.0, 0};
        auto it = parts.find(key); if (it == parts.end()) return {0.0, 0};
        auto& p = it->second; if (p.live.empty()) return {0.0, 0};
        if (p.dirty) rebuild(p);
        int64_t A = rs - p.t_origin, Bp = (re - tau) - p.t_origin;
        if (is_q4) {
            bool sgt = (tau == 0);
            size_t iy = sgt ? static_cast<size_t>(std::upper_bound(p.yc.begin(), p.yc.end(), A) - p.yc.begin())
                            : static_cast<size_t>(std::lower_bound(p.yc.begin(), p.yc.end(), A) - p.yc.begin());
            size_t ux = sgt ? static_cast<size_t>(std::lower_bound(p.xc.begin(), p.xc.end(), Bp) - p.xc.begin())
                            : static_cast<size_t>(std::upper_bound(p.xc.begin(), p.xc.end(), Bp) - p.xc.begin());
            return {static_cast<double>(p.tot_w - p.swy[iy] - p.swx[ux]), static_cast<uint64_t>(p.m_valid - p.cy[iy] - p.cx[ux])};
        }
        auto er = [](const std::vector<int64_t>& c, const std::vector<long double>& sw, const std::vector<long double>& swz, int64_t pt) {
            size_t idx = static_cast<size_t>(std::upper_bound(c.begin(), c.end(), pt) - c.begin());
            return swz[idx] - static_cast<long double>(pt) * sw[idx];
        };
        return {static_cast<double>((er(p.yc, p.swy, p.swzy, A) - er(p.xc, p.swx, p.swzx, A))
                                  - (er(p.yc, p.swy, p.swzy, Bp) - er(p.xc, p.swx, p.swzx, Bp))), 0ULL};
    }
};

static DynWL gen_dyn_wl(const std::string& name, size_t n0, size_t n_ops, int64_t parts,
                        double target_k, double write_frac, int64_t tau, bool is_q4, uint64_t seed) {
    DynWL wl; wl.name = name; wl.write_frac = write_frac; wl.tau = tau; wl.is_q4 = is_q4;
    const int64_t L = 10000;
    const double per_part = static_cast<double>(n0) / static_cast<double>(std::max<int64_t>(1, parts));
    const int64_t span = std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * per_part / std::max(1.0, target_k)));
    wl.init_S.resize(n0);
    std::vector<RawIv> alive; alive.reserve(n0 + n_ops);
    for (size_t i = 0; i < n0; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        wl.init_S[i] = {static_cast<uint32_t>(i), k, st, en, 1.0 + static_cast<double>(h1 & 63ULL)};
        alive.push_back(wl.init_S[i]);
    }
    uint32_t nid = static_cast<uint32_t>(n0);
    uint64_t rng = splitmix64(seed ^ 0xdeadbeefULL);
    wl.ops.reserve(n_ops);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < write_frac) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0) && (alive.size() > n0 / 2);
            if (do_del) {
                size_t pk = static_cast<size_t>((rng >> 32) % alive.size());
                RawIv v = alive[pk]; alive[pk] = alive.back(); alive.pop_back();
                wl.ops.push_back({1, v.id, v.key, 0, 0, 0.0});
            } else {
                uint64_t h1 = splitmix64(rng ^ 0x123456789abcdef0ULL);
                uint64_t h2 = splitmix64(rng ^ 0xfedcba9876543210ULL);
                int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
                int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
                int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
                RawIv iv{nid++, k, st, en, 1.0 + static_cast<double>(h1 & 63ULL)};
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

static DynWL build_dyn_from_bin(const std::string& path, const std::string& name, size_t n0, size_t n_ops,
                                double wf, int64_t tau, bool is_q4, uint64_t seed) {
    IntervalTable tbl = load_binary(path);
    DynWL wl; wl.name = name; wl.write_frac = wf; wl.tau = tau; wl.is_q4 = is_q4;
    size_t use_n0 = std::min(n0, tbl.ns / 2);
    std::vector<RawIv> alive; alive.reserve(use_n0 + n_ops);
    for (size_t i = 0; i < use_n0; ++i) {
        RawIv iv{static_cast<uint32_t>(i), tbl.s_key[i], tbl.s_st[i], tbl.s_en[i], tbl.s_w[i]};
        wl.init_S.push_back(iv); alive.push_back(iv);
    }
    size_t sc = use_n0, qc = 0; uint32_t nid = static_cast<uint32_t>(use_n0);
    uint64_t rng = splitmix64(seed);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < wf) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0) && (alive.size() > use_n0 / 2);
            if (do_del) {
                size_t pk = static_cast<size_t>((rng >> 32) % alive.size());
                RawIv v = alive[pk]; alive[pk] = alive.back(); alive.pop_back();
                wl.ops.push_back({1, v.id, v.key, 0, 0, 0.0});
            } else {
                size_t src = sc % tbl.ns; sc++;
                RawIv iv{nid++, tbl.s_key[src], tbl.s_st[src], tbl.s_en[src], tbl.s_w[src]};
                alive.push_back(iv); wl.ops.push_back({0, iv.id, iv.key, iv.st, iv.en, iv.w});
            }
        } else {
            size_t qi = qc % tbl.nr; qc++;
            wl.ops.push_back({2, 0, tbl.r_key[qi], tbl.r_st[qi], tbl.r_en[qi], 0.0});
        }
    }
    return wl;
}

template <typename Engine>
static std::tuple<double, double, uint64_t, uint64_t, double, double> run_dyn(
    Engine& eng, const std::vector<DynOp>& ops, std::vector<double>* qout = nullptr, std::vector<uint64_t>* cout = nullptr, double to_ms = 12000.0
) {
    double t0 = now_ms();
    long double agg = 0.0L; uint64_t act = 0, csum = 0; bool to = false;
    if (qout) qout->clear();
    if (cout) cout->clear();
    for (size_t i = 0; i < ops.size(); ++i) {
        if ((i & 511U) == 0 && now_ms() - t0 > to_ms) { to = true; break; }
        const auto& op = ops[i];
        if (op.type == 0) eng.insert({op.id, op.key, op.st, op.en, op.w});
        else if (op.type == 1) eng.erase(op.key, op.id);
        else {
            auto [v, c] = eng.query(op.key, op.st, op.en);
            if (qout) qout->push_back(v);
            if (cout) cout->push_back(c);
            if (c > 0 || std::abs(v) > 1e-11) act++;
            csum += c; agg += static_cast<long double>(v);
        }
    }
    double dt = now_ms() - t0;
    double thr = (!to && dt > 0.0) ? (static_cast<double>(ops.size()) / (dt / 1000.0)) : 0.0;
    double dyn_mb = static_cast<double>(eng.mem_bytes()) / (1024.0 * 1024.0);
    return {to ? -dt : dt, static_cast<double>(agg), act, csum, thr, dyn_mb};
}

// ============================================================================
// Self-Test & Mode Runners
// ============================================================================
static int run_self_test() {
    ThreadPool pool(4);
    // 1. Unified Precision check (Q1 + Q3)
    {
        auto d = gen_prec_200kx10k("st_prec", 1790000000000000000LL, 20000000LL, 50000LL, true, 0, 7);
        // Shrink test sizes cleanly via sample for quick self-test
        d.ns = 2000; d.nr = 400; d.s_key.resize(2000); d.s_st.resize(2000); d.s_en.resize(2000); d.s_w_int.resize(2000); d.s_w.resize(2000);
        d.r_key.resize(400); d.r_st.resize(400); d.r_en.resize(400);
        auto q1o = compute_q1_int128_oracle(d, pool);
        auto [t1, q1_128] = run_prec_ramp<i128, i128>(d, false, true, pool); (void)t1;
        for (size_t i = 0; i < q1o.size(); ++i) if (q1_128[i] != q1o[i]) throw std::runtime_error("Suite A Q1 Int128 mismatch!");
        auto q3o = compute_q3_f128_oracle(d, pool);
        auto [t3, q3_128] = run_prec_ramp<f128, f128>(d, true, true, pool); (void)t3;
        for (size_t i = 0; i < q3o.size(); ++i) {
            f128 rel = abs_f128(q3_128[i] - q3o[i]) / (abs_f128(q3o[i]) > 1e-12 ? abs_f128(q3o[i]) : 1.0);
            if (rel > 1e-18) throw std::runtime_error("Suite A Q3 Float128 mismatch!");
        }
    }

    // 2. Instrumented comparator parity
    {
        auto tbl = gen_grid(4000, 1000, 16, 32.0, 99);
        auto r1 = run_inst_ramp(tbl, 1, true, true, true, true, true);
        auto r2 = run_inst_ramp(tbl, 1, false, false, false, false, false);
        auto rh = run_inst_hint_preagg(tbl);
        auto rf = run_inst_forward_scan(tbl);
        auto chk = [&](const InstOutcome& a, const InstOutcome& b) {
            if (a.active_q != b.active_q || std::abs(a.total_agg - b.total_agg) / (1.0 + std::abs(a.total_agg)) > 1e-8)
                throw std::runtime_error("Suite B parity fail!");
        };
        chk(r1, r2); chk(r1, rh); chk(r1, rf);
        if (r1.touched == 0 || rh.touched == 0 || rf.touched == 0) throw std::runtime_error("Zero real touches recorded!");
    }

    // 3. Dynamic multi-engine Q1 & Q4 parity + O(K) reanchor drift check vs exact LazyScan
    {
        for (int trial = 0; trial < 4; ++trial) {
            bool q4 = (trial % 2 == 1);
            int64_t tau = (trial >= 2) ? 3000LL : 0LL;
            auto wl = gen_dyn_wl("st_dyn", 1200, 3000, 4, 24.0, 0.4, tau, q4, 100 + trial);
            DynamicFenwickEngine<long double> bf; bf.init(wl.init_S, q4, tau, true, 5000);
            DynamicSSHINTDeltaEngine hd; hd.init(wl.init_S, wl.ops, q4, tau);
            DynamicHintIncEngine hi; hi.init(wl.init_S, wl.ops, q4, tau);
            BatchRebuildEngine br; br.init(wl.init_S, q4, tau);
            DynamicLazyScanEngine lz; lz.init(wl.init_S, q4, tau);
            std::vector<double> q1, q2, q3, q4v, q5; std::vector<uint64_t> c1, c2, c3, c4, c5;
            run_dyn(bf, wl.ops, &q1, &c1); run_dyn(hd, wl.ops, &q2, &c2);
            run_dyn(hi, wl.ops, &q3, &c3); run_dyn(br, wl.ops, &q4v, &c4); run_dyn(lz, wl.ops, &q5, &c5);
            for (size_t i = 0; i < q5.size(); ++i) {
                auto eq = [&](const char* tag, double v, uint64_t c) {
                    if (q4 && c != c5[i]) throw std::runtime_error(std::string(tag) + " Q4 cnt mismatch");
                    if (std::abs(v - q5[i]) / (1.0 + std::abs(q5[i])) > 1e-8) throw std::runtime_error(std::string(tag) + " agg mismatch");
                };
                eq("BlockFenwick", q1[i], c1[i]); eq("SS_HINT_Hybrid_Delta", q2[i], c2[i]);
                eq("Dynamic_HINT_Inc", q3[i], c3[i]); eq("BatchRebuild", q4v[i], c4[i]);
            }
        }
        // Negative control on sliding-window nanosecond drift: Frozen FP64 fails, ReAnchored FP64/FP80 matches!
        {
            DynamicFenwickEngine<double> frozen, reanch;
            std::vector<RawIv> s0;
            int64_t base = 1700000000000000000LL;
            const uint32_t W = 80;
            for (uint32_t i = 0; i < W; ++i) s0.push_back({i, 0, base + static_cast<int64_t>(i * 100LL), base + static_cast<int64_t>(i * 100LL) + 5000LL, 7.0});
            frozen.init(s0, false, 0, false);
            reanch.init(s0, false, 0, true, 1000000000LL);
            DynamicLazyScanEngine ref; ref.init(s0, false, 0);
            uint32_t nid = W, vic = 0;
            // Drain W oldest intervals cleanly per epoch jump (+1.5e15 ns/epoch x 200 epochs = 3e17 ns shift, live span <= 1e4 ns!)
            int64_t qs = base;
            for (int ep = 1; ep <= 200; ++ep) {
                for (uint32_t j = 0; j < W; ++j) { frozen.erase(0, vic); reanch.erase(0, vic); ref.erase(0, vic); ++vic; }
                int64_t cur = base + static_cast<int64_t>(ep) * 1500000000000000LL;
                for (uint32_t j = 0; j < W; ++j) {
                    int64_t st = cur + static_cast<int64_t>(j) * 100LL;
                    RawIv iv{nid++, 0, st, st + 5000LL, 7.0};
                    frozen.insert(iv); reanch.insert(iv); ref.insert(iv);
                }
                qs = cur;
            }
            auto [rf, cf] = frozen.query(0, qs, qs + 4000LL); (void)cf;
            auto [rr, cr] = reanch.query(0, qs, qs + 4000LL); (void)cr;
            auto [ro, co] = ref.query(0, qs, qs + 4000LL); (void)co;
            double rel_f = std::abs(rf - ro) / (1.0 + std::abs(ro));
            double rel_r = std::abs(rr - ro) / (1.0 + std::abs(ro));
            if (rel_f < 1e-3) throw std::runtime_error("Negative control expected Frozen FP64 drift corruption!");
            if (rel_r > 1e-10 || reanch.reanchor_count == 0) throw std::runtime_error("ReAnchored O(K) FP64 failed under sliding drift!");
        }
    }
    std::cout << "[SELF-TEST] PASS: Suite A (Int128/Float128), Suite B (Real instrumented cmps), Suite C (Q1/Q4 Hybrid_Delta & ReAnchored drift).\n";
    return 0;
}

static double med3(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    // 1) suite_a_synth (Unified 200k x 10k 16t for BOTH Q1 & Q3!)
    if (mode == "suite_a_synth") {
        ThreadPool pool(16);
        struct Reg { std::string name; int64_t bts, sp, ml; bool can; uint32_t bur; };
        std::vector<Reg> regs = {
            {"Millis_1e12",       1790000000000LL,       200000LL,            20000LL,  false, 0},
            {"Nanos_1e18_20ms",   1790000000000000000LL, 20000000LL,          200000LL, false, 0},
            {"Span_20Min_Ns",     1790000000000000000LL, 1200000000000LL,     20000LL,  false, 16},
            {"Span_1Hour_Ns_Can", 1790000000000000000LL, 3600000000000LL,     5000LL,   true,  16},
            {"Span_1Year_Ns_Pos", 1790000000000000000LL, 31536000000000000LL, 500000LL, false, 16},
            {"Span_1Year_Ns_Can", 1790000000000000000LL, 31536000000000000LL, 500000LL, true,  16},
        };
        for (const auto& rg : regs) {
            auto d = gen_prec_200kx10k(rg.name, rg.bts, rg.sp, rg.ml, rg.can, rg.bur, 2027);
            auto q1o = compute_q1_int128_oracle(d, pool);
            auto [t1, g1] = run_prec_ramp<double, double>(d, false, false, pool); emit_prec_q1_row(d, "Unshifted_FP64", q1o, g1, t1, 16);
            auto [t2, g2] = run_prec_ramp<double, double>(d, false, true, pool);  emit_prec_q1_row(d, "Shifted_FP64", q1o, g2, t2, 16);
            auto [t3, g3] = run_prec_ramp<long double, long double>(d, false, false, pool); emit_prec_q1_row(d, "Unshifted_FP80", q1o, g3, t3, 16);
            auto [t4, g4] = run_prec_ramp<long double, long double>(d, false, true, pool);  emit_prec_q1_row(d, "Shifted_FP80", q1o, g4, t4, 16);
            auto [t5, g5] = run_prec_ramp<i128, i128>(d, false, true, pool);      emit_prec_q1_row(d, "Exact_Int128", q1o, g5, t5, 16);

            auto q3o = compute_q3_f128_oracle(d, pool);
            auto [q1, h1] = run_prec_ramp<double, double>(d, true, false, pool);       emit_prec_q3_row(d, "Unshifted_FP64w_FP64acc", 16, q3o, h1, q1, 16);
            auto [q2, h2] = run_prec_ramp<double, double>(d, true, true, pool);        emit_prec_q3_row(d, "Shifted_FP64w_FP64acc", 16, q3o, h2, q2, 16);
            auto [q3, h3] = run_prec_ramp<double, long double>(d, true, true, pool);   emit_prec_q3_row(d, "Shifted_FP64w_FP80acc", 16, q3o, h3, q3, 16);
            auto [q4, h4] = run_prec_ramp<long double, long double>(d, true, true, pool); emit_prec_q3_row(d, "Shifted_FP80w_FP80acc", 32, q3o, h4, q4, 16);
            auto [q5, h5] = run_prec_ramp<f128, f128>(d, true, true, pool);            emit_prec_q3_row(d, "Shifted_Float128", 32, q3o, h5, q5, 16);
        }
        return 0;
    }

    // 2) suite_a_real <bin_path> <ds_name> <max_q_q3> <run_dollars_cents:0|1>
    if (mode == "suite_a_real") {
        IntervalTable tbl = load_binary(argv[2]);
        std::string ds = argv[3];
        size_t max_q = std::stoull(argv[4]);
        bool do_cents = (argc >= 6 && std::stoi(argv[5]) != 0);
        ThreadPool pool(16);

        // Q3 exactness on real data against __float128 oracle (comparing 16B YPt64 vs 32B YPt80 vs 32B Float128)
        auto d = sample_prec_from_table(ds, tbl, max_q);
        auto q3o = compute_q3_f128_oracle(d, pool);
        auto [q1, h1] = run_prec_ramp<double, double>(d, true, false, pool);          emit_prec_q3_row(d, "Unshifted_FP64w_FP64acc", 16, q3o, h1, q1, 16);
        auto [q2, h2] = run_prec_ramp<double, double>(d, true, true, pool);           emit_prec_q3_row(d, "Shifted_FP64w_FP64acc", 16, q3o, h2, q2, 16);
        auto [q3, h3] = run_prec_ramp<double, long double>(d, true, true, pool);      emit_prec_q3_row(d, "Shifted_FP64w_FP80acc", 16, q3o, h3, q3, 16);
        auto [q4, h4] = run_prec_ramp<long double, long double>(d, true, true, pool); emit_prec_q3_row(d, "Shifted_FP80w_FP80acc", 32, q3o, h4, q4, 16);
        auto [q5, h5] = run_prec_ramp<f128, f128>(d, true, true, pool);               emit_prec_q3_row(d, "Shifted_Float128", 32, q3o, h5, q5, 16);

        // Real-data Q1 footprint vs exactness (Shifted FP64 48B vs FP80 80B vs Int128 80B)
        auto run_fp_cmp = [&](const std::string& label, bool sc_cents) {
            std::vector<i128> ref_i, dum_i; std::vector<long double> l64, l80, dum_ld;
            auto [m128, mb128] = run_real_q1_footprint<i128>(tbl, sc_cents, pool, ref_i, dum_ld, true);
            auto [m80, mb80]   = run_real_q1_footprint<long double>(tbl, sc_cents, pool, dum_i, l80, false);
            auto [m64, mb64]   = run_real_q1_footprint<double>(tbl, sc_cents, pool, dum_i, l64, false);
            auto calc_err = [&](const std::vector<long double>& got) {
                f128 mx = 0.0; size_t bad = 0;
                for (size_t i = 0; i < ref_i.size(); ++i) {
                    f128 r = static_cast<f128>(ref_i[i]), v = static_cast<f128>(got[i]);
                    f128 rel = abs_f128(v - r) / (abs_f128(r) > 1.0 ? abs_f128(r) : 1.0);
                    if (rel > mx) mx = rel;
                    if (rel > 1e-6) bad++;
                }
                return std::make_pair(100.0 * static_cast<double>(bad) / ref_i.size(), static_cast<double>(mx));
            };
            auto e64 = calc_err(l64), e80 = calc_err(l80);
            std::cout << "{\"suite\":\"A_Real_Footprint\",\"dataset\":\"" << ds << "\",\"variant\":\"" << label
                      << "\",\"threads\":16,\"fp64_ms\":" << std::fixed << std::setprecision(1) << m64 << ",\"fp64_mb\":" << std::setprecision(2) << mb64
                      << ",\"fp64_bad_pct\":" << e64.first << ",\"fp64_max_rel\":" << std::scientific << std::setprecision(3) << e64.second
                      << ",\"fp80_ms\":" << std::fixed << std::setprecision(1) << m80 << ",\"fp80_mb\":" << std::setprecision(2) << mb80
                      << ",\"fp80_bad_pct\":" << e80.first << ",\"fp80_max_rel\":" << std::scientific << std::setprecision(3) << e80.second
                      << ",\"int128_ms\":" << std::fixed << std::setprecision(1) << m128 << ",\"int128_mb\":" << std::setprecision(2) << mb128 << "}\n";
        };
        run_fp_cmp(do_cents ? "Integer_Dollars" : "Default", false);
        if (do_cents) run_fp_cmp("Integer_Cents", true);
        return 0;
    }

    // 3) suite_b_cycles (Real instrumented 1t RDTSCP on 1M x 100k, 64 partitions, m_p=15,625)
    if (mode == "suite_b_cycles") {
        for (double tk : {2.0, 16.0, 128.0, 1024.0}) {
            auto tbl = gen_grid(1000000, 100000, 64, tk, 777 + static_cast<uint64_t>(tk));
            // 1 warmup + 1 instrumented run
            (void)run_inst_ramp(tbl, 1, true, true, true, true, true);
            auto rm = run_inst_ramp(tbl, 1, true, true, true, true, true);
            auto hp = run_inst_hint_preagg(tbl);
            auto fs = run_inst_forward_scan(tbl);
            auto emit = [&](const std::string& arm, const InstOutcome& o, double act_k) {
                std::cout << std::fixed << std::setprecision(2)
                          << "{\"suite\":\"B_Real_Cycles\",\"parts\":64,\"m_p\":15625,\"target_k\":" << tk << ",\"actual_k\":" << act_k
                          << ",\"arm\":\"" << arm << "\",\"ms\":" << o.ms << ",\"p2_ms\":" << o.p2_ms << ",\"p3_ms\":" << o.p3_ms
                          << ",\"probe_cyc_per_q\":" << (static_cast<double>(o.probe_cyc) / 100000.0)
                          << ",\"touches_per_q\":" << (static_cast<double>(o.touched) / 100000.0)
                          << ",\"total_agg\":" << std::setprecision(1) << o.total_agg << "}\n";
            };
            // Measure actual mean overlapping count k cleanly via ForwardScan count or exact quick check
            double act_k = (rm.active_q > 0) ? tk : 0.0;
            // Let's get exact overlap degree via a fast pass:
            {
                IntervalTable probe_k = gen_grid(1000000, 10000, 64, tk, 777 + static_cast<uint64_t>(tk));
                double sumk = 0.0; size_t act = 0;
                // Using std::unordered_map on 64 parts would be slow; exact count from fs touches minus cursor checks is approximate,
                // let's compute exact mean k over first 5000 queries directly via Partitioned ForwardScan:
                std::vector<std::vector<IntervalRec>> sb, rb; ThreadPool p1(1); radix_partition_inputs(p1, probe_k, sb, rb);
                for (int b = 0; b < NUM_BUCKETS; ++b) {
                    if (sb[b].empty() || rb[b].empty()) continue;
                    std::sort(sb[b].begin(), sb[b].end(), [](const auto& x, const auto& y) { return (x.key != y.key) ? x.key < y.key : x.st < y.st; });
                    std::sort(rb[b].begin(), rb[b].end(), [](const auto& x, const auto& y) { return (x.key != y.key) ? x.key < y.key : x.st < y.st; });
                    for (size_t ri = 0; ri < rb[b].size(); ++ri) {
                        uint64_t hits = 0;
                        for (size_t si = 0; si < sb[b].size(); ++si) {
                            if (sb[b][si].key == rb[b][ri].key && sb[b][si].st < rb[b][ri].en && sb[b][si].en > rb[b][ri].st) hits++;
                        }
                        if (hits > 0) { act++; sumk += hits; }
                    }
                }
                if (act > 0) act_k = sumk / static_cast<double>(act);
            }
            emit("RampInterval", rm, act_k);
            emit("SS_HINT_PreAgg", hp, act_k);
            emit("ForwardScan", fs, act_k);
        }
        return 0;
    }

    // 4) suite_b_loo <ds_name> <bin_path_or_SYNTH>
    if (mode == "suite_b_loo") {
        std::string ds = argv[2];
        std::string bp = argv[3];
        IntervalTable tbl = (ds == "Adv_ZeroOverlap_2Mx2M") ? gen_grid(2000000, 2000000, 200, 0.0, 111)
                          : (ds == "Adv_TinyPart_2M" ? gen_grid(2000000, 1000000, 500000, 8.0, 222) : load_binary(bp));
        struct Spec { std::string name; bool coal, clip, b16, mono, byp; };
        std::vector<Spec> specs = {
            {"Full_RampInterval",     true,  true,  true,  true,  true},
            {"No_Coalesce",           false, true,  true,  true,  true},
            {"No_SupportClip",        true,  false, true,  true,  true},
            {"No_Compact16B_Scratch", true,  true,  false, true,  true},
            {"No_MonotoneAPtr",       true,  true,  true,  false, true},
            {"No_SmallPartBypass",    true,  true,  true,  true,  false},
        };
        std::vector<std::vector<double>> msv(specs.size()), p1v(specs.size()), p2v(specs.size()), p3v(specs.size());
        InstOutcome ref0 = run_inst_ramp(tbl, 16, true, true, true, true, true);
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t off = 0; off < specs.size(); ++off) {
                size_t ai = (off + rep) % specs.size();
                const auto& sp = specs[ai];
                auto o = run_inst_ramp(tbl, 16, sp.coal, sp.clip, sp.b16, sp.mono, sp.byp);
                if (o.active_q != ref0.active_q || std::abs(o.total_agg - ref0.total_agg) / (1.0 + std::abs(ref0.total_agg)) > 1e-8) {
                    throw std::runtime_error("LOO parity failure on " + ds + " " + sp.name);
                }
                msv[ai].push_back(o.ms); p1v[ai].push_back(o.p1_ms); p2v[ai].push_back(o.p2_ms); p3v[ai].push_back(o.p3_ms);
            }
        }
        for (size_t i = 0; i < specs.size(); ++i) {
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"suite\":\"B_LOO_Ablation\",\"dataset\":\"" << ds << "\",\"arm\":\"" << specs[i].name
                      << "\",\"ms\":" << med3(msv[i]) << ",\"p1_ms\":" << med3(p1v[i])
                      << ",\"p2_crit_ms\":" << med3(p2v[i]) << ",\"p3_crit_ms\":" << med3(p3v[i])
                      << ",\"total_agg\":" << ref0.total_agg << "}\n";
        }
        return 0;
    }

    // 5) suite_c_dyn <cb_bin> <books_bin>
    if (mode == "suite_c_dyn") {
        std::string cb_bin = argv[2], bk_bin = argv[3];
        // 5a. Write-fraction crossover (w=0..99.5%) on Dense64, CB-Sess-200k, AARHUS-BOOKS-200k
        std::vector<double> wfs = {0.0, 0.001, 0.01, 0.05, 0.20, 0.50, 0.90, 0.98, 0.995};
        for (const auto& ds : {"Synth_Dense64_200k", "ClickBench_Sess_200k", "AARHUS_BOOKS_200k"}) {
            for (double wf : wfs) {
                std::string dsn(ds);
                DynWL wl = (dsn == "Synth_Dense64_200k")
                    ? gen_dyn_wl(dsn, 200000, 50000, 64, 128.0, wf, 0, false, 2027)
                    : (dsn == "ClickBench_Sess_200k"
                        ? build_dyn_from_bin(cb_bin, dsn, 200000, 50000, wf, 0, false, 2028)
                        : build_dyn_from_bin(bk_bin, dsn, 200000, 50000, wf, 0, false, 2029));

                auto run_arm = [&](const std::string& arm, int which) {
                    std::vector<double> msv, thv, mbv; bool any_to = false; double lagg = 0.0; uint64_t lact = 0;
                    for (int rep = 0; rep < 3; ++rep) {
                        double dt = 0, agg = 0, thr = 0, mb = 0; uint64_t act = 0, cs = 0;
                        if (which == 0) { BatchRebuildEngine e; e.init(wl.init_S, false, 0); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                        else if (which == 1) { DynamicFenwickEngine<long double> e; e.init(wl.init_S, false, 0, true); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                        else if (which == 2) { DynamicSSHINTDeltaEngine e; e.init(wl.init_S, wl.ops, false, 0); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                        else if (which == 3) { DynamicHintIncEngine e; e.init(wl.init_S, wl.ops, false, 0); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                        else { DynamicLazyScanEngine e; e.init(wl.init_S, false, 0); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                        (void)cs;
                        if (dt < 0.0) { any_to = true; msv.push_back(-dt); thv.push_back(0.0); mbv.push_back(mb); break; }
                        msv.push_back(dt); thv.push_back(thr); mbv.push_back(mb); lagg = agg; lact = act;
                    }
                    std::cout << std::fixed << std::setprecision(3)
                              << "{\"suite\":\"C_Dyn_Xover\",\"dataset\":\"" << dsn << "\",\"write_frac\":" << wf
                              << ",\"arm\":\"" << arm << "\",\"timeout\":" << (any_to ? 1 : 0)
                              << ",\"ms\":" << med3(msv) << ",\"ops_per_sec\":" << std::setprecision(1) << med3(thv)
                              << ",\"dyn_mb\":" << std::setprecision(2) << med3(mbv)
                              << ",\"active_q\":" << lact << ",\"total_agg\":" << lagg << "}\n";
                };
                run_arm("Static_BatchRebuild", 0);
                run_arm("Dynamic_BlockFenwick", 1);
                run_arm("SS_HINT_Hybrid_Delta", 2);
                run_arm("Dynamic_HINT_Inc", 3);
                run_arm("Dynamic_LazyScan", 4);
            }
        }

        // 5b. Multi-scale 200k -> 2M across Balanced_Dense64 & SinglePart_P1 on Q1 and Q4 (reporting ms & dyn_mb!)
        for (const auto& ds : {"Balanced_Dense64", "SinglePart_P1"}) {
            std::string dsn(ds);
            int64_t parts = (dsn == "Balanced_Dense64") ? 64 : 1;
            double tk = (dsn == "Balanced_Dense64") ? 256.0 : 512.0;
            for (bool is_q4 : {false, true}) {
                int64_t tau = is_q4 ? 3000LL : 0LL;
                for (double wf : {0.10, 0.50}) {
                    for (size_t n0 : {200000ULL, 500000ULL, 1000000ULL, 2000000ULL}) {
                        DynWL wl = gen_dyn_wl(dsn, n0, 20000, parts, tk, wf, tau, is_q4, 808 + n0 + (is_q4 ? 17 : 0));
                        auto bench = [&](const std::string& arm, int which) {
                            double dt = 0, agg = 0, thr = 0, mb = 0; uint64_t act = 0, cs = 0;
                            if (which == 0) { DynamicFenwickEngine<long double> e; e.init(wl.init_S, is_q4, tau, true); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                            else if (which == 1) { DynamicSSHINTDeltaEngine e; e.init(wl.init_S, wl.ops, is_q4, tau); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                            else if (which == 2) { DynamicHintIncEngine e; e.init(wl.init_S, wl.ops, is_q4, tau); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                            else if (which == 3) { DynamicLazyScanEngine e; e.init(wl.init_S, is_q4, tau); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                            else { BatchRebuildEngine e; e.init(wl.init_S, is_q4, tau); std::tie(dt, agg, act, cs, thr, mb) = run_dyn(e, wl.ops); }
                            (void)agg; (void)act; (void)cs;
                            bool is_to = (dt < 0.0);
                            std::cout << std::fixed << std::setprecision(2)
                                      << "{\"suite\":\"C_Dyn_Scale_2M\",\"dataset\":\"" << dsn << "\",\"query\":\"" << (is_q4 ? "Q4" : "Q1")
                                      << "\",\"n0\":" << n0 << ",\"write_frac\":" << wf << ",\"arm\":\"" << arm
                                      << "\",\"timeout\":" << (is_to ? 1 : 0) << ",\"ms\":" << std::abs(dt)
                                      << ",\"ops_per_sec\":" << std::setprecision(1) << thr
                                      << ",\"dyn_mb\":" << std::setprecision(2) << mb << "}\n";
                        };
                        bench("Dynamic_BlockFenwick", 0);
                        bench("SS_HINT_Hybrid_Delta", 1);
                        bench("Dynamic_HINT_Inc", 2);
                        bench("Dynamic_LazyScan", 3);
                        bench("Static_BatchRebuild", 4);
                    }
                }
            }
        }

        // 5c. Sliding-Window Nanosecond Drift Audit (100 burst epochs x 600 ops, advancing 1.5e15 ns/epoch = 1.5e17 ns shift!)
        {
            const size_t n0 = 200;
            const int n_epochs = 100;
            int64_t base = 1790000000000000000LL;
            std::vector<RawIv> init_s(n0);
            for (size_t i = 0; i < n0; ++i) {
                int64_t st = base + static_cast<int64_t>((splitmix64(i) % 20000000ULL));
                init_s[i] = {static_cast<uint32_t>(i), 0, st, st + 20000LL, 1.0 + static_cast<double>(i % 50)};
            }
            std::vector<DynOp> drift_ops; drift_ops.reserve(static_cast<size_t>(n_epochs) * n0 * 3);
            uint32_t nid = static_cast<uint32_t>(n0), vic = 0;
            for (int ep = 1; ep <= n_epochs; ++ep) {
                int64_t w_base = base + static_cast<int64_t>(ep) * 1500000000000000LL; // 1.5e15 ns/epoch -> 1.5e17 total shift
                for (size_t j = 0; j < n0; ++j) drift_ops.push_back({1, vic++, 0, 0, 0, 0.0});
                for (size_t j = 0; j < n0; ++j) {
                    int64_t st = w_base + static_cast<int64_t>(splitmix64(ep * 997ULL + j) % 20000000ULL);
                    drift_ops.push_back({0, nid++, 0, st, st + 20000LL, 1.0 + static_cast<double>(j % 50)});
                }
                for (size_t j = 0; j < n0; ++j) {
                    int64_t st = w_base + static_cast<int64_t>(splitmix64(ep * 1319ULL + j) % 19000000ULL);
                    drift_ops.push_back({2, 0, 0, st, st + 40000LL, 0.0});
                }
            }
            DynamicLazyScanEngine ref; ref.init(init_s, false, 0);
            std::vector<double> r_q; std::vector<uint64_t> r_c;
            run_dyn(ref, drift_ops, &r_q, &r_c, 60000.0);

            auto test_drift = [&](const std::string& arm, auto& eng) {
                std::vector<double> q; std::vector<uint64_t> c;
                auto [dt, agg, act, cs, thr, mb] = run_dyn(eng, drift_ops, &q, &c, 60000.0);
                (void)agg; (void)act; (void)cs;
                double max_rel = 0.0; size_t bad = 0;
                for (size_t i = 0; i < r_q.size(); ++i) {
                    double rel = std::abs(q[i] - r_q[i]) / std::max(1.0, std::abs(r_q[i]));
                    if (rel > max_rel) max_rel = rel;
                    if (rel > 1e-6) bad++;
                }
                double bad_pct = 100.0 * static_cast<double>(bad) / std::max<size_t>(1, r_q.size());
                std::cout << "{\"suite\":\"C_Sliding_Drift\",\"arm\":\"" << arm << "\",\"ms\":" << std::fixed << std::setprecision(2) << dt
                          << ",\"thr\":" << std::setprecision(1) << thr << ",\"dyn_mb\":" << std::setprecision(2) << mb
                          << ",\"corrupted_pct\":" << bad_pct << ",\"max_rel\":" << std::scientific << std::setprecision(3) << max_rel << "}\n";
            };
            DynamicFenwickEngine<double> f64_frz, f64_re;
            f64_frz.init(init_s, false, 0, false);
            f64_re.init(init_s, false, 0, true, 1000000000LL); // 1e9 ns threshold (1s << 2^53)
            DynamicFenwickEngine<long double> f80_frz, f80_re;
            f80_frz.init(init_s, false, 0, false);
            f80_re.init(init_s, false, 0, true, 1000000000LL);
            test_drift("BlockFenwick_FP64_FrozenOrigin", f64_frz);
            test_drift("BlockFenwick_FP64_ReAnchored_OK", f64_re);
            test_drift("BlockFenwick_FP80_FrozenOrigin", f80_frz);
            test_drift("BlockFenwick_FP80_ReAnchored_OK", f80_re);
        }
        return 0;
    }

    return 2;
}
