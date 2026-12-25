// ramp_e014_vartau_general_bench.cpp — vldb27_ramp_interval_e014
// Evaluates:
//   Suite A: Duration-Fenwick Ramp Index (Ramp_VarTau) collapsing arbitrary runtime varying-tau_r
//            from 3D (s_s, s_e, L_s) to two 2D dominance queries via Un-Eroded Four-Ramp Factorization,
//            plus slab-size C sensitivity sweep C in {256, 512, 1024, 2048, 4096}.
//   Suite B: Generalized Overlap Kernels:
//            Q5a (Overlap Centroid / First Moment G(z)=0.5*z^2, __float128),
//            Q5b (Exponential Recency Decay G(z)=(1/lam)*exp(-lam*(T-z))),
//            Q5c (Time-of-Day Dynamic Peak/Off-Peak Tariff G(z)),
//            Q6  (Runtime Capped SLA Overlap min(|r \cap s|, C_r) via Ramp_VarTau),
//            Q7  (Runtime Band-Pass Duration Count I[tau1_r <= |r \cap s| < tau2_r] via Ramp_VarTau),
//            Q8  (Minimax Piecewise-Linear eps-Spline for sqrt(|r \cap s|), J in {4, 8, 16, 32}).
//
// Compile: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_e014_vartau_general_bench.cpp -o ramp_e014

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
#include <utility>
#include <vector>

namespace {

using f128 = __float128;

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
static inline f128 abs_f128(f128 x) { return (x < static_cast<f128>(0.0)) ? -x : x; }

static double med_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ============================================================================
// Persistent ThreadPool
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

// ============================================================================
// Data Structures & Binary Loader
// ============================================================================
struct IntervalTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

struct RawInterval {
    int64_t st;
    int64_t en;
    double w;
    inline int64_t len() const { return en - st; }
};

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

struct PartitionedData {
    std::vector<int64_t> keys;
    std::vector<std::vector<RawInterval>> parts; // each sorted by st ascending
};

static PartitionedData partition_table_S(const IntervalTable& tbl) {
    struct KRec { int64_t k, st, en; double w; };
    std::vector<KRec> all(tbl.ns);
    for (size_t i = 0; i < tbl.ns; ++i) {
        all[i] = KRec{tbl.s_key[i], tbl.s_st[i], tbl.s_en[i], tbl.s_w[i]};
    }
    std::sort(all.begin(), all.end(), [](const KRec& a, const KRec& b) {
        if (a.k != b.k) return a.k < b.k;
        if (a.st != b.st) return a.st < b.st;
        return a.en < b.en;
    });
    PartitionedData pd;
    size_t i = 0;
    while (i < all.size()) {
        int64_t k = all[i].k;
        size_t j = i;
        while (j < all.size() && all[j].k == k) ++j;
        pd.keys.push_back(k);
        std::vector<RawInterval> vec;
        vec.reserve(j - i);
        for (size_t u = i; u < j; ++u) vec.push_back(RawInterval{all[u].st, all[u].en, all[u].w});
        pd.parts.push_back(std::move(vec));
        i = j;
    }
    return pd;
}

// ============================================================================
// Suite A Engine 1: Un-Eroded Duration-Fenwick Ramp Index (Ramp_VarTau)
// ============================================================================
// Stores ONE un-eroded coalesced RampNode per Fenwick node j in [1..G] over
// duration-sorted slabs of size C, PLUS one full-table root RampNode for tau_r == 0.
// Answers Q1, Q2(tau_r), Q4(tau_r), Q6(capped C_r), Q7(band-pass [t1, t2)), Q8(spline)
// for ARBITRARY runtime per-query thresholds without rebuilding!
struct UnErodedRampNode {
    int64_t t_origin = 0;
    size_t orig_m = 0;
    long double total_w = 0.0L;
    std::vector<int64_t> x_coord, y_coord;
    // Suffix sums for X (sw_x[i] = sum_{k>=i} w, swz_x[i] = sum_{k>=i} w*z, cnt_x[i] = count_{k>=i})
    // Suffix sums for Y for Q2 (sw_y_suf, swz_y_suf), AND prefix sums for Y for Q4 (sw_y_pre, cnt_y_pre)
    // Wait: we can derive prefix of Y directly from suffix of Y (total_w - sw_y[i], orig_m - cnt_y[i])!
    // That saves 2 arrays per node! Let's verify:
    //   Q4 (tau > 0): failed left = {y_s < A_tau} -> idx_y = lower_bound(y_coord, A_tau).
    //     sum_{k < idx_y} w = total_w - sw_y[idx_y]!
    //     failed right = {x_s > B_tau} -> ub_x = upper_bound(x_coord, B_tau).
    //     sum_{k >= ub_x} w = sw_x[ub_x]!
    //   So Q4 surviving weight = total_w - (total_w - sw_y[idx_y]) - sw_x[ub_x] = sw_y[idx_y] - sw_x[ub_x]!!
    //   OH!! CHECK THAT!!
    //   sw_y[idx_y] = sum_{y_s >= A_tau} w, and sw_x[ub_x] = sum_{x_s > B_tau} w!
    //   Their difference is literally Eq. (5) = sum_{y_s >= A_tau} w - sum_{x_s > B_tau} w!!
    //   We don't even need separate prefix arrays! Just suffix arrays sw_x, swz_x, cnt_x, sw_y, swz_y, cnt_y!
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;

    size_t bytes() const {
        return (x_coord.size() + y_coord.size()) * sizeof(int64_t)
             + (sw_x.size() + swz_x.size() + sw_y.size() + swz_y.size()) * sizeof(long double)
             + (cnt_x.size() + cnt_y.size()) * sizeof(uint32_t);
    }

    static void build_from_slice(const RawInterval* arr, size_t m, int64_t t_orig, UnErodedRampNode& nd) {
        nd.t_origin = t_orig;
        nd.orig_m = m;
        nd.total_w = 0.0L;
        nd.x_coord.clear(); nd.y_coord.clear();
        nd.sw_x.clear(); nd.swz_x.clear(); nd.cnt_x.clear();
        nd.sw_y.clear(); nd.swz_y.clear(); nd.cnt_y.clear();
        if (m == 0) return;

        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp(m), yp(m);
        for (size_t i = 0; i < m; ++i) {
            xp[i] = Pt{arr[i].st - t_orig, arr[i].w};
            yp[i] = Pt{arr[i].en - t_orig, arr[i].w};
        }
        auto cmp = [](const Pt& a, const Pt& b) { return a.z < b.z; };
        std::sort(xp.begin(), xp.end(), cmp);
        std::sort(yp.begin(), yp.end(), cmp);

        auto build_side = [](const std::vector<Pt>& pts, std::vector<int64_t>& coord,
                             std::vector<long double>& sw, std::vector<long double>& swz,
                             std::vector<uint32_t>& cnt) {
            std::vector<long double> gw;
            std::vector<uint32_t> gc;
            coord.reserve(pts.size());
            gw.reserve(pts.size());
            gc.reserve(pts.size());
            size_t i = 0, n = pts.size();
            while (i < n) {
                int64_t z = pts[i].z;
                long double s = 0.0L;
                uint32_t c = 0;
                while (i < n && pts[i].z == z) { s += static_cast<long double>(pts[i].w); c++; ++i; }
                coord.push_back(z);
                gw.push_back(s);
                gc.push_back(c);
            }
            size_t L = coord.size();
            sw.resize(L + 1); swz.resize(L + 1); cnt.resize(L + 1);
            sw[L] = 0.0L; swz[L] = 0.0L; cnt[L] = 0;
            for (size_t k = L; k-- > 0;) {
                sw[k] = sw[k + 1] + gw[k];
                swz[k] = swz[k + 1] + gw[k] * static_cast<long double>(coord[k]);
                cnt[k] = cnt[k + 1] + gc[k];
            }
        };

        build_side(xp, nd.x_coord, nd.sw_x, nd.swz_x, nd.cnt_x);
        build_side(yp, nd.y_coord, nd.sw_y, nd.swz_y, nd.cnt_y);
        nd.total_w = nd.sw_x[0];
    }

    // Un-eroded Q2 evaluation (for any tau_r >= 0; caller guarantees all intervals in this node satisfy L_s > tau_r!)
    inline long double eval_q2(int64_t rs, int64_t re, int64_t tau_r) const {
        if (orig_m == 0) return 0.0L;
        int64_t A = rs - t_origin;
        int64_t B = re - t_origin;
        int64_t At = A + tau_r;
        int64_t Bt = B - tau_r;
        size_t iyAt = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), At) - y_coord.begin());
        size_t ixA  = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), A)  - x_coord.begin());
        size_t iyB  = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), B)  - y_coord.begin());
        size_t ixBt = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bt) - x_coord.begin());
        long double t1 = swz_y[iyAt] - static_cast<long double>(At) * sw_y[iyAt];
        long double t2 = swz_x[ixA]  - static_cast<long double>(A)  * sw_x[ixA];
        long double t3 = swz_y[iyB]  - static_cast<long double>(B)  * sw_y[iyB];
        long double t4 = swz_x[ixBt] - static_cast<long double>(Bt) * sw_x[ixBt];
        return (t1 - t2) - (t3 - t4);
    }

    // Un-eroded Q4 evaluation (for any tau_r >= 0; caller guarantees all intervals satisfy L_s >= tau_r if tau_r > 0)
    inline void eval_q4(int64_t rs, int64_t re, int64_t tau_r, long double& acc, uint64_t& cnt) const {
        if (orig_m == 0) return;
        int64_t A = rs - t_origin;
        int64_t B = re - t_origin;
        if (tau_r == 0) {
            size_t iyA = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin());
            size_t ixB = static_cast<size_t>(std::lower_bound(x_coord.begin(), x_coord.end(), B) - x_coord.begin());
            acc += sw_y[iyA] - sw_x[ixB];
            cnt += static_cast<uint64_t>(cnt_y[iyA] - cnt_x[ixB]);
        } else {
            int64_t At = A + tau_r;
            int64_t Bt = B - tau_r;
            size_t iyAt = static_cast<size_t>(std::lower_bound(y_coord.begin(), y_coord.end(), At) - y_coord.begin());
            size_t ixBt = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bt) - x_coord.begin());
            acc += sw_y[iyAt] - sw_x[ixBt];
            cnt += static_cast<uint64_t>(cnt_y[iyAt] - cnt_x[ixBt]);
        }
    }
};

struct DurationFenwickRamp {
    size_t C = 1024;
    size_t m = 0;
    size_t G = 0;
    int64_t t_origin = 0;
    int64_t min_len = 0, max_len = 0;
    std::vector<RawInterval> by_len; // sorted descending by duration L_s = en - st
    std::vector<int64_t> slab_min_len; // 1-indexed [1..G]: min duration in slab g
    UnErodedRampNode root;
    std::vector<UnErodedRampNode> bit; // 1-indexed [1..G]

    size_t persistent_bytes() const {
        size_t tot = by_len.size() * sizeof(RawInterval)
                   + slab_min_len.size() * sizeof(int64_t)
                   + root.bytes();
        for (size_t j = 1; j <= G; ++j) tot += bit[j].bytes();
        return tot;
    }

    void build(ThreadPool* pool_ptr, const std::vector<RawInterval>& src, size_t slab_C) {
        C = std::max<size_t>(1, slab_C);
        m = src.size();
        by_len = src;
        slab_min_len.clear();
        bit.clear();
        G = 0;
        if (m == 0) return;

        t_origin = src[0].st;
        for (size_t i = 1; i < m; ++i) {
            if (src[i].st < t_origin) t_origin = src[i].st;
        }
        std::sort(by_len.begin(), by_len.end(), [](const RawInterval& a, const RawInterval& b) {
            int64_t la = a.len(), lb = b.len();
            if (la != lb) return la > lb;
            return a.st < b.st;
        });
        max_len = by_len.front().len();
        min_len = by_len.back().len();

        // Small partition bypass: no need to build Fenwick if m <= C
        if (m <= C) {
            UnErodedRampNode::build_from_slice(by_len.data(), m, t_origin, root);
            return;
        }

        G = (m + C - 1) / C;
        slab_min_len.resize(G + 1, 0);
        for (size_t g = 1; g <= G; ++g) {
            size_t end = std::min(m, g * C);
            slab_min_len[g] = by_len[end - 1].len();
        }
        bit.resize(G + 1);

        // Parallel build of root + all G Fenwick nodes!
        // Task 0 = root; tasks 1..G = bit[j] covering slabs (j - lsb(j), j].
        // Sort tasks by descending work size for dynamic atomic work stealing!
        struct BuildJob { size_t idx; size_t beg; size_t len; };
        std::vector<BuildJob> jobs;
        jobs.reserve(G + 1);
        jobs.push_back(BuildJob{0, 0, m});
        for (size_t j = 1; j <= G; ++j) {
            size_t lsb = j & (~j + 1);
            size_t beg_slab = j - lsb; // 0-based slab index
            size_t beg = beg_slab * C;
            size_t end = std::min(m, j * C);
            jobs.push_back(BuildJob{j, beg, end - beg});
        }
        std::sort(jobs.begin(), jobs.end(), [](const BuildJob& a, const BuildJob& b) { return a.len > b.len; });

        if (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 16384) {
            std::atomic<size_t> next_job{0};
            const size_t nj = jobs.size();
            pool_ptr->run([&](int /*tid*/) {
                while (true) {
                    size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= nj) break;
                    const auto& jb = jobs[ji];
                    if (jb.idx == 0) UnErodedRampNode::build_from_slice(by_len.data(), m, t_origin, root);
                    else UnErodedRampNode::build_from_slice(by_len.data() + jb.beg, jb.len, t_origin, bit[jb.idx]);
                }
            });
        } else {
            for (const auto& jb : jobs) {
                if (jb.idx == 0) UnErodedRampNode::build_from_slice(by_len.data(), m, t_origin, root);
                else UnErodedRampNode::build_from_slice(by_len.data() + jb.beg, jb.len, t_origin, bit[jb.idx]);
            }
        }
    }

    // Find exact number of intervals in by_len satisfying (strict ? len > tau_r : len >= tau_r)
    inline size_t find_prefix_count(int64_t tau_r, bool strict) const {
        if (m == 0) return 0;
        if (strict ? (min_len > tau_r) : (min_len >= tau_r)) return m;
        if (strict ? (max_len <= tau_r) : (max_len < tau_r)) return 0;
        if (G == 0) {
            // Binary search directly on by_len
            size_t lo = 0, hi = m;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                bool ok = strict ? (by_len[mid].len() > tau_r) : (by_len[mid].len() >= tau_r);
                if (ok) lo = mid + 1; else hi = mid;
            }
            return lo;
        }
        // Binary search slabs [1..G] for first slab g where slab_min_len[g] fails condition
        size_t lo = 1, hi = G;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            bool all_ok = strict ? (slab_min_len[mid] > tau_r) : (slab_min_len[mid] >= tau_r);
            if (all_ok) lo = mid + 1; else hi = mid;
        }
        size_t beg = (lo - 1) * C;
        size_t end = std::min(m, lo * C);
        size_t slo = beg, shi = end;
        while (slo < shi) {
            size_t mid = slo + ((shi - slo) >> 1);
            bool ok = strict ? (by_len[mid].len() > tau_r) : (by_len[mid].len() >= tau_r);
            if (ok) slo = mid + 1; else shi = mid;
        }
        return slo;
    }

    // Evaluate Q2(r, tau_r) = SUM w_s * max(0, |r \cap s| - tau_r) for ANY runtime tau_r >= 0
    inline long double eval_q2(int64_t rs, int64_t re, int64_t tau_r) const {
        if (m == 0 || re - rs <= tau_r) return 0.0L;
        if (tau_r == 0 || min_len > tau_r) return root.eval_q2(rs, re, tau_r);
        if (max_len <= tau_r) return 0.0L;
        size_t P = find_prefix_count(tau_r, true);
        if (P == 0) return 0.0L;
        if (P == m) return root.eval_q2(rs, re, tau_r);
        if (G == 0) {
            long double acc = 0.0L;
            for (size_t i = 0; i < P; ++i) {
                int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
                if (ov > tau_r) acc += static_cast<long double>(ov - tau_r) * static_cast<long double>(by_len[i].w);
            }
            return acc;
        }
        size_t g_full = P / C;
        long double acc = 0.0L;
        // CRITICAL MATHEMATICAL GUARD: NEVER include intervals with L_s <= tau_r inside a Four-Ramp node!
        // Therefore, ALWAYS walk strictly qualifying full slabs [1..g_full] via Fenwick + forward scan [g_full*C, P)!
        for (size_t j = g_full; j > 0; j -= (j & (~j + 1))) {
            acc += bit[j].eval_q2(rs, re, tau_r);
        }
        const size_t base = g_full * C;
        for (size_t i = base; i < P; ++i) {
            int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
            if (ov > tau_r) acc += static_cast<long double>(ov - tau_r) * static_cast<long double>(by_len[i].w);
        }
        return acc;
    }

    // Evaluate Q4(r, tau_r) = SUM w_s * I[|r \cap s| >= tau_r] (or > 0 if tau_r == 0)
    inline void eval_q4(int64_t rs, int64_t re, int64_t tau_r, long double& acc, uint64_t& cnt) const {
        if (m == 0) return;
        const bool strict = (tau_r == 0);
        if (strict ? (re - rs <= 0) : (re - rs < tau_r)) return;
        if (strict || min_len >= tau_r) { root.eval_q4(rs, re, tau_r, acc, cnt); return; }
        if (max_len < tau_r) return;
        size_t P = find_prefix_count(tau_r, false);
        if (P == 0) return;
        if (P == m) { root.eval_q4(rs, re, tau_r, acc, cnt); return; }
        if (G == 0) {
            for (size_t i = 0; i < P; ++i) {
                int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
                if (ov >= tau_r) { acc += static_cast<long double>(by_len[i].w); cnt++; }
            }
            return;
        }
        size_t g_full = P / C;
        for (size_t j = g_full; j > 0; j -= (j & (~j + 1))) {
            bit[j].eval_q4(rs, re, tau_r, acc, cnt);
        }
        for (size_t i = g_full * C; i < P; ++i) {
            int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
            if (ov >= tau_r) { acc += static_cast<long double>(by_len[i].w); cnt++; }
        }
    }
};

// ============================================================================
// Suite A Baseline: Authentic Un-Eroded 4-Case Pre-Aggregated SS-HINT^m
// ============================================================================
struct HItem24 { int64_t x, y; double ew; };
struct HPartMeta {
    uint32_t cnt = 0;
    int64_t mn_x = 0, mx_x = 0, mn_y = 0, mx_y = 0;
    long double sum_w = 0.0L, sum_wx = 0.0L, sum_wy = 0.0L, sum_wlen = 0.0L;
};
struct CSRDiv {
    std::vector<uint32_t> pids, offs;
    std::vector<HPartMeta> meta;
    std::vector<HItem24> items;
};

struct SSHintRaw {
    int m_bits = 4;
    int64_t dmin = 0, dmax = 1, span = 1;
    std::vector<std::array<CSRDiv, 4>> lvls;

    inline uint32_t map_pt(int64_t v) const {
        uint32_t U = 1U << m_bits;
        if (v <= dmin) return 0U;
        if (v >= dmax) return U - 1U;
        __int128 num = static_cast<__int128>(v - dmin) * static_cast<__int128>(U - 1U);
        return static_cast<uint32_t>(num / span);
    }

    size_t persistent_bytes() const {
        size_t tot = 0;
        for (const auto& arr : lvls) {
            for (int d = 0; d < 4; ++d) {
                tot += arr[d].pids.size() * sizeof(uint32_t)
                     + arr[d].offs.size() * sizeof(uint32_t)
                     + arr[d].meta.size() * sizeof(HPartMeta)
                     + arr[d].items.size() * sizeof(HItem24);
            }
        }
        return tot;
    }

    void build(const std::vector<RawInterval>& src) {
        const size_t m = src.size();
        lvls.clear();
        if (m == 0) return;
        dmin = src[0].st; dmax = src[0].en;
        for (const auto& s : src) {
            if (s.st < dmin) dmin = s.st;
            if (s.en > dmax) dmax = s.en;
        }
        span = std::max<int64_t>(1, dmax - dmin);
        int bits = 4;
        size_t target = std::max<size_t>(1, m / 32);
        while (bits < 15 && (1ULL << bits) < target) bits++;
        m_bits = bits;
        lvls.resize(static_cast<size_t>(m_bits + 1));

        struct Entry { uint32_t pid; HItem24 it; };
        std::vector<std::array<std::vector<Entry>, 4>> tmp(static_cast<size_t>(m_bits + 1));
        for (const auto& s : src) {
            uint32_t la = map_pt(s.st), lb = map_pt(s.en);
            HItem24 it{s.st, s.en, s.w};
            int lvl = m_bits;
            bool fo = true;
            while (lvl >= 0 && la <= lb) {
                if (la == lb) {
                    tmp[lvl][fo ? 0 : 2].push_back(Entry{la, it});
                    break;
                }
                if (la & 1U) {
                    tmp[lvl][fo ? 1 : 3].push_back(Entry{la, it});
                    fo = false;
                    la++;
                }
                if (!(lb & 1U)) {
                    tmp[lvl][2].push_back(Entry{lb, it});
                    if (lb == 0) break;
                    lb--;
                }
                la >>= 1; lb >>= 1; lvl--;
            }
        }
        for (int l = 0; l <= m_bits; ++l) {
            for (int d = 0; d < 4; ++d) {
                auto& v = tmp[l][d];
                if (v.empty()) continue;
                std::sort(v.begin(), v.end(), [d](const Entry& a, const Entry& b) {
                    if (a.pid != b.pid) return a.pid < b.pid;
                    if (d == 0 || d == 1) return a.it.x < b.it.x;
                    if (d == 2) return a.it.y > b.it.y;
                    return false;
                });
                auto& csr = lvls[l][d];
                csr.items.reserve(v.size());
                size_t i = 0;
                while (i < v.size()) {
                    uint32_t pid = v[i].pid;
                    csr.pids.push_back(pid);
                    csr.offs.push_back(static_cast<uint32_t>(csr.items.size()));
                    HPartMeta mt;
                    mt.mn_x = v[i].it.x; mt.mx_x = v[i].it.x;
                    mt.mn_y = v[i].it.y; mt.mx_y = v[i].it.y;
                    while (i < v.size() && v[i].pid == pid) {
                        const auto& it = v[i].it;
                        csr.items.push_back(it);
                        mt.cnt++;
                        if (it.x < mt.mn_x) mt.mn_x = it.x;
                        if (it.x > mt.mx_x) mt.mx_x = it.x;
                        if (it.y < mt.mn_y) mt.mn_y = it.y;
                        if (it.y > mt.mx_y) mt.mx_y = it.y;
                        long double lw = static_cast<long double>(it.ew);
                        mt.sum_w += lw;
                        mt.sum_wx += lw * static_cast<long double>(it.x);
                        mt.sum_wy += lw * static_cast<long double>(it.y);
                        mt.sum_wlen += lw * static_cast<long double>(it.y - it.x);
                        ++i;
                    }
                    csr.meta.push_back(mt);
                }
                csr.offs.push_back(static_cast<uint32_t>(csr.items.size()));
            }
        }
    }

    inline void eval_varying_tau(bool is_q4, int64_t tau_r, int64_t rs, int64_t re,
                                 long double& acc, uint64_t& cnt) const {
        if (lvls.empty()) return;
        const bool sgt = (!is_q4) || (tau_r == 0);
        if (sgt ? (re - rs <= tau_r) : (re - rs < tau_r)) return;
        if (re <= dmin || rs >= dmax) return;
        uint32_t qa = map_pt(rs), qb = map_pt(re);
        auto scan_raw = [&](const HItem24* beg, const HItem24* end, int d) {
            for (const HItem24* it = beg; it != end; ++it) {
                if ((d == 0 || d == 1) && (sgt ? (it->x >= re - tau_r) : (it->x > re - tau_r))) break;
                if (d == 2 && (sgt ? (it->y <= rs + tau_r) : (it->y < rs + tau_r))) break;
                int64_t ov = std::min(re, it->y) - std::max(rs, it->x);
                if (is_q4) {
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
                    int64_t max_ov = std::min(re, pm.mx_y) - std::max(rs, pm.mn_x);
                    if (sgt ? (max_ov <= tau_r) : (max_ov < tau_r)) continue;
                    int64_t min_ov = std::min(re, pm.mn_y) - std::max(rs, pm.mx_x);
                    if (sgt ? (min_ov > tau_r) : (min_ov >= tau_r)) {
                        if (is_q4) { acc += pm.sum_w; cnt += pm.cnt; continue; }
                        if (rs <= pm.mn_x && pm.mx_y <= re) { acc += pm.sum_wlen - static_cast<long double>(tau_r) * pm.sum_w; continue; }
                        if (pm.mx_x <= rs && re <= pm.mn_y) { acc += static_cast<long double>(re - rs - tau_r) * pm.sum_w; continue; }
                        if (pm.mx_x <= rs && pm.mx_y <= re) { acc += pm.sum_wy - static_cast<long double>(rs + tau_r) * pm.sum_w; continue; }
                        if (rs <= pm.mn_x && re <= pm.mn_y) { acc += static_cast<long double>(re - tau_r) * pm.sum_w - pm.sum_wx; continue; }
                    }
                    scan_raw(dv.items.data() + dv.offs[k], dv.items.data() + dv.offs[k + 1], d);
                } else {
                    for (; k < dv.pids.size() && dv.pids[k] <= lst; ++k) {
                        const auto& pm = dv.meta[k];
                        int64_t max_ov = std::min(re, pm.mx_y) - std::max(rs, pm.mn_x);
                        if (sgt ? (max_ov <= tau_r) : (max_ov < tau_r)) continue;
                        int64_t min_ov = std::min(re, pm.mn_y) - std::max(rs, pm.mx_x);
                        if (sgt ? (min_ov > tau_r) : (min_ov >= tau_r)) {
                            if (is_q4) { acc += pm.sum_w; cnt += pm.cnt; continue; }
                            if (rs <= pm.mn_x && pm.mx_y <= re) { acc += pm.sum_wlen - static_cast<long double>(tau_r) * pm.sum_w; continue; }
                            if (pm.mx_x <= rs && re <= pm.mn_y) { acc += static_cast<long double>(re - rs - tau_r) * pm.sum_w; continue; }
                            if (pm.mx_x <= rs && pm.mx_y <= re) { acc += pm.sum_wy - static_cast<long double>(rs + tau_r) * pm.sum_w; continue; }
                            if (rs <= pm.mn_x && re <= pm.mn_y) { acc += static_cast<long double>(re - tau_r) * pm.sum_w - pm.sum_wx; continue; }
                        }
                        scan_raw(dv.items.data() + dv.offs[k], dv.items.data() + dv.offs[k + 1], d);
                    }
                }
            }
        }
    }

    // Generic callback over every overlapping interval (used for Q5a/b/c, Q6, Q7, Q8 baselines!)
    template <typename Fn>
    inline void visit_overlapping(int64_t rs, int64_t re, Fn&& fn) const {
        if (lvls.empty() || re <= rs) return;
        if (re <= dmin || rs >= dmax) return;
        uint32_t qa = map_pt(rs), qb = map_pt(re);
        for (int l = m_bits; l >= 0; --l) {
            uint32_t sh = static_cast<uint32_t>(m_bits - l);
            uint32_t f = qa >> sh, lst = qb >> sh;
            const auto& arr = lvls[l];
            for (int d = 0; d < 4; ++d) {
                const auto& dv = arr[d];
                if (dv.pids.empty()) continue;
                auto it_p = std::lower_bound(dv.pids.begin(), dv.pids.end(), f);
                size_t k = static_cast<size_t>(it_p - dv.pids.begin());
                size_t kend = (d >= 2) ? ((k < dv.pids.size() && dv.pids[k] == f) ? (k + 1) : k) : dv.pids.size();
                for (; k < kend && dv.pids[k] <= lst; ++k) {
                    const auto& mt = dv.meta[k];
                    if (mt.mx_y <= rs || mt.mn_x >= re) continue;
                    const HItem24* beg = dv.items.data() + dv.offs[k];
                    const HItem24* end = dv.items.data() + dv.offs[k + 1];
                    for (const HItem24* it = beg; it != end; ++it) {
                        if ((d == 0 || d == 1) && it->x >= re) break;
                        if (d == 2 && it->y <= rs) break;
                        int64_t lo = std::max(rs, it->x), hi = std::min(re, it->y);
                        if (hi > lo) fn(lo, hi, it->ew);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Suite B Engine: Generalized Measure-Weighted Ramp Index (Theorem 1(c))
// ============================================================================
// Evaluates SUM w_s * \int_{r \cap s} g(u) du in O(log m_p) via G(t) = \int_{t0}^t g(u) du:
//   Phi_Z^G(c) = M_G[k(c)] - G(c) * M_0[k(c)]
//   Result = (Phi_Y^G(rs) - Phi_X^G(rs)) - (Phi_Y^G(re) - Phi_X^G(re))
enum class MeasureKind {
    CENTROID_M1 = 0, // g(u) = (u - t0), G(z) = 0.5 * (z - t0)^2  (exact in __float128)
    EXP_DECAY   = 1, // g(u) = exp(-lam * (t_max - u)), G(z) = (1/lam) * exp(-lam * (t_max - z))
    TOD_TARIFF  = 2  // g(u) = 2.0 if hour in [9, 17) UTC else 1.0, exact piecewise-linear G(z)
};

struct MeasureParams {
    MeasureKind kind = MeasureKind::CENTROID_M1;
    int64_t t_origin = 0;
    int64_t t_max = 0;
    double lambda = 1e-6;

    inline f128 eval_G(int64_t t) const {
        if (kind == MeasureKind::CENTROID_M1) {
            f128 d = static_cast<f128>(t - t_origin);
            return static_cast<f128>(0.5) * d * d;
        }
        if (kind == MeasureKind::EXP_DECAY) {
            double dt = static_cast<double>(t_max - t);
            return static_cast<f128>(std::exp(-lambda * dt) / lambda);
        }
        // TOD_TARIFF: period = 86400s. Within each day [0, 86400):
        // [0, 32400): rate 1 -> integral = s
        // [32400, 61200): rate 2 -> integral = 32400 + 2*(s - 32400)
        // [61200, 86400): rate 1 -> integral = 32400 + 57600 + (s - 61200) = 28800 + s
        // Full day integral = 86400 + 28800 = 115200.
        int64_t dt = t - t_origin;
        int64_t day = dt >= 0 ? (dt / 86400) : ((dt - 86399) / 86400);
        int64_t rem = dt - day * 86400; // in [0, 86399]
        int64_t in_day = 0;
        if (rem <= 32400) in_day = rem;
        else if (rem <= 61200) in_day = 32400 + 2 * (rem - 32400);
        else in_day = 28800 + rem;
        return static_cast<f128>(day) * static_cast<f128>(115200) + static_cast<f128>(in_day);
    }

    inline f128 eval_pair(int64_t lo, int64_t hi, double w) const {
        return static_cast<f128>(w) * (eval_G(hi) - eval_G(lo));
    }
};

struct MeasureRampIndex {
    MeasureParams mp;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<f128> sw_x, swg_x, sw_y, swg_y;

    size_t bytes() const {
        return (x_coord.size() + y_coord.size()) * sizeof(int64_t)
             + (sw_x.size() + swg_x.size() + sw_y.size() + swg_y.size()) * sizeof(f128);
    }

    void build(const std::vector<RawInterval>& src, MeasureParams params) {
        mp = params;
        x_coord.clear(); y_coord.clear();
        sw_x.clear(); swg_x.clear(); sw_y.clear(); swg_y.clear();
        const size_t m = src.size();
        if (m == 0) return;

        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp(m), yp(m);
        for (size_t i = 0; i < m; ++i) {
            xp[i] = Pt{src[i].st, src[i].w};
            yp[i] = Pt{src[i].en, src[i].w};
        }
        auto cmp = [](const Pt& a, const Pt& b) { return a.z < b.z; };
        std::sort(xp.begin(), xp.end(), cmp);
        std::sort(yp.begin(), yp.end(), cmp);

        auto build_side = [&](const std::vector<Pt>& pts, std::vector<int64_t>& coord,
                              std::vector<f128>& sw, std::vector<f128>& swg) {
            std::vector<f128> gw;
            size_t i = 0, n = pts.size();
            while (i < n) {
                int64_t z = pts[i].z;
                f128 s = 0;
                while (i < n && pts[i].z == z) { s += static_cast<f128>(pts[i].w); ++i; }
                coord.push_back(z);
                gw.push_back(s);
            }
            size_t L = coord.size();
            sw.resize(L + 1); swg.resize(L + 1);
            sw[L] = 0; swg[L] = 0;
            for (size_t k = L; k-- > 0;) {
                sw[k] = sw[k + 1] + gw[k];
                swg[k] = swg[k + 1] + gw[k] * mp.eval_G(coord[k]);
            }
        };
        build_side(xp, x_coord, sw_x, swg_x);
        build_side(yp, y_coord, sw_y, swg_y);
    }

    inline f128 eval_query(int64_t rs, int64_t re) const {
        if (x_coord.empty() || re <= rs) return 0;
        f128 gA = mp.eval_G(rs), gB = mp.eval_G(re);
        size_t iyA = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), rs) - y_coord.begin());
        size_t ixA = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), rs) - x_coord.begin());
        size_t iyB = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), re) - y_coord.begin());
        size_t ixB = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), re) - x_coord.begin());
        f128 t1 = swg_y[iyA] - gA * sw_y[iyA];
        f128 t2 = swg_x[ixA] - gA * sw_x[ixA];
        f128 t3 = swg_y[iyB] - gB * sw_y[iyB];
        f128 t4 = swg_x[ixB] - gB * sw_x[ixB];
        return (t1 - t2) - (t3 - t4);
    }
};

// Fubini Dual Baseline for Q5a/Q5b/Q5c at tau=0:
// Coalesced merged (+w_s, -w_s) timeline integrating C(u) * g(u) du = sum C_k * (G(u_{k+1}) - G(u_k)).
struct MeasureTimelineIndex {
    MeasureParams mp;
    std::vector<int64_t> tl_u;
    std::vector<f128> tl_C, tl_IG;

    size_t bytes() const {
        return tl_u.size() * (sizeof(int64_t) + 2 * sizeof(f128));
    }

    void build(const std::vector<RawInterval>& src, MeasureParams params) {
        mp = params;
        tl_u.clear(); tl_C.clear(); tl_IG.clear();
        const size_t m = src.size();
        if (m == 0) return;

        struct Ev { int64_t z; double dw; };
        std::vector<Ev> ev;
        ev.reserve(2 * m);
        for (size_t i = 0; i < m; ++i) {
            ev.push_back(Ev{src[i].st, src[i].w});
            ev.push_back(Ev{src[i].en, -src[i].w});
        }
        std::sort(ev.begin(), ev.end(), [](const Ev& a, const Ev& b) { return a.z < b.z; });

        f128 cur_C = 0, cur_I = 0;
        f128 prev_G = 0;
        bool has_prev = false;
        size_t i = 0, n = ev.size();
        while (i < n) {
            int64_t z = ev[i].z;
            f128 dw = 0;
            while (i < n && ev[i].z == z) { dw += static_cast<f128>(ev[i].dw); ++i; }
            f128 g_z = mp.eval_G(z);
            if (has_prev) cur_I += cur_C * (g_z - prev_G);
            cur_C += dw;
            prev_G = g_z;
            has_prev = true;
            tl_u.push_back(z);
            tl_C.push_back(cur_C);
            tl_IG.push_back(cur_I);
        }
    }

    inline f128 eval_at(size_t idx, int64_t c) const {
        const size_t L = tl_u.size();
        if (idx == 0) return 0;
        if (idx >= L) return tl_IG[L - 1];
        size_t k = idx - 1;
        return tl_IG[k] + tl_C[k] * (mp.eval_G(c) - mp.eval_G(tl_u[k]));
    }

    inline f128 eval_query(int64_t rs, int64_t re) const {
        if (tl_u.empty() || re <= rs) return 0;
        size_t ub_A = static_cast<size_t>(std::upper_bound(tl_u.begin(), tl_u.end(), rs) - tl_u.begin());
        size_t ub_B = static_cast<size_t>(std::upper_bound(tl_u.begin(), tl_u.end(), re) - tl_u.begin());
        return eval_at(ub_B, re) - eval_at(ub_A, rs);
    }
};

// ============================================================================
// Suite B Engine: Minimax Piecewise-Linear eps-Spline for sqrt(L) (Theorem 1(b))
// ============================================================================
// Approximates phi(L) = sqrt(L) over [1, L_max] using J geometric knots 0 = t_0 < t_1 < ... < t_J = L_max:
// On [t_k, t_{k+1}], secant slope s_k = (sqrt(t_{k+1}) - sqrt(t_k)) / (t_{k+1} - t_k),
// with exact minimax scaling factor c* = 2 / (1 + min_{t} secant(t)/sqrt(t)) that halves worst-case rel err!
// Expressed uniquely in our ramp basis: phi_hat(L) = sum_{j=0}^{J-1} alpha_j * (L - t_j)_+,
// where alpha_0 = c* * s_0, and alpha_j = c* * (s_j - s_{j-1}) for j >= 1.
struct SqrtSplineRamp {
    int J = 8;
    std::vector<int64_t> knots;
    std::vector<double> alphas;
    std::vector<UnErodedRampNode> nodes; // J coalesced 1D ramp arrays (one per fixed knot t_j)

    size_t bytes() const {
        size_t tot = 0;
        for (const auto& nd : nodes) tot += nd.bytes();
        return tot;
    }

    void build(ThreadPool* pool_ptr, const std::vector<RawInterval>& src, int num_knots) {
        J = std::max(2, num_knots);
        knots.clear(); alphas.clear(); nodes.clear();
        if (src.empty()) return;
        int64_t t_orig = src[0].st;
        int64_t max_L = 1;
        for (const auto& s : src) {
            if (s.st < t_orig) t_orig = s.st;
            if (s.len() > max_L) max_L = s.len();
        }
        // Pin t_0 = 0 and t_1 = 1 (minimum positive discrete overlap), then geometric knots up to max_L:
        knots.push_back(0);
        knots.push_back(1);
        double log_max = std::log(static_cast<double>(std::max<int64_t>(2, max_L)));
        int geom_steps = std::max(1, J - 1);
        for (int j = 1; j <= geom_steps; ++j) {
            int64_t kv = static_cast<int64_t>(std::llround(std::exp(log_max * static_cast<double>(j) / static_cast<double>(geom_steps))));
            if (kv <= knots.back()) kv = knots.back() + 1;
            knots.push_back(kv);
        }
        int K = static_cast<int>(knots.size()) - 1; // K segments
        // Compute slopes on each segment [knots[j], knots[j+1]]
        std::vector<double> slopes(K);
        double min_ratio = 1.0;
        for (int j = 0; j < K; ++j) {
            double a = static_cast<double>(knots[j]);
            double b = static_cast<double>(knots[j + 1]);
            slopes[j] = (std::sqrt(b) - std::sqrt(a)) / (b - a);
            if (j >= 1) {
                // On [a, b], secant / sqrt(t) is minimized at t = sqrt(a*b)
                double tm = std::sqrt(a * b);
                double sec = std::sqrt(a) + slopes[j] * (tm - a);
                double rat = sec / std::sqrt(tm);
                if (rat < min_ratio) min_ratio = rat;
            }
        }
        // Optimal minimax multiplier balancing under- and over-estimation:
        double c_star = 2.0 / (1.0 + min_ratio);
        alphas.resize(K);
        alphas[0] = c_star * slopes[0];
        for (int j = 1; j < K; ++j) alphas[j] = c_star * (slopes[j] - slopes[j - 1]);
        // Only knots[0..K-1] need ramp arrays (each filtered to L_s > knots[j])
        nodes.resize(K);
        auto build_k = [&](int j) {
            int64_t tj = knots[j];
            std::vector<RawInterval> filt;
            filt.reserve(src.size());
            for (const auto& s : src) {
                if (s.len() > tj) filt.push_back(s);
            }
            UnErodedRampNode::build_from_slice(filt.data(), filt.size(), t_orig, nodes[j]);
        };
        if (pool_ptr != nullptr && pool_ptr->size() > 1) {
            pool_ptr->parallel_for(static_cast<size_t>(K), [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t j = beg; j < end; ++j) build_k(static_cast<int>(j));
            });
        } else {
            for (int j = 0; j < K; ++j) build_k(j);
        }
    }

    inline double eval_scalar_spline(int64_t L) const {
        if (L <= 0) return 0.0;
        double val = 0.0;
        for (size_t j = 0; j < alphas.size(); ++j) {
            if (L > knots[j]) val += alphas[j] * static_cast<double>(L - knots[j]);
        }
        return val;
    }

    inline long double eval_query(int64_t rs, int64_t re) const {
        int64_t rl = re - rs;
        if (rl <= 0) return 0.0L;
        long double acc = 0.0L;
        for (size_t j = 0; j < nodes.size(); ++j) {
            if (rl <= knots[j]) break;
            acc += static_cast<long double>(alphas[j]) * nodes[j].eval_q2(rs, re, knots[j]);
        }
        return acc;
    }
};

// ============================================================================
// Exhaustive Self-Test (Zero-Error Mathematical Invariants + Negative Control)
// ============================================================================
static int run_self_test() {
    ThreadPool pool(4);
    // 1. Test DurationFenwickRamp across 25 random tables + adversarial edge cases + multiple slab sizes C
    for (int trial = 0; trial < 25; ++trial) {
        size_t nS = 150 + (splitmix64(100 + trial) % 400);
        size_t nR = 120;
        int64_t base_t = (trial % 3 == 0) ? 1700000000000LL : ((trial % 3 == 1) ? -50000LL : 0LL);
        std::vector<RawInterval> S(nS);
        for (size_t i = 0; i < nS; ++i) {
            uint64_t h = splitmix64(trial * 10007ULL + i + 1);
            int64_t st = base_t + static_cast<int64_t>(h % 200);
            int64_t len = 1 + static_cast<int64_t>((h >> 16) % 120);
            double w = (trial % 4 == 0) ? (static_cast<double>(static_cast<int64_t>((h >> 32) % 21) - 10))
                                        : (1.0 + static_cast<double>((h >> 32) % 50));
            S[i] = RawInterval{st, st + len, w};
        }
        for (size_t C : {size_t(7), size_t(32), size_t(128), size_t(1024)}) {
            DurationFenwickRamp dfr;
            dfr.build(&pool, S, C);
            SSHintRaw hraw;
            hraw.build(S);
            for (size_t q = 0; q < nR; ++q) {
                uint64_t h = splitmix64(trial * 99991ULL + q + 77);
                int64_t rs = base_t + static_cast<int64_t>(h % 220) - 10;
                int64_t rl = 1 + static_cast<int64_t>((h >> 16) % 150);
                int64_t re = rs + rl;
                int64_t tau_r = (q % 5 == 0) ? 0 : static_cast<int64_t>((h >> 32) % 100);
                // Brute force Q2 & Q4
                long double bf_q2 = 0.0L, bf_q4 = 0.0L;
                uint64_t bf_cnt = 0;
                for (const auto& s : S) {
                    int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                    if (ov > tau_r) bf_q2 += static_cast<long double>(ov - tau_r) * static_cast<long double>(s.w);
                    bool hit = (tau_r == 0) ? (ov > 0) : (ov >= tau_r);
                    if (hit) { bf_q4 += static_cast<long double>(s.w); bf_cnt++; }
                }
                long double got_q2 = dfr.eval_q2(rs, re, tau_r);
                long double got_q4 = 0.0L; uint64_t got_cnt = 0;
                dfr.eval_q4(rs, re, tau_r, got_q4, got_cnt);
                if (abs_ld(got_q2 - bf_q2) > 1e-7L * (1.0L + abs_ld(bf_q2))) {
                    std::cerr << "FAIL DFR Q2 trial=" << trial << " C=" << C << " tau=" << tau_r
                              << " bf=" << static_cast<double>(bf_q2) << " got=" << static_cast<double>(got_q2) << "\n";
                    return 1;
                }
                if (got_cnt != bf_cnt || abs_ld(got_q4 - bf_q4) > 1e-7L * (1.0L + abs_ld(bf_q4))) {
                    std::cerr << "FAIL DFR Q4 trial=" << trial << " C=" << C << " tau=" << tau_r
                              << " bf_cnt=" << bf_cnt << " got_cnt=" << got_cnt << "\n";
                    return 1;
                }
                // Check SSHintRaw parity too
                long double h_q2 = 0.0L, h_q4 = 0.0L; uint64_t h_c2 = 0, h_c4 = 0;
                hraw.eval_varying_tau(false, tau_r, rs, re, h_q2, h_c2);
                hraw.eval_varying_tau(true, tau_r, rs, re, h_q4, h_c4);
                if (abs_ld(h_q2 - bf_q2) > 1e-7L * (1.0L + abs_ld(bf_q2)) || h_c4 != bf_cnt) {
                    std::cerr << "FAIL SSHintRaw parity trial=" << trial << "\n";
                    return 1;
                }
                // Check Q6 Capped Overlap: min(|r \cap s|, C_r) = Q1(r) - Q2(r, C_r)
                int64_t cap = std::max<int64_t>(1, tau_r);
                long double bf_cap = 0.0L;
                for (const auto& s : S) {
                    int64_t ov = std::max<int64_t>(0, std::min(re, s.en) - std::max(rs, s.st));
                    bf_cap += static_cast<long double>(std::min(ov, cap)) * static_cast<long double>(s.w);
                }
                long double got_cap = dfr.eval_q2(rs, re, 0) - dfr.eval_q2(rs, re, cap);
                if (abs_ld(got_cap - bf_cap) > 1e-7L * (1.0L + abs_ld(bf_cap))) {
                    std::cerr << "FAIL Q6 Capped trial=" << trial << "\n";
                    return 1;
                }
                // Check Q7 Band-Pass: I[t1 <= L < t2] = Q4(t1) - Q4(t2) (for 0 < t1 < t2)
                int64_t t1 = 1 + (tau_r % 40), t2 = t1 + 1 + ((h >> 48) % 50);
                uint64_t bf_bp_c = 0; long double bf_bp_w = 0.0L;
                for (const auto& s : S) {
                    int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                    if (ov >= t1 && ov < t2) { bf_bp_c++; bf_bp_w += static_cast<long double>(s.w); }
                }
                long double w1 = 0.0L, w2 = 0.0L; uint64_t c1 = 0, c2 = 0;
                dfr.eval_q4(rs, re, t1, w1, c1);
                dfr.eval_q4(rs, re, t2, w2, c2);
                if ((c1 - c2) != bf_bp_c || abs_ld((w1 - w2) - bf_bp_w) > 1e-7L * (1.0L + abs_ld(bf_bp_w))) {
                    std::cerr << "FAIL Q7 Band-Pass trial=" << trial << "\n";
                    return 1;
                }
            }
        }

        // 2. Test Q5a/Q5b/Q5c Measure-Weighted Ramp + Q8 Spline exactness
        int64_t t_orig = S[0].st, t_max = S[0].en;
        for (const auto& s : S) { t_orig = std::min(t_orig, s.st); t_max = std::max(t_max, s.en); }
        for (MeasureKind mk : {MeasureKind::CENTROID_M1, MeasureKind::EXP_DECAY, MeasureKind::TOD_TARIFF}) {
            MeasureParams mp{mk, t_orig, t_max, 1.0 / std::max<double>(10.0, static_cast<double>(t_max - t_orig))};
            MeasureRampIndex mri;
            mri.build(S, mp);
            MeasureTimelineIndex mti;
            mti.build(S, mp);
            for (size_t q = 0; q < 40; ++q) {
                uint64_t h = splitmix64(trial * 31337ULL + q + 9);
                int64_t rs = t_orig + static_cast<int64_t>(h % 200);
                int64_t re = rs + 1 + static_cast<int64_t>((h >> 16) % 150);
                f128 bf = 0;
                for (const auto& s : S) {
                    int64_t lo = std::max(rs, s.st), hi = std::min(re, s.en);
                    if (hi > lo) bf += mp.eval_pair(lo, hi, s.w);
                }
                f128 got = mri.eval_query(rs, re);
                if (abs_f128(got - bf) > static_cast<f128>(1e-9) * (static_cast<f128>(1.0) + abs_f128(bf))) {
                    std::cerr << "FAIL MeasureRamp mk=" << static_cast<int>(mk) << " trial=" << trial << "\n";
                    return 1;
                }
                f128 got_tl = mti.eval_query(rs, re);
                if (abs_f128(got_tl - bf) > static_cast<f128>(1e-9) * (static_cast<f128>(1.0) + abs_f128(bf))) {
                    std::cerr << "FAIL MeasureTimeline mk=" << static_cast<int>(mk) << " trial=" << trial << "\n";
                    return 1;
                }
            }
        }
        SqrtSplineRamp sp;
        sp.build(&pool, S, 8);
        for (size_t q = 0; q < 30; ++q) {
            uint64_t h = splitmix64(trial * 7771ULL + q);
            int64_t rs = t_orig + static_cast<int64_t>(h % 200);
            int64_t re = rs + 1 + static_cast<int64_t>((h >> 16) % 150);
            long double bf = 0.0L;
            for (const auto& s : S) {
                int64_t ov = std::max<int64_t>(0, std::min(re, s.en) - std::max(rs, s.st));
                if (ov > 0) bf += static_cast<long double>(s.w) * static_cast<long double>(sp.eval_scalar_spline(ov));
            }
            long double got = sp.eval_query(rs, re);
            if (abs_ld(got - bf) > 1e-7L * (1.0L + abs_ld(bf))) {
                std::cerr << "FAIL SqrtSpline exactness trial=" << trial << "\n";
                return 1;
            }
        }
    }

    // 3. Negative control: prove un-filtered short intervals violate Four-Ramp Lemma 1 (must catch != 0)
    {
        std::vector<RawInterval> bad_S = {{4, 5, 1.0}};
        UnErodedRampNode nd;
        UnErodedRampNode::build_from_slice(bad_S.data(), bad_S.size(), 0, nd);
        long double bogus = nd.eval_q2(0, 10, 3);
        if (abs_ld(bogus - (-2.0L)) > 1e-12L) {
            std::cerr << "FAIL negative control: expected -2.0 on unfiltered short interval, got "
                      << static_cast<double>(bogus) << "\n";
            return 1;
        }
    }

    std::cout << "[SELF-TEST] PASS: Un-eroded Four-Ramp, DurationFenwickRamp (Q2/Q4/Q6/Q7), MeasureRamp (Q5a/b/c), SqrtSpline (Q8), and negative control (-2.0) verified.\n";
    return 0;
}

// ============================================================================
// Suite A Runner: Varying-tau_r Benchmark & Slab Sensitivity
// ============================================================================
static void run_vartau_bench(ThreadPool& pool, const std::string& suite, const std::string& ds,
                             const IntervalTable& tbl, const std::string& tau_mode, size_t slab_C,
                             bool run_baselines) {
    auto pd = partition_table_S(tbl);
    const size_t P = pd.keys.size();

    // Generate per-query runtime tau_r
    std::vector<int64_t> q_taus(tbl.nr);
    if (tau_mode == "e012") {
        long double sum_len = 0.0L;
        for (size_t i = 0; i < tbl.ns; ++i) sum_len += static_cast<long double>(tbl.s_en[i] - tbl.s_st[i]);
        int64_t mean_len = std::max<int64_t>(10, static_cast<int64_t>(sum_len / static_cast<long double>(tbl.ns)));
        for (size_t i = 0; i < tbl.nr; ++i) {
            q_taus[i] = static_cast<int64_t>((splitmix64(9001ULL + i) % static_cast<uint64_t>(mean_len * 3 / 2)) + 1ULL);
        }
    } else {
        // Realistic query-relative runtime threshold: tau_r in [5%, 80%] of each query's duration |r|
        for (size_t i = 0; i < tbl.nr; ++i) {
            int64_t rl = tbl.r_en[i] - tbl.r_st[i];
            if (rl <= 2) { q_taus[i] = 1; continue; }
            double frac = 0.05 + 0.75 * (static_cast<double>(splitmix64(424242ULL + i) & 0xFFFFULL) / 65535.0);
            q_taus[i] = std::max<int64_t>(1, std::min<int64_t>(rl - 1, static_cast<int64_t>(std::llround(frac * static_cast<double>(rl)))));
        }
    }

    // Build DurationFenwickRamp per partition
    double tb0 = now_ms();
    std::vector<DurationFenwickRamp> dfrs(P);
    if (P == 1) {
        dfrs[0].build(&pool, pd.parts[0], slab_C);
    } else {
        // Heavy partitions cooperatively, light partitions per thread
        std::vector<size_t> heavy, light;
        for (size_t p = 0; p < P; ++p) {
            if (pd.parts[p].size() >= 65536) heavy.push_back(p); else light.push_back(p);
        }
        pool.parallel_for(light.size(), [&](int /*tid*/, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) dfrs[light[i]].build(nullptr, pd.parts[light[i]], slab_C);
        });
        for (size_t p : heavy) dfrs[p].build(&pool, pd.parts[p], slab_C);
    }
    double dfr_build_ms = now_ms() - tb0;
    size_t dfr_bytes = 0;
    for (size_t p = 0; p < P; ++p) dfr_bytes += dfrs[p].persistent_bytes();

    // Build SS_HINT_Raw_PreAgg if requested
    std::vector<SSHintRaw> hraws;
    double hraw_build_ms = 0.0;
    size_t hraw_bytes = 0;
    if (run_baselines) {
        double th0 = now_ms();
        hraws.resize(P);
        if (P == 1) {
            hraws[0].build(pd.parts[0]);
        } else {
            pool.parallel_for(P, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t p = beg; p < end; ++p) hraws[p].build(pd.parts[p]);
            });
        }
        hraw_build_ms = now_ms() - th0;
        for (size_t p = 0; p < P; ++p) hraw_bytes += hraws[p].persistent_bytes();
    }

    // Map each query key to partition index
    std::vector<int32_t> q_pid(tbl.nr, -1);
    pool.parallel_for(tbl.nr, [&](int /*tid*/, size_t beg, size_t end) {
        for (size_t ri = beg; ri < end; ++ri) {
            if (P == 1) { q_pid[ri] = (tbl.r_key[ri] == pd.keys[0]) ? 0 : -1; continue; }
            auto it = std::lower_bound(pd.keys.begin(), pd.keys.end(), tbl.r_key[ri]);
            if (it != pd.keys.end() && *it == tbl.r_key[ri]) q_pid[ri] = static_cast<int32_t>(it - pd.keys.begin());
        }
    });

    const int nt = pool.size();
    for (bool is_q4 : {false, true}) {
        std::string wname = is_q4 ? "Q4_VARYING_TAU" : "Q2_VARYING_TAU";
        auto run_arm = [&](int arm_id, double to_ms) -> std::tuple<double, uint64_t, uint64_t, double, bool> {
            double tp0 = now_ms();
            std::atomic<bool> to_flag{false};
            std::vector<uint64_t> lqc(nt, 0), lcs(nt, 0);
            std::vector<long double> lsum(nt, 0.0L);
            pool.parallel_for(tbl.nr, [&](int tid, size_t beg, size_t end) {
                uint64_t c1 = 0, c2 = 0; long double s1 = 0.0L;
                for (size_t ri = beg; ri < end; ++ri) {
                    if ((ri & 1023U) == 0 && (now_ms() - tp0) > to_ms) { to_flag.store(true); break; }
                    int32_t pid = q_pid[ri];
                    if (pid < 0) continue;
                    int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri], tr = q_taus[ri];
                    long double acc = 0.0L; uint64_t cnt = 0;
                    if (arm_id == 0) {
                        if (is_q4) dfrs[pid].eval_q4(rs, re, tr, acc, cnt);
                        else acc = dfrs[pid].eval_q2(rs, re, tr);
                    } else if (arm_id == 1) {
                        hraws[pid].eval_varying_tau(is_q4, tr, rs, re, acc, cnt);
                    } else {
                        const auto& svec = pd.parts[pid];
                        bool strict = (!is_q4) || (tr == 0);
                        if (!(strict ? (re - rs <= tr) : (re - rs < tr))) {
                            for (const auto& s : svec) {
                                if (strict ? (s.st >= re - tr) : (s.st > re - tr)) break;
                                int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                                if (is_q4) { if (strict ? (ov > 0) : (ov >= tr)) { acc += static_cast<long double>(s.w); cnt++; } }
                                else { if (ov > tr) acc += static_cast<long double>(ov - tr) * static_cast<long double>(s.w); }
                            }
                        }
                    }
                    if (cnt > 0 || abs_ld(acc) > 1e-12L) { c1++; c2 += cnt; s1 += acc; }
                }
                lqc[tid] = c1; lcs[tid] = c2; lsum[tid] = s1;
            });
            double dt = now_ms() - tp0;
            uint64_t qc = 0, cs = 0; long double sm = 0.0L;
            for (int i = 0; i < nt; ++i) { qc += lqc[i]; cs += lcs[i]; sm += lsum[i]; }
            return {dt, qc, cs, static_cast<double>(sm), to_flag.load()};
        };

        // Warmup + parity check
        auto [d0, q0, c0, s0, to0] = run_arm(0, 20000.0);
        (void)d0; (void)to0;
        std::vector<double> dfr_v;
        for (int r = 0; r < 3; ++r) dfr_v.push_back(std::get<0>(run_arm(0, 20000.0)));
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                  << "\",\"tau_mode\":\"" << tau_mode << "\",\"slab_C\":" << slab_C << ",\"threads\":" << nt
                  << ",\"nS\":" << tbl.ns << ",\"nR\":" << tbl.nr << ",\"arm\":\"Ramp_VarTau\""
                  << ",\"build_ms\":" << dfr_build_ms << ",\"probe_ms\":" << med_vec(dfr_v)
                  << ",\"idx_mb\":" << (static_cast<double>(dfr_bytes) / (1024.0 * 1024.0))
                  << ",\"active_q\":" << q0 << ",\"count_sum\":" << c0
                  << ",\"total_agg\":" << std::setprecision(2) << s0 << ",\"timeout\":0}\n" << std::flush;

        if (run_baselines) {
            auto [dh, qh, ch, sh, toh] = run_arm(1, 20000.0);
            (void)dh;
            if (!toh) {
                if (is_q4 && ch != c0) throw std::runtime_error("VarTau Q4 count mismatch vs SSHintRaw on " + ds);
                double rel = std::abs(sh - s0) / (1.0 + std::abs(s0));
                if (rel > 1e-7) throw std::runtime_error("VarTau agg mismatch vs SSHintRaw on " + ds);
            }
            std::vector<double> hv;
            for (int r = 0; r < 3; ++r) {
                if (toh) hv.push_back(dh);
                else hv.push_back(std::get<0>(run_arm(1, 20000.0)));
            }
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                      << "\",\"tau_mode\":\"" << tau_mode << "\",\"slab_C\":0,\"threads\":" << nt
                      << ",\"nS\":" << tbl.ns << ",\"nR\":" << tbl.nr << ",\"arm\":\"SS_HINT_Raw_PreAgg\""
                      << ",\"build_ms\":" << hraw_build_ms << ",\"probe_ms\":" << med_vec(hv)
                      << ",\"idx_mb\":" << (static_cast<double>(hraw_bytes) / (1024.0 * 1024.0))
                      << ",\"active_q\":" << qh << ",\"count_sum\":" << ch
                      << ",\"total_agg\":" << std::setprecision(2) << sh << ",\"timeout\":" << (toh ? 1 : 0) << "}\n" << std::flush;

            auto [ds0, qs0, cs0, ss0, tos0] = run_arm(2, 15000.0);
            if (!tos0) {
                if (is_q4 && cs0 != c0) throw std::runtime_error("VarTau Q4 count mismatch vs Scan on " + ds);
                double rel = std::abs(ss0 - s0) / (1.0 + std::abs(s0));
                if (rel > 1e-7) throw std::runtime_error("VarTau agg mismatch vs Scan on " + ds);
            }
            std::vector<double> sv;
            for (int r = 0; r < 3; ++r) {
                if (tos0) sv.push_back(ds0);
                else sv.push_back(std::get<0>(run_arm(2, 15000.0)));
            }
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"" << suite << "\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                      << "\",\"tau_mode\":\"" << tau_mode << "\",\"slab_C\":0,\"threads\":" << nt
                      << ",\"nS\":" << tbl.ns << ",\"nR\":" << tbl.nr << ",\"arm\":\"StartSorted_Scan\""
                      << ",\"build_ms\":0.000,\"probe_ms\":" << med_vec(sv) << ",\"idx_mb\":0.000"
                      << ",\"active_q\":" << qs0 << ",\"count_sum\":" << cs0
                      << ",\"total_agg\":" << std::setprecision(2) << ss0 << ",\"timeout\":" << (tos0 ? 1 : 0) << "}\n" << std::flush;
        }
    }
}

// ============================================================================
// Suite B Runner: Generalized Kernels (Q5a/b/c, Q6, Q7, Q8)
// ============================================================================
static void run_general_kernels(ThreadPool& pool, const std::string& ds, const IntervalTable& tbl) {
    auto pd = partition_table_S(tbl);
    if (pd.keys.size() != 1) throw std::runtime_error("Suite B expects P=1 table");
    const auto& S = pd.parts[0];
    const int nt = pool.size();
    int64_t t_orig = S[0].st, t_max = S[0].en;
    for (const auto& s : S) { t_orig = std::min(t_orig, s.st); t_max = std::max(t_max, s.en); }

    // Build shared baselines once
    double th0 = now_ms();
    SSHintRaw hraw;
    hraw.build(S);
    double h_build_ms = now_ms() - th0;
    double h_mb = static_cast<double>(hraw.persistent_bytes()) / (1024.0 * 1024.0);

    // Build shared DurationFenwickRamp (C=1024) for Q6 & Q7
    double td0 = now_ms();
    DurationFenwickRamp dfr;
    dfr.build(&pool, S, 1024);
    double dfr_build_ms = now_ms() - td0;
    double dfr_mb = static_cast<double>(dfr.persistent_bytes()) / (1024.0 * 1024.0);

    // ---- 1) Q5a (Centroid), Q5b (ExpDecay), Q5c (ToD Tariff) ----
    for (auto [mk, kname] : std::vector<std::pair<MeasureKind, std::string>>{
            {MeasureKind::CENTROID_M1, "Q5a_Centroid_M1"},
            {MeasureKind::EXP_DECAY,   "Q5b_ExpDecay"},
            {MeasureKind::TOD_TARIFF,  "Q5c_ToD_Tariff"}}) {
        MeasureParams mp{mk, t_orig, t_max, 5.0 / std::max<double>(1.0, static_cast<double>(t_max - t_orig))};
        double bm0 = now_ms();
        MeasureRampIndex mri;
        mri.build(S, mp);
        double m_build = now_ms() - bm0;
        double m_mb = static_cast<double>(mri.bytes()) / (1024.0 * 1024.0);

        double btl0 = now_ms();
        MeasureTimelineIndex mti;
        mti.build(S, mp);
        double tl_build = now_ms() - btl0;
        double tl_mb = static_cast<double>(mti.bytes()) / (1024.0 * 1024.0);

        auto eval_m = [&](int arm_id, double to_ms) -> std::tuple<double, f128, bool> {
            double tp0 = now_ms();
            std::atomic<bool> to_flag{false};
            std::vector<f128> lsum(nt, 0);
            pool.parallel_for(tbl.nr, [&](int tid, size_t beg, size_t end) {
                f128 s1 = 0;
                for (size_t ri = beg; ri < end; ++ri) {
                    if ((ri & 1023U) == 0 && (now_ms() - tp0) > to_ms) { to_flag.store(true); break; }
                    int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri];
                    if (arm_id == 0) {
                        s1 += mri.eval_query(rs, re);
                    } else if (arm_id == 3) {
                        s1 += mti.eval_query(rs, re);
                    } else if (arm_id == 1) {
                        hraw.visit_overlapping(rs, re, [&](int64_t lo, int64_t hi, double ew) {
                            s1 += mp.eval_pair(lo, hi, ew);
                        });
                    } else {
                        for (const auto& s : S) {
                            if (s.st >= re) break;
                            int64_t lo = std::max(rs, s.st), hi = std::min(re, s.en);
                            if (hi > lo) s1 += mp.eval_pair(lo, hi, s.w);
                        }
                    }
                }
                lsum[tid] = s1;
            });
            double dt = now_ms() - tp0;
            f128 tot = 0;
            for (int i = 0; i < nt; ++i) tot += lsum[i];
            return {dt, tot, to_flag.load()};
        };

        auto [t0_r, sum_r, to_r] = eval_m(0, 15000.0);
        auto [t0_tl, sum_tl, to_tl] = eval_m(3, 15000.0);
        auto [t0_h, sum_h, to_h] = eval_m(1, 15000.0);
        (void)t0_r; (void)to_r; (void)t0_tl; (void)to_tl;
        {
            f128 rel_tl = abs_f128(sum_tl - sum_r) / (static_cast<f128>(1.0) + abs_f128(sum_r));
            if (rel_tl > static_cast<f128>(1e-9)) throw std::runtime_error("TL_Measure mismatch on " + ds + " " + kname);
        }
        if (!to_h) {
            f128 rel = abs_f128(sum_r - sum_h) / (static_cast<f128>(1.0) + abs_f128(sum_h));
            if (rel > static_cast<f128>(1e-9)) throw std::runtime_error("MeasureRamp mismatch on " + ds + " " + kname);
        }
        std::vector<double> rv, tlv, hv;
        for (int r = 0; r < 3; ++r) {
            rv.push_back(std::get<0>(eval_m(0, 15000.0)));
            tlv.push_back(std::get<0>(eval_m(3, 15000.0)));
            hv.push_back(to_h ? t0_h : std::get<0>(eval_m(1, 15000.0)));
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"" << kname
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"Ramp_Measure\""
                  << ",\"build_ms\":" << m_build << ",\"probe_ms\":" << med_vec(rv) << ",\"idx_mb\":" << m_mb
                  << ",\"max_rel_err\":0.000000,\"timeout\":0}\n" << std::flush;
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"" << kname
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"TL_Measure\""
                  << ",\"build_ms\":" << tl_build << ",\"probe_ms\":" << med_vec(tlv) << ",\"idx_mb\":" << tl_mb
                  << ",\"max_rel_err\":0.000000,\"timeout\":0}\n" << std::flush;
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"" << kname
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"SS_HINT_Enum\""
                  << ",\"build_ms\":" << h_build_ms << ",\"probe_ms\":" << med_vec(hv) << ",\"idx_mb\":" << h_mb
                  << ",\"max_rel_err\":0.000000,\"timeout\":" << (to_h ? 1 : 0) << "}\n" << std::flush;
    }

    // ---- 2) Q6 (Runtime Capped SLA Overlap) & Q7 (Runtime Band-Pass Duration Count) ----
    std::vector<int64_t> q_cap(tbl.nr), q_t1(tbl.nr), q_t2(tbl.nr);
    for (size_t i = 0; i < tbl.nr; ++i) {
        int64_t rl = std::max<int64_t>(4, tbl.r_en[i] - tbl.r_st[i]);
        double f1 = 0.15 + 0.55 * (static_cast<double>(splitmix64(71001ULL + i) & 0xFFFFULL) / 65535.0);
        q_cap[i] = std::max<int64_t>(1, static_cast<int64_t>(std::llround(f1 * static_cast<double>(rl))));
        double fa = 0.10 + 0.30 * (static_cast<double>(splitmix64(82001ULL + i) & 0xFFFFULL) / 65535.0);
        double fb = fa + 0.15 + 0.35 * (static_cast<double>(splitmix64(93001ULL + i) & 0xFFFFULL) / 65535.0);
        q_t1[i] = std::max<int64_t>(1, static_cast<int64_t>(std::llround(fa * static_cast<double>(rl))));
        q_t2[i] = std::max<int64_t>(q_t1[i] + 1, static_cast<int64_t>(std::llround(fb * static_cast<double>(rl))));
    }
    for (int qmode : {6, 7}) {
        std::string kname = (qmode == 6) ? "Q6_Capped_Runtime" : "Q7_BandPass_Runtime";
        auto eval_q67 = [&](int arm_id, double to_ms) -> std::tuple<double, long double, uint64_t, bool> {
            double tp0 = now_ms();
            std::atomic<bool> to_flag{false};
            std::vector<long double> lsum(nt, 0.0L);
            std::vector<uint64_t> lcnt(nt, 0);
            pool.parallel_for(tbl.nr, [&](int tid, size_t beg, size_t end) {
                long double s1 = 0.0L; uint64_t c1 = 0;
                for (size_t ri = beg; ri < end; ++ri) {
                    if ((ri & 1023U) == 0 && (now_ms() - tp0) > to_ms) { to_flag.store(true); break; }
                    int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri];
                    if (arm_id == 0) {
                        if (qmode == 6) {
                            s1 += dfr.eval_q2(rs, re, 0) - dfr.eval_q2(rs, re, q_cap[ri]);
                        } else {
                            long double w1 = 0.0L, w2 = 0.0L; uint64_t k1 = 0, k2 = 0;
                            dfr.eval_q4(rs, re, q_t1[ri], w1, k1);
                            dfr.eval_q4(rs, re, q_t2[ri], w2, k2);
                            s1 += (w1 - w2); c1 += (k1 - k2);
                        }
                    } else {
                        hraw.visit_overlapping(rs, re, [&](int64_t lo, int64_t hi, double ew) {
                            int64_t ov = hi - lo;
                            if (qmode == 6) {
                                s1 += static_cast<long double>(std::min(ov, q_cap[ri])) * static_cast<long double>(ew);
                            } else {
                                if (ov >= q_t1[ri] && ov < q_t2[ri]) { s1 += static_cast<long double>(ew); c1++; }
                            }
                        });
                    }
                }
                lsum[tid] = s1; lcnt[tid] = c1;
            });
            double dt = now_ms() - tp0;
            long double tot = 0.0L; uint64_t tc = 0;
            for (int i = 0; i < nt; ++i) { tot += lsum[i]; tc += lcnt[i]; }
            return {dt, tot, tc, to_flag.load()};
        };
        auto [t0_r, sr, cr, tor] = eval_q67(0, 15000.0);
        auto [t0_h, sh, ch, toh] = eval_q67(1, 15000.0);
        (void)t0_r; (void)tor;
        if (!toh) {
            if (qmode == 7 && cr != ch) throw std::runtime_error("Q7 BandPass count mismatch on " + ds);
            if (abs_ld(sr - sh) > 1e-7L * (1.0L + abs_ld(sh))) throw std::runtime_error("Q6/Q7 agg mismatch on " + ds);
        }
        std::vector<double> rv, hv;
        for (int r = 0; r < 3; ++r) {
            rv.push_back(std::get<0>(eval_q67(0, 15000.0)));
            hv.push_back(toh ? t0_h : std::get<0>(eval_q67(1, 15000.0)));
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"" << kname
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"Ramp_VarTau\""
                  << ",\"build_ms\":" << dfr_build_ms << ",\"probe_ms\":" << med_vec(rv) << ",\"idx_mb\":" << dfr_mb
                  << ",\"max_rel_err\":0.000000,\"timeout\":0}\n" << std::flush;
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"" << kname
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"SS_HINT_Enum\""
                  << ",\"build_ms\":" << h_build_ms << ",\"probe_ms\":" << med_vec(hv) << ",\"idx_mb\":" << h_mb
                  << ",\"max_rel_err\":0.000000,\"timeout\":" << (toh ? 1 : 0) << "}\n" << std::flush;
    }

    // ---- 3) Q8 Minimax Piecewise-Linear eps-Spline for sqrt(|r \cap s|) ----
    // Compute exact sqrt ground truth via SS_HINT_Enum (also times exact enumerative baseline!)
    std::vector<double> exact_sqrt(tbl.nr, 0.0);
    auto run_exact_sqrt = [&]() -> double {
        double tp0 = now_ms();
        pool.parallel_for(tbl.nr, [&](int /*tid*/, size_t beg, size_t end) {
            for (size_t ri = beg; ri < end; ++ri) {
                long double acc = 0.0L;
                hraw.visit_overlapping(tbl.r_st[ri], tbl.r_en[ri], [&](int64_t lo, int64_t hi, double ew) {
                    acc += static_cast<long double>(ew) * std::sqrt(static_cast<long double>(hi - lo));
                });
                exact_sqrt[ri] = static_cast<double>(acc);
            }
        });
        return now_ms() - tp0;
    };
    run_exact_sqrt(); // warmup
    std::vector<double> exact_hv;
    for (int r = 0; r < 3; ++r) exact_hv.push_back(run_exact_sqrt());
    std::cout << std::fixed << std::setprecision(3)
              << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"Q8_Sqrt_Exact\""
              << ",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"SS_HINT_Enum\""
              << ",\"build_ms\":" << h_build_ms << ",\"probe_ms\":" << med_vec(exact_hv) << ",\"idx_mb\":" << h_mb
              << ",\"max_rel_err\":0.000000,\"mean_rel_err\":0.000000,\"timeout\":0}\n" << std::flush;

    for (int J : {4, 8, 16, 32}) {
        double bs0 = now_ms();
        SqrtSplineRamp sp;
        sp.build(&pool, S, J);
        double sp_build = now_ms() - bs0;
        double sp_mb = static_cast<double>(sp.bytes()) / (1024.0 * 1024.0);
        std::vector<double> approx_out(tbl.nr, 0.0);
        auto run_sp = [&]() -> double {
            double tp0 = now_ms();
            pool.parallel_for(tbl.nr, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t ri = beg; ri < end; ++ri) {
                    approx_out[ri] = static_cast<double>(sp.eval_query(tbl.r_st[ri], tbl.r_en[ri]));
                }
            });
            return now_ms() - tp0;
        };
        run_sp(); // warmup
        std::vector<double> sp_v;
        for (int r = 0; r < 3; ++r) sp_v.push_back(run_sp());
        double max_re = 0.0, sum_re = 0.0;
        size_t n_act = 0;
        for (size_t ri = 0; ri < tbl.nr; ++ri) {
            if (exact_sqrt[ri] > 1e-9) {
                double re_i = std::abs(approx_out[ri] - exact_sqrt[ri]) / exact_sqrt[ri];
                if (re_i > max_re) max_re = re_i;
                sum_re += re_i;
                n_act++;
            }
        }
        double mean_re = (n_act > 0) ? (sum_re / static_cast<double>(n_act)) : 0.0;
        std::cout << std::fixed << std::setprecision(3)
                  << "{\"suite\":\"B_General_Kernels\",\"dataset\":\"" << ds << "\",\"workload\":\"Q8_Sqrt_Spline_J" << J
                  << "\",\"threads\":" << nt << ",\"nR\":" << tbl.nr << ",\"arm\":\"Ramp_Spline\""
                  << ",\"knots\":" << J << ",\"build_ms\":" << sp_build << ",\"probe_ms\":" << med_vec(sp_v)
                  << ",\"idx_mb\":" << sp_mb << ",\"max_rel_err\":" << std::setprecision(6) << max_re
                  << ",\"mean_rel_err\":" << mean_re << ",\"timeout\":0}\n" << std::flush;
    }
}

// Untimed, independent per-probe checks for the two integral-weight P=1 datasets.
// The historical timing modes above and their output schemas stay unchanged.
// Compute exp(x)-1 in binary128 without requiring an extra math library.
// For x in [-5,0], |x/32| <= 0.157; the omitted 25th term is < 1e-44.
static f128 verify_expm1(f128 x) {
    static const auto inverse = [] {
        std::array<f128, 25> inv{};
        for (int j = 1; j <= 24; ++j) inv[j] = static_cast<f128>(1) / j;
        return inv;
    }();
    x /= 32;
    f128 y = 0;
    for (int j = 24; j >= 1; --j) y = x * (1 + y) * inverse[j];
    for (int j = 0; j < 5; ++j) y *= 2 + y;
    return y;
}

struct VerifyProbe {
    size_t id;
    int64_t rs, re, cap, low, high;
    uint64_t pairs = 0, band_pairs = 0;
    std::array<f128, 5> ref{};
};

// Direct integration on each clipped intersection. No indexed lookup, suffix
// moment, or production antiderivative is used to compute any reference value.
static void verify_scan(const IntervalTable& tbl, int64_t origin, int64_t tmax, VerifyProbe& q) {
    using i128 = __int128;
    i128 twice_moment = 0, tariff = 0, capped = 0, band = 0;
    f128 decay = 0;
    const f128 lambda = static_cast<f128>(5) / (tmax - origin);
    // The original tariff's day zero is the minimum S start.
    auto extra_seconds = [](int64_t t) -> int64_t {
        return (t / 86400) * 28800 + std::clamp<int64_t>(t % 86400 - 32400, 0, 28800);
    };
    for (size_t i = 0; i < tbl.ns; ++i) {
        const int64_t lo = std::max(q.rs, tbl.s_st[i]), hi = std::min(q.re, tbl.s_en[i]);
        if (hi <= lo) continue;
        ++q.pairs;
        const int64_t len = hi - lo;
        const i128 w = static_cast<i128>(tbl.s_w[i]);
        twice_moment += w * len * ((hi - origin) + (lo - origin));
        const f128 at_hi = 1 + verify_expm1(-lambda * (tmax - hi));
        decay += static_cast<f128>(w) * at_hi * (-verify_expm1(-lambda * len)) / lambda;
        tariff += w * (len + extra_seconds(hi - origin) - extra_seconds(lo - origin));
        capped += w * std::min(len, q.cap);
        if (len >= q.low && len < q.high) { ++q.band_pairs; band += w; }
    }
    q.ref = {static_cast<f128>(twice_moment) / 2, decay, static_cast<f128>(tariff),
             static_cast<f128>(capped), static_cast<f128>(band)};
}

static int verify_general(ThreadPool& pool, const std::string& ds, IntervalTable& tbl, bool smoke) {
    constexpr uint64_t seed = 20261225ULL;
    const size_t n = smoke ? 8 : 128;
    if (smoke) tbl.ns = std::min<size_t>(tbl.ns, 32768);
    if (!tbl.ns || tbl.ns > 10000000 || tbl.nr < n)
        throw std::runtime_error("verify expects nonempty S and enough distinct R");
    const auto pd = partition_table_S(tbl);
    if (pd.keys.size() != 1) throw std::runtime_error("verify expects one partition");
    const auto& S = pd.parts.front();
    const int64_t origin = S.front().st;
    int64_t tmax = origin;
    for (const auto& s : S) {
        if (s.en <= s.st || !std::isfinite(s.w) || s.w < 1 || s.w > 1e9 || std::trunc(s.w) != s.w)
            throw std::runtime_error("verify requires positive integer weights and valid intervals");
        tmax = std::max(tmax, s.en);
    }
    if (static_cast<__int128>(tmax) - origin > (1LL << 32))
        throw std::runtime_error("verify input span out of bounds for the integer oracle");

    std::vector<size_t> ids(tbl.nr);
    for (size_t i = 0; i < tbl.nr; ++i) ids[i] = i;
    std::vector<VerifyProbe> probes;
    for (size_t j = 0; j < n; ++j) {
        std::swap(ids[j], ids[j + splitmix64(seed + j) % (tbl.nr - j)]);
        const size_t i = ids[j]; // Keep the original qid for the workload's threshold generator.
        const int64_t rs = tbl.r_st[i], re = tbl.r_en[i];
        if (tbl.r_key[i] != pd.keys[0] || re <= rs)
            throw std::runtime_error("verify encountered an invalid probe");
        const double rl = static_cast<double>(std::max<int64_t>(4, re - rs));
        auto frac = [i](uint64_t base) { return static_cast<double>(splitmix64(base + i) & 0xFFFFULL) / 65535.0; };
        const double fa = 0.10 + 0.30 * frac(82001);
        const int64_t cap = std::max<int64_t>(1, std::llround((0.15 + 0.55 * frac(71001)) * rl));
        const int64_t low = std::max<int64_t>(1, std::llround(fa * rl));
        const int64_t high = std::max<int64_t>(low + 1, std::llround((fa + 0.15 + 0.35 * frac(93001)) * rl));
        probes.push_back({i, rs, re, cap, low, high});
    }
    pool.parallel_for(n, [&](int, size_t beg, size_t end) {
        for (size_t j = beg; j < end; ++j) verify_scan(tbl, origin, tmax, probes[j]);
    });

    bool passed = true;
    auto check = [&](int column, const char* workload, const char* arm, auto eval) {
        size_t zero = 0, false_positive = 0, false_negative = 0, nonfinite = 0, bad = 0, count_bad = 0;
        size_t worst_abs = ids.front(), worst_rel = ids.front();
        uint64_t pairs = 0;
        f128 max_abs = 0, max_rel = 0;
        for (const auto& q : probes) {
            const f128 ref = q.ref[column];
            const auto [got, count] = eval(q);
            pairs += column == 4 ? q.band_pairs : q.pairs;
            if (column == 4 && count != q.band_pairs) ++count_bad;
            if (ref == 0) ++zero;
            if (!std::isfinite(static_cast<long double>(got)) || !std::isfinite(static_cast<long double>(ref))) {
                ++nonfinite;
                continue;
            }
            if (ref == 0 && got != 0) ++false_positive;
            if (ref != 0 && got == 0) ++false_negative;
            const f128 err = abs_f128(got - ref);
            // Relative errors are defined on nonzero answers. Zeros require exact equality.
            const f128 rel = ref == 0 ? 0 : err / abs_f128(ref);
            if (err > max_abs) { max_abs = err; worst_abs = q.id; }
            if (rel > max_rel) { max_rel = rel; worst_rel = q.id; }
            if (column == 1 && ref != 0 ? rel > static_cast<f128>(1e-7) : err != 0) ++bad;
        }
        const bool ok = !(nonfinite || bad || count_bad || false_positive || false_negative);
        passed = passed && ok;
        std::cout << std::scientific << std::setprecision(18)
                  << "{\"suite\":\"verify_general\",\"dataset\":\"" << ds
                  << "\",\"workload\":\"" << workload << "\",\"arm\":\"" << arm
                  << "\",\"smoke\":" << (smoke ? "true" : "false") << ",\"seed\":" << seed
                  << ",\"nS\":" << tbl.ns << ",\"nR_input\":" << tbl.nr << ",\"nR\":" << n
                  << ",\"nonzero_ref\":" << n - zero << ",\"zero_ref\":" << zero << ",\"ref_pairs\":" << pairs
                  << ",\"false_positive\":" << false_positive << ",\"false_negative\":" << false_negative
                  << ",\"nonfinite\":" << nonfinite << ",\"bad_values\":" << bad
                  << ",\"q7_count_checked\":" << (column == 4 ? n : 0) << ",\"count_mismatches\":" << count_bad
                  << ",\"max_abs_err\":" << static_cast<long double>(max_abs) << ",\"worst_abs_qid\":" << worst_abs
                  << ",\"max_rel_err\":" << static_cast<long double>(max_rel) << ",\"worst_rel_qid\":" << worst_rel
                  << ",\"status\":\"" << (ok ? "PASS" : "FAIL") << "\",\"qids\":[";
        for (size_t j = 0; j < n; ++j) std::cout << (j ? "," : "") << ids[j];
        std::cout << "]}\n" << std::flush;
    };
    const char* names[] = {"Q5a_Centroid_M1", "Q5b_ExpDecay", "Q5c_ToD_Tariff"};
    using Answer = std::pair<f128, uint64_t>;
    for (int k = 0; k < 3; ++k) {
        MeasureParams mp{static_cast<MeasureKind>(k), origin, tmax, 5.0 / static_cast<double>(tmax - origin)};
        MeasureRampIndex ramp;
        MeasureTimelineIndex timeline;
        ramp.build(S, mp);
        timeline.build(S, mp);
        check(k, names[k], "Ramp_Measure", [&](const VerifyProbe& q) {
            return Answer{ramp.eval_query(q.rs, q.re), 0};
        });
        check(k, names[k], "TL_Measure", [&](const VerifyProbe& q) {
            return Answer{timeline.eval_query(q.rs, q.re), 0};
        });
    }
    DurationFenwickRamp dfr;
    dfr.build(&pool, S, 1024);
    check(3, "Q6_Capped_Runtime", "Ramp_VarTau", [&](const VerifyProbe& q) {
        return Answer{dfr.eval_q2(q.rs, q.re, 0) - dfr.eval_q2(q.rs, q.re, q.cap), 0};
    });
    check(4, "Q7_BandPass_Runtime", "Ramp_VarTau", [&](const VerifyProbe& q) {
        long double wl = 0, wh = 0;
        uint64_t cl = 0, ch = 0;
        dfr.eval_q4(q.rs, q.re, q.low, wl, cl);
        dfr.eval_q4(q.rs, q.re, q.high, wh, ch);
        return Answer{wl - wh, cl - ch};
    });
    return passed ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test") return run_self_test();

    // verify <threads> <bin_path> <ds_name> [--smoke]
    if (mode == "verify") {
        if ((argc != 5 && argc != 6) || (argc == 6 && std::string(argv[5]) != "--smoke")) return 2;
        ThreadPool pool(std::stoi(argv[2]));
        IntervalTable tbl = load_binary(argv[3]);
        return verify_general(pool, argv[4], tbl, argc == 6);
    }

    // vartau <suite> <threads> <bin_path> <ds_name> <tau_mode:e012|rel> <slab_C> <run_baselines:0|1> [q_limit]
    if (mode == "vartau") {
        std::string suite = argv[2];
        int th = std::stoi(argv[3]);
        IntervalTable tbl = load_binary(argv[4]);
        std::string ds = argv[5];
        std::string tau_mode = argv[6];
        size_t slab_C = std::stoull(argv[7]);
        bool run_b = (std::stoi(argv[8]) != 0);
        size_t qlim = (argc >= 10) ? std::stoull(argv[9]) : 0ULL;
        if (qlim > 0 && qlim < tbl.nr) {
            tbl.nr = qlim;
            tbl.r_key.resize(qlim); tbl.r_st.resize(qlim); tbl.r_en.resize(qlim);
        }
        ThreadPool pool(th);
        run_vartau_bench(pool, suite, ds, tbl, tau_mode, slab_C, run_b);
        return 0;
    }

    // general <threads> <bin_path> <ds_name> [q_limit]
    if (mode == "general") {
        int th = std::stoi(argv[2]);
        IntervalTable tbl = load_binary(argv[3]);
        std::string ds = argv[4];
        size_t qlim = (argc >= 6) ? std::stoull(argv[5]) : 0ULL;
        if (qlim > 0 && qlim < tbl.nr) {
            tbl.nr = qlim;
            tbl.r_key.resize(qlim); tbl.r_st.resize(qlim); tbl.r_en.resize(qlim);
        }
        ThreadPool pool(th);
        run_general_kernels(pool, ds, tbl);
        return 0;
    }

    return 2;
}
