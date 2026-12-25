// ramp_morsel_2d_bench.cpp — e010 Reviewer-Proof Benchmark:
//   1) Unpartitioned Global Temporal Overlap (P = 1)
//   2) Exact 2D Orthogonal Merge-Sort Range Tree (Willard 1985) O(m log m) space / O(log^2 m) probe baseline
//   3) Symmetric Persistent-ThreadPool Morsel-Driven Parallelism across ALL engines:
//      - Persistent worker ThreadPool created once before benchmark loops (zero OS pthread_create overhead)
//      - Principled work-share heavy-partition threshold: nS > max(65536, total_nS/t) || nR > max(32768, total_nR/t)
//      - Compact 16-byte YPt staging + persistent thread scratches (zero per-partition heap churn)
//      - Exact symmetric HINT hierarchy bit-depth (m <= 9, identical across HINT_PreAgg_Key & HINT_PreAgg_Morsel)
//
// Compiles cleanly under g++ 9+:
//   g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_morsel_2d_bench.cpp -o ramp_morsel_2d_bench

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
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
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

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

// ---------- Persistent ThreadPool (Zero per-barrier OS thread spawns) ----------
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
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            return;
        }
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

enum class QueryKind {
    PRO_RATA_WEIGHTED = 0, // SUM w_s * max(0, |r \cap s| - tau)
    REL_UNCERTAIN_RD  = 1, // SUM (|r \cap s| / |s|) * w_s
    DURATION_COUNT    = 2  // SUM I[|r \cap s| >= tau]
};

struct IntervalTable {
    size_t ns = 0;
    size_t nr = 0;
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

struct RTMom {
    long double sw;
    long double swx;
    long double swy;
};

struct RTElem {
    int64_t x;
    int64_t y;
    long double w;
};

struct HItem {
    int64_t st;
    int64_t en;
    long double ew;
};

struct HPart {
    std::vector<HItem> po_in, po_aft, pr_in, pr_aft;
    uint64_t po_in_cnt = 0;
    long double po_in_agg = 0.0L;
    int64_t po_in_min_st = std::numeric_limits<int64_t>::max();
    int64_t po_in_max_en = std::numeric_limits<int64_t>::min();
};

struct LocalEmit {
    uint32_t list_id;
    HItem it;
};

struct HINTMorselScratch {
    std::vector<std::vector<HPart>> levels;
    std::vector<std::vector<LocalEmit>> emits;
    std::vector<std::vector<uint32_t>> lcounts;
};

struct RampMorselScratch {
    std::vector<IntervalRec> s_act;
    std::vector<YPt> x_pts, y_pts, y_tmp;
    std::vector<std::vector<YPt>> part_x, part_y;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
};

struct RangeTree2DScratch {
    std::vector<IntervalRec> s_act;
    std::vector<int64_t> x_coord;
    std::vector<std::vector<RTElem>> base_levels;
    std::vector<std::vector<int64_t>> y_levels;
    std::vector<std::vector<RTMom>> mom_levels;
    std::vector<std::vector<IntervalRec>> part_s;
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
    bool timed_out = false;
    bool oom_guarded = false;
};

static constexpr int NUM_BUCKETS = 256;
static constexpr size_t MORSEL_SIZE = 4096;
static constexpr size_t RT2D_MAX_BYTES = 14ULL * 1024ULL * 1024ULL * 1024ULL; // 14 GiB cap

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
        if (ov > 0 && sl > 0) {
            acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(sw);
        }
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

// ---------- Key-Parallel Execution (Reference from e002/e003, pool-backed radix only) ----------
template <typename ScratchT, typename SeqKernelFn>
static RampOutcome run_key_parallel(
    ThreadPool& pool, size_t nr, SeqKernelFn&& kfn, double t0,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck,
    double timeout_ms
) {
    double t1 = now_ms();
    std::vector<double> qvals(nr, 0.0);
    double* qout = qvals.data();
    const int t = pool.size();
    std::vector<uint64_t> q_cnt(NUM_BUCKETS, 0), c_sum(NUM_BUCKETS, 0), h_sig(NUM_BUCKETS, 0);
    std::vector<long double> l_tot(NUM_BUCKETS, 0.0L);
    std::vector<double> b_ms(NUM_BUCKETS, 0.0), p_ms(NUM_BUCKETS, 0.0);
    std::vector<size_t> p_tot(NUM_BUCKETS, 0), p_byp(NUM_BUCKETS, 0), p_bytes(NUM_BUCKETS, 0);
    std::atomic<bool> timed_out{false};
    std::atomic<int> next_b{0};

    pool.run([&](int /*tid*/) {
        ScratchT scratch;
        while (true) {
            if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b];
            auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms();
            std::sort(sv.begin(), sv.end(), cmp_irec);
            std::sort(rv.begin(), rv.end(), cmp_irec);

            size_t si = 0, ri = 0;
            uint64_t l_qc = 0, l_cs = 0, l_hs = 0;
            long double l_sum = 0.0L;
            double acc_bms = now_ms() - tb0;
            double acc_pms = 0.0;
            size_t l_pt = 0, l_pb = 0, l_idx_b = 0;

            while (si < sv.size() && ri < rv.size()) {
                if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                l_pt++;
                double kb = 0.0, kp = 0.0;
                bool byp = false;
                size_t kbytes = 0;
                kfn(scratch, sv.data() + si, se - si, rv.data() + ri, re - ri,
                    l_qc, l_cs, l_sum, l_hs, kb, kp, byp, kbytes, qout, t0, timeout_ms, timed_out);
                acc_bms += kb;
                acc_pms += kp;
                if (byp) l_pb++;
                l_idx_b += kbytes;
                if (timed_out.load()) break;
                si = se;
                ri = re;
            }
            q_cnt[b] = l_qc; c_sum[b] = l_cs; l_tot[b] = l_sum; h_sig[b] = l_hs;
            b_ms[b] = acc_bms; p_ms[b] = acc_pms;
            p_tot[b] = l_pt; p_byp[b] = l_pb; p_bytes[b] = l_idx_b;
        }
    });

    RampOutcome out;
    out.timed_out = timed_out.load();
    long double g_tot = 0.0L;
    double sum_b = 0.0, sum_p = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_queries += q_cnt[b];
        out.count_sum += c_sum[b];
        g_tot += l_tot[b];
        out.sig_hash ^= h_sig[b];
        sum_b += b_ms[b];
        sum_p += p_ms[b];
        out.parts_total += p_tot[b];
        out.parts_bypassed += p_byp[b];
        out.index_bytes += p_bytes[b];
    }
    double denom = static_cast<double>(t);
    out.total_agg = static_cast<double>(g_tot);
    out.qvals = std::move(qvals);
    out.p1_part_ms = t1 - t0;
    out.p2_build_ms = sum_b / denom;
    out.p3_probe_ms = sum_p / denom;
    out.elapsed_ms = now_ms() - t0;
    return out;
}

// ---------- Symmetric Persistent-Pool Morsel-Parallel Framework ----------
template <typename ScratchT, typename SeqKernelFn, typename HeavyKernelFn>
static RampOutcome run_morsel_parallel(
    ThreadPool& pool, size_t totS, size_t totR, SeqKernelFn&& seq_kfn, HeavyKernelFn&& heavy_kfn, double t0,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck,
    double timeout_ms
) {
    double t1 = now_ms();
    const int t = pool.size();
    std::vector<double> qvals(totR, 0.0);
    double* qout = qvals.data();
    std::atomic<bool> timed_out{false};
    bool oom_flag = false;

    // 1. Classify buckets: light buckets sorted in parallel across workers; oversized buckets sorted cooperatively
    std::vector<int> light_b, heavy_b;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        if (sbuck[b].empty() || rbuck[b].empty()) continue;
        if (is_heavy_work(sbuck[b].size(), rbuck[b].size(), totS, totR, t)) {
            heavy_b.push_back(b);
        } else {
            light_b.push_back(b);
        }
    }

    double sum_sort_light = 0.0;
    double wall_sort_heavy = 0.0;
    if (!light_b.empty()) {
        std::atomic<size_t> next_lb{0};
        std::vector<double> t_sort(t, 0.0);
        pool.run([&](int tid) {
            double ts = now_ms();
            while (true) {
                size_t idx = next_lb.fetch_add(1, std::memory_order_relaxed);
                if (idx >= light_b.size()) break;
                int b = light_b[idx];
                std::sort(sbuck[b].begin(), sbuck[b].end(), cmp_irec);
                std::sort(rbuck[b].begin(), rbuck[b].end(), cmp_irec);
            }
            t_sort[tid] = now_ms() - ts;
        });
        for (double v : t_sort) sum_sort_light += v;
    }
    if (!heavy_b.empty()) {
        double ts = now_ms();
        std::vector<IntervalRec> sort_tmp;
        for (int b : heavy_b) {
            if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
            parallel_sort(pool, sbuck[b], sort_tmp, cmp_irec);
            parallel_sort(pool, rbuck[b], sort_tmp, cmp_irec);
        }
        wall_sort_heavy = now_ms() - ts;
    }

    // 2. Match equality keys across sorted buckets into light_parts and heavy_parts
    std::vector<PartitionSlice> light_parts, heavy_parts;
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
            size_t nS = se - si, nR = re - ri;
            PartitionSlice ps{sv.data() + si, nS, rv.data() + ri, nR};
            if (is_heavy_work(nS, nR, totS, totR, t)) {
                heavy_parts.push_back(ps);
            } else {
                light_parts.push_back(ps);
            }
            si = se;
            ri = re;
        }
    }

    uint64_t tot_qc = 0, tot_cs = 0, tot_hs = 0;
    long double tot_sum = 0.0L;
    size_t tot_byp = 0, tot_bytes = 0;
    double light_b_sum = 0.0, light_p_sum = 0.0;
    double heavy_b_wall = 0.0, heavy_p_wall = 0.0;

    // 3. Process light partitions via atomic work-stealing on pool
    if (!light_parts.empty() && !timed_out.load()) {
        std::atomic<size_t> next_lp{0};
        std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
        std::vector<long double> lsum(t, 0.0L);
        std::vector<double> lkb(t, 0.0), lkp(t, 0.0);
        std::vector<size_t> lbyp(t, 0), lbytes(t, 0);
        std::vector<uint8_t> loom(t, 0);

        pool.run([&](int tid) {
            ScratchT sc;
            while (true) {
                if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
                size_t idx = next_lp.fetch_add(1, std::memory_order_relaxed);
                if (idx >= light_parts.size()) break;
                const auto& ps = light_parts[idx];
                double kb = 0.0, kp = 0.0;
                bool byp = false;
                size_t kbytes = 0;
                bool local_oom = false;
                seq_kfn(sc, ps.S, ps.nS, ps.R, ps.nR,
                        lqc[tid], lcs[tid], lsum[tid], lhs[tid],
                        kb, kp, byp, kbytes, qout, t0, timeout_ms, timed_out, local_oom);
                lkb[tid] += kb;
                lkp[tid] += kp;
                if (byp) lbyp[tid]++;
                lbytes[tid] += kbytes;
                if (local_oom) { loom[tid] = 1; break; }
                if (timed_out.load()) break;
            }
        });
        for (int i = 0; i < t; ++i) {
            tot_qc += lqc[i]; tot_cs += lcs[i]; tot_sum += lsum[i]; tot_hs ^= lhs[i];
            light_b_sum += lkb[i]; light_p_sum += lkp[i];
            tot_byp += lbyp[i]; tot_bytes += lbytes[i];
            if (loom[i]) oom_flag = true;
        }
    }

    // 4. Process heavy partitions cooperatively using ALL pool threads + persistent shared scratch
    if (!heavy_parts.empty() && !timed_out.load() && !oom_flag) {
        ScratchT shared_sc;
        for (const auto& ps : heavy_parts) {
            if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
            double kb = 0.0, kp = 0.0;
            bool byp = false;
            size_t kbytes = 0;
            bool local_oom = false;
            heavy_kfn(pool, shared_sc, ps.S, ps.nS, ps.R, ps.nR,
                      tot_qc, tot_cs, tot_sum, tot_hs,
                      kb, kp, byp, kbytes, qout, t0, timeout_ms, timed_out, local_oom);
            heavy_b_wall += kb;
            heavy_p_wall += kp;
            if (byp) tot_byp++;
            tot_bytes += kbytes;
            if (local_oom) { oom_flag = true; break; }
            if (timed_out.load()) break;
        }
    }

    RampOutcome out;
    out.timed_out = timed_out.load();
    out.oom_guarded = oom_flag;
    out.active_queries = tot_qc;
    out.count_sum = tot_cs;
    out.total_agg = static_cast<double>(tot_sum);
    out.sig_hash = tot_hs;
    out.qvals = std::move(qvals);
    out.parts_total = light_parts.size() + heavy_parts.size();
    out.parts_bypassed = tot_byp;
    out.index_bytes = tot_bytes;
    out.p1_part_ms = t1 - t0;
    double denom = static_cast<double>(t);
    out.p2_build_ms = (sum_sort_light + light_b_sum) / denom + wall_sort_heavy + heavy_b_wall;
    out.p3_probe_ms = light_p_sum / denom + heavy_p_wall;
    out.elapsed_ms = now_ms() - t0;
    return out;
}

// =========================================================================
// ARM 1 & 2: RampInterval (Key and Persistent-Pool Morsel-Parallel)
// =========================================================================
static void ramp_seq_kernel(
    RampMorselScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double /*t0_ref*/, double /*to_ms*/, std::atomic<bool>& /*to_flag*/, bool& /*oom*/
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
        int64_t bp = re - eff_tau;
        if (bp > max_Bp) max_Bp = bp;
    }
    if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
        byp = true; return;
    }
    if (nS <= 32 || nS * valid_R <= 256) {
        byp = true;
        kbytes += nS * sizeof(IntervalRec);
        double tp0 = now_ms();
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (size_t si = 0; si < nS; ++si) {
                if (strict_gt ? (S[si].st >= re - eff_tau) : (S[si].st > re - eff_tau)) break;
                eval_pair_scalar(kind, eff_tau, rs, re, S[si].st, S[si].en, S[si].w, acc, cnt);
            }
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return;
    }

    double tb0 = now_ms();
    const int64_t t_origin = min_A;
    sc.s_act.clear();
    sc.y_pts.clear();
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st;
        if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
        int64_t se = S[i].en;
        int64_t sl = se - ss;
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
    }
    const size_t m = sc.s_act.size();
    if (m == 0) { kb += now_ms() - tb0; byp = true; return; }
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
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return;
    }

    std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const YPt& a, const YPt& b) { return a.z < b.z; });
    sc.x_coord.resize(m);
    sc.y_coord.resize(m);

    if (kind == QueryKind::DURATION_COUNT) {
        sc.sw_x.resize(m + 1);
        sc.sw_y.resize(m + 1);
        sc.sw_x[m] = 0.0L;
        sc.sw_y[0] = 0.0L;
        long double total_w = 0.0L;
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
        kbytes += m * (2 * sizeof(int64_t) + 2 * sizeof(long double));
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        size_t ptr_yA = 0;
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < tau) continue;
            int64_t A = rs - t_origin;
            int64_t Bp = (re - tau) - t_origin;
            while (ptr_yA < m && sc.y_coord[ptr_yA] < A) ptr_yA++;
            size_t idx_y = ptr_yA;
            size_t ub_x = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
            uint64_t cnt = m - idx_y - (m - ub_x);
            long double acc = total_w - sc.sw_y[idx_y] - sc.sw_x[ub_x];
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return;
    }

    sc.sw_x.resize(m + 1); sc.swz_x.resize(m + 1);
    sc.sw_y.resize(m + 1); sc.swz_y.resize(m + 1);
    sc.sw_x[m] = 0.0L; sc.swz_x[m] = 0.0L;
    sc.sw_y[m] = 0.0L; sc.swz_y[m] = 0.0L;
    for (size_t i = m; i-- > 0;) {
        int64_t xz = sc.s_act[i].st - t_origin;
        long double xw = static_cast<long double>(sc.s_act[i].w);
        sc.x_coord[i] = xz;
        sc.sw_x[i]  = sc.sw_x[i + 1]  + xw;
        sc.swz_x[i] = sc.swz_x[i + 1] + xw * static_cast<long double>(xz);

        int64_t yz = sc.y_pts[i].z;
        long double yw = static_cast<long double>(sc.y_pts[i].ew);
        sc.y_coord[i] = yz;
        sc.sw_y[i]  = sc.sw_y[i + 1]  + yw;
        sc.swz_y[i] = sc.swz_y[i + 1] + yw * static_cast<long double>(yz);
    }
    kbytes += m * (2 * sizeof(int64_t) + 4 * sizeof(long double));
    kb += now_ms() - tb0;

    double tp0 = now_ms();
    size_t ptr_yA = 0, ptr_xA = 0;
    for (size_t ri = 0; ri < nR; ++ri) {
        int64_t rs = R[ri].st, re = R[ri].en;
        if (re - rs <= eff_tau) continue;
        int64_t A = rs - t_origin;
        int64_t Bp = (re - eff_tau) - t_origin;
        while (ptr_yA < m && sc.y_coord[ptr_yA] <= A) ptr_yA++;
        while (ptr_xA < m && sc.x_coord[ptr_xA] <= A) ptr_xA++;
        size_t ub_yB = static_cast<size_t>(std::upper_bound(sc.y_coord.begin(), sc.y_coord.end(), Bp) - sc.y_coord.begin());
        size_t ub_xB = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
        long double term_yA = sc.swz_y[ptr_yA] - static_cast<long double>(A) * sc.sw_y[ptr_yA];
        long double term_xA = sc.swz_x[ptr_xA] - static_cast<long double>(A) * sc.sw_x[ptr_xA];
        long double term_yB = sc.swz_y[ub_yB]  - static_cast<long double>(Bp) * sc.sw_y[ub_yB];
        long double term_xB = sc.swz_x[ub_xB]  - static_cast<long double>(Bp) * sc.sw_x[ub_xB];
        long double acc = (term_yA - term_xA) - (term_yB - term_xB);
        if (std::abs(acc) > 1e-12L) {
            out_qc++; out_sum += acc;
            qout[R[ri].id] = static_cast<double>(acc);
        }
    }
    kp += now_ms() - tp0;
}

static void ramp_heavy_kernel(
    ThreadPool& pool, RampMorselScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double t0_ref, double to_ms, std::atomic<bool>& to_flag, bool& oom
) {
    const int t = pool.size();
    if (t <= 1 || nS <= 32) {
        ramp_seq_kernel(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs,
                        kb, kp, byp, kbytes, qout, t0_ref, to_ms, to_flag, oom);
        return;
    }
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = (kind != QueryKind::DURATION_COUNT);

    double tb0 = now_ms();
    // 1. Parallel scan of R to get support envelope [min_A, max_Bp]
    std::vector<int64_t> lmin(t, std::numeric_limits<int64_t>::max());
    std::vector<int64_t> lmax(t, std::numeric_limits<int64_t>::min());
    std::vector<size_t> lcnt(t, 0);
    pool.parallel_for(nR, [&](int tid, size_t beg, size_t end) {
        int64_t mn = std::numeric_limits<int64_t>::max();
        int64_t mx = std::numeric_limits<int64_t>::min();
        size_t vc = 0;
        for (size_t ri = beg; ri < end; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            int64_t rl = re - rs;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            vc++;
            if (rs < mn) mn = rs;
            int64_t bp = re - eff_tau;
            if (bp > mx) mx = bp;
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
        byp = true; return;
    }

    // 2. Parallel filter into persistent compact 16B chunk buffers (part_x, part_y)
    const int64_t t_origin = min_A;
    sc.part_x.resize(t);
    sc.part_y.resize(t);
    pool.parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        auto& lx = sc.part_x[tid];
        auto& ly = sc.part_y[tid];
        lx.clear(); ly.clear();
        for (size_t i = beg; i < end; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break;
            int64_t se = S[i].en;
            int64_t sl = se - ss;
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
    if (m == 0) { kb += now_ms() - tb0; byp = true; return; }
    if (m <= 32 || m * valid_R <= 256) {
        kb += now_ms() - tb0;
        ramp_seq_kernel(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs,
                        kb, kp, byp, kbytes, qout, t0_ref, to_ms, to_flag, oom);
        return;
    }

    sc.x_pts.resize(m);
    sc.y_pts.resize(m);
    pool.run([&](int tid) {
        if (!sc.part_x[tid].empty()) {
            std::copy(sc.part_x[tid].begin(), sc.part_x[tid].end(), sc.x_pts.begin() + off_s[tid]);
            std::copy(sc.part_y[tid].begin(), sc.part_y[tid].end(), sc.y_pts.begin() + off_s[tid]);
        }
    });

    // 3. Cooperative parallel_sort on compact YPt + 2-pass parallel suffix moments
    parallel_sort(pool, sc.y_pts, sc.y_tmp, [](const YPt& a, const YPt& b) { return a.z < b.z; });
    sc.x_coord.resize(m);
    sc.y_coord.resize(m);

    if (kind == QueryKind::DURATION_COUNT) {
        sc.sw_x.resize(m + 1);
        sc.sw_y.resize(m + 1);
        sc.sw_x[m] = 0.0L;
        sc.sw_y[0] = 0.0L;
        std::vector<long double> ctot_y(t, 0.0L), ctot_x(t, 0.0L);
        pool.parallel_for(m, [&](int tid, size_t beg, size_t end) {
            long double ry = 0.0L;
            for (size_t i = beg; i < end; ++i) {
                sc.y_coord[i] = sc.y_pts[i].z;
                ry += static_cast<long double>(sc.y_pts[i].ew);
                sc.sw_y[i + 1] = ry;
            }
            ctot_y[tid] = ry;

            long double rx = 0.0L;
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
        const long double total_w = py;
        pool.parallel_for(m, [&](int tid, size_t beg, size_t end) {
            long double oy = off_y[tid], ox = off_x[tid];
            if (oy != 0.0L) for (size_t i = beg; i < end; ++i) sc.sw_y[i + 1] += oy;
            if (ox != 0.0L) for (size_t i = beg; i < end; ++i) sc.sw_x[i] += ox;
        });
        kbytes += m * (2 * sizeof(int64_t) + 2 * sizeof(long double));
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        std::atomic<size_t> next_q{0};
        std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
        std::vector<long double> lsum(t, 0.0L);
        pool.run([&](int tid) {
            while (true) {
                size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                if (qb >= nR) break;
                size_t qe = std::min(nR, qb + MORSEL_SIZE);
                bool first = true;
                size_t ptr_yA = 0;
                uint64_t t_qc = 0, t_cs = 0, t_hs = 0;
                long double t_sum = 0.0L;
                for (size_t ri = qb; ri < qe; ++ri) {
                    int64_t rs = R[ri].st, re = R[ri].en;
                    if (re - rs < tau) continue;
                    int64_t A = rs - t_origin;
                    int64_t Bp = (re - tau) - t_origin;
                    if (first) {
                        ptr_yA = static_cast<size_t>(std::lower_bound(sc.y_coord.begin(), sc.y_coord.end(), A) - sc.y_coord.begin());
                        first = false;
                    } else {
                        while (ptr_yA < m && sc.y_coord[ptr_yA] < A) ptr_yA++;
                    }
                    size_t ub_x = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
                    uint64_t cnt = m - ptr_yA - (m - ub_x);
                    long double acc = total_w - sc.sw_y[ptr_yA] - sc.sw_x[ub_x];
                    if (cnt > 0 || std::abs(acc) > 1e-15L) {
                        t_qc++; t_cs += cnt; t_sum += acc;
                        t_hs ^= hash_query_res(R[ri].id, kind, cnt);
                        qout[R[ri].id] = static_cast<double>(acc);
                    }
                }
                lqc[tid] += t_qc; lcs[tid] += t_cs; lsum[tid] += t_sum; lhs[tid] ^= t_hs;
            }
        });
        for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_cs += lcs[i]; out_sum += lsum[i]; out_hs ^= lhs[i]; }
        kp += now_ms() - tp0;
        return;
    }

    // Q1-Q3: 2-pass parallel backward suffix scan
    sc.sw_x.resize(m + 1); sc.swz_x.resize(m + 1);
    sc.sw_y.resize(m + 1); sc.swz_y.resize(m + 1);
    sc.sw_x[m] = 0.0L; sc.swz_x[m] = 0.0L;
    sc.sw_y[m] = 0.0L; sc.swz_y[m] = 0.0L;
    std::vector<long double> tx(t, 0.0L), tzx(t, 0.0L), ty(t, 0.0L), tzy(t, 0.0L);
    pool.parallel_for(m, [&](int tid, size_t beg, size_t end) {
        long double r_x = 0.0L, r_zx = 0.0L, r_y = 0.0L, r_zy = 0.0L;
        for (size_t i = end; i-- > beg;) {
            int64_t xz = sc.x_pts[i].z;
            long double xw = static_cast<long double>(sc.x_pts[i].ew);
            sc.x_coord[i] = xz;
            r_x += xw;
            r_zx += xw * static_cast<long double>(xz);
            sc.sw_x[i] = r_x;
            sc.swz_x[i] = r_zx;

            int64_t yz = sc.y_pts[i].z;
            long double yw = static_cast<long double>(sc.y_pts[i].ew);
            sc.y_coord[i] = yz;
            r_y += yw;
            r_zy += yw * static_cast<long double>(yz);
            sc.sw_y[i] = r_y;
            sc.swz_y[i] = r_zy;
        }
        tx[tid] = r_x; tzx[tid] = r_zx; ty[tid] = r_y; tzy[tid] = r_zy;
    });
    std::vector<long double> ox(t, 0.0L), ozx(t, 0.0L), oy(t, 0.0L), ozy(t, 0.0L);
    long double ax = 0.0L, azx = 0.0L, ay = 0.0L, azy = 0.0L;
    for (int i = t - 1; i >= 0; --i) {
        ox[i] = ax; ozx[i] = azx; oy[i] = ay; ozy[i] = azy;
        ax += tx[i]; azx += tzx[i]; ay += ty[i]; azy += tzy[i];
    }
    pool.parallel_for(m, [&](int tid, size_t beg, size_t end) {
        long double a1 = ox[tid], a2 = ozx[tid], a3 = oy[tid], a4 = ozy[tid];
        if (a1 == 0.0L && a2 == 0.0L && a3 == 0.0L && a4 == 0.0L) return;
        for (size_t i = beg; i < end; ++i) {
            sc.sw_x[i] += a1; sc.swz_x[i] += a2;
            sc.sw_y[i] += a3; sc.swz_y[i] += a4;
        }
    });
    kbytes += m * (2 * sizeof(int64_t) + 4 * sizeof(long double));
    kb += now_ms() - tb0;

    // 4. Parallel 4096-query morsel probing on pool
    double tp0 = now_ms();
    std::atomic<size_t> next_q{0};
    std::vector<uint64_t> lqc(t, 0);
    std::vector<long double> lsum(t, 0.0L);
    pool.run([&](int tid) {
        while (true) {
            size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
            if (qb >= nR) break;
            size_t qe = std::min(nR, qb + MORSEL_SIZE);
            bool first = true;
            size_t ptr_yA = 0, ptr_xA = 0;
            uint64_t t_qc = 0;
            long double t_sum = 0.0L;
            for (size_t ri = qb; ri < qe; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en;
                if (re - rs <= eff_tau) continue;
                int64_t A = rs - t_origin;
                int64_t Bp = (re - eff_tau) - t_origin;
                if (first) {
                    ptr_yA = static_cast<size_t>(std::upper_bound(sc.y_coord.begin(), sc.y_coord.end(), A) - sc.y_coord.begin());
                    ptr_xA = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), A) - sc.x_coord.begin());
                    first = false;
                } else {
                    while (ptr_yA < m && sc.y_coord[ptr_yA] <= A) ptr_yA++;
                    while (ptr_xA < m && sc.x_coord[ptr_xA] <= A) ptr_xA++;
                }
                size_t ub_yB = static_cast<size_t>(std::upper_bound(sc.y_coord.begin(), sc.y_coord.end(), Bp) - sc.y_coord.begin());
                size_t ub_xB = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
                long double term_yA = sc.swz_y[ptr_yA] - static_cast<long double>(A) * sc.sw_y[ptr_yA];
                long double term_xA = sc.swz_x[ptr_xA] - static_cast<long double>(A) * sc.sw_x[ptr_xA];
                long double term_yB = sc.swz_y[ub_yB]  - static_cast<long double>(Bp) * sc.sw_y[ub_yB];
                long double term_xB = sc.swz_x[ub_xB]  - static_cast<long double>(Bp) * sc.sw_x[ub_xB];
                long double acc = (term_yA - term_xA) - (term_yB - term_xB);
                if (std::abs(acc) > 1e-12L) {
                    t_qc++; t_sum += acc;
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            lqc[tid] += t_qc; lsum[tid] += t_sum;
        }
    });
    for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_sum += lsum[i]; }
    kp += now_ms() - tp0;
}

// =========================================================================
// ARM 3 & 4: HINT+PreAgg (Key & Symmetric Pool Morsel, SAME m <= 9!)
// =========================================================================
static inline int pick_hint_bits_std(size_t nS) {
    if (nS < 512) return 5;
    if (nS < 4096) return 7;
    return 9;
}

static void hint_seq_kernel(
    HINTMorselScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double t0_ref, double to_ms, std::atomic<bool>& to_flag, bool& /*oom*/
) {
    double tb0 = now_ms();
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    if (nS <= 32) {
        byp = true;
        kbytes += nS * sizeof(IntervalRec);
        double tp0 = now_ms();
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
            long double acc = 0.0L; uint64_t cnt = 0;
            for (size_t si = 0; si < nS; ++si) eval_pair_scalar(kind, eff_tau, rs, re, S[si].st, S[si].en, S[si].w, acc, cnt);
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return;
    }

    int64_t dmin = S[0].st, dmax = S[0].en;
    for (size_t i = 0; i < nS; ++i) {
        if (S[i].st < dmin) dmin = S[i].st;
        if (S[i].en > dmax) dmax = S[i].en;
    }
    int64_t span = std::max<int64_t>(1, dmax - dmin);
    int m = pick_hint_bits_std(nS);
    uint32_t U = 1U << m;
    auto map_pt = [&](int64_t x) -> uint32_t {
        if (x <= dmin) return 0U;
        if (x >= dmax) return U - 1U;
        __int128 num = static_cast<__int128>(x - dmin) * static_cast<__int128>(U - 1U);
        return static_cast<uint32_t>(num / span);
    };

    sc.levels.resize(m + 1);
    for (int l = 0; l <= m; ++l) {
        auto& lv = sc.levels[l];
        lv.resize(1U << l);
        for (auto& P : lv) {
            P.po_in.clear(); P.po_aft.clear(); P.pr_in.clear(); P.pr_aft.clear();
            P.po_in_cnt = 0; P.po_in_agg = 0.0L;
            P.po_in_min_st = std::numeric_limits<int64_t>::max();
            P.po_in_max_en = std::numeric_limits<int64_t>::min();
        }
    }

    size_t total_items = 0;
    for (size_t i = 0; i < nS; ++i) {
        int64_t ss = S[i].st, se = S[i].en;
        if (se - ss < eff_tau || (kind != QueryKind::DURATION_COUNT && se - ss <= eff_tau)) continue;
        long double ew = static_cast<long double>(S[i].w);
        if (kind == QueryKind::REL_UNCERTAIN_RD) ew /= static_cast<long double>(se - ss);
        HItem it{ss, se, ew};

        uint32_t a = map_pt(ss), b = map_pt(se);
        int lvl = m;
        bool first_orig = true;
        uint32_t la = a, lb = b;
        while (lvl >= 0 && la <= lb) {
            if (la == lb) {
                if (first_orig) sc.levels[lvl][la].po_in.push_back(it);
                else sc.levels[lvl][la].pr_in.push_back(it);
                total_items++;
                break;
            }
            if (la & 1U) {
                if (first_orig) { sc.levels[lvl][la].po_aft.push_back(it); first_orig = false; }
                else sc.levels[lvl][la].pr_aft.push_back(it);
                total_items++;
                la++;
            }
            if (!(lb & 1U)) {
                sc.levels[lvl][lb].pr_in.push_back(it);
                total_items++;
                lb--;
            }
            la >>= 1; lb >>= 1; lvl--;
        }
    }

    for (int l = 0; l <= m; ++l) {
        for (auto& P : sc.levels[l]) {
            if (P.po_in.size() > 1) std::sort(P.po_in.begin(), P.po_in.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
            if (P.po_aft.size() > 1) std::sort(P.po_aft.begin(), P.po_aft.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
            if (P.pr_in.size() > 1) std::sort(P.pr_in.begin(), P.pr_in.end(), [](const HItem& a, const HItem& b) { return a.en > b.en; });
            if (!P.po_in.empty()) {
                P.po_in_cnt = P.po_in.size();
                long double agg = 0.0L;
                int64_t mn = P.po_in[0].st, mx = P.po_in[0].en;
                for (const auto& it : P.po_in) {
                    if (it.st < mn) mn = it.st;
                    if (it.en > mx) mx = it.en;
                    if (kind == QueryKind::DURATION_COUNT) agg += it.ew;
                    else if (kind == QueryKind::PRO_RATA_WEIGHTED) agg += static_cast<long double>((it.en - it.st) - eff_tau) * it.ew;
                    else agg += static_cast<long double>(it.en - it.st) * it.ew;
                }
                P.po_in_agg = agg; P.po_in_min_st = mn; P.po_in_max_en = mx;
            }
        }
    }
    kbytes += total_items * sizeof(HItem) + sc.levels.size() * 64;
    kb += now_ms() - tb0;

    double tp0 = now_ms();
    auto eval_item = [&](const HItem& it, int64_t rs, int64_t re, long double& acc, uint64_t& cnt) {
        int64_t ov = std::min(re, it.en) - std::max(rs, it.st);
        if (kind == QueryKind::DURATION_COUNT) {
            if (ov >= eff_tau) { acc += it.ew; cnt++; }
        } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
            if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * it.ew;
        } else {
            if (ov > 0) acc += static_cast<long double>(ov) * it.ew;
        }
    };

    for (size_t ri = 0; ri < nR; ++ri) {
        if ((ri & 4095) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
        int64_t rs = R[ri].st, re = R[ri].en;
        if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
        uint32_t qa = map_pt(rs), qb = map_pt(re);
        long double acc = 0.0L; uint64_t cnt = 0;
        for (int l = m; l >= 0; --l) {
            uint32_t f = qa >> (m - l);
            uint32_t lst = qb >> (m - l);
            for (uint32_t p = f; p <= lst; ++p) {
                const auto& P = sc.levels[l][p];
                if (rs <= P.po_in_min_st && P.po_in_max_en <= re) {
                    acc += P.po_in_agg;
                    if (kind == QueryKind::DURATION_COUNT) cnt += P.po_in_cnt;
                } else {
                    for (const auto& it : P.po_in) {
                        if (it.st > re) break;
                        eval_item(it, rs, re, acc, cnt);
                    }
                }
                for (const auto& it : P.po_aft) {
                    if (it.st > re) break;
                    eval_item(it, rs, re, acc, cnt);
                }
                if (p == f) {
                    for (const auto& it : P.pr_in) {
                        if (it.en < rs) break;
                        eval_item(it, rs, re, acc, cnt);
                    }
                    for (const auto& it : P.pr_aft) eval_item(it, rs, re, acc, cnt);
                }
            }
        }
        if (cnt > 0 || std::abs(acc) > 1e-15L) {
            out_qc++; out_cs += cnt; out_sum += acc;
            out_hs ^= hash_query_res(R[ri].id, kind, cnt);
            qout[R[ri].id] = static_cast<double>(acc);
        }
    }
    kp += now_ms() - tp0;
}

static void hint_heavy_kernel(
    ThreadPool& pool, HINTMorselScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double t0_ref, double to_ms, std::atomic<bool>& to_flag, bool& oom
) {
    const int t = pool.size();
    if (t <= 1 || nS <= 32) {
        hint_seq_kernel(sc, kind, tau, S, nS, R, nR, out_qc, out_cs, out_sum, out_hs,
                        kb, kp, byp, kbytes, qout, t0_ref, to_ms, to_flag, oom);
        return;
    }
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    double tb0 = now_ms();

    std::vector<int64_t> lmin(t, std::numeric_limits<int64_t>::max());
    std::vector<int64_t> lmax(t, std::numeric_limits<int64_t>::min());
    pool.parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
        for (size_t i = beg; i < end; ++i) {
            if (S[i].st < mn) mn = S[i].st;
            if (S[i].en > mx) mx = S[i].en;
        }
        lmin[tid] = mn; lmax[tid] = mx;
    });
    int64_t dmin = S[0].st, dmax = S[0].en;
    for (int i = 0; i < t; ++i) {
        if (lmin[i] < dmin) dmin = lmin[i];
        if (lmax[i] > dmax) dmax = lmax[i];
    }
    int64_t span = std::max<int64_t>(1, dmax - dmin);
    int m = pick_hint_bits_std(nS);
    uint32_t U = 1U << m;
    auto map_pt = [&](int64_t x) -> uint32_t {
        if (x <= dmin) return 0U;
        if (x >= dmax) return U - 1U;
        __int128 num = static_cast<__int128>(x - dmin) * static_cast<__int128>(U - 1U);
        return static_cast<uint32_t>(num / span);
    };

    const uint32_t n_nodes = (1U << (m + 1)) - 1;
    std::vector<uint32_t> lvl_base(m + 1, 0);
    for (int l = 0; l <= m; ++l) lvl_base[l] = (1U << l) - 1;

    const size_t n_lists = static_cast<size_t>(n_nodes) * 4;
    sc.emits.resize(t);
    sc.lcounts.resize(t);
    for (int ti = 0; ti < t; ++ti) sc.lcounts[ti].assign(n_lists, 0);

    pool.parallel_for(nS, [&](int tid, size_t beg, size_t end) {
        auto& em = sc.emits[tid];
        auto& lc = sc.lcounts[tid];
        em.clear();
        for (size_t i = beg; i < end; ++i) {
            int64_t ss = S[i].st, se = S[i].en;
            if (se - ss < eff_tau || (kind != QueryKind::DURATION_COUNT && se - ss <= eff_tau)) continue;
            long double ew = static_cast<long double>(S[i].w);
            if (kind == QueryKind::REL_UNCERTAIN_RD) ew /= static_cast<long double>(se - ss);
            HItem it{ss, se, ew};

            uint32_t a = map_pt(ss), b = map_pt(se);
            int lvl = m;
            bool first_orig = true;
            uint32_t la = a, lb = b;
            while (lvl >= 0 && la <= lb) {
                uint32_t base = lvl_base[lvl];
                if (la == lb) {
                    uint32_t nid = base + la;
                    uint32_t lid = nid * 4 + (first_orig ? 0U : 2U);
                    em.push_back(LocalEmit{lid, it});
                    lc[lid]++;
                    break;
                }
                if (la & 1U) {
                    uint32_t nid = base + la;
                    uint32_t lid = nid * 4 + (first_orig ? 1U : 3U);
                    if (first_orig) first_orig = false;
                    em.push_back(LocalEmit{lid, it});
                    lc[lid]++;
                    la++;
                }
                if (!(lb & 1U)) {
                    uint32_t nid = base + lb;
                    uint32_t lid = nid * 4 + 2U;
                    em.push_back(LocalEmit{lid, it});
                    lc[lid]++;
                    lb--;
                }
                la >>= 1; lb >>= 1; lvl--;
            }
        }
    });

    sc.levels.resize(m + 1);
    for (int l = 0; l <= m; ++l) sc.levels[l].resize(1U << l);

    std::vector<uint32_t> tot_list_cnt(n_lists, 0);
    pool.parallel_for(n_lists, [&](int /*tid*/, size_t beg, size_t end) {
        for (size_t lid = beg; lid < end; ++lid) {
            uint32_t s = 0;
            for (int ti = 0; ti < t; ++ti) s += sc.lcounts[ti][lid];
            tot_list_cnt[lid] = s;
        }
    });
    size_t total_items = 0;
    for (size_t lid = 0; lid < n_lists; ++lid) total_items += tot_list_cnt[lid];

    std::vector<std::pair<int, uint32_t>> nid_map(n_nodes);
    for (int l = 0; l <= m; ++l) {
        uint32_t slots = 1U << l;
        for (uint32_t p = 0; p < slots; ++p) nid_map[lvl_base[l] + p] = {l, p};
    }

    pool.parallel_for(n_nodes, [&](int /*tid*/, size_t beg, size_t end) {
        for (size_t nid = beg; nid < end; ++nid) {
            int l = nid_map[nid].first;
            uint32_t p = nid_map[nid].second;
            auto& P = sc.levels[l][p];
            P.po_in.resize(tot_list_cnt[nid * 4 + 0]);
            P.po_aft.resize(tot_list_cnt[nid * 4 + 1]);
            P.pr_in.resize(tot_list_cnt[nid * 4 + 2]);
            P.pr_aft.resize(tot_list_cnt[nid * 4 + 3]);
            P.po_in_cnt = 0; P.po_in_agg = 0.0L;
            P.po_in_min_st = std::numeric_limits<int64_t>::max();
            P.po_in_max_en = std::numeric_limits<int64_t>::min();
        }
    });

    std::vector<uint32_t> write_pos(static_cast<size_t>(t) * n_lists, 0);
    pool.parallel_for(n_lists, [&](int /*tid*/, size_t beg, size_t end) {
        for (size_t lid = beg; lid < end; ++lid) {
            uint32_t cur = 0;
            for (int ti = 0; ti < t; ++ti) {
                write_pos[static_cast<size_t>(ti) * n_lists + lid] = cur;
                cur += sc.lcounts[ti][lid];
            }
        }
    });
    pool.run([&](int ti) {
        const auto& em = sc.emits[ti];
        uint32_t* wpos = write_pos.data() + static_cast<size_t>(ti) * n_lists;
        for (const auto& e : em) {
            uint32_t lid = e.list_id;
            uint32_t nid = lid >> 2;
            uint32_t kind_idx = lid & 3U;
            int l = nid_map[nid].first;
            uint32_t p = nid_map[nid].second;
            auto& P = sc.levels[l][p];
            uint32_t pos = wpos[lid]++;
            if (kind_idx == 0U) P.po_in[pos] = e.it;
            else if (kind_idx == 1U) P.po_aft[pos] = e.it;
            else if (kind_idx == 2U) P.pr_in[pos] = e.it;
            else P.pr_aft[pos] = e.it;
        }
    });

    // Sort all nodes dynamically (coarse top nodes first)
    std::atomic<uint32_t> next_nid{0};
    pool.run([&](int /*tid*/) {
        while (true) {
            uint32_t nid = next_nid.fetch_add(1, std::memory_order_relaxed);
            if (nid >= n_nodes) break;
            int l = nid_map[nid].first;
            uint32_t p = nid_map[nid].second;
            auto& P = sc.levels[l][p];
            if (P.po_in.size() > 1) std::sort(P.po_in.begin(), P.po_in.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
            if (P.po_aft.size() > 1) std::sort(P.po_aft.begin(), P.po_aft.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
            if (P.pr_in.size() > 1) std::sort(P.pr_in.begin(), P.pr_in.end(), [](const HItem& a, const HItem& b) { return a.en > b.en; });
            if (!P.po_in.empty()) {
                P.po_in_cnt = P.po_in.size();
                long double agg = 0.0L;
                int64_t mn = P.po_in[0].st, mx = P.po_in[0].en;
                for (const auto& it : P.po_in) {
                    if (it.st < mn) mn = it.st;
                    if (it.en > mx) mx = it.en;
                    if (kind == QueryKind::DURATION_COUNT) agg += it.ew;
                    else if (kind == QueryKind::PRO_RATA_WEIGHTED) agg += static_cast<long double>((it.en - it.st) - eff_tau) * it.ew;
                    else agg += static_cast<long double>(it.en - it.st) * it.ew;
                }
                P.po_in_agg = agg; P.po_in_min_st = mn; P.po_in_max_en = mx;
            }
        }
    });

    kbytes += total_items * sizeof(HItem) + sc.levels.size() * 64;
    kb += now_ms() - tb0;

    // 3. Parallel 4096-morsel probing across all t threads on pool
    double tp0 = now_ms();
    std::atomic<size_t> next_q{0};
    std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
    std::vector<long double> lsum(t, 0.0L);

    auto eval_item = [&](const HItem& it, int64_t rs, int64_t re, long double& acc, uint64_t& cnt) {
        int64_t ov = std::min(re, it.en) - std::max(rs, it.st);
        if (kind == QueryKind::DURATION_COUNT) {
            if (ov >= eff_tau) { acc += it.ew; cnt++; }
        } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
            if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * it.ew;
        } else {
            if (ov > 0) acc += static_cast<long double>(ov) * it.ew;
        }
    };

    pool.run([&](int tid) {
        while (true) {
            if (to_flag.load(std::memory_order_relaxed)) break;
            size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
            if (qb >= nR) break;
            size_t qe = std::min(nR, qb + MORSEL_SIZE);
            uint64_t t_qc = 0, t_cs = 0, t_hs = 0;
            long double t_sum = 0.0L;
            for (size_t ri = qb; ri < qe; ++ri) {
                if ((ri & 511) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
                int64_t rs = R[ri].st, re = R[ri].en;
                if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
                uint32_t qa = map_pt(rs), qb_p = map_pt(re);
                long double acc = 0.0L; uint64_t cnt = 0;
                for (int l = m; l >= 0; --l) {
                    uint32_t f = qa >> (m - l);
                    uint32_t lst = qb_p >> (m - l);
                    for (uint32_t p = f; p <= lst; ++p) {
                        const auto& P = sc.levels[l][p];
                        if (rs <= P.po_in_min_st && P.po_in_max_en <= re) {
                            acc += P.po_in_agg;
                            if (kind == QueryKind::DURATION_COUNT) cnt += P.po_in_cnt;
                        } else {
                            for (const auto& it : P.po_in) {
                                if (it.st > re) break;
                                eval_item(it, rs, re, acc, cnt);
                            }
                        }
                        for (const auto& it : P.po_aft) {
                            if (it.st > re) break;
                            eval_item(it, rs, re, acc, cnt);
                        }
                        if (p == f) {
                            for (const auto& it : P.pr_in) {
                                if (it.en < rs) break;
                                eval_item(it, rs, re, acc, cnt);
                            }
                            for (const auto& it : P.pr_aft) eval_item(it, rs, re, acc, cnt);
                        }
                    }
                }
                if (cnt > 0 || std::abs(acc) > 1e-15L) {
                    t_qc++; t_cs += cnt; t_sum += acc;
                    t_hs ^= hash_query_res(R[ri].id, kind, cnt);
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            lqc[tid] += t_qc; lcs[tid] += t_cs; lsum[tid] += t_sum; lhs[tid] ^= t_hs;
        }
    });
    for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_cs += lcs[i]; out_sum += lsum[i]; out_hs ^= lhs[i]; }
    kp += now_ms() - tp0;
}

// =========================================================================
// ARM 5: RangeTree2D_Morsel (Willard 1985 Orthogonal Merge-Sort Range Tree)
// =========================================================================
static void rt2d_build_and_probe(
    ThreadPool* pool_ptr, RangeTree2DScratch& sc, QueryKind kind, int64_t tau,
    const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
    uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
    double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
    double t0_ref, double to_ms, std::atomic<bool>& to_flag, bool& oom
) {
    const int t = (pool_ptr != nullptr) ? pool_ptr->size() : 1;
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    const bool strict_gt = (kind != QueryKind::DURATION_COUNT);

    double tb0 = now_ms();
    int64_t min_A = std::numeric_limits<int64_t>::max();
    int64_t max_Bp = std::numeric_limits<int64_t>::min();
    size_t valid_R = 0;
    if (pool_ptr != nullptr && t > 1) {
        std::vector<int64_t> lmn(t, min_A), lmx(t, max_Bp);
        std::vector<size_t> lc(t, 0);
        pool_ptr->parallel_for(nR, [&](int tid, size_t beg, size_t end) {
            int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
            size_t c = 0;
            for (size_t ri = beg; ri < end; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
                if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
                c++;
                if (rs < mn) mn = rs;
                if (re - eff_tau > mx) mx = re - eff_tau;
            }
            lmn[tid] = mn; lmx[tid] = mx; lc[tid] = c;
        });
        for (int i = 0; i < t; ++i) {
            valid_R += lc[i];
            if (lmn[i] < min_A) min_A = lmn[i];
            if (lmx[i] > max_Bp) max_Bp = lmx[i];
        }
    } else {
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en, rl = re - rs;
            if (strict_gt ? (rl <= eff_tau) : (rl < eff_tau)) continue;
            valid_R++;
            if (rs < min_A) min_A = rs;
            if (re - eff_tau > max_Bp) max_Bp = re - eff_tau;
        }
    }
    if (valid_R == 0 || (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp))) {
        kb += now_ms() - tb0;
        byp = true; return;
    }

    const int64_t t_origin = min_A;
    sc.s_act.clear();
    if (pool_ptr != nullptr && t > 1) {
        sc.part_s.resize(t);
        pool_ptr->parallel_for(nS, [&](int tid, size_t beg, size_t end) {
            auto& ls = sc.part_s[tid];
            ls.clear();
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
                IntervalRec rec = S[i]; rec.w = ew;
                ls.push_back(rec);
            }
        });
        std::vector<size_t> off(t + 1, 0);
        for (int i = 0; i < t; ++i) off[i + 1] = off[i] + sc.part_s[i].size();
        sc.s_act.resize(off[t]);
        pool_ptr->run([&](int tid) {
            if (!sc.part_s[tid].empty()) std::copy(sc.part_s[tid].begin(), sc.part_s[tid].end(), sc.s_act.begin() + off[tid]);
        });
    } else {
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
            IntervalRec rec = S[i]; rec.w = ew;
            sc.s_act.push_back(rec);
        }
    }
    const size_t m = sc.s_act.size();
    if (m == 0) { kb += now_ms() - tb0; byp = true; return; }
    if (m <= 32 || m * valid_R <= 256) {
        kb += now_ms() - tb0;
        byp = true;
        kbytes += m * sizeof(IntervalRec);
        double tp0 = now_ms();
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (strict_gt ? (re - rs <= eff_tau) : (re - rs < eff_tau)) continue;
            long double acc = 0.0L; uint64_t cnt = 0;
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
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
        return;
    }

    int H = 0;
    while ((1ULL << H) < m) H++;
    const size_t N = 1ULL << H;
    const int n_lvls = (m == N) ? (H + 1) : H;

    const size_t bytes_per_lvl = sizeof(int64_t) + sizeof(RTMom);
    const size_t est_bytes = m * sizeof(int64_t) + static_cast<size_t>(std::max(1, n_lvls - 1)) * m * bytes_per_lvl + m * sizeof(RTElem);
    if (est_bytes > RT2D_MAX_BYTES) {
        kb += now_ms() - tb0;
        kbytes += est_bytes;
        oom = true;
        return;
    }

    sc.x_coord.resize(m);
    sc.base_levels.resize(n_lvls);
    sc.base_levels[0].resize(m);
    auto fill_l0 = [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
            int64_t x = sc.s_act[i].st - t_origin;
            int64_t y = (sc.s_act[i].en - eff_tau) - t_origin;
            sc.x_coord[i] = x;
            sc.base_levels[0][i] = RTElem{x, y, static_cast<long double>(sc.s_act[i].w)};
        }
    };
    if (pool_ptr != nullptr && t > 1) pool_ptr->parallel_for(m, [&](int /*tid*/, size_t b, size_t e) { fill_l0(b, e); });
    else fill_l0(0, m);

    auto cmp_y = [](const RTElem& a, const RTElem& b) { return a.y < b.y; };
    for (int lvl = 1; lvl < n_lvls; ++lvl) {
        if (now_ms() - t0_ref > to_ms) { to_flag.store(true); kb += now_ms() - tb0; return; }
        sc.base_levels[lvl].resize(m);
        size_t half = 1ULL << (lvl - 1);
        size_t span = 1ULL << lvl;
        size_t num_pairs = (m + span - 1) / span;
        const RTElem* src = sc.base_levels[lvl - 1].data();
        RTElem* dst = sc.base_levels[lvl].data();

        if (pool_ptr == nullptr || t <= 1 || m < 16384) {
            for (size_t pid = 0; pid < num_pairs; ++pid) {
                size_t L = pid * span, mid = std::min(m, L + half), R_end = std::min(m, L + span);
                if (mid < R_end) std::merge(src + L, src + mid, src + mid, src + R_end, dst + L, cmp_y);
                else std::copy(src + L, src + R_end, dst + L);
            }
        } else if (num_pairs >= static_cast<size_t>(t) * 2) {
            pool_ptr->parallel_for(num_pairs, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t pid = beg; pid < end; ++pid) {
                    size_t L = pid * span, mid = std::min(m, L + half), R_end = std::min(m, L + span);
                    if (mid < R_end) std::merge(src + L, src + mid, src + mid, src + R_end, dst + L, cmp_y);
                    else std::copy(src + L, src + R_end, dst + L);
                }
            });
        } else {
            for (size_t pid = 0; pid < num_pairs; ++pid) {
                size_t L = pid * span, mid = std::min(m, L + half), R_end = std::min(m, L + span);
                if (mid < R_end) parallel_merge_two(*pool_ptr, src + L, mid - L, src + mid, R_end - mid, dst + L, cmp_y);
                else std::copy(src + L, src + R_end, dst + L);
            }
        }
    }

    size_t actual_bytes = m * sizeof(int64_t) + m * sizeof(RTElem);
    sc.y_levels.resize(n_lvls);
    sc.mom_levels.resize(n_lvls);
    for (int lvl = 1; lvl < n_lvls; ++lvl) {
        sc.y_levels[lvl].resize(m);
        sc.mom_levels[lvl].resize(m);
        actual_bytes += m * (sizeof(int64_t) + sizeof(RTMom));
        size_t span = 1ULL << lvl;
        size_t num_nodes = (m + span - 1) / span;
        const auto& src = sc.base_levels[lvl];
        auto& yarr = sc.y_levels[lvl];
        auto& marr = sc.mom_levels[lvl];

        auto fill_node = [&](size_t nid) {
            size_t L = nid * span, R_end = std::min(m, L + span);
            if (kind == QueryKind::DURATION_COUNT) {
                long double rw = 0.0L;
                for (size_t i = R_end; i-- > L;) {
                    yarr[i] = src[i].y;
                    rw += src[i].w;
                    marr[i].sw = rw;
                }
            } else {
                long double rw = 0.0L, rwx = 0.0L, rwy = 0.0L;
                for (size_t i = R_end; i-- > L;) {
                    yarr[i] = src[i].y;
                    rw  += src[i].w;
                    rwx += src[i].w * static_cast<long double>(src[i].x);
                    rwy += src[i].w * static_cast<long double>(src[i].y);
                    marr[i] = RTMom{rw, rwx, rwy};
                }
            }
        };
        if (pool_ptr != nullptr && t > 1 && num_nodes >= 2) {
            pool_ptr->parallel_for(num_nodes, [&](int /*tid*/, size_t beg, size_t end) {
                for (size_t nid = beg; nid < end; ++nid) fill_node(nid);
            });
        } else {
            for (size_t nid = 0; nid < num_nodes; ++nid) fill_node(nid);
        }
    }
    for (int lvl = 1; lvl < n_lvls; ++lvl) std::vector<RTElem>().swap(sc.base_levels[lvl]);
    kbytes += actual_bytes;
    kb += now_ms() - tb0;

    double tp0 = now_ms();
    auto eval_leaf = [&](size_t idx, int64_t A, int64_t Bp, long double& acc, uint64_t& cnt) {
        const auto& pt = sc.base_levels[0][idx];
        if (kind == QueryKind::DURATION_COUNT) {
            if (pt.y >= A) { acc += pt.w; cnt++; }
        } else if (pt.y > A) {
            int64_t hi = std::min(pt.y, Bp), lo = std::max(pt.x, A);
            if (hi > lo) acc += static_cast<long double>(hi - lo) * pt.w;
        }
    };

    auto eval_query = [&](int64_t rs, int64_t re, long double& acc, uint64_t& cnt) {
        if (kind == QueryKind::DURATION_COUNT) {
            if (re - rs < eff_tau) return;
            int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;
            size_t idx_B = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());
            size_t l = N, r = idx_B + N;
            int lvl = 0;
            while (l < r) {
                if (l & 1U) {
                    size_t nid = l - (N >> lvl);
                    if (lvl == 0) eval_leaf(nid, A, Bp, acc, cnt);
                    else {
                        size_t beg = nid << lvl, end = beg + (1ULL << lvl);
                        const int64_t* yp = sc.y_levels[lvl].data();
                        size_t pos = static_cast<size_t>(std::lower_bound(yp + beg, yp + end, A) - yp);
                        if (pos < end) { acc += sc.mom_levels[lvl][pos].sw; cnt += (end - pos); }
                    }
                    l++;
                }
                if (r & 1U) {
                    r--;
                    size_t nid = r - (N >> lvl);
                    if (lvl == 0) eval_leaf(nid, A, Bp, acc, cnt);
                    else {
                        size_t beg = nid << lvl, end = beg + (1ULL << lvl);
                        const int64_t* yp = sc.y_levels[lvl].data();
                        size_t pos = static_cast<size_t>(std::lower_bound(yp + beg, yp + end, A) - yp);
                        if (pos < end) { acc += sc.mom_levels[lvl][pos].sw; cnt += (end - pos); }
                    }
                }
                l >>= 1; r >>= 1; lvl++;
            }
            return;
        }

        if (re - rs <= eff_tau) return;
        int64_t A = rs - t_origin, Bp = (re - eff_tau) - t_origin;
        size_t idx_A = static_cast<size_t>(std::upper_bound(sc.x_coord.begin(), sc.x_coord.end(), A) - sc.x_coord.begin());
        size_t idx_B = static_cast<size_t>(std::lower_bound(sc.x_coord.begin(), sc.x_coord.end(), Bp) - sc.x_coord.begin());

        auto visit_left = [&](int lvl, size_t nid) {
            if (lvl == 0) { eval_leaf(nid, A, Bp, acc, cnt); return; }
            size_t beg = nid << lvl, end = beg + (1ULL << lvl);
            const int64_t* yp = sc.y_levels[lvl].data();
            const RTMom* mp = sc.mom_levels[lvl].data();
            size_t uA = static_cast<size_t>(std::upper_bound(yp + beg, yp + end, A) - yp);
            if (uA == end) return;
            size_t uB = static_cast<size_t>(std::upper_bound(yp + uA, yp + end, Bp) - yp);
            long double sw_A = mp[uA].sw, swy_A = mp[uA].swy;
            long double sw_B = (uB < end) ? mp[uB].sw : 0.0L;
            long double swy_B = (uB < end) ? mp[uB].swy : 0.0L;
            acc += (swy_A - static_cast<long double>(A) * sw_A) - (swy_B - static_cast<long double>(Bp) * sw_B);
        };
        {
            size_t l = N, r = idx_A + N;
            int lvl = 0;
            while (l < r) {
                if (l & 1U) { visit_left(lvl, l - (N >> lvl)); l++; }
                if (r & 1U) { r--; visit_left(lvl, r - (N >> lvl)); }
                l >>= 1; r >>= 1; lvl++;
            }
        }

        auto visit_mid = [&](int lvl, size_t nid) {
            if (lvl == 0) { eval_leaf(nid, A, Bp, acc, cnt); return; }
            size_t beg = nid << lvl, end = beg + (1ULL << lvl);
            const int64_t* yp = sc.y_levels[lvl].data();
            const RTMom* mp = sc.mom_levels[lvl].data();
            size_t uB = static_cast<size_t>(std::upper_bound(yp + beg, yp + end, Bp) - yp);
            long double sw_B = (uB < end) ? mp[uB].sw : 0.0L;
            long double swy_B = (uB < end) ? mp[uB].swy : 0.0L;
            acc += static_cast<long double>(Bp) * sw_B + mp[beg].swy - swy_B - mp[beg].swx;
        };
        if (idx_A < idx_B) {
            size_t l = idx_A + N, r = idx_B + N;
            int lvl = 0;
            while (l < r) {
                if (l & 1U) { visit_mid(lvl, l - (N >> lvl)); l++; }
                if (r & 1U) { r--; visit_mid(lvl, r - (N >> lvl)); }
                l >>= 1; r >>= 1; lvl++;
            }
        }
    };

    if (pool_ptr == nullptr || t <= 1 || nR < 1024) {
        for (size_t ri = 0; ri < nR; ++ri) {
            if ((ri & 4095) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
            long double acc = 0.0L; uint64_t cnt = 0;
            eval_query(R[ri].st, R[ri].en, acc, cnt);
            if (cnt > 0 || std::abs(acc) > 1e-12L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
    } else {
        std::atomic<size_t> next_q{0};
        std::vector<uint64_t> lqc(t, 0), lcs(t, 0), lhs(t, 0);
        std::vector<long double> lsum(t, 0.0L);
        pool_ptr->run([&](int tid) {
            while (true) {
                if (to_flag.load(std::memory_order_relaxed)) break;
                size_t qb = next_q.fetch_add(MORSEL_SIZE, std::memory_order_relaxed);
                if (qb >= nR) break;
                size_t qe = std::min(nR, qb + MORSEL_SIZE);
                uint64_t t_qc = 0, t_cs = 0, t_hs = 0;
                long double t_sum = 0.0L;
                for (size_t ri = qb; ri < qe; ++ri) {
                    if ((ri & 1023) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
                    long double acc = 0.0L; uint64_t cnt = 0;
                    eval_query(R[ri].st, R[ri].en, acc, cnt);
                    if (cnt > 0 || std::abs(acc) > 1e-12L) {
                        t_qc++; t_cs += cnt; t_sum += acc;
                        t_hs ^= hash_query_res(R[ri].id, kind, cnt);
                        qout[R[ri].id] = static_cast<double>(acc);
                    }
                }
                lqc[tid] += t_qc; lcs[tid] += t_cs; lsum[tid] += t_sum; lhs[tid] ^= t_hs;
            }
        });
        for (int i = 0; i < t; ++i) { out_qc += lqc[i]; out_cs += lcs[i]; out_sum += lsum[i]; out_hs ^= lhs[i]; }
    }
    kp += now_ms() - tp0;
}

// =========================================================================
// Dispatchers & Reference Helpers
// =========================================================================
enum class E010Arm {
    RAMP_KEY = 0,
    RAMP_MORSEL = 1,
    HPA_KEY = 2,
    HPA_MORSEL = 3,
    RANGETREE2D_MORSEL = 4
};

static std::string arm_str(E010Arm a) {
    switch (a) {
        case E010Arm::RAMP_KEY: return "RampInterval_Key";
        case E010Arm::RAMP_MORSEL: return "RampInterval_Morsel";
        case E010Arm::HPA_KEY: return "HINT_PreAgg_Key";
        case E010Arm::HPA_MORSEL: return "HINT_PreAgg_Morsel";
        case E010Arm::RANGETREE2D_MORSEL: return "RangeTree2D_Morsel";
    }
    return "Unknown";
}

static RampOutcome run_arm(ThreadPool& pool, E010Arm arm, const IntervalTable& tbl, QueryKind kind, int64_t tau, double to_ms = 25000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(pool, tbl, sbuck, rbuck);

    if (arm == E010Arm::RAMP_KEY) {
        auto k = [kind, tau](RampMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                             uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                             bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof) {
            bool oom = false;
            ramp_seq_kernel(sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        return run_key_parallel<RampMorselScratch>(pool, tbl.nr, k, t0, sbuck, rbuck, to_ms);
    }
    if (arm == E010Arm::RAMP_MORSEL) {
        auto sk = [kind, tau](RampMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                              uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                              bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
            ramp_seq_kernel(sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        auto hk = [kind, tau](ThreadPool& pl, RampMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                              uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                              bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
            ramp_heavy_kernel(pl, sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        return run_morsel_parallel<RampMorselScratch>(pool, tbl.ns, tbl.nr, sk, hk, t0, sbuck, rbuck, to_ms);
    }
    if (arm == E010Arm::HPA_KEY) {
        auto k = [kind, tau](HINTMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                             uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                             bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof) {
            bool oom = false;
            hint_seq_kernel(sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        return run_key_parallel<HINTMorselScratch>(pool, tbl.nr, k, t0, sbuck, rbuck, to_ms);
    }
    if (arm == E010Arm::HPA_MORSEL) {
        auto sk = [kind, tau](HINTMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                              uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                              bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
            hint_seq_kernel(sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        auto hk = [kind, tau](ThreadPool& pl, HINTMorselScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                              uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                              bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
            hint_heavy_kernel(pl, sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
        };
        return run_morsel_parallel<HINTMorselScratch>(pool, tbl.ns, tbl.nr, sk, hk, t0, sbuck, rbuck, to_ms);
    }

    auto sk2d = [kind, tau](RangeTree2DScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                            uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                            bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
        rt2d_build_and_probe(nullptr, sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
    };
    auto hk2d = [kind, tau](ThreadPool& pl, RangeTree2DScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
                            uint64_t& qc, uint64_t& cs, long double& sum, uint64_t& hs, double& kb, double& kp,
                            bool& byp, size_t& bytes, double* qout, double t0r, double tom, std::atomic<bool>& tof, bool& oom) {
        rt2d_build_and_probe(&pl, sc, kind, tau, S, nS, R, nR, qc, cs, sum, hs, kb, kp, byp, bytes, qout, t0r, tom, tof, oom);
    };
    return run_morsel_parallel<RangeTree2DScratch>(pool, tbl.ns, tbl.nr, sk2d, hk2d, t0, sbuck, rbuck, to_ms);
}

static RampOutcome run_bruteforce_ref(const IntervalTable& tbl, QueryKind kind, int64_t tau) {
    RampOutcome out;
    out.qvals.assign(tbl.nr, 0.0);
    long double gsum = 0.0L;
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    for (size_t ri = 0; ri < tbl.nr; ++ri) {
        int64_t key = tbl.r_key[ri], rs = tbl.r_st[ri], re = tbl.r_en[ri];
        if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
        long double acc = 0.0L; uint64_t cnt = 0;
        for (size_t si = 0; si < tbl.ns; ++si) {
            if (tbl.s_key[si] != key) continue;
            int64_t ss = tbl.s_st[si], se = tbl.s_en[si];
            if (se - ss < eff_tau) continue;
            eval_pair_scalar(kind, eff_tau, rs, re, ss, se, tbl.s_w[si], acc, cnt);
        }
        if (cnt > 0 || std::abs(acc) > 1e-12L) {
            out.active_queries++; out.count_sum += cnt; gsum += acc;
            out.sig_hash ^= hash_query_res(static_cast<uint32_t>(ri), kind, cnt);
            out.qvals[ri] = static_cast<double>(acc);
        }
    }
    out.total_agg = static_cast<double>(gsum);
    return out;
}

static void assert_parity(const std::string& tag, const RampOutcome& ref, const RampOutcome& got) {
    if (ref.timed_out || got.timed_out || got.oom_guarded) return;
    double rel_err = std::abs(ref.total_agg - got.total_agg) / (1.0 + std::abs(ref.total_agg));
    double max_qrel = 0.0; size_t bad_qid = 0;
    if (ref.qvals.size() != got.qvals.size()) throw std::runtime_error("PARITY MISMATCH [" + tag + "]: qvals size");
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double qrel = std::abs(ref.qvals[i] - got.qvals[i]) / (1.0 + std::abs(ref.qvals[i]));
        if (qrel > max_qrel) { max_qrel = qrel; bad_qid = i; }
    }
    if (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash || rel_err > 1e-9 || max_qrel > 1e-7) {
        std::ostringstream oss;
        oss << std::setprecision(15) << "PARITY MISMATCH [" << tag << "]: ref=(cnt=" << ref.count_sum
            << ", sum=" << ref.total_agg << ", sig=" << ref.sig_hash
            << ") vs got=(cnt=" << got.count_sum << ", sum=" << got.total_agg
            << ", sig=" << got.sig_hash << ", rel=" << rel_err << ", max_qrel=" << max_qrel << " qid=" << bad_qid << ")";
        throw std::runtime_error(oss.str());
    }
}

static IntervalTable gen_synth(size_t nS, size_t nR, int64_t n_parts, int64_t base_ts, int64_t dom_span, int64_t max_len, bool zero_overlap, uint64_t seed) {
    IntervalTable tbl;
    tbl.ns = nS; tbl.nr = nR;
    tbl.s_key.resize(nS); tbl.s_st.resize(nS); tbl.s_en.resize(nS); tbl.s_w.resize(nS);
    tbl.r_key.resize(nR); tbl.r_st.resize(nR); tbl.r_en.resize(nR);
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.s_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(n_parts));
        int64_t st = base_ts + static_cast<int64_t>(h2 % static_cast<uint64_t>(dom_span));
        int64_t len = static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(max_len));
        tbl.s_st[i] = st; tbl.s_en[i] = st + len;
        tbl.s_w[i] = 0.5 + static_cast<double>(static_cast<int64_t>(h1 & 1023ULL) - 200) * 0.125;
    }
    int64_t r_shift = zero_overlap ? (dom_span + max_len + 1000) : 0;
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 99) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 99) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(n_parts));
        int64_t st = base_ts + r_shift + static_cast<int64_t>(h2 % static_cast<uint64_t>(dom_span));
        int64_t len = static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(max_len * 2 + 1));
        tbl.r_st[i] = st; tbl.r_en[i] = st + len;
    }
    return tbl;
}

static int run_self_test() {
    std::cout << "[SELF-TEST] Verifying persistent ThreadPool, parallel_sort, RangeTree2D, HINT_PreAgg_Morsel, RampInterval_Morsel...\n";
    // 1. Rapid barrier stress test (500 back-to-back calls across 8 threads) + parallel_sort test
    {
        ThreadPool pool8(8);
        std::atomic<uint64_t> acc{0};
        for (int iter = 0; iter < 500; ++iter) {
            pool8.parallel_for(128, [&](int /*tid*/, size_t beg, size_t end) {
                acc.fetch_add(end - beg, std::memory_order_relaxed);
            });
        }
        if (acc.load() != 500ULL * 128ULL) throw std::runtime_error("ThreadPool stress mismatch!");

        std::vector<int64_t> a(110000), b, tmp;
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int64_t>(splitmix64(1234 + i) % 500ULL) - 250;
        b = a;
        std::sort(b.begin(), b.end());
        parallel_sort(pool8, a, tmp, std::less<int64_t>{});
        if (a != b) throw std::runtime_error("parallel_sort mismatch!");
    }

    // 2. 40 multi-case trials x 5 arms (t=4 and t=1)
    {
        ThreadPool pool4(4);
        for (int t = 0; t < 40; ++t) {
            int64_t base_ts = (t % 3 == 0) ? 1372708800LL : ((t % 3 == 1) ? -5000LL : 100LL);
            int parts = (t % 4 == 0) ? 1 : (1 + (t % 6));
            int64_t dom = (t % 5 == 0) ? 200 : 4000;
            auto tbl = gen_synth(300 + t * 25, 220 + t * 15, parts, base_ts, dom, 900, (t == 39), 9000 + t);
            QueryKind kinds[3] = {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT};
            QueryKind k = kinds[t % 3];
            int64_t tau = (t % 5 == 0) ? 0 : ((t % 4) * 120);

            auto r_ref = run_bruteforce_ref(tbl, k, tau);
            for (E010Arm arm : {E010Arm::RAMP_KEY, E010Arm::RAMP_MORSEL, E010Arm::HPA_KEY, E010Arm::HPA_MORSEL, E010Arm::RANGETREE2D_MORSEL}) {
                auto r_got = run_arm(pool4, arm, tbl, k, tau);
                assert_parity(arm_str(arm) + "_t" + std::to_string(t), r_ref, r_got);
            }
        }
    }

    // 3. Heavy P=1 cooperative morsel path test (nS=90,000 > thS=65536, nR=40,000 > thR=32768 at t=8)
    {
        ThreadPool pool1(1), pool8(8);
        for (QueryKind k : {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT}) {
            int64_t tau = (k == QueryKind::REL_UNCERTAIN_RD) ? 0 : 150;
            auto tbl = gen_synth(90000, 40000, 1, 1700000000LL, 25000, 3000, false, 777 + static_cast<uint64_t>(k));
            auto r_key = run_arm(pool1, E010Arm::RAMP_KEY, tbl, k, tau);
            auto r_rm  = run_arm(pool8, E010Arm::RAMP_MORSEL, tbl, k, tau);
            auto r_hm  = run_arm(pool8, E010Arm::HPA_MORSEL, tbl, k, tau);
            auto r_rt  = run_arm(pool8, E010Arm::RANGETREE2D_MORSEL, tbl, k, tau);
            assert_parity("heavy_rm", r_key, r_rm);
            assert_parity("heavy_hm", r_key, r_hm);
            assert_parity("heavy_rt2d", r_key, r_rt);
        }
    }

    // 4. Negative control parity failure test
    {
        ThreadPool pool4(4);
        auto tneg = gen_synth(300, 150, 1, 1372708800LL, 3000, 800, false, 4242);
        auto r_clean = run_arm(pool4, E010Arm::RANGETREE2D_MORSEL, tneg, QueryKind::PRO_RATA_WEIGHTED, 50);
        tneg.s_en[5] += 25;
        auto r_bad = run_bruteforce_ref(tneg, QueryKind::PRO_RATA_WEIGHTED, 50);
        bool caught = false;
        try { assert_parity("neg_ctrl", r_clean, r_bad); }
        catch (const std::runtime_error&) { caught = true; }
        if (!caught) throw std::runtime_error("Negative control failed!");
    }
    std::cout << "[SELF-TEST] PASS: ThreadPool(500 iters) + parallel_sort + 40x5 trials + P=1 heavy cooperative morsels + neg ctrl.\n";
    return 0;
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

static double median3(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void print_json(const std::string& suite, const std::string& ds, const std::string& qname, int th,
                       const std::string& arm, const RampOutcome& rep,
                       double med_ms, double med_p1, double med_p2, double med_p3) {
    std::cout << std::setprecision(3) << std::fixed
              << "{\"suite\":\"" << suite << "\""
              << ",\"dataset\":\"" << ds << "\""
              << ",\"workload\":\"" << qname << "\""
              << ",\"threads\":" << th
              << ",\"arm\":\"" << arm << "\""
              << ",\"timeout\":" << (rep.timed_out ? 1 : 0)
              << ",\"oom\":" << (rep.oom_guarded ? 1 : 0)
              << ",\"ms\":" << med_ms
              << ",\"p1_ms\":" << med_p1
              << ",\"p2_ms\":" << med_p2
              << ",\"p3_ms\":" << med_p3
              << ",\"active_q\":" << rep.active_queries
              << ",\"count_sum\":" << rep.count_sum
              << ",\"total_agg\":" << std::setprecision(4) << rep.total_agg
              << ",\"sig\":" << rep.sig_hash
              << ",\"parts\":" << rep.parts_total
              << ",\"byp\":" << rep.parts_bypassed
              << ",\"idx_mb\":" << std::setprecision(2) << (static_cast<double>(rep.index_bytes) / (1024.0 * 1024.0))
              << ",\"rss_mb\":" << std::setprecision(1) << peak_rss_mb()
              << "}\n";
}

static std::vector<E010Arm> parse_arms(const std::string& csv) {
    std::vector<E010Arm> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == "RAMP_KEY") out.push_back(E010Arm::RAMP_KEY);
        else if (tok == "RAMP_MORSEL") out.push_back(E010Arm::RAMP_MORSEL);
        else if (tok == "HPA_KEY") out.push_back(E010Arm::HPA_KEY);
        else if (tok == "HPA_MORSEL") out.push_back(E010Arm::HPA_MORSEL);
        else if (tok == "RT2D_MORSEL") out.push_back(E010Arm::RANGETREE2D_MORSEL);
        else throw std::runtime_error("Unknown arm: " + tok);
    }
    return out;
}

static std::vector<std::pair<std::string, std::pair<QueryKind, int64_t>>> parse_wls(const std::string& csv, int64_t tau_ex, int64_t tau_cn) {
    std::vector<std::pair<std::string, std::pair<QueryKind, int64_t>>> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == "Q1") out.push_back({"Q1_PRORATA", {QueryKind::PRO_RATA_WEIGHTED, 0}});
        else if (tok == "Q2") out.push_back({"Q2_EXCESS_TAU", {QueryKind::PRO_RATA_WEIGHTED, tau_ex}});
        else if (tok == "Q3") out.push_back({"Q3_REL_UNCERTAIN", {QueryKind::REL_UNCERTAIN_RD, 0}});
        else if (tok == "Q4") out.push_back({"Q4_DUR_COUNT", {QueryKind::DURATION_COUNT, tau_cn}});
        else throw std::runtime_error("Unknown wl: " + tok);
    }
    return out;
}

static void run_suite_bin(
    const std::string& suite, const std::string& ds, const IntervalTable& tbl, int th,
    int64_t tau_ex, int64_t tau_cn, const std::vector<E010Arm>& arms, const std::string& wls_csv
) {
    ThreadPool pool(th);
    auto specs = parse_wls(wls_csv, tau_ex, tau_cn);
    const double TO_MS = 25000.0;
    for (const auto& sp : specs) {
        const auto& qname = sp.first;
        QueryKind kind = sp.second.first;
        int64_t tau = sp.second.second;
        const size_t K = arms.size();
        std::vector<RampOutcome> refs(K);
        for (size_t i = 0; i < K; ++i) {
            refs[i] = run_arm(pool, arms[i], tbl, kind, tau, TO_MS);
            if (i > 0) assert_parity(ds + "_" + qname + "_" + arm_str(arms[i]), refs[0], refs[i]);
        }
        std::vector<std::vector<double>> ms(K), p1(K), p2(K), p3(K);
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t off = 0; off < K; ++off) {
                size_t ai = (off + static_cast<size_t>(rep)) % K;
                if (refs[ai].timed_out || refs[ai].oom_guarded) {
                    ms[ai].push_back(refs[ai].elapsed_ms);
                    p1[ai].push_back(refs[ai].p1_part_ms);
                    p2[ai].push_back(refs[ai].p2_build_ms);
                    p3[ai].push_back(refs[ai].p3_probe_ms);
                    continue;
                }
                auto o = run_arm(pool, arms[ai], tbl, kind, tau, TO_MS);
                if (!o.timed_out && !o.oom_guarded && !refs[0].timed_out && !refs[0].oom_guarded) {
                    assert_parity(ds + "_" + qname + "_" + arm_str(arms[ai]) + "_r" + std::to_string(rep), refs[0], o);
                }
                ms[ai].push_back(o.elapsed_ms);
                p1[ai].push_back(o.p1_part_ms);
                p2[ai].push_back(o.p2_build_ms);
                p3[ai].push_back(o.p3_probe_ms);
                if (o.timed_out || o.oom_guarded) refs[ai] = std::move(o);
            }
        }
        for (size_t ai = 0; ai < K; ++ai) {
            print_json(suite, ds, qname, th, arm_str(arms[ai]), refs[ai],
                       median3(ms[ai]), median3(p1[ai]), median3(p2[ai]), median3(p3[ai]));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") return run_self_test();
    if (argc < 10) {
        std::cerr << "Usage: bench <suite> <threads> <bin_path> <ds> <tau_ex> <tau_cn> <arms_csv> <wls_csv>\n";
        return 2;
    }
    std::string mode = argv[1];
    std::string suite = argv[2];
    int th = std::stoi(argv[3]);
    std::string bin_path = argv[4];
    std::string ds = argv[5];
    int64_t tau_ex = std::stoll(argv[6]);
    int64_t tau_cn = std::stoll(argv[7]);
    auto arms = parse_arms(argv[8]);
    std::string wls_csv = argv[9];

    if (mode != "bench") return 2;
    auto tbl = load_binary(bin_path);
    run_suite_bin(suite, ds, tbl, th, tau_ex, tau_cn, arms, wls_csv);
    return 0;
}
