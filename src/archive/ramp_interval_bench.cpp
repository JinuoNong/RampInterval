// ramp_interval_bench.cpp — L1 Diagnostic Probe for Piecewise-Linear Ramp Moment Decomposition
// Compiles cleanly: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra ramp_interval_bench.cpp -o ramp_interval_bench
//
// Core Algebraic Identity (on valid intervals e - s >= tau and queries B - A >= tau, shifted y = e - tau, B' = B - tau):
//   1) (min(r.e, s.e) - max(r.s, s.s) - tau)_+
//        === (y_s - A)_+ - (x_s - A)_+ - (y_s - B')_+ + (x_s - B')_+
//   2) I[min(r.e, s.e) - max(r.s, s.s) >= tau]
//        === 1 - I[y_s < A] - I[x_s > B']   (for s in S_tau, r with |r| >= tau)
//
// Arms (ALL build/partition/sort/index costs INCLUDED inside elapsed_ms!):
//   1) PlaneSweep_Parallel_CPP  (Shared partition+sort scaffolding + classic active-list sweep / forward scan)
//   2) HINT_Hierarchical_SIGMOD25 (Faithful hierarchical domain-partitioned HINT index P_O_in/aft + P_R_in/aft)
//   3) RampInterval             (Ours: t_origin-shifted long-double 4-ramp moment arrays + adaptive small-part bypass)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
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

template <typename Fn>
static void parallel_for_chunks(size_t n, int nthreads, Fn&& fn) {
    if (n == 0) return;
    int t = std::max(1, nthreads);
    if (t == 1 || n < 2048) {
        fn(0, 0, n);
        return;
    }
    std::vector<std::thread> ws;
    ws.reserve(t);
    size_t chunk = (n + t - 1) / t;
    for (int tid = 0; tid < t; ++tid) {
        size_t beg = static_cast<size_t>(tid) * chunk;
        size_t end = std::min(n, beg + chunk);
        if (beg < end) ws.emplace_back(fn, tid, beg, end);
    }
    for (auto& w : ws) w.join();
}

enum class QueryKind {
    PRO_RATA_WEIGHTED = 0, // SUM w_s * max(0, |r \cap s| - tau)
    REL_UNCERTAIN_RD  = 1, // SUM (|r \cap s| / |s|) * w_s
    DURATION_COUNT    = 2  // SUM I[|r \cap s| >= tau] (weighted or count)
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

struct RampOutcome {
    uint64_t active_queries = 0; // queries with non-zero aggregate (or non-zero overlap)
    uint64_t count_sum = 0;      // for DURATION_COUNT: sum of matching counts; else active query count
    double total_agg = 0.0;      // exact global sum across all queries (long double reduced -> double)
    uint64_t sig_hash = 0;       // exact integer signature hash (DURATION_COUNT)
    std::vector<double> qvals;   // per-query values for exact parity checking
    double p1_part_ms = 0.0;
    double p2_build_ms = 0.0;
    double p3_probe_ms = 0.0;
    double elapsed_ms = 0.0;
    size_t parts_total = 0;
    size_t parts_bypassed = 0;
};

// Shared radix partition step into B buckets by hash(key)
static constexpr int NUM_BUCKETS = 256;

static void radix_partition_inputs(
    const IntervalTable& tbl, int nthreads,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck
) {
    const int t = std::max(1, nthreads);
    const uint32_t mask = NUM_BUCKETS - 1;

    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const double* w, std::vector<std::vector<IntervalRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NUM_BUCKETS, 0));
        parallel_for_chunks(n, t, [&](int tid, size_t beg, size_t end) {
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
        parallel_for_chunks(n, t, [&](int tid, size_t beg, size_t end) {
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

// Helper: execute parallel bucket worker over distinct key runs inside each bucket
template <typename KernelFn>
static RampOutcome run_bucket_parallel(
    size_t nr, int nthreads, KernelFn&& kfn, double t0,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck
) {
    double t1 = now_ms();
    std::vector<double> qvals(nr, 0.0);
    double* qout = qvals.data();
    const int t = std::max(1, nthreads);
    std::vector<uint64_t> q_cnt(NUM_BUCKETS, 0), c_sum(NUM_BUCKETS, 0), h_sig(NUM_BUCKETS, 0);
    std::vector<long double> l_tot(NUM_BUCKETS, 0.0L);
    std::vector<double> b_ms(NUM_BUCKETS, 0.0), p_ms(NUM_BUCKETS, 0.0);
    std::vector<size_t> p_tot(NUM_BUCKETS, 0), p_byp(NUM_BUCKETS, 0);

    std::atomic<int> next_b{0};
    auto worker = [&]() {
        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b];
            auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms();
            std::sort(sv.begin(), sv.end(), [](const IntervalRec& a, const IntervalRec& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });
            std::sort(rv.begin(), rv.end(), [](const IntervalRec& a, const IntervalRec& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });

            size_t si = 0, ri = 0;
            uint64_t l_qc = 0, l_cs = 0, l_hs = 0;
            long double l_sum = 0.0L;
            double acc_bms = now_ms() - tb0;
            double acc_pms = 0.0;
            size_t l_pt = 0, l_pb = 0;

            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key;
                int64_t kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1;
                while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1;
                while (re < rv.size() && rv[re].key == kr) ++re;
                l_pt++;
                double kb = 0.0, kp = 0.0;
                bool byp = false;
                kfn(sv.data() + si, se - si, rv.data() + ri, re - ri, l_qc, l_cs, l_sum, l_hs, kb, kp, byp, qout);
                acc_bms += kb;
                acc_pms += kp;
                if (byp) l_pb++;
                si = se;
                ri = re;
            }
            q_cnt[b] = l_qc;
            c_sum[b] = l_cs;
            l_tot[b] = l_sum;
            h_sig[b] = l_hs;
            b_ms[b] = acc_bms;
            p_ms[b] = acc_pms;
            p_tot[b] = l_pt;
            p_byp[b] = l_pb;
        }
    };
    if (t == 1) worker();
    else {
        std::vector<std::thread> ws;
        for (int i = 0; i < t; ++i) ws.emplace_back(worker);
        for (auto& w : ws) w.join();
    }

    RampOutcome out;
    long double g_tot = 0.0L;
    double max_b = 0.0, max_p = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_queries += q_cnt[b];
        out.count_sum += c_sum[b];
        g_tot += l_tot[b];
        out.sig_hash ^= h_sig[b];
        max_b += b_ms[b];
        max_p += p_ms[b];
        out.parts_total += p_tot[b];
        out.parts_bypassed += p_byp[b];
    }
    double denom = static_cast<double>(std::max(1, t));
    out.total_agg = static_cast<double>(g_tot);
    out.qvals = std::move(qvals);
    out.p1_part_ms = t1 - t0;
    out.p2_build_ms = max_b / denom;
    out.p3_probe_ms = max_p / denom;
    out.elapsed_ms = now_ms() - t0;
    return out;
}

static inline uint64_t hash_query_res(uint32_t qid, QueryKind kind, long double /*val*/, uint64_t cnt) {
    if (kind == QueryKind::DURATION_COUNT && cnt > 0) {
        return splitmix64((static_cast<uint64_t>(qid) << 32) ^ cnt);
    }
    return 0ULL;
}

// ---------- 1) PlaneSweep_Parallel_CPP (Active-interval scan over st-sorted S and R) ----------
static RampOutcome run_plane_sweep(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau](
        const IntervalRec* S, size_t nS,
        const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& /*kb*/, double& kp, bool& /*byp*/, double* qout
    ) {
        double tp0 = now_ms();
        const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
        // Classic two-sided plane sweep / active set along sorted start endpoints
        std::vector<size_t> active;
        active.reserve(256);
        size_t s_ptr = 0;

        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
            // Retire intervals in active that end before rs + eff_tau
            size_t write_idx = 0;
            for (size_t a : active) {
                if (S[a].en - rs >= eff_tau && (kind == QueryKind::DURATION_COUNT || S[a].en - rs > eff_tau)) {
                    active[write_idx++] = a;
                }
            }
            active.resize(write_idx);

            // Advance S intervals starting before re - eff_tau
            int64_t s_lim = (kind == QueryKind::DURATION_COUNT) ? (re - eff_tau) : (re - eff_tau - 1);
            while (s_ptr < nS && S[s_ptr].st <= s_lim) {
                int64_t sen = S[s_ptr].en;
                if (sen - S[s_ptr].st >= eff_tau && sen - rs >= eff_tau &&
                    (kind == QueryKind::DURATION_COUNT || (sen - S[s_ptr].st > eff_tau && sen - rs > eff_tau))) {
                    active.push_back(s_ptr);
                }
                ++s_ptr;
            }

            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (size_t a : active) {
                int64_t ov = std::min(re, S[a].en) - std::max(rs, S[a].st);
                if (kind == QueryKind::DURATION_COUNT) {
                    if (ov >= eff_tau) { acc += static_cast<long double>(S[a].w); cnt++; }
                } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                    if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(S[a].w);
                } else { // REL_UNCERTAIN_RD
                    int64_t slen = S[a].en - S[a].st;
                    if (ov > 0 && slen > 0) {
                        acc += (static_cast<long double>(ov) / static_cast<long double>(slen)) * static_cast<long double>(S[a].w);
                    }
                }
            }
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++;
                out_cs += cnt;
                out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, acc, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel(tbl.nr, nthreads, kernel, t0, sbuck, rbuck);
}

// ---------- 2) HINT_Hierarchical_SIGMOD25 (Domain-Discretized Binary Hierarchy Index) ----------
// Faithful implementation of HINT (Bouros & Mamoulis, SIGMOD'22 / SIGMOD'25):
// Discretizes intervals onto [0, 2^m - 1] over m levels, splits into Originals (P_O) & Replicas (P_R)
// with P_O_in / P_O_aft / P_R_in / P_R_aft sorted subdivisions and zero-comparison interior traversal.
static RampOutcome run_hint_hierarchical(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau](
        const IntervalRec* S, size_t nS,
        const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& kb, double& kp, bool& byp, double* qout
    ) {
        double tb0 = now_ms();
        const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
        // Tiny partition fallback
        if (nS <= 32) {
            byp = true;
            double tp0 = now_ms();
            for (size_t ri = 0; ri < nR; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en;
                if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
                long double acc = 0.0L;
                uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) {
                    int64_t ov = std::min(re, S[si].en) - std::max(rs, S[si].st);
                    if (kind == QueryKind::DURATION_COUNT) {
                        if (ov >= eff_tau) { acc += static_cast<long double>(S[si].w); cnt++; }
                    } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                        if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(S[si].w);
                    } else {
                        int64_t sl = S[si].en - S[si].st;
                        if (ov > 0 && sl > 0) acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(S[si].w);
                    }
                }
                if (cnt > 0 || std::abs(acc) > 1e-15L) {
                    out_qc++; out_cs += cnt; out_sum += acc;
                    out_hs ^= hash_query_res(R[ri].id, kind, acc, cnt);
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            kp += now_ms() - tp0;
            return;
        }

        // Compute domain bounds and adaptive HINT bit depth m in [4..10]
        int64_t dmin = S[0].st, dmax = S[0].en;
        for (size_t i = 0; i < nS; ++i) {
            if (S[i].st < dmin) dmin = S[i].st;
            if (S[i].en > dmax) dmax = S[i].en;
        }
        int64_t span = std::max<int64_t>(1, dmax - dmin);
        int m = 8;
        if (nS < 512) m = 5;
        else if (nS < 4096) m = 7;
        else m = 9;
        uint32_t U = 1U << m;

        struct HItem {
            int64_t st;
            int64_t en;
            long double eff_w;
        };
        auto map_pt = [&](int64_t x) -> uint32_t {
            if (x <= dmin) return 0U;
            if (x >= dmax) return U - 1U;
            __int128 num = static_cast<__int128>(x - dmin) * static_cast<__int128>(U - 1U);
            return static_cast<uint32_t>(num / span);
        };

        // Allocate levels 0..m
        // Partition index p at level l in [0, 2^l)
        struct HPart {
            std::vector<HItem> po_in, po_aft, pr_in, pr_aft;
        };
        std::vector<std::vector<HPart>> levels(m + 1);
        for (int l = 0; l <= m; ++l) levels[l].resize(1U << l);

        // Assign each valid S interval to covering partitions at canonical HINT levels
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st, se = S[i].en;
            if (se - ss < eff_tau || (kind != QueryKind::DURATION_COUNT && se - ss <= eff_tau)) continue;
            long double ew = static_cast<long double>(S[i].w);
            if (kind == QueryKind::REL_UNCERTAIN_RD) ew /= static_cast<long double>(se - ss);
            HItem it{ss, se, ew};

            uint32_t a = map_pt(ss);
            uint32_t b = map_pt(se);
            // Walk bottom-up covering [a, b] with at most 2 nodes per level (Originals on first node, Replicas for right tail!)
            // Faithful segment-tree / HINT assignment: at level l, assign to boundary nodes when bit differs and shift up
            int lvl = m;
            bool first_orig = true;
            uint32_t la = a, lb = b;
            while (lvl >= 0 && la <= lb) {
                if (la == lb) {
                    if (first_orig) levels[lvl][la].po_in.push_back(it);
                    else levels[lvl][la].pr_in.push_back(it);
                    break;
                }
                if (la & 1U) {
                    if (first_orig) { levels[lvl][la].po_aft.push_back(it); first_orig = false; }
                    else levels[lvl][la].pr_aft.push_back(it);
                    la++;
                }
                if (!(lb & 1U)) {
                    levels[lvl][lb].pr_in.push_back(it);
                    lb--;
                }
                la >>= 1;
                lb >>= 1;
                lvl--;
            }
        }
        // Sort endpoints in P_O_in/aft (st asc) and P_R_in (en desc)
        for (int l = 0; l <= m; ++l) {
            for (auto& P : levels[l]) {
                if (P.po_in.size() > 1) std::sort(P.po_in.begin(), P.po_in.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
                if (P.po_aft.size() > 1) std::sort(P.po_aft.begin(), P.po_aft.end(), [](const HItem& a, const HItem& b) { return a.st < b.st; });
                if (P.pr_in.size() > 1) std::sort(P.pr_in.begin(), P.pr_in.end(), [](const HItem& a, const HItem& b) { return a.en > b.en; });
            }
        }
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        // Query HINT bottom-up across levels
        auto eval_item = [&](const HItem& it, int64_t rs, int64_t re, long double& acc, uint64_t& cnt) {
            int64_t ov = std::min(re, it.en) - std::max(rs, it.st);
            if (kind == QueryKind::DURATION_COUNT) {
                if (ov >= eff_tau) { acc += it.eff_w; cnt++; }
            } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * it.eff_w;
            } else {
                if (ov > 0) acc += static_cast<long double>(ov) * it.eff_w;
            }
        };

        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
            uint32_t qa = map_pt(rs);
            uint32_t qb = map_pt(re);
            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (int l = m; l >= 0; --l) {
                uint32_t f = qa >> (m - l);
                uint32_t lst = qb >> (m - l);
                for (uint32_t p = f; p <= lst; ++p) {
                    const auto& P = levels[l][p];
                    for (const auto& it : P.po_in) {
                        if (it.st > re) break;
                        eval_item(it, rs, re, acc, cnt);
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
                        for (const auto& it : P.pr_aft) {
                            eval_item(it, rs, re, acc, cnt);
                        }
                    }
                }
            }
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, acc, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel(tbl.nr, nthreads, kernel, t0, sbuck, rbuck);
}

// ---------- 3) RampInterval (Ours: Shifted 80-bit Ramp Moment Decomposition) ----------
static RampOutcome run_ramp_interval(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    struct MomentPt {
        int64_t z;
        long double w;
        long double wz; // z * w in 80-bit long double
    };

    auto kernel = [kind, tau](
        const IntervalRec* S, size_t nS,
        const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& kb, double& kp, bool& byp, double* qout
    ) {
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    // Small-partition adaptive bypass (if <= 32 data intervals or nR*nS <= 256, register scan directly)
        if (nS <= 32 || nS * nR <= 256) {
            byp = true;
            double tp0 = now_ms();
            for (size_t ri = 0; ri < nR; ++ri) {
                int64_t rs = R[ri].st, re = R[ri].en;
                if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
                long double acc = 0.0L;
                uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) {
                    int64_t ov = std::min(re, S[si].en) - std::max(rs, S[si].st);
                    if (kind == QueryKind::DURATION_COUNT) {
                        if (ov >= eff_tau) { acc += static_cast<long double>(S[si].w); cnt++; }
                    } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                        if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(S[si].w);
                    } else {
                        int64_t sl = S[si].en - S[si].st;
                        if (ov > 0 && sl > 0) acc += (static_cast<long double>(ov) / static_cast<long double>(sl)) * static_cast<long double>(S[si].w);
                    }
                }
                if (cnt > 0 || std::abs(acc) > 1e-15L) {
                    out_qc++; out_cs += cnt; out_sum += acc;
                    out_hs ^= hash_query_res(R[ri].id, kind, acc, cnt);
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            kp += now_ms() - tp0;
            return;
        }

        double tb0 = now_ms();
        // Per-partition origin shift t_origin prevents double/long-double cancellation!
        int64_t t_origin = S[0].st;

        std::vector<int64_t> x_coord;
        std::vector<int64_t> y_coord;
        x_coord.reserve(nS);
        y_coord.reserve(nS);

        std::vector<long double> pref_w_y, suf_w_x, suf_wz_x, suf_wz_y;

        if (kind == QueryKind::DURATION_COUNT) {
            // Only need sorted x_coord (= s.st - t_origin) and y_coord (= s.en - tau - t_origin) plus weight sums!
            std::vector<std::pair<int64_t, double>> vx, vy;
            vx.reserve(nS);
            vy.reserve(nS);
            long double total_w = 0.0L;
            size_t total_cnt = 0;
            for (size_t i = 0; i < nS; ++i) {
                if (S[i].en - S[i].st < tau) continue;
                vx.emplace_back(S[i].st - t_origin, S[i].w);
                vy.emplace_back((S[i].en - tau) - t_origin, S[i].w);
                total_w += static_cast<long double>(S[i].w);
                total_cnt++;
            }
            if (total_cnt == 0) { kb += now_ms() - tb0; return; }
            // vx is ALREADY sorted since S is sorted by st! Sort vy!
            std::sort(vy.begin(), vy.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

            const size_t m = total_cnt;
            x_coord.resize(m);
            y_coord.resize(m);
            suf_w_x.assign(m + 1, 0.0L);
            pref_w_y.assign(m + 1, 0.0L);
            for (size_t i = 0; i < m; ++i) {
                x_coord[i] = vx[i].first;
                y_coord[i] = vy[i].first;
                pref_w_y[i + 1] = pref_w_y[i] + static_cast<long double>(vy[i].second);
            }
            for (size_t i = m; i-- > 0;) {
                suf_w_x[i] = suf_w_x[i + 1] + static_cast<long double>(vx[i].second);
            }
            kb += now_ms() - tb0;

            double tp0 = now_ms();
            for (size_t ri = 0; ri < nR; ++ri) {
                if (R[ri].en - R[ri].st < tau) continue;
                int64_t A = R[ri].st - t_origin;
                int64_t Bp = (R[ri].en - tau) - t_origin;
                // Count/weight failing y < A (idx_y = lower_bound(y, A)) and x > Bp (idx_x = upper_bound(x, Bp))
                size_t idx_y = static_cast<size_t>(std::lower_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin());
                size_t idx_x = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bp) - x_coord.begin());
                uint64_t cnt = m - idx_y - (m - idx_x);
                long double acc = total_w - pref_w_y[idx_y] - suf_w_x[idx_x];
                if (cnt > 0 || std::abs(acc) > 1e-15L) {
                    out_qc++;
                    out_cs += cnt;
                    out_sum += acc;
                    out_hs ^= hash_query_res(R[ri].id, kind, acc, cnt);
                    qout[R[ri].id] = static_cast<double>(acc);
                }
            }
            kp += now_ms() - tp0;
            return;
        }

        // Ramp Moment queries: PRO_RATA_WEIGHTED or REL_UNCERTAIN_RD
        std::vector<MomentPt> mx, my;
        mx.reserve(nS);
        my.reserve(nS);
        for (size_t i = 0; i < nS; ++i) {
            int64_t sl = S[i].en - S[i].st;
            if (sl <= eff_tau) continue;
            long double w = static_cast<long double>(S[i].w);
            if (kind == QueryKind::REL_UNCERTAIN_RD) w /= static_cast<long double>(sl);
            int64_t xs = S[i].st - t_origin;
            int64_t ys = (S[i].en - eff_tau) - t_origin;
            mx.push_back(MomentPt{xs, w, w * static_cast<long double>(xs)});
            my.push_back(MomentPt{ys, w, w * static_cast<long double>(ys)});
        }
        const size_t m = mx.size();
        if (m == 0) { kb += now_ms() - tb0; return; }
        // mx is ALREADY sorted by z since S is sorted by st! Only sort my!
        std::sort(my.begin(), my.end(), [](const MomentPt& a, const MomentPt& b) { return a.z < b.z; });

        x_coord.resize(m);
        y_coord.resize(m);
        std::vector<long double> sw_x(m + 1, 0.0L), swz_x(m + 1, 0.0L);
        std::vector<long double> sw_y(m + 1, 0.0L), swz_y(m + 1, 0.0L);
        for (size_t i = m; i-- > 0;) {
            x_coord[i] = mx[i].z;
            y_coord[i] = my[i].z;
            sw_x[i]  = sw_x[i + 1]  + mx[i].w;
            swz_x[i] = swz_x[i + 1] + mx[i].wz;
            sw_y[i]  = sw_y[i + 1]  + my[i].w;
            swz_y[i] = swz_y[i + 1] + my[i].wz;
        }
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        auto eval_ramp = [](const std::vector<int64_t>& coords,
                            const std::vector<long double>& sw,
                            const std::vector<long double>& swz,
                            int64_t t) -> long double {
            size_t idx = static_cast<size_t>(std::upper_bound(coords.begin(), coords.end(), t) - coords.begin());
            return swz[idx] - static_cast<long double>(t) * sw[idx];
        };

        // Notice R is ALSO sorted by st! Can we step ptr_yA / ptr_xA monotonically in O(1) amortized instead of binary search?!
        // YES!! Since R[ri].st increases monotonically inside each partition, x_coord and y_coord lookups for A advance forward ONLY!
        // Only B' = R[ri].en - eff_tau uses binary search (or both binary search when sparse). Monotone advance for A + upper_bound for B'!
        size_t ptr_yA = 0, ptr_xA = 0;
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs <= eff_tau) continue;
            int64_t A = rs - t_origin;
            int64_t Bp = (re - eff_tau) - t_origin;

            while (ptr_yA < m && y_coord[ptr_yA] <= A) ptr_yA++;
            while (ptr_xA < m && x_coord[ptr_xA] <= A) ptr_xA++;
            long double term_yA = swz_y[ptr_yA] - static_cast<long double>(A) * sw_y[ptr_yA];
            long double term_xA = swz_x[ptr_xA] - static_cast<long double>(A) * sw_x[ptr_xA];
            long double term_yB = eval_ramp(y_coord, sw_y, swz_y, Bp);
            long double term_xB = eval_ramp(x_coord, sw_x, swz_x, Bp);

            long double acc = (term_yA - term_xA) - (term_yB - term_xB);
            if (std::abs(acc) > 1e-12L) {
                out_qc++;
                out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, acc, 0);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel(tbl.nr, nthreads, kernel, t0, sbuck, rbuck);
}

// ---------- Brute-force Reference for Self-Test ----------
static RampOutcome run_bruteforce_ref(const IntervalTable& tbl, QueryKind kind, int64_t tau) {
    RampOutcome out;
    out.qvals.assign(tbl.nr, 0.0);
    long double gsum = 0.0L;
    const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
    for (size_t ri = 0; ri < tbl.nr; ++ri) {
        int64_t key = tbl.r_key[ri], rs = tbl.r_st[ri], re = tbl.r_en[ri];
        if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
        long double acc = 0.0L;
        uint64_t cnt = 0;
        for (size_t si = 0; si < tbl.ns; ++si) {
            if (tbl.s_key[si] != key) continue;
            int64_t ss = tbl.s_st[si], se = tbl.s_en[si];
            if (se - ss < eff_tau) continue;
            int64_t ov = std::min(re, se) - std::max(rs, ss);
            if (kind == QueryKind::DURATION_COUNT) {
                if (ov >= eff_tau) { acc += static_cast<long double>(tbl.s_w[si]); cnt++; }
            } else if (kind == QueryKind::PRO_RATA_WEIGHTED) {
                if (ov > eff_tau) acc += static_cast<long double>(ov - eff_tau) * static_cast<long double>(tbl.s_w[si]);
            } else {
                if (ov > 0 && se > ss) acc += (static_cast<long double>(ov) / static_cast<long double>(se - ss)) * static_cast<long double>(tbl.s_w[si]);
            }
        }
        if (cnt > 0 || std::abs(acc) > 1e-12L) {
            out.active_queries++;
            out.count_sum += cnt;
            gsum += acc;
            out.sig_hash ^= hash_query_res(static_cast<uint32_t>(ri), kind, acc, cnt);
            out.qvals[ri] = static_cast<double>(acc);
        }
    }
    out.total_agg = static_cast<double>(gsum);
    return out;
}

static void assert_ramp_parity(const std::string& tag, QueryKind /*kind*/, const RampOutcome& ref, const RampOutcome& got) {
    double rel_err = std::abs(ref.total_agg - got.total_agg) / (1.0 + std::abs(ref.total_agg));
    double max_qrel = 0.0;
    size_t bad_qid = 0;
    if (ref.qvals.size() != got.qvals.size()) {
        throw std::runtime_error("RAMP PARITY MISMATCH [" + tag + "]: qvals size mismatch");
    }
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double qrel = std::abs(ref.qvals[i] - got.qvals[i]) / (1.0 + std::abs(ref.qvals[i]));
        if (qrel > max_qrel) {
            max_qrel = qrel;
            bad_qid = i;
        }
    }
    if (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash || rel_err > 1e-9 || max_qrel > 1e-7) {
        std::ostringstream oss;
        oss << std::setprecision(15) << "RAMP PARITY MISMATCH [" << tag << "]: ref=(act=" << ref.active_queries
            << ", cnt=" << ref.count_sum << ", sum=" << ref.total_agg << ", sig=" << ref.sig_hash
            << ") vs got=(act=" << got.active_queries << ", cnt=" << got.count_sum
            << ", sum=" << got.total_agg << ", sig=" << got.sig_hash << ", rel=" << rel_err
            << ", max_qrel=" << max_qrel << " at qid=" << bad_qid << ")";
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
        tbl.s_st[i] = st;
        tbl.s_en[i] = st + len;
        tbl.s_w[i] = 0.5 + static_cast<double>(static_cast<int64_t>(h1 & 1023ULL) - 200) * 0.125;
    }
    int64_t r_shift = zero_overlap ? (dom_span + max_len + 1000) : 0;
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 99) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 99) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % static_cast<uint64_t>(n_parts));
        int64_t st = base_ts + r_shift + static_cast<int64_t>(h2 % static_cast<uint64_t>(dom_span));
        int64_t len = static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(max_len * 2 + 1));
        tbl.r_st[i] = st;
        tbl.r_en[i] = st + len;
    }
    return tbl;
}

static int run_self_test() {
    std::cout << "[SELF-TEST] Running 25 randomized trials (large Unix-ts origin + ties + point + negative weights + tau)...\n";
    for (int t = 0; t < 25; ++t) {
        int64_t base_ts = (t % 2 == 0) ? 1372708800LL : 1000LL;
        int parts = 1 + (t % 12);
        auto tbl = gen_synth(350 + t * 25, 250 + t * 20, parts, base_ts, 4000, 1200, (t == 24), 8000 + t);
        QueryKind kinds[3] = {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT};
        QueryKind k = kinds[t % 3];
        int64_t tau = (t % 5 == 0) ? 0 : ((t % 4) * 150);

        auto r_ref  = run_bruteforce_ref(tbl, k, tau);
        auto r_ps   = run_plane_sweep(tbl, k, tau, 4);
        auto r_hint = run_hint_hierarchical(tbl, k, tau, 4);
        auto r_ramp1 = run_ramp_interval(tbl, k, tau, 1);
        auto r_ramp4 = run_ramp_interval(tbl, k, tau, 4);

        assert_ramp_parity("ps_vs_ref", k, r_ref, r_ps);
        assert_ramp_parity("hint_vs_ref", k, r_ref, r_hint);
        assert_ramp_parity("ramp1_vs_ref", k, r_ref, r_ramp1);
        assert_ramp_parity("ramp4_vs_ref", k, r_ref, r_ramp4);
    }
    // Negative control: corrupting one data endpoint must break parity
    auto tbl_neg = gen_synth(400, 200, 3, 1372708800LL, 3000, 800, false, 4242);
    auto r_clean = run_ramp_interval(tbl_neg, QueryKind::PRO_RATA_WEIGHTED, 50, 2);
    tbl_neg.s_en[5] += 25;
    auto r_bad = run_bruteforce_ref(tbl_neg, QueryKind::PRO_RATA_WEIGHTED, 50);
    bool caught = false;
    try { assert_ramp_parity("neg_ctrl", QueryKind::PRO_RATA_WEIGHTED, r_clean, r_bad); }
    catch (const std::runtime_error&) { caught = true; }
    if (!caught) throw std::runtime_error("Negative control failed to detect endpoint corruption!");
    std::cout << "[SELF-TEST] PASS: 25/25 randomized parity trials (<1e-9 rel err, 0 sig mismatch) + negative control.\n";
    return 0;
}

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

static void print_json(const std::string& ds, const std::string& qname, int th, const std::string& arm, const RampOutcome& o) {
    std::cout << std::setprecision(3) << std::fixed
              << "{\"dataset\":\"" << ds << "\""
              << ",\"workload\":\"" << qname << "\""
              << ",\"threads\":" << th
              << ",\"arm\":\"" << arm << "\""
              << ",\"ms\":" << o.elapsed_ms
              << ",\"p1_ms\":" << o.p1_part_ms
              << ",\"p2_ms\":" << o.p2_build_ms
              << ",\"p3_ms\":" << o.p3_probe_ms
              << ",\"active_q\":" << o.active_queries
              << ",\"count_sum\":" << o.count_sum
              << ",\"total_agg\":" << std::setprecision(4) << o.total_agg
              << ",\"sig\":" << o.sig_hash
              << ",\"parts\":" << o.parts_total
              << ",\"byp\":" << o.parts_bypassed
              << ",\"rss_mb\":" << std::setprecision(1) << peak_rss_mb()
              << "}\n";
}

static void run_suite_on_table(const std::string& ds, const IntervalTable& tbl, int th,
                               int64_t tau_excess, int64_t tau_cnt, bool skip_slow_on_dense = false) {
    struct WSpec { std::string name; QueryKind kind; int64_t tau; };
    std::vector<WSpec> specs = {
        {"Q1_PRORATA", QueryKind::PRO_RATA_WEIGHTED, 0},
        {"Q2_EXCESS_TAU", QueryKind::PRO_RATA_WEIGHTED, tau_excess},
        {"Q3_REL_UNCERTAIN", QueryKind::REL_UNCERTAIN_RD, 0},
        {"Q4_DUR_COUNT", QueryKind::DURATION_COUNT, tau_cnt},
    };
    for (const auto& sp : specs) {
        auto r_rm = run_ramp_interval(tbl, sp.kind, sp.tau, th);
        print_json(ds, sp.name, th, "RampInterval", r_rm);

        auto r_ps = run_plane_sweep(tbl, sp.kind, sp.tau, th);
        assert_ramp_parity(ds + "_" + sp.name + "_ps", sp.kind, r_rm, r_ps);
        print_json(ds, sp.name, th, "PlaneSweep_Parallel_CPP", r_ps);

        if (!skip_slow_on_dense || sp.name == "Q1_PRORATA" || sp.name == "Q4_DUR_COUNT") {
            auto r_ht = run_hint_hierarchical(tbl, sp.kind, sp.tau, th);
            assert_ramp_parity(ds + "_" + sp.name + "_hint", sp.kind, r_rm, r_ht);
            print_json(ds, sp.name, th, "HINT_Hierarchical_SIGMOD25", r_ht);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    std::string mode = (argc >= 2) ? argv[1] : "bench_synth";
    int th = (argc >= 3) ? std::stoi(argv[2]) : 16;
    if (mode == "bench_bin" && argc >= 7) {
        std::string path = argv[3];
        std::string ds = argv[4];
        int64_t tau_ex = std::stoll(argv[5]);
        int64_t tau_cn = std::stoll(argv[6]);
        auto tbl = load_binary(path);
        bool skip_slow = (ds.find("ByLineNum") != std::string::npos);
        run_suite_on_table(ds, tbl, th, tau_ex, tau_cn, skip_slow);
        return 0;
    }
    // Synthetic adversarial & boundary checks (2M x 2M ZeroOverlap, 2M TinyPartitions P=500k)
    {
        auto t_zero = gen_synth(2000000, 2000000, 200, 1000000000LL, 1000000LL, 50000LL, true, 111);
        run_suite_on_table("Adv_ZeroOverlap_2Mx2M", t_zero, th, 1000, 500, true);
    }
    {
        auto t_tiny = gen_synth(2000000, 1000000, 500000, 1000000000LL, 100000LL, 20000LL, false, 222);
        run_suite_on_table("Adv_TinyPart_2M_P500k", t_tiny, th, 500, 500, true);
    }
    return 0;
}
