// ramp_l2_bench.cpp — L2 Benchmark for Piecewise-Linear Ramp Moment Decomposition (e002 / e003)
// Compiles: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_l2_bench.cpp -o ramp_l2_bench
//
// Features:
//   - Symmetric Fair Harness: 1 untimed warmup pass + 3 cyclically rotated repetitions reporting median
//     (eliminating cold glibc mmap / NUMA demand-paging bias across arms!).
//   - 5 Parallel C++17 Arms (all partition + sort + index + probe times measured symmetrically):
//     1) PlaneSweep_Parallel_CPP     (Start-sorted active-list sweep with thread-local reusable scratch)
//     2) HINT_Hierarchical_SIGMOD25  (Bouros & Mamoulis hierarchical P_O_in/aft + P_R_in/aft)
//     3) HINT_PreAgg_SIGMOD25        (Enhanced HINT with interior P_O_in pre-aggregates & min/max node bounds)
//     4) IntervalTree_Centered_CPP   (Flat centered interval tree with sorted split lists)
//     5) RampInterval                (Unified frozen kernel: zero per-partition heap malloc,
//                                     active-domain support clipping [min_A, max_Bp], compact 16B YPt +
//                                     origin-shifted 80-bit suffix moments, direct small-partition fallback)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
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
};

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

static inline uint64_t hash_query_res(uint32_t qid, QueryKind kind, uint64_t cnt) {
    if (kind == QueryKind::DURATION_COUNT && cnt > 0) {
        return splitmix64((static_cast<uint64_t>(qid) << 32) ^ cnt);
    }
    return 0ULL;
}

template <typename ScratchT, typename KernelFn>
static RampOutcome run_bucket_parallel(
    size_t nr, int nthreads, KernelFn&& kfn, double t0,
    std::vector<std::vector<IntervalRec>>& sbuck,
    std::vector<std::vector<IntervalRec>>& rbuck,
    double timeout_ms
) {
    double t1 = now_ms();
    std::vector<double> qvals(nr, 0.0);
    double* qout = qvals.data();
    const int t = std::max(1, nthreads);
    std::vector<uint64_t> q_cnt(NUM_BUCKETS, 0), c_sum(NUM_BUCKETS, 0), h_sig(NUM_BUCKETS, 0);
    std::vector<long double> l_tot(NUM_BUCKETS, 0.0L);
    std::vector<double> b_ms(NUM_BUCKETS, 0.0), p_ms(NUM_BUCKETS, 0.0);
    std::vector<size_t> p_tot(NUM_BUCKETS, 0), p_byp(NUM_BUCKETS, 0), p_bytes(NUM_BUCKETS, 0);
    std::atomic<bool> timed_out{false};
    std::atomic<int> next_b{0};

    auto worker = [&]() {
        ScratchT scratch;
        while (true) {
            if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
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
            size_t l_pt = 0, l_pb = 0, l_idx_b = 0;

            while (si < sv.size() && ri < rv.size()) {
                if (now_ms() - t0 > timeout_ms) { timed_out.store(true); break; }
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
            q_cnt[b] = l_qc;
            c_sum[b] = l_cs;
            l_tot[b] = l_sum;
            h_sig[b] = l_hs;
            b_ms[b] = acc_bms;
            p_ms[b] = acc_pms;
            p_tot[b] = l_pt;
            p_byp[b] = l_pb;
            p_bytes[b] = l_idx_b;
        }
    };
    if (t == 1) worker();
    else {
        std::vector<std::thread> ws;
        for (int i = 0; i < t; ++i) ws.emplace_back(worker);
        for (auto& w : ws) w.join();
    }

    RampOutcome out;
    out.timed_out = timed_out.load();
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
        out.index_bytes += p_bytes[b];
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

// ---------- 1) PlaneSweep_Parallel_CPP (Thread-local reusable active list) ----------
struct PSScratch { std::vector<size_t> active; };

static RampOutcome run_plane_sweep(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads, double timeout_ms = 30000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau](
        PSScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& /*kb*/, double& kp, bool& /*byp*/, size_t& kbytes, double* qout,
        double t0_ref, double to_ms, std::atomic<bool>& to_flag
    ) {
        double tp0 = now_ms();
        const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
        kbytes += nS * sizeof(IntervalRec);
        sc.active.clear();
        size_t s_ptr = 0;

        for (size_t ri = 0; ri < nR; ++ri) {
            if ((ri & 4095) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
            size_t write_idx = 0;
            for (size_t a : sc.active) {
                if (S[a].en - rs >= eff_tau && (kind == QueryKind::DURATION_COUNT || S[a].en - rs > eff_tau)) {
                    sc.active[write_idx++] = a;
                }
            }
            sc.active.resize(write_idx);

            int64_t s_lim = (kind == QueryKind::DURATION_COUNT) ? (re - eff_tau) : (re - eff_tau - 1);
            while (s_ptr < nS && S[s_ptr].st <= s_lim) {
                int64_t sen = S[s_ptr].en;
                if (sen - S[s_ptr].st >= eff_tau && sen - rs >= eff_tau &&
                    (kind == QueryKind::DURATION_COUNT || (sen - S[s_ptr].st > eff_tau && sen - rs > eff_tau))) {
                    sc.active.push_back(s_ptr);
                }
                ++s_ptr;
            }

            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (size_t a : sc.active) {
                eval_pair_scalar(kind, eff_tau, rs, re, S[a].st, S[a].en, S[a].w, acc, cnt);
            }
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++;
                out_cs += cnt;
                out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel<PSScratch>(tbl.nr, nthreads, kernel, t0, sbuck, rbuck, timeout_ms);
}

// ---------- 2 & 3) HINT_Hierarchical_SIGMOD25 & HINT_PreAgg_SIGMOD25 ----------
struct HINTScratch {
    struct HItem { int64_t st; int64_t en; long double ew; };
    struct HPart {
        std::vector<HItem> po_in, po_aft, pr_in, pr_aft;
        uint64_t po_in_cnt = 0;
        long double po_in_agg = 0.0L;
        int64_t po_in_min_st = std::numeric_limits<int64_t>::max();
        int64_t po_in_max_en = std::numeric_limits<int64_t>::min();
    };
    std::vector<std::vector<HPart>> levels;
};

static RampOutcome run_hint_impl(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads,
                                 bool use_preagg, double timeout_ms = 30000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau, use_preagg](
        HINTScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
        double t0_ref, double to_ms, std::atomic<bool>& to_flag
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
                long double acc = 0.0L;
                uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) {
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

        int64_t dmin = S[0].st, dmax = S[0].en;
        for (size_t i = 0; i < nS; ++i) {
            if (S[i].st < dmin) dmin = S[i].st;
            if (S[i].en > dmax) dmax = S[i].en;
        }
        int64_t span = std::max<int64_t>(1, dmax - dmin);
        int m = (nS < 512) ? 5 : ((nS < 4096) ? 7 : 9);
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
            HINTScratch::HItem it{ss, se, ew};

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
                la >>= 1;
                lb >>= 1;
                lvl--;
            }
        }

        for (int l = 0; l <= m; ++l) {
            for (auto& P : sc.levels[l]) {
                if (P.po_in.size() > 1) std::sort(P.po_in.begin(), P.po_in.end(), [](const auto& a, const auto& b) { return a.st < b.st; });
                if (P.po_aft.size() > 1) std::sort(P.po_aft.begin(), P.po_aft.end(), [](const auto& a, const auto& b) { return a.st < b.st; });
                if (P.pr_in.size() > 1) std::sort(P.pr_in.begin(), P.pr_in.end(), [](const auto& a, const auto& b) { return a.en > b.en; });
                if (use_preagg && !P.po_in.empty()) {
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
                    P.po_in_agg = agg;
                    P.po_in_min_st = mn;
                    P.po_in_max_en = mx;
                }
            }
        }
        kbytes += total_items * sizeof(HINTScratch::HItem) + sc.levels.size() * 64;
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        auto eval_item = [&](const HINTScratch::HItem& it, int64_t rs, int64_t re, long double& acc, uint64_t& cnt) {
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
            long double acc = 0.0L;
            uint64_t cnt = 0;
            for (int l = m; l >= 0; --l) {
                uint32_t f = qa >> (m - l);
                uint32_t lst = qb >> (m - l);
                for (uint32_t p = f; p <= lst; ++p) {
                    const auto& P = sc.levels[l][p];
                    if (use_preagg && rs <= P.po_in_min_st && P.po_in_max_en <= re) {
                        // Exact continuous containment check: avoids discrete HINT right-tail spillover!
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
                        for (const auto& it : P.pr_aft) {
                            eval_item(it, rs, re, acc, cnt);
                        }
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
    };
    return run_bucket_parallel<HINTScratch>(tbl.nr, nthreads, kernel, t0, sbuck, rbuck, timeout_ms);
}

// ---------- 4) IntervalTree_Centered_CPP (Flat Centered Interval Tree) ----------
struct ITScratch {
    struct Item { int64_t st; int64_t en; double ew; };
    struct Node {
        int64_t x_mid = 0;
        int left = -1;
        int right = -1;
        uint32_t st_beg = 0, st_len = 0;
        uint32_t en_beg = 0, en_len = 0;
    };
    std::vector<Item> src, tmp, by_st, by_en;
    std::vector<int64_t> centers;
    std::vector<Node> nodes;
    std::vector<int> qstack;
};

static RampOutcome run_interval_tree(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads, double timeout_ms = 30000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau](
        ITScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
        double t0_ref, double to_ms, std::atomic<bool>& to_flag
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
                long double acc = 0.0L;
                uint64_t cnt = 0;
                for (size_t si = 0; si < nS; ++si) {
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

        sc.src.clear();
        for (size_t i = 0; i < nS; ++i) {
            int64_t sl = S[i].en - S[i].st;
            if (sl < eff_tau || (kind != QueryKind::DURATION_COUNT && sl <= eff_tau)) continue;
            sc.src.push_back(ITScratch::Item{S[i].st, S[i].en, S[i].w});
        }
        if (sc.src.empty()) { kb += now_ms() - tb0; return; }
        sc.by_st.clear(); sc.by_en.clear(); sc.nodes.clear();
        sc.nodes.reserve(std::min<size_t>(sc.src.size() * 2 + 1, 65536));

        auto build_node = [&](auto& self, size_t beg, size_t end) -> int {
            if (beg >= end) return -1;
            int my_id = static_cast<int>(sc.nodes.size());
            sc.nodes.emplace_back();
            sc.centers.clear();
            sc.centers.reserve(end - beg);
            for (size_t i = beg; i < end; ++i) {
                sc.centers.push_back(sc.src[i].st + ((sc.src[i].en - sc.src[i].st) >> 1));
            }
            size_t mid_k = sc.centers.size() / 2;
            std::nth_element(sc.centers.begin(), sc.centers.begin() + mid_k, sc.centers.end());
            int64_t xm = sc.centers[mid_k];
            sc.nodes[my_id].x_mid = xm;

            // Partition sc.src[beg..end) into [left | mid | right]
            size_t l_cnt = 0, m_cnt = 0;
            for (size_t i = beg; i < end; ++i) {
                if (sc.src[i].en < xm) l_cnt++;
                else if (sc.src[i].st <= xm) m_cnt++;
            }
            sc.tmp.resize(end - beg);
            size_t li = 0, mi = l_cnt, ri_p = l_cnt + m_cnt;
            for (size_t i = beg; i < end; ++i) {
                if (sc.src[i].en < xm) sc.tmp[li++] = sc.src[i];
                else if (sc.src[i].st <= xm) sc.tmp[mi++] = sc.src[i];
                else sc.tmp[ri_p++] = sc.src[i];
            }
            std::copy(sc.tmp.begin(), sc.tmp.end(), sc.src.begin() + beg);

            uint32_t st_b = static_cast<uint32_t>(sc.by_st.size());
            uint32_t en_b = static_cast<uint32_t>(sc.by_en.size());
            sc.by_st.insert(sc.by_st.end(), sc.src.begin() + beg + l_cnt, sc.src.begin() + beg + l_cnt + m_cnt);
            sc.by_en.insert(sc.by_en.end(), sc.src.begin() + beg + l_cnt, sc.src.begin() + beg + l_cnt + m_cnt);
            std::sort(sc.by_st.begin() + st_b, sc.by_st.end(), [](const auto& a, const auto& b) { return a.st < b.st; });
            std::sort(sc.by_en.begin() + en_b, sc.by_en.end(), [](const auto& a, const auto& b) { return a.en > b.en; });

            sc.nodes[my_id].st_beg = st_b; sc.nodes[my_id].st_len = static_cast<uint32_t>(m_cnt);
            sc.nodes[my_id].en_beg = en_b; sc.nodes[my_id].en_len = static_cast<uint32_t>(m_cnt);
            int lc = self(self, beg, beg + l_cnt);
            int rc = self(self, beg + l_cnt + m_cnt, end);
            sc.nodes[my_id].left = lc;
            sc.nodes[my_id].right = rc;
            return my_id;
        };
        int root = build_node(build_node, 0, sc.src.size());
        kbytes += sc.by_st.size() * 2 * sizeof(ITScratch::Item) + sc.nodes.size() * sizeof(ITScratch::Node);
        kb += now_ms() - tb0;

        double tp0 = now_ms();
        for (size_t ri = 0; ri < nR; ++ri) {
            if ((ri & 4095) == 0 && now_ms() - t0_ref > to_ms) { to_flag.store(true); break; }
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs < eff_tau || (kind != QueryKind::DURATION_COUNT && re - rs <= eff_tau)) continue;
            long double acc = 0.0L;
            uint64_t cnt = 0;
            sc.qstack.clear();
            if (root >= 0) sc.qstack.push_back(root);
            while (!sc.qstack.empty()) {
                int nid = sc.qstack.back();
                sc.qstack.pop_back();
                const auto& nd = sc.nodes[nid];
                if (re < nd.x_mid) {
                    const ITScratch::Item* ptr = sc.by_st.data() + nd.st_beg;
                    for (uint32_t j = 0; j < nd.st_len; ++j) {
                        if (ptr[j].st > re) break;
                        eval_pair_scalar(kind, eff_tau, rs, re, ptr[j].st, ptr[j].en, ptr[j].ew, acc, cnt);
                    }
                    if (nd.left >= 0) sc.qstack.push_back(nd.left);
                } else if (rs > nd.x_mid) {
                    const ITScratch::Item* ptr = sc.by_en.data() + nd.en_beg;
                    for (uint32_t j = 0; j < nd.en_len; ++j) {
                        if (ptr[j].en < rs) break;
                        eval_pair_scalar(kind, eff_tau, rs, re, ptr[j].st, ptr[j].en, ptr[j].ew, acc, cnt);
                    }
                    if (nd.right >= 0) sc.qstack.push_back(nd.right);
                } else {
                    const ITScratch::Item* ptr = sc.by_st.data() + nd.st_beg;
                    for (uint32_t j = 0; j < nd.st_len; ++j) {
                        eval_pair_scalar(kind, eff_tau, rs, re, ptr[j].st, ptr[j].en, ptr[j].ew, acc, cnt);
                    }
                    if (nd.left >= 0) sc.qstack.push_back(nd.left);
                    if (nd.right >= 0) sc.qstack.push_back(nd.right);
                }
            }
            if (cnt > 0 || std::abs(acc) > 1e-15L) {
                out_qc++; out_cs += cnt; out_sum += acc;
                out_hs ^= hash_query_res(R[ri].id, kind, cnt);
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel<ITScratch>(tbl.nr, nthreads, kernel, t0, sbuck, rbuck, timeout_ms);
}

// ---------- 5) RampInterval (Unified Frozen Kernel: Zero-Alloc Scratch + Support Clipping + Compact 16B YPt) ----------
struct RampScratch {
    struct YPt {
        int64_t z;
        double ew; // 16 bytes total (3x smaller than e001's 48B MomentPt!)
    };
    std::vector<IntervalRec> s_act;
    std::vector<YPt> y_pts;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<long double> sw_x, swz_x, sw_y, swz_y;
};

static RampOutcome run_ramp_interval(const IntervalTable& tbl, QueryKind kind, int64_t tau, int nthreads, double timeout_ms = 30000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);

    auto kernel = [kind, tau](
        RampScratch& sc, const IntervalRec* S, size_t nS, const IntervalRec* R, size_t nR,
        uint64_t& out_qc, uint64_t& out_cs, long double& out_sum, uint64_t& out_hs,
        double& kb, double& kp, bool& byp, size_t& kbytes, double* qout,
        double /*t0_ref*/, double /*to_ms*/, std::atomic<bool>& /*to_flag*/
    ) {
        const int64_t eff_tau = (kind == QueryKind::REL_UNCERTAIN_RD) ? 0 : tau;
        const bool strict_gt = (kind != QueryKind::DURATION_COUNT);

        // 1) Scan R to get valid query support envelope [min_A, max_Bp]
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
        if (valid_R == 0) { byp = true; return; }
        // Early zero-support exit before ANY S scan or sort (since S is sorted by st!)
        if (strict_gt ? (S[0].st >= max_Bp) : (S[0].st > max_Bp)) { byp = true; return; }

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

        // 2) Active-support clipping along st-sorted S (Lemma 2: intervals outside [min_A, max_Bp] contribute identically 0!)
        for (size_t i = 0; i < nS; ++i) {
            int64_t ss = S[i].st;
            if (strict_gt ? (ss >= max_Bp) : (ss > max_Bp)) break; // S is st-sorted -> break immediately!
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
            sc.y_pts.push_back(RampScratch::YPt{y_abs - t_origin, ew});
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

        // 3) Sort compact 16B YPt (s_act is ALREADY sorted by st!) & accumulate 80-bit suffix moments
        std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const auto& a, const auto& b) { return a.z < b.z; });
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
        auto eval_ramp = [](const std::vector<int64_t>& coords,
                            const std::vector<long double>& sw,
                            const std::vector<long double>& swz,
                            int64_t t) -> long double {
            size_t idx = static_cast<size_t>(std::upper_bound(coords.begin(), coords.end(), t) - coords.begin());
            return swz[idx] - static_cast<long double>(t) * sw[idx];
        };

        size_t ptr_yA = 0, ptr_xA = 0;
        for (size_t ri = 0; ri < nR; ++ri) {
            int64_t rs = R[ri].st, re = R[ri].en;
            if (re - rs <= eff_tau) continue;
            int64_t A = rs - t_origin;
            int64_t Bp = (re - eff_tau) - t_origin;
            while (ptr_yA < m && sc.y_coord[ptr_yA] <= A) ptr_yA++;
            while (ptr_xA < m && sc.x_coord[ptr_xA] <= A) ptr_xA++;
            long double term_yA = sc.swz_y[ptr_yA] - static_cast<long double>(A) * sc.sw_y[ptr_yA];
            long double term_xA = sc.swz_x[ptr_xA] - static_cast<long double>(A) * sc.sw_x[ptr_xA];
            long double term_yB = eval_ramp(sc.y_coord, sc.sw_y, sc.swz_y, Bp);
            long double term_xB = eval_ramp(sc.x_coord, sc.sw_x, sc.swz_x, Bp);
            long double acc = (term_yA - term_xA) - (term_yB - term_xB);
            if (std::abs(acc) > 1e-12L) {
                out_qc++; out_sum += acc;
                qout[R[ri].id] = static_cast<double>(acc);
            }
        }
        kp += now_ms() - tp0;
    };
    return run_bucket_parallel<RampScratch>(tbl.nr, nthreads, kernel, t0, sbuck, rbuck, timeout_ms);
}

// ---------- Brute-force Reference & Exact Parity Assertion ----------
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
            eval_pair_scalar(kind, eff_tau, rs, re, ss, se, tbl.s_w[si], acc, cnt);
        }
        if (cnt > 0 || std::abs(acc) > 1e-12L) {
            out.active_queries++;
            out.count_sum += cnt;
            gsum += acc;
            out.sig_hash ^= hash_query_res(static_cast<uint32_t>(ri), kind, cnt);
            out.qvals[ri] = static_cast<double>(acc);
        }
    }
    out.total_agg = static_cast<double>(gsum);
    return out;
}

static void assert_ramp_parity(const std::string& tag, const RampOutcome& ref, const RampOutcome& got) {
    if (ref.timed_out || got.timed_out) return;
    double rel_err = std::abs(ref.total_agg - got.total_agg) / (1.0 + std::abs(ref.total_agg));
    double max_qrel = 0.0;
    size_t bad_qid = 0;
    if (ref.qvals.size() != got.qvals.size()) {
        throw std::runtime_error("RAMP PARITY MISMATCH [" + tag + "]: qvals size mismatch");
    }
    for (size_t i = 0; i < ref.qvals.size(); ++i) {
        double qrel = std::abs(ref.qvals[i] - got.qvals[i]) / (1.0 + std::abs(ref.qvals[i]));
        if (qrel > max_qrel) { max_qrel = qrel; bad_qid = i; }
    }
    if (ref.count_sum != got.count_sum || ref.sig_hash != got.sig_hash || rel_err > 1e-9 || max_qrel > 1e-7) {
        std::ostringstream oss;
        oss << std::setprecision(15) << "RAMP PARITY MISMATCH [" << tag << "]: ref=(cnt=" << ref.count_sum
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
    std::cout << "[SELF-TEST] Running 50 randomized trials across 5 C++ arms (incl. HINT_PreAgg & IntervalTree)...\n";
    for (int t = 0; t < 50; ++t) {
        int64_t base_ts = (t % 2 == 0) ? 1372708800LL : 1000LL;
        int parts = 1 + (t % 12);
        auto tbl = gen_synth(350 + t * 20, 250 + t * 15, parts, base_ts, 4000, 1200, (t >= 48), 8000 + t);
        QueryKind kinds[3] = {QueryKind::PRO_RATA_WEIGHTED, QueryKind::REL_UNCERTAIN_RD, QueryKind::DURATION_COUNT};
        QueryKind k = kinds[t % 3];
        int64_t tau = (t % 5 == 0) ? 0 : ((t % 4) * 150);

        auto r_ref   = run_bruteforce_ref(tbl, k, tau);
        auto r_ps    = run_plane_sweep(tbl, k, tau, 4);
        auto r_hint  = run_hint_impl(tbl, k, tau, 4, false);
        auto r_hpa   = run_hint_impl(tbl, k, tau, 4, true);
        auto r_it    = run_interval_tree(tbl, k, tau, 4);
        auto r_ramp1 = run_ramp_interval(tbl, k, tau, 1);
        auto r_ramp4 = run_ramp_interval(tbl, k, tau, 4);

        assert_ramp_parity("ps", r_ref, r_ps);
        assert_ramp_parity("hint", r_ref, r_hint);
        assert_ramp_parity("hint_preagg", r_ref, r_hpa);
        assert_ramp_parity("itree", r_ref, r_it);
        assert_ramp_parity("ramp1", r_ref, r_ramp1);
        assert_ramp_parity("ramp4", r_ref, r_ramp4);
    }
    // Negative control
    auto tneg = gen_synth(300, 150, 3, 1372708800LL, 3000, 800, false, 4242);
    auto r_clean = run_ramp_interval(tneg, QueryKind::PRO_RATA_WEIGHTED, 50, 2);
    tneg.s_en[5] += 25;
    auto r_bad = run_bruteforce_ref(tneg, QueryKind::PRO_RATA_WEIGHTED, 50);
    bool caught = false;
    try { assert_ramp_parity("neg_ctrl", r_clean, r_bad); }
    catch (const std::runtime_error&) { caught = true; }
    if (!caught) throw std::runtime_error("Negative control failed!");
    std::cout << "[SELF-TEST] PASS: 50/50 trials x 6 variants (0 parity errors, max_qrel<=1e-7) + neg ctrl.\n";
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

static void print_json(const std::string& ds, const std::string& qname, int th, const std::string& arm,
                       const RampOutcome& rep, double med_ms, double med_p1, double med_p2, double med_p3) {
    std::cout << std::setprecision(3) << std::fixed
              << "{\"dataset\":\"" << ds << "\""
              << ",\"workload\":\"" << qname << "\""
              << ",\"threads\":" << th
              << ",\"arm\":\"" << arm << "\""
              << ",\"timeout\":" << (rep.timed_out ? 1 : 0)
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

// Symmetric fair runner: 1 untimed warmup across all arms + 3 cyclically rotated repetitions (median!)
static void run_fair_suite(const std::string& ds, const IntervalTable& tbl, int th,
                           int64_t tau_excess, int64_t tau_cnt, bool include_hint_all = true) {
    struct WSpec { std::string name; QueryKind kind; int64_t tau; };
    std::vector<WSpec> specs = {
        {"Q1_PRORATA", QueryKind::PRO_RATA_WEIGHTED, 0},
        {"Q2_EXCESS_TAU", QueryKind::PRO_RATA_WEIGHTED, tau_excess},
        {"Q3_REL_UNCERTAIN", QueryKind::REL_UNCERTAIN_RD, 0},
        {"Q4_DUR_COUNT", QueryKind::DURATION_COUNT, tau_cnt},
    };
    const double TO_MS = 25000.0;

    enum ArmId { ARM_RAMP = 0, ARM_PS = 1, ARM_HINT = 2, ARM_HPA = 3, ARM_IT = 4 };
    auto run_one = [&](ArmId a, QueryKind k, int64_t tau) -> RampOutcome {
        if (a == ARM_RAMP) return run_ramp_interval(tbl, k, tau, th, TO_MS);
        if (a == ARM_PS)   return run_plane_sweep(tbl, k, tau, th, TO_MS);
        if (a == ARM_HINT) return run_hint_impl(tbl, k, tau, th, false, TO_MS);
        if (a == ARM_HPA)  return run_hint_impl(tbl, k, tau, th, true, TO_MS);
        return run_interval_tree(tbl, k, tau, th, TO_MS);
    };
    auto arm_name = [&](ArmId a) -> std::string {
        if (a == ARM_RAMP) return "RampInterval";
        if (a == ARM_PS)   return "PlaneSweep_Parallel_CPP";
        if (a == ARM_HINT) return "HINT_Hierarchical_SIGMOD25";
        if (a == ARM_HPA)  return "HINT_PreAgg_SIGMOD25";
        return "IntervalTree_Centered_CPP";
    };

    for (const auto& sp : specs) {
        std::vector<ArmId> arms = {ARM_RAMP, ARM_PS, ARM_HPA, ARM_IT};
        if (include_hint_all || sp.name == "Q1_PRORATA" || sp.name == "Q4_DUR_COUNT") {
            arms.push_back(ARM_HINT);
        }
        // 1 untimed warmup pass for OS page / allocator parity across all arms
        std::vector<RampOutcome> refs(arms.size());
        for (size_t i = 0; i < arms.size(); ++i) {
            refs[i] = run_one(arms[i], sp.kind, sp.tau);
            if (i > 0) assert_ramp_parity(ds + "_" + sp.name + "_" + arm_name(arms[i]), refs[0], refs[i]);
        }

        const size_t K = arms.size();
        std::vector<std::vector<double>> ms(K), p1(K), p2(K), p3(K);
        // 3 timed repetitions with cyclic arm rotation (skip redundant re-runs if arm already hit 25s timeout cap)
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t off = 0; off < K; ++off) {
                size_t ai = (off + static_cast<size_t>(rep)) % K;
                if (refs[ai].timed_out) {
                    ms[ai].push_back(refs[ai].elapsed_ms);
                    p1[ai].push_back(refs[ai].p1_part_ms);
                    p2[ai].push_back(refs[ai].p2_build_ms);
                    p3[ai].push_back(refs[ai].p3_probe_ms);
                    continue;
                }
                auto o = run_one(arms[ai], sp.kind, sp.tau);
                if (!o.timed_out && !refs[0].timed_out) {
                    assert_ramp_parity(ds + "_" + sp.name + "_" + arm_name(arms[ai]) + "_r" + std::to_string(rep), refs[0], o);
                }
                ms[ai].push_back(o.elapsed_ms);
                p1[ai].push_back(o.p1_part_ms);
                p2[ai].push_back(o.p2_build_ms);
                p3[ai].push_back(o.p3_probe_ms);
                if (o.timed_out) refs[ai] = std::move(o);
            }
        }
        for (size_t ai = 0; ai < K; ++ai) {
            print_json(ds, sp.name, th, arm_name(arms[ai]), refs[ai],
                       median3(ms[ai]), median3(p1[ai]), median3(p2[ai]), median3(p3[ai]));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") return run_self_test();
    std::string mode = (argc >= 2) ? argv[1] : "bench_synth";
    int th = (argc >= 3) ? std::stoi(argv[2]) : 16;

    if (mode == "bench_bin" && argc >= 7) {
        std::string path = argv[3];
        std::string ds = argv[4];
        int64_t tau_ex = std::stoll(argv[5]);
        int64_t tau_cn = std::stoll(argv[6]);
        bool hint_all = (argc >= 8) ? (std::stoi(argv[7]) != 0) : true;
        auto tbl = load_binary(path);
        run_fair_suite(ds, tbl, th, tau_ex, tau_cn, hint_all);
        return 0;
    }
    if (mode == "bench_synth_scale") {
        // Thread & scale suite helper: <mode> <th> <nS> <nR> <parts> <span > <max_len> <ds>
        size_t nS = std::stoull(argv[3]);
        size_t nR = std::stoull(argv[4]);
        int64_t parts = std::stoll(argv[5]);
        int64_t span = std::stoll(argv[6]);
        int64_t mlen = std::stoll(argv[7]);
        std::string ds = argv[8];
        auto tbl = gen_synth(nS, nR, parts, 1700000000LL, span, mlen, false, 98765);
        run_fair_suite(ds, tbl, th, mlen / 4, mlen / 4, true);
        return 0;
    }
    // Adversarial boundaries
    {
        auto t_zero = gen_synth(2000000, 2000000, 200, 1700000000LL, 1000000LL, 50000LL, true, 111);
        run_fair_suite("Adv_ZeroOverlap_2Mx2M", t_zero, th, 1000, 500, true);
    }
    {
        auto t_tiny = gen_synth(2000000, 1000000, 500000, 1700000000LL, 100000LL, 20000LL, false, 222);
        run_fair_suite("Adv_TinyPart_2M_P500k", t_tiny, th, 500, 500, true);
    }
    return 0;
}
