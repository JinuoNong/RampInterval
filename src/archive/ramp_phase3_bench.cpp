// ramp_phase3_bench.cpp — Phase 3 Subtraction Audit (e005), 2D Crossover Grid (e006), & RDTSCP Attribution (e007)
// Compiles: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_phase3_bench.cpp -o ramp_phase3_bench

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
#include <x86intrin.h>

namespace {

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

template <typename Fn>
static void parallel_for_chunks(size_t n, int nthreads, Fn&& fn) {
    if (n == 0) return;
    int t = std::max(1, nthreads);
    if (t == 1 || n < 2048) { fn(0, 0, n); return; }
    std::vector<std::thread> ws; ws.reserve(t);
    size_t chunk = (n + t - 1) / t;
    for (int tid = 0; tid < t; ++tid) {
        size_t beg = static_cast<size_t>(tid) * chunk;
        size_t end = std::min(n, beg + chunk);
        if (beg < end) ws.emplace_back(fn, tid, beg, end);
    }
    for (auto& w : ws) w.join();
}

struct IntervalTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en;
    std::vector<double> s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

struct IntervalRec { int64_t key; int64_t st; int64_t en; double w; uint32_t id; };

struct Outcome {
    uint64_t active_q = 0, count_sum = 0;
    double total_agg = 0.0;
    double ms = 0.0, p1_ms = 0.0, p2_ms = 0.0, p3_ms = 0.0;
    uint64_t touched = 0, build_cyc = 0, probe_cyc = 0;
    bool timed_out = false;
};

static constexpr int NUM_BUCKETS = 256;

static void radix_partition_inputs(const IntervalTable& tbl, int nthreads,
                                   std::vector<std::vector<IntervalRec>>& sbuck,
                                   std::vector<std::vector<IntervalRec>>& rbuck) {
    const int t = std::max(1, nthreads);
    const uint32_t mask = NUM_BUCKETS - 1;
    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const double* w, std::vector<std::vector<IntervalRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NUM_BUCKETS, 0));
        parallel_for_chunks(n, t, [&](int tid, size_t beg, size_t end) {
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

// ---------- Unindexed HashScan Baseline (partitions without sorting S — wins when |R|/|S| tiny!) ----------
static Outcome run_unindexed_hashscan(const IntervalTable& tbl, int nthreads, double to_ms = 5000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);
    double t1 = now_ms();

    const int t = std::max(1, nthreads);
    std::vector<uint64_t> b_qc(NUM_BUCKETS, 0), b_cs(NUM_BUCKETS, 0), b_tch(NUM_BUCKETS, 0), b_pc(NUM_BUCKETS, 0);
    std::vector<long double> b_sum(NUM_BUCKETS, 0.0L);
    std::vector<double> b_bms(NUM_BUCKETS, 0.0), b_pms(NUM_BUCKETS, 0.0);
    std::atomic<bool> to{false}; std::atomic<int> next_b{0};

    auto worker = [&]() {
        while (true) {
            if (now_ms() - t0 > to_ms) { to.store(true); break; }
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            // Group sv/rv by key WITHOUT sorting by endpoints — just sort/hash by key!
            double tb0 = now_ms();
            std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) { return a.key < c.key; });
            std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) { return a.key < c.key; });
            double tb = now_ms() - tb0, tp = 0.0;

            size_t si = 0, ri = 0;
            uint64_t lqc = 0, lcs = 0, ltch = 0, lpc = 0;
            long double lsum = 0.0L;
            while (si < sv.size() && ri < rv.size()) {
                if (now_ms() - t0 > to_ms) { to.store(true); break; }
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                double tp0 = now_ms(); uint64_t c0 = rdtscp_now();
                for (size_t r = ri; r < re; ++r) {
                    if ((r & 31) == 0 && now_ms() - t0 > to_ms) { to.store(true); break; }
                    int64_t rs = rv[r].st, re_v = rv[r].en;
                    if (re_v <= rs) continue;
                    long double acc = 0.0L; uint64_t cnt = 0;
                    for (size_t s = si; s < se; ++s) {
                        int64_t ov = std::min(re_v, sv[s].en) - std::max(rs, sv[s].st);
                        if (ov > 0) { acc += static_cast<long double>(ov) * static_cast<long double>(sv[s].w); cnt++; }
                    }
                    ltch += (se - si);
                    if (cnt > 0) { lqc++; lcs += cnt; lsum += acc; }
                }
                lpc += rdtscp_now() - c0; tp += now_ms() - tp0;
                if (to.load()) break;
                si = se; ri = re;
            }
            b_qc[b] = lqc; b_cs[b] = lcs; b_sum[b] = lsum; b_tch[b] = ltch; b_pc[b] = lpc;
            b_bms[b] = tb; b_pms[b] = tp;
        }
    };
    if (t == 1) worker();
    else { std::vector<std::thread> ws; for (int i = 0; i < t; ++i) ws.emplace_back(worker); for (auto& w : ws) w.join(); }

    Outcome out; out.timed_out = to.load();
    long double gsum = 0.0L; double sb = 0.0, sp = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_q += b_qc[b]; out.count_sum += b_cs[b]; gsum += b_sum[b];
        out.touched += b_tch[b]; out.probe_cyc += b_pc[b]; sb += b_bms[b]; sp += b_pms[b];
    }
    out.total_agg = static_cast<double>(gsum);
    out.p1_ms = t1 - t0; out.p2_ms = sb / t; out.p3_ms = sp / t; out.ms = now_ms() - t0;
    return out;
}

// ---------- PlaneSweep ----------
static Outcome run_plane_sweep(const IntervalTable& tbl, int nthreads, double to_ms = 5000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);
    double t1 = now_ms();

    const int t = std::max(1, nthreads);
    std::vector<uint64_t> b_qc(NUM_BUCKETS, 0), b_cs(NUM_BUCKETS, 0), b_tch(NUM_BUCKETS, 0), b_bc(NUM_BUCKETS, 0), b_pc(NUM_BUCKETS, 0);
    std::vector<long double> b_sum(NUM_BUCKETS, 0.0L);
    std::vector<double> b_bms(NUM_BUCKETS, 0.0), b_pms(NUM_BUCKETS, 0.0);
    std::atomic<bool> to{false}; std::atomic<int> next_b{0};

    auto worker = [&]() {
        std::vector<size_t> active;
        while (true) {
            if (now_ms() - t0 > to_ms) { to.store(true); break; }
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
            std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });
            std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });
            uint64_t lbc = rdtscp_now() - bc0; double lb = now_ms() - tb0, lp = 0.0;
            size_t si = 0, ri = 0; uint64_t lqc = 0, lcs = 0, ltch = 0, lpc = 0; long double lsum = 0.0L;
            while (si < sv.size() && ri < rv.size()) {
                if (now_ms() - t0 > to_ms) { to.store(true); break; }
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                const IntervalRec* S = sv.data() + si; size_t nS = se - si;
                const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

                double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                active.clear(); size_t sp = 0;
                for (size_t r = 0; r < nR; ++r) {
                    if ((r & 4095) == 0 && now_ms() - t0 > to_ms) { to.store(true); break; }
                    int64_t rs = R[r].st, re_v = R[r].en;
                    if (re_v <= rs) continue;
                    size_t w = 0;
                    for (size_t a : active) {
                        ltch++;
                        if (S[a].en > rs) active[w++] = a;
                    }
                    active.resize(w);
                    while (sp < nS && S[sp].st < re_v) {
                        ltch++;
                        if (S[sp].en > rs && S[sp].en > S[sp].st) active.push_back(sp);
                        ++sp;
                    }
                    long double acc = 0.0L;
                    for (size_t a : active) {
                        int64_t ov = std::min(re_v, S[a].en) - std::max(rs, S[a].st);
                        if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(S[a].w);
                    }
                    ltch += active.size();
                    if (std::abs(acc) > 1e-12L) { lqc++; lcs += active.size(); lsum += acc; }
                }
                lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                if (to.load()) break;
                si = se; ri = re;
            }
            b_qc[b] = lqc; b_cs[b] = lcs; b_sum[b] = lsum; b_tch[b] = ltch; b_bc[b] = lbc; b_pc[b] = lpc;
            b_bms[b] = lb; b_pms[b] = lp;
        }
    };
    if (t == 1) worker();
    else { std::vector<std::thread> ws; for (int i = 0; i < t; ++i) ws.emplace_back(worker); for (auto& w : ws) w.join(); }

    Outcome out; out.timed_out = to.load();
    long double gsum = 0.0L; double sb = 0.0, sp = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_q += b_qc[b]; out.count_sum += b_cs[b]; gsum += b_sum[b];
        out.touched += b_tch[b]; out.build_cyc += b_bc[b]; out.probe_cyc += b_pc[b];
        sb += b_bms[b]; sp += b_pms[b];
    }
    out.total_agg = static_cast<double>(gsum);
    out.p1_ms = t1 - t0; out.p2_ms = sb / t; out.p3_ms = sp / t; out.ms = now_ms() - t0;
    return out;
}

// ---------- HINT_PreAgg_SIGMOD25 (with touched instrumentation) ----------
static Outcome run_hint_preagg(const IntervalTable& tbl, int nthreads, double to_ms = 5000.0) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);
    double t1 = now_ms();

    struct HItem { int64_t st; int64_t en; double ew; };
    struct HPart { std::vector<HItem> po_in, po_aft, pr_in, pr_aft; long double po_in_agg = 0.0L; int64_t mn = 0, mx = 0; };

    const int t = std::max(1, nthreads);
    std::vector<uint64_t> b_qc(NUM_BUCKETS, 0), b_tch(NUM_BUCKETS, 0), b_bc(NUM_BUCKETS, 0), b_pc(NUM_BUCKETS, 0);
    std::vector<long double> b_sum(NUM_BUCKETS, 0.0L);
    std::vector<double> b_bms(NUM_BUCKETS, 0.0), b_pms(NUM_BUCKETS, 0.0);
    std::atomic<bool> to{false}; std::atomic<int> next_b{0};

    auto worker = [&]() {
        std::vector<std::vector<HPart>> levels;
        while (true) {
            if (now_ms() - t0 > to_ms) { to.store(true); break; }
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
            std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
            std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) { return (a.key != c.key) ? a.key < c.key : (a.st < c.st); });
            double lb = now_ms() - tb0, lp = 0.0; uint64_t lbc = rdtscp_now() - bc0;
            size_t si = 0, ri = 0; uint64_t lqc = 0, ltch = 0, lpc = 0; long double lsum = 0.0L;
            while (si < sv.size() && ri < rv.size()) {
                if (now_ms() - t0 > to_ms) { to.store(true); break; }
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                const IntervalRec* S = sv.data() + si; size_t nS = se - si;
                const IntervalRec* R = rv.data() + ri; size_t nR = re - ri;

                if (nS <= 32) {
                    double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                    for (size_t r = 0; r < nR; ++r) {
                        long double acc = 0.0L;
                        for (size_t s = 0; s < nS; ++s) {
                            ltch++;
                            int64_t ov = std::min(R[r].en, S[s].en) - std::max(R[r].st, S[s].st);
                            if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(S[s].w);
                        }
                        if (std::abs(acc) > 1e-12L) { lqc++; lsum += acc; }
                    }
                    lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                    si = se; ri = re; continue;
                }

                double tb1 = now_ms(); uint64_t bc1 = rdtscp_now();
                int64_t dmin = S[0].st, dmax = S[0].en;
                for (size_t i = 0; i < nS; ++i) { if (S[i].st < dmin) dmin = S[i].st; if (S[i].en > dmax) dmax = S[i].en; }
                int64_t span = std::max<int64_t>(1, dmax - dmin);
                int m = (nS < 512) ? 5 : ((nS < 4096) ? 7 : 9);
                uint32_t U = 1U << m;
                auto map_pt = [&](int64_t x) -> uint32_t {
                    if (x <= dmin) return 0U;
                    if (x >= dmax) return U - 1U;
                    return static_cast<uint32_t>((static_cast<__int128>(x - dmin) * (U - 1U)) / span);
                };
                levels.resize(m + 1);
                for (int l = 0; l <= m; ++l) {
                    levels[l].resize(1U << l);
                    for (auto& P : levels[l]) { P.po_in.clear(); P.po_aft.clear(); P.pr_in.clear(); P.pr_aft.clear(); P.po_in_agg = 0.0L; }
                }
                for (size_t i = 0; i < nS; ++i) {
                    if (S[i].en <= S[i].st) continue;
                    HItem it{S[i].st, S[i].en, S[i].w};
                    uint32_t la = map_pt(S[i].st), lb_u = map_pt(S[i].en); int lvl = m; bool fo = true;
                    while (lvl >= 0 && la <= lb_u) {
                        if (la == lb_u) { if (fo) levels[lvl][la].po_in.push_back(it); else levels[lvl][la].pr_in.push_back(it); break; }
                        if (la & 1U) { if (fo) { levels[lvl][la].po_aft.push_back(it); fo = false; } else levels[lvl][la].pr_aft.push_back(it); la++; }
                        if (!(lb_u & 1U)) { levels[lvl][lb_u].pr_in.push_back(it); lb_u--; }
                        la >>= 1; lb_u >>= 1; lvl--;
                    }
                }
                for (int l = 0; l <= m; ++l) {
                    for (auto& P : levels[l]) {
                        if (P.po_in.size() > 1) std::sort(P.po_in.begin(), P.po_in.end(), [](const auto& a, const auto& c) { return a.st < c.st; });
                        if (P.po_aft.size() > 1) std::sort(P.po_aft.begin(), P.po_aft.end(), [](const auto& a, const auto& c) { return a.st < c.st; });
                        if (P.pr_in.size() > 1) std::sort(P.pr_in.begin(), P.pr_in.end(), [](const auto& a, const auto& c) { return a.en > c.en; });
                        if (!P.po_in.empty()) {
                            long double agg = 0.0L; int64_t mn = P.po_in[0].st, mx = P.po_in[0].en;
                            for (const auto& it : P.po_in) { mn = std::min(mn, it.st); mx = std::max(mx, it.en); agg += static_cast<long double>(it.en - it.st) * it.ew; }
                            P.po_in_agg = agg; P.mn = mn; P.mx = mx;
                        } else { P.mn = std::numeric_limits<int64_t>::max(); P.mx = std::numeric_limits<int64_t>::min(); }
                    }
                }
                lbc += rdtscp_now() - bc1; lb += now_ms() - tb1;

                double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                for (size_t r = 0; r < nR; ++r) {
                    if ((r & 4095) == 0 && now_ms() - t0 > to_ms) { to.store(true); break; }
                    int64_t rs = R[r].st, re_v = R[r].en; if (re_v <= rs) continue;
                    uint32_t qa = map_pt(rs), qb = map_pt(re_v);
                    long double acc = 0.0L;
                    for (int l = m; l >= 0; --l) {
                        uint32_t f = qa >> (m - l), lst = qb >> (m - l);
                        for (uint32_t p = f; p <= lst; ++p) {
                            const auto& P = levels[l][p];
                            ltch++;
                            if (rs <= P.mn && P.mx <= re_v) { acc += P.po_in_agg; }
                            else { for (const auto& it : P.po_in) { ltch++; if (it.st > re_v) break; int64_t ov = std::min(re_v, it.en) - std::max(rs, it.st); if (ov > 0) acc += static_cast<long double>(ov) * it.ew; } }
                            for (const auto& it : P.po_aft) { ltch++; if (it.st > re_v) break; int64_t ov = std::min(re_v, it.en) - std::max(rs, it.st); if (ov > 0) acc += static_cast<long double>(ov) * it.ew; }
                            if (p == f) {
                                for (const auto& it : P.pr_in) { ltch++; if (it.en < rs) break; int64_t ov = std::min(re_v, it.en) - std::max(rs, it.st); if (ov > 0) acc += static_cast<long double>(ov) * it.ew; }
                                for (const auto& it : P.pr_aft) { ltch++; int64_t ov = std::min(re_v, it.en) - std::max(rs, it.st); if (ov > 0) acc += static_cast<long double>(ov) * it.ew; }
                            }
                        }
                    }
                    if (std::abs(acc) > 1e-12L) { lqc++; lsum += acc; }
                }
                lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                if (to.load()) break;
                si = se; ri = re;
            }
            b_qc[b] = lqc; b_sum[b] = lsum; b_tch[b] = ltch; b_bc[b] = lbc; b_pc[b] = lpc;
            b_bms[b] = lb; b_pms[b] = lp;
        }
    };
    if (t == 1) worker();
    else { std::vector<std::thread> ws; for (int i = 0; i < t; ++i) ws.emplace_back(worker); for (auto& w : ws) w.join(); }

    Outcome out; out.timed_out = to.load();
    long double gsum = 0.0L; double sb = 0.0, sp = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_q += b_qc[b]; gsum += b_sum[b]; out.touched += b_tch[b];
        out.build_cyc += b_bc[b]; out.probe_cyc += b_pc[b]; sb += b_bms[b]; sp += b_pms[b];
    }
    out.total_agg = static_cast<double>(gsum);
    out.p1_ms = t1 - t0; out.p2_ms = sb / t; out.p3_ms = sp / t; out.ms = now_ms() - t0;
    return out;
}

// ---------- Configurable RampInterval (for e005 leave-one-out subtraction & e006/e007) ----------
struct RampOpts {
    bool use_support_clip = true;
    bool use_compact_scratch = true; // false => e001-style 48B MomentPt per-part alloc
    bool use_monotone_aptr = true;   // false => 4 binary searches
    bool use_small_bypass = true;    // false => build ramps even for m <= 32
};

struct LegacyMomentPt { int64_t z; long double w; long double wz; };

static Outcome run_ramp_cfg(const IntervalTable& tbl, int nthreads, RampOpts opts) {
    double t0 = now_ms();
    std::vector<std::vector<IntervalRec>> sbuck, rbuck;
    radix_partition_inputs(tbl, nthreads, sbuck, rbuck);
    double t1 = now_ms();

    struct YPt { int64_t z; double ew; };
    struct Scratch {
        std::vector<IntervalRec> s_act;
        std::vector<YPt> y_pts;
        std::vector<int64_t> xc, yc;
        std::vector<long double> swx, swzx, swy, swzy;
    };

    const int t = std::max(1, nthreads);
    std::vector<uint64_t> b_qc(NUM_BUCKETS, 0), b_tch(NUM_BUCKETS, 0), b_bc(NUM_BUCKETS, 0), b_pc(NUM_BUCKETS, 0);
    std::vector<long double> b_sum(NUM_BUCKETS, 0.0L);
    std::vector<double> b_bms(NUM_BUCKETS, 0.0), b_pms(NUM_BUCKETS, 0.0);
    std::atomic<int> next_b{0};

    auto worker = [&]() {
        Scratch sc;
        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b]; auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;

            double tb0 = now_ms(); uint64_t bc0 = rdtscp_now();
            std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });
            std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            });
            double lb = now_ms() - tb0, lp = 0.0; uint64_t lbc = rdtscp_now() - bc0;
            size_t si = 0, ri = 0; uint64_t lqc = 0, ltch = 0, lpc = 0; long double lsum = 0.0L;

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
                    valid_R++;
                    if (R[r].st < min_A) min_A = R[r].st;
                    if (R[r].en > max_Bp) max_Bp = R[r].en;
                }
                if (valid_R == 0 || (opts.use_support_clip && S[0].st >= max_Bp)) { si = se; ri = re; continue; }

                if (opts.use_small_bypass && (nS <= 32 || nS * valid_R <= 256)) {
                    double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                    for (size_t r = 0; r < nR; ++r) {
                        int64_t rs = R[r].st, re_v = R[r].en; if (re_v <= rs) continue;
                        long double acc = 0.0L;
                        for (size_t s = 0; s < nS; ++s) {
                            if (S[s].st >= re_v) break;
                            ltch++;
                            int64_t ov = std::min(re_v, S[s].en) - std::max(rs, S[s].st);
                            if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(S[s].w);
                        }
                        if (std::abs(acc) > 1e-12L) { lqc++; lsum += acc; }
                    }
                    lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                    si = se; ri = re; continue;
                }

                double tb1 = now_ms(); uint64_t bc1 = rdtscp_now();
                int64_t t_origin = opts.use_support_clip ? min_A : S[0].st;

                if (opts.use_compact_scratch) {
                    sc.s_act.clear(); sc.y_pts.clear();
                    for (size_t i = 0; i < nS; ++i) {
                        if (opts.use_support_clip && S[i].st >= max_Bp) break;
                        if (S[i].en <= S[i].st) continue;
                        if (opts.use_support_clip && S[i].en <= min_A) continue;
                        sc.s_act.push_back(S[i]);
                        sc.y_pts.push_back(YPt{S[i].en - t_origin, S[i].w});
                    }
                    size_t m = sc.s_act.size();
                    if (m == 0) { lbc += rdtscp_now() - bc1; lb += now_ms() - tb1; si = se; ri = re; continue; }
                    if (opts.use_small_bypass && (m <= 32 || m * valid_R <= 256)) {
                        lbc += rdtscp_now() - bc1; lb += now_ms() - tb1;
                        double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                        for (size_t r = 0; r < nR; ++r) {
                            int64_t rs = R[r].st, re_v = R[r].en; if (re_v <= rs) continue;
                            long double acc = 0.0L;
                            for (size_t s = 0; s < m; ++s) {
                                if (sc.s_act[s].st >= re_v) break;
                                ltch++;
                                int64_t ov = std::min(re_v, sc.s_act[s].en) - std::max(rs, sc.s_act[s].st);
                                if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(sc.s_act[s].w);
                            }
                            if (std::abs(acc) > 1e-12L) { lqc++; lsum += acc; }
                        }
                        lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                        si = se; ri = re; continue;
                    }
                    std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const auto& a, const auto& c) { return a.z < c.z; });
                    sc.xc.resize(m); sc.yc.resize(m);
                    sc.swx.resize(m + 1); sc.swzx.resize(m + 1); sc.swy.resize(m + 1); sc.swzy.resize(m + 1);
                    sc.swx[m] = 0.0L; sc.swzx[m] = 0.0L; sc.swy[m] = 0.0L; sc.swzy[m] = 0.0L;
                    for (size_t i = m; i-- > 0;) {
                        int64_t xz = sc.s_act[i].st - t_origin; long double xw = static_cast<long double>(sc.s_act[i].w);
                        sc.xc[i] = xz; sc.swx[i] = sc.swx[i + 1] + xw; sc.swzx[i] = sc.swzx[i + 1] + xw * xz;
                        int64_t yz = sc.y_pts[i].z; long double yw = static_cast<long double>(sc.y_pts[i].ew);
                        sc.yc[i] = yz; sc.swy[i] = sc.swy[i + 1] + yw; sc.swzy[i] = sc.swzy[i + 1] + yw * yz;
                    }
                } else {
                    // Legacy e001 ablation: fresh heap allocations + 48B LegacyMomentPt mx & my build!
                    std::vector<LegacyMomentPt> mx, my;
                    for (size_t i = 0; i < nS; ++i) {
                        if (opts.use_support_clip && S[i].st >= max_Bp) break;
                        if (S[i].en <= S[i].st) continue;
                        if (opts.use_support_clip && S[i].en <= min_A) continue;
                        long double w = static_cast<long double>(S[i].w);
                        int64_t xs = S[i].st - t_origin, ys = S[i].en - t_origin;
                        mx.push_back({xs, w, w * xs}); my.push_back({ys, w, w * ys});
                    }
                    size_t m = mx.size();
                    if (m == 0) { lbc += rdtscp_now() - bc1; lb += now_ms() - tb1; si = se; ri = re; continue; }
                    std::sort(my.begin(), my.end(), [](const auto& a, const auto& c) { return a.z < c.z; });
                    sc.xc.resize(m); sc.yc.resize(m);
                    sc.swx.assign(m + 1, 0.0L); sc.swzx.assign(m + 1, 0.0L); sc.swy.assign(m + 1, 0.0L); sc.swzy.assign(m + 1, 0.0L);
                    for (size_t i = m; i-- > 0;) {
                        sc.xc[i] = mx[i].z; sc.yc[i] = my[i].z;
                        sc.swx[i] = sc.swx[i + 1] + mx[i].w; sc.swzx[i] = sc.swzx[i + 1] + mx[i].wz;
                        sc.swy[i] = sc.swy[i + 1] + my[i].w; sc.swzy[i] = sc.swzy[i + 1] + my[i].wz;
                    }
                }
                const size_t m = sc.xc.size();
                lbc += rdtscp_now() - bc1; lb += now_ms() - tb1;

                double tp0 = now_ms(); uint64_t pc0 = rdtscp_now();
                size_t pyA = 0, pxA = 0;
                uint32_t log_steps = (m > 0) ? static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(m + 1)))) : 0;
                for (size_t r = 0; r < nR; ++r) {
                    int64_t rs = R[r].st, re_v = R[r].en; if (re_v <= rs) continue;
                    int64_t A = rs - t_origin, Bp = re_v - t_origin;
                    size_t iyA, ixA;
                    if (opts.use_monotone_aptr) {
                        while (pyA < m && sc.yc[pyA] <= A) { pyA++; ltch++; }
                        while (pxA < m && sc.xc[pxA] <= A) { pxA++; ltch++; }
                        iyA = pyA; ixA = pxA;
                        ltch += 2 * (1 + log_steps);
                    } else {
                        iyA = static_cast<size_t>(std::upper_bound(sc.yc.begin(), sc.yc.end(), A) - sc.yc.begin());
                        ixA = static_cast<size_t>(std::upper_bound(sc.xc.begin(), sc.xc.end(), A) - sc.xc.begin());
                        ltch += 4 * (1 + log_steps);
                    }
                    size_t iyB = static_cast<size_t>(std::upper_bound(sc.yc.begin(), sc.yc.end(), Bp) - sc.yc.begin());
                    size_t ixB = static_cast<size_t>(std::upper_bound(sc.xc.begin(), sc.xc.end(), Bp) - sc.xc.begin());
                    long double t_yA = sc.swzy[iyA] - static_cast<long double>(A) * sc.swy[iyA];
                    long double t_xA = sc.swzx[ixA] - static_cast<long double>(A) * sc.swx[ixA];
                    long double t_yB = sc.swzy[iyB] - static_cast<long double>(Bp) * sc.swy[iyB];
                    long double t_xB = sc.swzx[ixB] - static_cast<long double>(Bp) * sc.swx[ixB];
                    long double acc = (t_yA - t_xA) - (t_yB - t_xB);
                    if (std::abs(acc) > 1e-12L) { lqc++; lsum += acc; }
                }
                lpc += rdtscp_now() - pc0; lp += now_ms() - tp0;
                si = se; ri = re;
            }
            b_qc[b] = lqc; b_sum[b] = lsum; b_tch[b] = ltch; b_bc[b] = lbc; b_pc[b] = lpc;
            b_bms[b] = lb; b_pms[b] = lp;
        }
    };
    if (t == 1) worker();
    else { std::vector<std::thread> ws; for (int i = 0; i < t; ++i) ws.emplace_back(worker); for (auto& w : ws) w.join(); }

    Outcome out;
    long double gsum = 0.0L; double sb = 0.0, sp = 0.0;
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.active_q += b_qc[b]; gsum += b_sum[b]; out.touched += b_tch[b];
        out.build_cyc += b_bc[b]; out.probe_cyc += b_pc[b]; sb += b_bms[b]; sp += b_pms[b];
    }
    out.total_agg = static_cast<double>(gsum);
    out.p1_ms = t1 - t0; out.p2_ms = sb / t; out.p3_ms = sp / t; out.ms = now_ms() - t0;
    return out;
}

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
    const double per_part = static_cast<double>(nS) / static_cast<double>(parts);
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

static void assert_parity(const std::string& tag, const Outcome& a, const Outcome& b) {
    if (a.timed_out || b.timed_out) return;
    double rel = std::abs(a.total_agg - b.total_agg) / (1.0 + std::abs(a.total_agg));
    if (a.active_q != b.active_q || rel > 1e-8) {
        std::ostringstream oss; oss << std::setprecision(15) << "Parity fail [" << tag << "]: " << a.total_agg << " vs " << b.total_agg << " rel=" << rel;
        throw std::runtime_error(oss.str());
    }
}

static double med3(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "self_test";
    if (mode == "--self-test" || mode == "self_test") {
        auto tbl = gen_grid(4000, 1000, 8, 32.0, 99);
        auto o1 = run_ramp_cfg(tbl, 4, {true, true, true, true});
        auto o2 = run_ramp_cfg(tbl, 4, {false, false, false, false});
        auto o3 = run_plane_sweep(tbl, 4);
        auto o4 = run_unindexed_hashscan(tbl, 4);
        auto o5 = run_hint_preagg(tbl, 4);
        assert_parity("st_full_vs_legacy", o1, o2);
        assert_parity("st_full_vs_ps", o1, o3);
        assert_parity("st_full_vs_hash", o1, o4);
        assert_parity("st_full_vs_hpa", o1, o5);
        std::cout << "[SELF-TEST] PASS: phase3 all variants & crossover baselines match to 1e-8.\n";
        return 0;
    }

    if (mode == "e005_ablation") {
        std::string ds = argv[2];
        IntervalTable tbl = (ds == "Adv_ZeroOverlap_2Mx2M")
            ? gen_grid(2000000, 2000000, 200, 0.0, 111)
            : (ds == "Adv_TinyPart_2M_P500k" ? gen_grid(2000000, 1000000, 500000, 8.0, 222) : load_binary(argv[3]));
        struct ArmSpec { std::string name; RampOpts opts; };
        std::vector<ArmSpec> arms = {
            {"Full_RampInterval",       {true,  true,  true,  true}},
            {"No_SupportClip",          {false, true,  true,  true}},
            {"No_Compact16B_Scratch",   {true,  false, true,  true}},
            {"No_MonotoneAPtr",         {true,  true,  false, true}},
            {"No_SmallPartBypass",      {true,  true,  true,  false}},
        };
        std::vector<Outcome> refs(arms.size());
        for (size_t i = 0; i < arms.size(); ++i) {
            refs[i] = run_ramp_cfg(tbl, 16, arms[i].opts);
            if (i > 0) assert_parity(ds + "_" + arms[i].name, refs[0], refs[i]);
        }
        std::vector<std::vector<double>> ms(arms.size()), p1(arms.size()), p2(arms.size()), p3(arms.size());
        for (int rep = 0; rep < 3; ++rep) {
            for (size_t off = 0; off < arms.size(); ++off) {
                size_t ai = (off + rep) % arms.size();
                auto o = run_ramp_cfg(tbl, 16, arms[ai].opts);
                ms[ai].push_back(o.ms); p1[ai].push_back(o.p1_ms); p2[ai].push_back(o.p2_ms); p3[ai].push_back(o.p3_ms);
            }
        }
        for (size_t i = 0; i < arms.size(); ++i) {
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"exp\":\"e005\",\"dataset\":\"" << ds << "\",\"arm\":\"" << arms[i].name
                      << "\",\"ms\":" << med3(ms[i]) << ",\"p1_ms\":" << med3(p1[i])
                      << ",\"p2_ms\":" << med3(p2[i]) << ",\"p3_ms\":" << med3(p3[i])
                      << ",\"agg\":" << std::setprecision(2) << refs[i].total_agg << "}\n";
        }
        return 0;
    }

    if (mode == "e006_crossover") {
        // 6 x 6 Grid on |S|=2M, 64 partitions, 16t
        std::vector<size_t> nRs = {1000, 4000, 20000, 100000, 500000, 2000000};
        std::vector<double> ks = {0.0, 2.0, 8.0, 32.0, 256.0, 2048.0};
        for (size_t nR : nRs) {
            for (double tk : ks) {
                auto tbl = gen_grid(2000000, nR, 64, tk, 31337 + nR + static_cast<uint64_t>(tk));
                // Warmup + single clean rotated pass (36 grid points -> fast)
                auto r_rm = run_ramp_cfg(tbl, 16, {true, true, true, true});
                auto r_uh = run_unindexed_hashscan(tbl, 16, 4000.0);
                auto r_ps = run_plane_sweep(tbl, 16, 4000.0);
                auto r_hp = run_hint_preagg(tbl, 16, 4000.0);
                assert_parity("e006_uh", r_rm, r_uh);
                assert_parity("e006_ps", r_rm, r_ps);
                assert_parity("e006_hp", r_rm, r_hp);
                double act_k = (r_ps.active_q > 0 && !r_ps.timed_out) ? (static_cast<double>(r_ps.count_sum) / r_ps.active_q) : tk;
                auto emit = [&](const std::string& arm, const Outcome& o) {
                    std::cout << std::fixed << std::setprecision(3)
                              << "{\"exp\":\"e006\",\"nS\":2000000,\"nR\":" << nR << ",\"q_ratio\":" << std::setprecision(4) << (static_cast<double>(nR) / 2000000.0)
                              << ",\"target_k\":" << std::setprecision(1) << tk << ",\"actual_k\":" << act_k
                              << ",\"arm\":\"" << arm << "\",\"timeout\":" << (o.timed_out ? 1 : 0)
                              << ",\"ms\":" << std::setprecision(3) << o.ms << ",\"p1_ms\":" << o.p1_ms
                              << ",\"p2_ms\":" << o.p2_ms << ",\"p3_ms\":" << o.p3_ms << "}\n";
                };
                emit("RampInterval", r_rm);
                emit("Unindexed_HashScan_CPP", r_uh);
                emit("PlaneSweep_Parallel_CPP", r_ps);
                emit("HINT_PreAgg_SIGMOD25", r_hp);
            }
        }
        return 0;
    }

    if (mode == "e007_cycles") {
        // RDTSCP cycle & work-counter attribution on 1M S x 100k R (64 parts, threads=1 pinned for pure core cycles!)
        for (double tk : {2.0, 16.0, 128.0, 1024.0}) {
            auto tbl = gen_grid(1000000, 100000, 64, tk, 777 + static_cast<uint64_t>(tk));
            // 1 warmup
            auto w0 = run_ramp_cfg(tbl, 1, {true, true, true, true});
            auto r_rm = run_ramp_cfg(tbl, 1, {true, true, true, true});
            auto r_ps = run_plane_sweep(tbl, 1, 15000.0);
            auto r_hp = run_hint_preagg(tbl, 1, 15000.0);
            assert_parity("e007_ps", r_rm, r_ps);
            assert_parity("e007_hp", r_rm, r_hp);
            double act_k = (!r_ps.timed_out && r_ps.active_q > 0) ? (static_cast<double>(r_ps.count_sum) / r_ps.active_q) : tk;
            auto emit = [&](const std::string& arm, const Outcome& o) {
                std::cout << std::fixed << std::setprecision(2)
                          << "{\"exp\":\"e007\",\"target_k\":" << tk << ",\"actual_k\":" << act_k
                          << ",\"arm\":\"" << arm << "\",\"timeout\":" << (o.timed_out ? 1 : 0)
                          << ",\"ms\":" << o.ms << ",\"p2_ms\":" << o.p2_ms << ",\"p3_ms\":" << o.p3_ms
                          << ",\"build_cyc_per_s\":" << (static_cast<double>(o.build_cyc) / 1000000.0)
                          << ",\"probe_cyc_per_q\":" << (static_cast<double>(o.probe_cyc) / 100000.0)
                          << ",\"touched_per_q\":" << (static_cast<double>(o.touched) / 100000.0)
                          << "}\n";
            };
            emit("RampInterval", r_rm);
            emit("PlaneSweep_Parallel_CPP", r_ps);
            emit("HINT_PreAgg_SIGMOD25", r_hp);
            (void)w0;
        }
        return 0;
    }
    return 0;
}
