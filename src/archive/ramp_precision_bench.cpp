// ramp_precision_bench.cpp — Numerical Precision & Unix Epoch Scale Stress Benchmark (e004)
// Compiles: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_precision_bench.cpp -o ramp_precision_bench
//
// Compares 5 floating/integer variants of the 4-ramp decomposition against an EXACT __int128 nested-loop ground truth:
//   1) Unshifted_FP64        (naive IEEE-754 double ramp moments without t_origin shift)
//   2) Shifted_FP64          (per-partition t_origin shifted IEEE-754 double)
//   3) Unshifted_FP80        (80-bit extended long double without t_origin shift)
//   4) RampInterval_FP80     (Ours default: per-partition t_origin shifted 80-bit long double)
//   5) RampInterval_Int128   (Ours exact mode: per-partition __int128 exact integer ramp moments)
//
// Stress regimes:
//   - Unix epoch bases: Seconds (1.79e9), Millis (1.79e12), Micros (1.79e15), Nanos (1.79e18)
//   - Positive weights vs Adversarial +/- Cancellation Billing Ledger weights

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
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

struct PrecDataset {
    std::string name;
    int64_t base_ts;
    int64_t span;
    int64_t max_len;
    bool signed_cancel;
    uint32_t bursts;
    size_t nS;
    size_t nR;
    std::vector<int64_t> s_st, s_en, s_w;
    std::vector<int64_t> r_st, r_en;
};

static PrecDataset gen_prec_data(const std::string& name, int64_t base_ts, int64_t span,
                                 int64_t max_len, bool signed_cancel, size_t nS, size_t nR, uint64_t seed,
                                 uint32_t bursts = 0) {
    PrecDataset d;
    d.name = name; d.base_ts = base_ts; d.span = span; d.max_len = max_len;
    d.signed_cancel = signed_cancel; d.bursts = bursts; d.nS = nS; d.nR = nR;
    d.s_st.resize(nS); d.s_en.resize(nS); d.s_w.resize(nS);
    d.r_st.resize(nR); d.r_en.resize(nR);

    int64_t burst_w = std::max<int64_t>(max_len * 200LL, 1000LL);
    for (size_t i = 0; i < nS; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st;
        if (bursts > 1) {
            uint64_t slot = i % bursts;
            int64_t slot_base = (static_cast<__int128>(span - burst_w) * static_cast<__int128>(slot)) / static_cast<__int128>(bursts - 1);
            st = base_ts + slot_base + static_cast<int64_t>(h1 % static_cast<uint64_t>(burst_w));
        } else {
            st = base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span));
        }
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.s_st[i] = st;
        d.s_en[i] = st + len;
        if (signed_cancel) {
            int64_t mag = 1 + static_cast<int64_t>((h1 >> 32) % 1000ULL);
            d.s_w[i] = (i & 1) ? -mag : mag;
        } else {
            d.s_w[i] = 1 + static_cast<int64_t>((h1 >> 32) % 1000ULL);
        }
    }
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 17) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 17) ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t st;
        if (bursts > 1) {
            uint64_t slot = i % bursts;
            int64_t slot_base = (static_cast<__int128>(span - burst_w) * static_cast<__int128>(slot)) / static_cast<__int128>(bursts - 1);
            st = base_ts + slot_base + static_cast<int64_t>(h1 % static_cast<uint64_t>(burst_w));
        } else {
            st = base_ts + static_cast<int64_t>(h1 % static_cast<uint64_t>(span));
        }
        int64_t len = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(max_len));
        d.r_st[i] = st;
        d.r_en[i] = st + len;
    }
    return d;
}

// Exact __int128 ground truth using sorted-start interval active scan (no ramp formula — independent definition!)
static std::vector<__int128> compute_exact_oracle(const PrecDataset& d) {
    struct IV { int64_t st; int64_t en; int64_t w; };
    struct QR { int64_t st; int64_t en; size_t id; };
    std::vector<IV> S(d.nS);
    std::vector<QR> R(d.nR);
    for (size_t i = 0; i < d.nS; ++i) S[i] = {d.s_st[i], d.s_en[i], d.s_w[i]};
    for (size_t i = 0; i < d.nR; ++i) R[i] = {d.r_st[i], d.r_en[i], i};
    std::sort(S.begin(), S.end(), [](const IV& a, const IV& b) { return a.st < b.st; });
    std::sort(R.begin(), R.end(), [](const QR& a, const QR& b) { return a.st < b.st; });

    std::vector<__int128> out(d.nR, 0);
    std::vector<size_t> active;
    size_t sp = 0;
    for (const auto& q : R) {
        size_t w = 0;
        for (size_t a : active) if (S[a].en > q.st) active[w++] = a;
        active.resize(w);
        while (sp < S.size() && S[sp].st < q.en) {
            if (S[sp].en > q.st) active.push_back(sp);
            ++sp;
        }
        __int128 acc = 0;
        for (size_t a : active) {
            int64_t ov = std::min(q.en, S[a].en) - std::max(q.st, S[a].st);
            if (ov > 0) acc += static_cast<__int128>(ov) * static_cast<__int128>(S[a].w);
        }
        out[q.id] = acc;
    }
    return out;
}

template <typename AccT>
static std::pair<double, std::vector<AccT>> run_fp_ramp(const PrecDataset& d, bool use_shift) {
    double t0 = now_ms();
    int64_t origin = d.base_ts;
    if (use_shift && d.nS > 0) {
        origin = *std::min_element(d.s_st.begin(), d.s_st.end());
        if (d.nR > 0) origin = std::min(origin, *std::min_element(d.r_st.begin(), d.r_st.end()));
    } else {
        origin = 0;
    }

    struct Pt { int64_t z; int64_t w; };
    std::vector<Pt> xp(d.nS), yp(d.nS);
    for (size_t i = 0; i < d.nS; ++i) {
        xp[i] = {d.s_st[i] - origin, d.s_w[i]};
        yp[i] = {d.s_en[i] - origin, d.s_w[i]};
    }
    std::sort(xp.begin(), xp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
    std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });

    const size_t m = d.nS;
    std::vector<int64_t> xc(m), yc(m);
    std::vector<AccT> swx(m + 1, AccT(0)), swzx(m + 1, AccT(0));
    std::vector<AccT> swy(m + 1, AccT(0)), swzy(m + 1, AccT(0));
    for (size_t i = m; i-- > 0;) {
        xc[i] = xp[i].z;
        yc[i] = yp[i].z;
        AccT wx = static_cast<AccT>(xp[i].w), wy = static_cast<AccT>(yp[i].w);
        swx[i]  = swx[i + 1]  + wx;
        swzx[i] = swzx[i + 1] + wx * static_cast<AccT>(xp[i].z);
        swy[i]  = swy[i + 1]  + wy;
        swzy[i] = swzy[i + 1] + wy * static_cast<AccT>(yp[i].z);
    }

    std::vector<AccT> out(d.nR, AccT(0));
    auto eval_ramp = [](const std::vector<int64_t>& c, const std::vector<AccT>& sw,
                        const std::vector<AccT>& swz, int64_t t) -> AccT {
        size_t idx = static_cast<size_t>(std::upper_bound(c.begin(), c.end(), t) - c.begin());
        return swz[idx] - static_cast<AccT>(t) * sw[idx];
    };
    for (size_t i = 0; i < d.nR; ++i) {
        int64_t a = d.r_st[i] - origin, b = d.r_en[i] - origin;
        out[i] = (eval_ramp(yc, swy, swzy, a) - eval_ramp(xc, swx, swzx, a))
               - (eval_ramp(yc, swy, swzy, b) - eval_ramp(xc, swx, swzx, b));
    }
    double dt = now_ms() - t0;
    return {dt, std::move(out)};
}

template <typename AccT>
static void report_prec(const std::string& ds, const std::string& arm, const std::vector<__int128>& oracle,
                        const std::vector<AccT>& got, double ms) {
    long double max_rel = 0.0L, sum_rel = 0.0L;
    long double max_abs = 0.0L;
    size_t corrupted = 0;
    for (size_t i = 0; i < oracle.size(); ++i) {
        long double ref = static_cast<long double>(oracle[i]);
        long double val = static_cast<long double>(got[i]);
        long double abs_err = std::abs(val - ref);
        long double rel_err = abs_err / std::max<long double>(1.0L, std::abs(ref));
        if (abs_err > max_abs) max_abs = abs_err;
        if (rel_err > max_rel) max_rel = rel_err;
        sum_rel += rel_err;
        if (rel_err > 1e-6L) corrupted++;
    }
    long double mean_rel = sum_rel / static_cast<long double>(oracle.size());
    double corr_pct = 100.0 * static_cast<double>(corrupted) / static_cast<double>(oracle.size());
    std::cout << std::scientific << std::setprecision(3)
              << "{\"dataset\":\"" << ds << "\""
              << ",\"arm\":\"" << arm << "\""
              << ",\"ms\":" << std::fixed << std::setprecision(2) << ms
              << ",\"max_rel_err\":" << std::scientific << std::setprecision(3) << static_cast<double>(max_rel)
              << ",\"mean_rel_err\":" << static_cast<double>(mean_rel)
              << ",\"max_abs_err\":" << static_cast<double>(max_abs)
              << ",\"corrupted_pct\":" << std::fixed << std::setprecision(2) << corr_pct
              << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        auto d = gen_prec_data("selftest_ns", 1790000000000000000LL, 20000000LL, 50000LL, true, 500, 200, 1);
        auto orc = compute_exact_oracle(d);
        auto [m1, g1] = run_fp_ramp<__int128>(d, true);
        auto [m2, g2] = run_fp_ramp<long double>(d, true);
        (void)m1; (void)m2;
        for (size_t i = 0; i < orc.size(); ++i) {
            if (g1[i] != orc[i]) throw std::runtime_error("Exact_Int128 parity mismatch!");
            long double rel = std::abs(g2[i] - static_cast<long double>(orc[i])) / std::max<long double>(1.0L, std::abs(static_cast<long double>(orc[i])));
            if (rel > 1e-10L) throw std::runtime_error("Shifted_FP80 exceeded 1e-10 rel err!");
        }
        auto [m3, g3] = run_fp_ramp<double>(d, false);
        (void)m3;
        double max_bad = 0.0;
        for (size_t i = 0; i < orc.size(); ++i) {
            max_bad = std::max(max_bad, std::abs(g3[i] - static_cast<double>(orc[i])) / std::max(1.0, std::abs(static_cast<double>(orc[i]))));
        }
        if (max_bad < 1e-2) throw std::runtime_error("Negative control expected Unshifted_FP64 cancellation at ns scale!");
        std::cout << "[SELF-TEST] PASS: Exact_Int128 zero-bit error & Shifted_FP80 <1e-10 vs Unshifted_FP64 catastrophic loss (" << max_bad << ").\n";
        return 0;
    }

    struct Regime { std::string name; int64_t base_ts; int64_t span; int64_t max_len; bool cancel; uint32_t bursts; };
    std::vector<Regime> suite = {
        {"Epoch_Seconds_1e9_Pos",     1790000000LL,          20000LL,             2000LL,     false, 0},
        {"Epoch_Millis_1e12_Pos",     1790000000000LL,       200000LL,            20000LL,    false, 0},
        {"Epoch_Micros_1e15_Pos",     1790000000000000LL,    2000000LL,           200000LL,   false, 0},
        {"Epoch_Nanos_1e18_Pos",      1790000000000000000LL, 20000000LL,          200000LL,   false, 0},
        {"Epoch_Millis_1e12_Cancel",  1790000000000LL,       200000LL,            20000LL,    true,  0},
        {"Epoch_Nanos_1e18_Cancel",   1790000000000000000LL, 20000000LL,          200000LL,   true,  0},
        {"Span_20Min_Nanos_Pos",      1790000000000000000LL, 1200000000000LL,     20000LL,    false, 16},
        {"Span_1Hour_Nanos_Cancel",   1790000000000000000LL, 3600000000000LL,     5000LL,     true,  16},
        {"Span_1Year_Nanos_Pos",      1790000000000000000LL, 31536000000000000LL, 500000LL,   false, 16},
        {"Span_1Year_Nanos_Cancel",   1790000000000000000LL, 31536000000000000LL, 500000LL,   true,  16},
    };
    // 20k S x 5k R: tests Prop. 1 three-tier thresholds (unshifted vs shifted FP64 < 2^53 vs FP80 < 2^64 vs Int128 < 2^127)
    for (const auto& reg : suite) {
        auto d = gen_prec_data(reg.name, reg.base_ts, reg.span, reg.max_len, reg.cancel, 20000, 5000, 2027, reg.bursts);
        auto orc = compute_exact_oracle(d);
        auto [t1, g1] = run_fp_ramp<double>(d, false);
        report_prec(reg.name, "Unshifted_FP64", orc, g1, t1);
        auto [t2, g2] = run_fp_ramp<double>(d, true);
        report_prec(reg.name, "Shifted_FP64", orc, g2, t2);
        auto [t3, g3] = run_fp_ramp<long double>(d, false);
        report_prec(reg.name, "Unshifted_FP80", orc, g3, t3);
        auto [t4, g4] = run_fp_ramp<long double>(d, true);
        report_prec(reg.name, "RampInterval_Shifted_FP80", orc, g4, t4);
        auto [t5, g5] = run_fp_ramp<__int128>(d, true);
        report_prec(reg.name, "RampInterval_Exact_Int128", orc, g5, t5);
    }
    return 0;
}
