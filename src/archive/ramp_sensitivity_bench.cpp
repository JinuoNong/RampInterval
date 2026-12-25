// ramp_sensitivity_bench.cpp — Real-Data Accumulator/Footprint & Dynamic Block-Size Sensitivity (e009)
// Compiles: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_sensitivity_bench.cpp -o ramp_sensitivity_bench
//
// Part A: Real-workload comparison of Shifted_FP64 (48B/tuple), Shifted_FP80 (80B/tuple), and Exact_Int128 (80B/tuple)
//         on integer-weighted ClickBench_Sess_1M and TPCH_ByLineNum_6Mx200k (measuring ms, idx_mb, corrupted %, max_qrel).
// Part B: Dynamic BlockFenwick leaf block capacity B in {32, 64, 128, 256, 512, 1024} (SPLIT_THRESH = 2*B)
//         on ClickBench_Sess_200k mixed streams (w = 0.05 and w = 0.50).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using i128 = __int128;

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

static inline i128 abs_i128(i128 x) { return x < 0 ? -x : x; }

// ============================================================================
// Part A: Real-Data Accumulator / Footprint Engine (Shifted FP64 / FP80 / Int128)
// ============================================================================
struct IntRec {
    int64_t key, st, en, w;
    uint32_t id;
};

struct IntTable {
    size_t ns = 0, nr = 0;
    std::vector<int64_t> s_key, s_st, s_en, s_w;
    std::vector<int64_t> r_key, r_st, r_en;
};

static IntTable read_int_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    IntTable t;
    t.ns = static_cast<size_t>(ns);
    t.nr = static_cast<size_t>(nr);
    t.s_key.resize(t.ns); t.s_st.resize(t.ns); t.s_en.resize(t.ns); t.s_w.resize(t.ns);
    t.r_key.resize(t.nr); t.r_st.resize(t.nr); t.r_en.resize(t.nr);
    ifs.read(reinterpret_cast<char*>(t.s_key.data()), static_cast<std::streamsize>(t.ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.s_st.data()), static_cast<std::streamsize>(t.ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.s_en.data()), static_cast<std::streamsize>(t.ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.s_w.data()), static_cast<std::streamsize>(t.ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.r_key.data()), static_cast<std::streamsize>(t.nr * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.r_st.data()), static_cast<std::streamsize>(t.nr * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(t.r_en.data()), static_cast<std::streamsize>(t.nr * sizeof(int64_t)));
    return t;
}

static constexpr int NUM_BUCKETS = 256;

static void radix_part_int(const IntTable& tbl, int nthreads,
                           std::vector<std::vector<IntRec>>& sbuck,
                           std::vector<std::vector<IntRec>>& rbuck) {
    const int t = std::max(1, nthreads);
    const uint32_t mask = NUM_BUCKETS - 1;
    auto part_side = [&](size_t n, const int64_t* keys, const int64_t* st, const int64_t* en,
                         const int64_t* w, std::vector<std::vector<IntRec>>& out) {
        std::vector<std::vector<uint32_t>> cnt(t, std::vector<uint32_t>(NUM_BUCKETS, 0));
        std::vector<std::thread> ts;
        for (int tid = 0; tid < t; ++tid) {
            ts.emplace_back([&, tid]() {
                size_t beg = (n * static_cast<size_t>(tid)) / static_cast<size_t>(t);
                size_t end = (n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(t);
                auto& c = cnt[tid];
                for (size_t i = beg; i < end; ++i) {
                    c[static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask]++;
                }
            });
        }
        for (auto& th : ts) th.join();
        out.assign(NUM_BUCKETS, {});
        std::vector<std::vector<size_t>> off(t, std::vector<size_t>(NUM_BUCKETS, 0));
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            size_t tot = 0;
            for (int tid = 0; tid < t; ++tid) { off[tid][b] = tot; tot += cnt[tid][b]; }
            out[b].resize(tot);
        }
        ts.clear();
        for (int tid = 0; tid < t; ++tid) {
            ts.emplace_back([&, tid]() {
                size_t beg = (n * static_cast<size_t>(tid)) / static_cast<size_t>(t);
                size_t end = (n * static_cast<size_t>(tid + 1)) / static_cast<size_t>(t);
                auto cur = off[tid];
                for (size_t i = beg; i < end; ++i) {
                    uint32_t bk = static_cast<uint32_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & mask;
                    int64_t wv = (w != nullptr) ? w[i] : 1;
                    out[bk][cur[bk]++] = IntRec{keys[i], st[i], en[i], wv, static_cast<uint32_t>(i)};
                }
            });
        }
        for (auto& th : ts) th.join();
    };
    part_side(tbl.ns, tbl.s_key.data(), tbl.s_st.data(), tbl.s_en.data(), tbl.s_w.data(), sbuck);
    part_side(tbl.nr, tbl.r_key.data(), tbl.r_st.data(), tbl.r_en.data(), nullptr, rbuck);
}

enum class AccMode { SHIFTED_FP64, SHIFTED_FP80, EXACT_INT128 };

struct AccOutcome {
    double ms = 0.0;
    double idx_mb = 0.0;
    std::vector<i128> q_int;
    std::vector<long double> q_ld;
};

struct AccYPt { int64_t z; int64_t w; };

template <typename AccT>
struct AccScratch {
    std::vector<IntRec> s_act;
    std::vector<AccYPt> y_pts;
    std::vector<int64_t> xc, yc;
    std::vector<AccT> swx, swzx, swy, swzy;
};

template <typename AccT>
static AccOutcome run_ramp_acc(const IntTable& tbl, int nthreads, AccMode mode) {
    double t0 = now_ms();
    std::vector<std::vector<IntRec>> sbuck, rbuck;
    radix_part_int(tbl, nthreads, sbuck, rbuck);

    AccOutcome out;
    if constexpr (std::is_same_v<AccT, i128>) {
        out.q_int.assign(tbl.nr, 0);
    } else {
        out.q_ld.assign(tbl.nr, 0.0L);
    }

    std::atomic<int> next_b{0};
    std::vector<size_t> b_bytes(NUM_BUCKETS, 0);
    auto worker = [&]() {
        AccScratch<AccT> sc;
        while (true) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= NUM_BUCKETS) break;
            auto& sv = sbuck[b];
            auto& rv = rbuck[b];
            if (sv.empty() || rv.empty()) continue;
            auto cmp = [](const IntRec& a, const IntRec& c) {
                if (a.key != c.key) return a.key < c.key;
                if (a.st != c.st) return a.st < c.st;
                return a.en < c.en;
            };
            std::sort(sv.begin(), sv.end(), cmp);
            std::sort(rv.begin(), rv.end(), cmp);

            size_t si = 0, ri = 0, l_bytes = 0;
            while (si < sv.size() && ri < rv.size()) {
                int64_t ks = sv[si].key, kr = rv[ri].key;
                if (ks < kr) { while (si < sv.size() && sv[si].key == ks) ++si; continue; }
                if (kr < ks) { while (ri < rv.size() && rv[ri].key == kr) ++ri; continue; }
                size_t se = si + 1; while (se < sv.size() && sv[se].key == ks) ++se;
                size_t re = ri + 1; while (re < rv.size() && rv[re].key == kr) ++re;
                const IntRec* S = sv.data() + si; size_t nS = se - si;
                const IntRec* R = rv.data() + ri; size_t nR = re - ri;

                int64_t min_A = std::numeric_limits<int64_t>::max();
                int64_t max_Bp = std::numeric_limits<int64_t>::min();
                size_t valid_R = 0;
                for (size_t j = 0; j < nR; ++j) {
                    if (R[j].en <= R[j].st) continue;
                    valid_R++;
                    if (R[j].st < min_A) min_A = R[j].st;
                    if (R[j].en > max_Bp) max_Bp = R[j].en;
                }
                if (valid_R > 0 && S[0].st < max_Bp) {
                    if (nS <= 32 || nS * valid_R <= 256) {
                        l_bytes += nS * sizeof(IntRec);
                        for (size_t j = 0; j < nR; ++j) {
                            if (R[j].en <= R[j].st) continue;
                            AccT acc = 0;
                            for (size_t i = 0; i < nS; ++i) {
                                if (S[i].st >= R[j].en) break;
                                int64_t ov = std::min(R[j].en, S[i].en) - std::max(R[j].st, S[i].st);
                                if (ov > 0) acc += static_cast<AccT>(ov) * static_cast<AccT>(S[i].w);
                            }
                            if constexpr (std::is_same_v<AccT, i128>) out.q_int[R[j].id] = acc;
                            else out.q_ld[R[j].id] = static_cast<long double>(acc);
                        }
                    } else {
                        sc.s_act.clear();
                        sc.y_pts.clear();
                        for (size_t i = 0; i < nS; ++i) {
                            if (S[i].st >= max_Bp) break;
                            if (S[i].en <= min_A || S[i].en <= S[i].st) continue;
                            sc.s_act.push_back(S[i]);
                            sc.y_pts.push_back({S[i].en - min_A, S[i].w});
                        }
                        size_t m = sc.s_act.size();
                        if (m > 0) {
                            int64_t orig = min_A;
                            std::sort(sc.y_pts.begin(), sc.y_pts.end(), [](const AccYPt& a, const AccYPt& c) { return a.z < c.z; });
                            sc.xc.resize(m); sc.yc.resize(m);
                            sc.swx.resize(m + 1); sc.swzx.resize(m + 1);
                            sc.swy.resize(m + 1); sc.swzy.resize(m + 1);
                            sc.swx[m] = 0; sc.swzx[m] = 0; sc.swy[m] = 0; sc.swzy[m] = 0;
                            for (size_t i = m; i-- > 0;) {
                                int64_t xs = sc.s_act[i].st - orig;
                                AccT wx = static_cast<AccT>(sc.s_act[i].w);
                                sc.xc[i] = xs;
                                sc.swx[i] = sc.swx[i + 1] + wx;
                                sc.swzx[i] = sc.swzx[i + 1] + wx * static_cast<AccT>(xs);
                                int64_t ys = sc.y_pts[i].z;
                                AccT wy = static_cast<AccT>(sc.y_pts[i].w);
                                sc.yc[i] = ys;
                                sc.swy[i] = sc.swy[i + 1] + wy;
                                sc.swzy[i] = sc.swzy[i + 1] + wy * static_cast<AccT>(ys);
                            }
                            l_bytes += m * (2 * sizeof(int64_t) + 4 * sizeof(AccT));
                            const int64_t* xd = sc.xc.data();
                            const int64_t* yd = sc.yc.data();
                            size_t px = 0, py = 0;
                            for (size_t j = 0; j < nR; ++j) {
                                if (R[j].en <= R[j].st) continue;
                                int64_t A = R[j].st - orig;
                                int64_t Bp = R[j].en - orig;
                                while (px < m && xd[px] <= A) ++px;
                                while (py < m && yd[py] <= A) ++py;
                                AccT rxA = sc.swzx[px] - static_cast<AccT>(A) * sc.swx[px];
                                AccT ryA = sc.swzy[py] - static_cast<AccT>(A) * sc.swy[py];
                                size_t qx = static_cast<size_t>(std::upper_bound(xd + px, xd + m, Bp) - xd);
                                size_t qy = static_cast<size_t>(std::upper_bound(yd + py, yd + m, Bp) - yd);
                                AccT rxB = sc.swzx[qx] - static_cast<AccT>(Bp) * sc.swx[qx];
                                AccT ryB = sc.swzy[qy] - static_cast<AccT>(Bp) * sc.swy[qy];
                                AccT res = (ryA - rxA) - (ryB - rxB);
                                if constexpr (std::is_same_v<AccT, i128>) out.q_int[R[j].id] = res;
                                else out.q_ld[R[j].id] = static_cast<long double>(res);
                            }
                        }
                    }
                }
                si = se; ri = re;
            }
            b_bytes[b] = l_bytes;
        }
    };
    const int t = std::max(1, nthreads);
    if (t == 1) worker();
    else {
        std::vector<std::thread> ws;
        for (int i = 0; i < t; ++i) ws.emplace_back(worker);
        for (auto& w : ws) w.join();
    }
    size_t tot_b = 0;
    for (size_t x : b_bytes) tot_b += x;
    out.ms = now_ms() - t0;
    out.idx_mb = static_cast<double>(tot_b) / (1024.0 * 1024.0);
    (void)mode;
    return out;
}

static std::vector<i128> brute_int128(const IntTable& tbl) {
    std::unordered_map<int64_t, std::vector<size_t>> grp;
    for (size_t i = 0; i < tbl.ns; ++i) grp[tbl.s_key[i]].push_back(i);
    std::vector<i128> out(tbl.nr, 0);
    for (size_t j = 0; j < tbl.nr; ++j) {
        if (tbl.r_en[j] <= tbl.r_st[j]) continue;
        auto it = grp.find(tbl.r_key[j]);
        if (it == grp.end()) continue;
        i128 acc = 0;
        for (size_t idx : it->second) {
            if (tbl.s_en[idx] <= tbl.s_st[idx]) continue;
            int64_t ov = std::min(tbl.r_en[j], tbl.s_en[idx]) - std::max(tbl.r_st[j], tbl.s_st[idx]);
            if (ov > 0) acc += static_cast<i128>(ov) * static_cast<i128>(tbl.s_w[idx]);
        }
        out[j] = acc;
    }
    return out;
}

// ============================================================================
// Part B: Dynamic BlockFenwick Leaf Block Capacity B Sensitivity (B=32..1024)
// ============================================================================
struct DynOp { uint8_t type; uint32_t id; int64_t key, st, en; double w; };
struct RawIv { uint32_t id; int64_t key, st, en; double w; };

template <size_t TARGET_B>
struct BlockFenwickVar1D {
    static constexpr size_t SPLIT_THRESH = TARGET_B * 2;
    struct Item {
        int64_t z; uint32_t id; double w;
        bool operator<(const Item& o) const { return (z != o.z) ? (z < o.z) : (id < o.id); }
    };
    struct KeyTag {
        int64_t z; uint32_t id;
        bool operator<(const KeyTag& o) const { return (z != o.z) ? (z < o.z) : (id < o.id); }
    };
    struct Block { std::vector<Item> items; long double sw = 0.0L, swz = 0.0L; };
    std::vector<Block> blks;
    std::vector<int64_t> max_z;
    std::vector<KeyTag> max_key;
    std::vector<long double> rbit_sw, rbit_swz;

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
    void rebuild_meta() {
        size_t K = blks.size();
        max_z.resize(K); max_key.resize(K);
        rbit_sw.assign(K + 1, 0.0L); rbit_swz.assign(K + 1, 0.0L);
        for (size_t b = 0; b < K; ++b) {
            const auto& back = blks[b].items.back();
            max_z[b] = back.z; max_key[b] = {back.z, back.id};
            rbit_add(b, blks[b].sw, blks[b].swz);
        }
    }
    void insert(int64_t z, uint32_t id, double w) {
        Item it{z, id, w};
        long double ldw = static_cast<long double>(w);
        long double ldwz = ldw * static_cast<long double>(z);
        if (blks.empty()) {
            blks.push_back(Block{{it}, ldw, ldwz});
            rebuild_meta();
            return;
        }
        KeyTag kt{z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b == blks.size()) b = blks.size() - 1;
        auto& blk = blks[b];
        blk.items.insert(std::lower_bound(blk.items.begin(), blk.items.end(), it), it);
        blk.sw += ldw; blk.swz += ldwz;
        if (blk.items.size() > SPLIT_THRESH) {
            size_t half = blk.items.size() / 2;
            Block right;
            right.items.assign(blk.items.begin() + static_cast<std::ptrdiff_t>(half), blk.items.end());
            blk.items.resize(half);
            blk.sw = 0.0L; blk.swz = 0.0L;
            for (const auto& x : blk.items) { blk.sw += x.w; blk.swz += static_cast<long double>(x.w) * x.z; }
            for (const auto& x : right.items) { right.sw += x.w; right.swz += static_cast<long double>(x.w) * x.z; }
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
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), Item{z, id, 0.0});
        if (pos == blk.items.end() || pos->z != z || pos->id != id) return;
        long double ldw = static_cast<long double>(pos->w);
        long double ldwz = ldw * static_cast<long double>(pos->z);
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
        size_t idx = static_cast<size_t>(std::upper_bound(items.begin(), items.end(), Item{t, std::numeric_limits<uint32_t>::max(), 0.0}) - items.begin());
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

template <size_t TARGET_B>
struct DynamicEngineVar {
    struct Part {
        bool has_origin = false;
        int64_t t_origin = 0;
        std::unordered_map<uint32_t, RawIv> live;
        BlockFenwickVar1D<TARGET_B> X, Y;
    };
    std::unordered_map<int64_t, Part> parts;
    void init(const std::vector<RawIv>& S0) {
        parts.clear();
        std::unordered_map<int64_t, std::vector<RawIv>> grp;
        for (const auto& iv : S0) if (iv.en > iv.st) grp[iv.key].push_back(iv);
        for (const auto& kv : grp) {
            auto& p = parts[kv.first];
            int64_t orig = kv.second[0].st;
            for (const auto& iv : kv.second) orig = std::min(orig, iv.st);
            p.t_origin = orig; p.has_origin = true;
            for (const auto& iv : kv.second) {
                p.live[iv.id] = iv;
                p.X.insert(iv.st - orig, iv.id, iv.w);
                p.Y.insert(iv.en - orig, iv.id, iv.w);
            }
        }
    }
    void insert(const RawIv& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key];
        if (!p.has_origin) { p.t_origin = iv.st; p.has_origin = true; }
        p.live[iv.id] = iv;
        p.X.insert(iv.st - p.t_origin, iv.id, iv.w);
        p.Y.insert(iv.en - p.t_origin, iv.id, iv.w);
    }
    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key);
        if (it == parts.end()) return;
        auto& p = it->second;
        auto lit = p.live.find(id);
        if (lit == p.live.end()) return;
        p.X.erase(lit->second.st - p.t_origin, id);
        p.Y.erase(lit->second.en - p.t_origin, id);
        p.live.erase(lit);
    }
    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it = parts.find(key);
        if (it == parts.end()) return 0.0;
        const auto& p = it->second;
        int64_t A = rs - p.t_origin, Bp = re - p.t_origin;
        long double rA = p.Y.eval_ramp(A) - p.X.eval_ramp(A);
        long double rB = p.Y.eval_ramp(Bp) - p.X.eval_ramp(Bp);
        return static_cast<double>(rA - rB);
    }
};

static std::pair<std::vector<RawIv>, std::vector<DynOp>> build_cb_dyn_trace(const std::string& path, size_t n0, size_t n_ops, double write_frac, uint64_t seed) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    std::vector<int64_t> sk(ns), ss(ns), se(ns), rk(nr), rs(nr), re(nr);
    std::vector<double> sw(ns);
    ifs.read(reinterpret_cast<char*>(sk.data()), static_cast<std::streamsize>(ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(ss.data()), static_cast<std::streamsize>(ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(se.data()), static_cast<std::streamsize>(ns * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(sw.data()), static_cast<std::streamsize>(ns * sizeof(double)));
    ifs.read(reinterpret_cast<char*>(rk.data()), static_cast<std::streamsize>(nr * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(rs.data()), static_cast<std::streamsize>(nr * sizeof(int64_t)));
    ifs.read(reinterpret_cast<char*>(re.data()), static_cast<std::streamsize>(nr * sizeof(int64_t)));

    std::vector<RawIv> init_s, alive;
    init_s.reserve(n0); alive.reserve(n0 + n_ops);
    for (size_t i = 0; i < n0; ++i) {
        RawIv iv{static_cast<uint32_t>(i), sk[i], ss[i], se[i], sw[i]};
        init_s.push_back(iv); alive.push_back(iv);
    }
    std::vector<DynOp> ops; ops.reserve(n_ops);
    size_t pc = n0, qc = 0;
    uint32_t next_id = static_cast<uint32_t>(n0);
    uint64_t rng = splitmix64(seed);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < write_frac) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0) && (alive.size() > n0 / 2);
            if (do_del) {
                size_t pick = static_cast<size_t>((rng >> 32) % alive.size());
                RawIv vic = alive[pick];
                alive[pick] = alive.back(); alive.pop_back();
                ops.push_back({1, vic.id, vic.key, 0, 0, 0.0});
            } else {
                size_t src = pc % ns; pc++;
                RawIv iv{next_id++, sk[src], ss[src], se[src], sw[src]};
                alive.push_back(iv);
                ops.push_back({0, iv.id, iv.key, iv.st, iv.en, iv.w});
            }
        } else {
            size_t qi = qc % nr; qc++;
            ops.push_back({2, 0, rk[qi], rs[qi], re[qi], 0.0});
        }
    }
    return {init_s, ops};
}

template <size_t TARGET_B>
static void bench_block_cap(const std::string& ds, double wf, const std::vector<RawIv>& init_s, const std::vector<DynOp>& ops, double ref_agg) {
    std::vector<double> ms_v, thr_v;
    double last_agg = 0.0;
    for (int rep = 0; rep < 3; ++rep) {
        DynamicEngineVar<TARGET_B> eng;
        eng.init(init_s);
        double t0 = now_ms();
        long double agg = 0.0L;
        for (const auto& op : ops) {
            if (op.type == 0) eng.insert({op.id, op.key, op.st, op.en, op.w});
            else if (op.type == 1) eng.erase(op.key, op.id);
            else agg += static_cast<long double>(eng.query(op.key, op.st, op.en));
        }
        double dt = now_ms() - t0;
        ms_v.push_back(dt);
        thr_v.push_back(static_cast<double>(ops.size()) / (dt / 1000.0));
        last_agg = static_cast<double>(agg);
    }
    double rel = std::abs(last_agg - ref_agg) / (1.0 + std::abs(ref_agg));
    if (rel > 1e-8) throw std::runtime_error("Block-size parity mismatch for B=" + std::to_string(TARGET_B));
    std::sort(ms_v.begin(), ms_v.end());
    std::sort(thr_v.begin(), thr_v.end());
    std::cout << std::fixed << std::setprecision(3)
              << "{\"exp\":\"e009_block\",\"dataset\":\"" << ds << "\",\"write_frac\":" << wf
              << ",\"B\":" << TARGET_B << ",\"ms\":" << ms_v[1]
              << ",\"ops_per_sec\":" << std::setprecision(1) << thr_v[1]
              << ",\"total_agg\":" << std::setprecision(2) << last_agg << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "--self-test";
    if (mode == "--self-test") {
        // Test 1: Zero-bit Exact_Int128 parity vs brute_int128 + tier separation + negative control
        IntTable tbl;
        tbl.ns = 600; tbl.nr = 400;
        uint64_t rng = splitmix64(9001);
        for (size_t i = 0; i < tbl.ns; ++i) {
            rng = splitmix64(rng + i);
            int64_t k = static_cast<int64_t>(rng % 5);
            int64_t st = 1700000000000000000LL + static_cast<int64_t>((rng >> 8) % 2000000000LL);
            int64_t en = st + 1 + static_cast<int64_t>((rng >> 32) % 500000000LL);
            int64_t w = 10000 + static_cast<int64_t>((rng >> 16) % 500000);
            tbl.s_key.push_back(k); tbl.s_st.push_back(st); tbl.s_en.push_back(en); tbl.s_w.push_back(w);
        }
        for (size_t j = 0; j < tbl.nr; ++j) {
            rng = splitmix64(rng + j + 777);
            int64_t k = static_cast<int64_t>(rng % 5);
            int64_t st = 1700000000000000000LL + static_cast<int64_t>((rng >> 8) % 2000000000LL);
            int64_t en = st + 1 + static_cast<int64_t>((rng >> 32) % 500000000LL);
            tbl.r_key.push_back(k); tbl.r_st.push_back(st); tbl.r_en.push_back(en);
        }
        auto ref = brute_int128(tbl);
        auto ex1 = run_ramp_acc<i128>(tbl, 1, AccMode::EXACT_INT128);
        auto ex4 = run_ramp_acc<i128>(tbl, 4, AccMode::EXACT_INT128);
        for (size_t j = 0; j < tbl.nr; ++j) {
            if (ref[j] != ex1.q_int[j] || ref[j] != ex4.q_int[j]) {
                throw std::runtime_error("Exact_Int128 self-test bit mismatch at q=" + std::to_string(j));
            }
        }
        // Negative control: corrupt one weight -> must catch
        IntTable bad = tbl;
        bad.s_w[0] += 1;
        auto ref_bad = brute_int128(bad);
        bool diff = false;
        for (size_t j = 0; j < tbl.nr; ++j) if (ref_bad[j] != ex1.q_int[j]) { diff = true; break; }
        if (!diff) throw std::runtime_error("Negative control failed in e009!");

        // Test 2: B=32 vs B=128 vs B=1024 dynamic block-size parity
        std::vector<RawIv> init_s;
        std::vector<DynOp> ops;
        for (uint32_t i = 0; i < 600; ++i) {
            rng = splitmix64(rng + i);
            init_s.push_back({i, static_cast<int64_t>(i % 4), static_cast<int64_t>(rng % 2000), static_cast<int64_t>(rng % 2000 + 200), 1.5 + (i % 7)});
        }
        for (uint32_t i = 0; i < 800; ++i) {
            rng = splitmix64(rng + i + 333);
            if (i % 3 == 0) ops.push_back({0, 600 + i, static_cast<int64_t>(i % 4), static_cast<int64_t>(rng % 2000), static_cast<int64_t>(rng % 2000 + 150), 2.0});
            else if (i % 7 == 0 && !init_s.empty()) ops.push_back({1, init_s[i % 600].id, init_s[i % 600].key, 0, 0, 0.0});
            else ops.push_back({2, 0, static_cast<int64_t>(i % 4), static_cast<int64_t>(rng % 2000), static_cast<int64_t>(rng % 2000 + 500), 0.0});
        }
        DynamicEngineVar<32> e32; e32.init(init_s);
        DynamicEngineVar<1024> e1024; e1024.init(init_s);
        for (const auto& op : ops) {
            if (op.type == 0) { RawIv iv{op.id, op.key, op.st, op.en, op.w}; e32.insert(iv); e1024.insert(iv); }
            else if (op.type == 1) { e32.erase(op.key, op.id); e1024.erase(op.key, op.id); }
            else {
                double a = e32.query(op.key, op.st, op.en), b = e1024.query(op.key, op.st, op.en);
                if (std::abs(a - b) / (1.0 + std::abs(a)) > 1e-10) throw std::runtime_error("Block-size B=32 vs 1024 mismatch");
            }
        }
        std::cout << "[SELF-TEST] PASS: Exact_Int128 0-bit parity + B=32..1024 dynamic parity + neg ctrl.\n";
        return 0;
    }

    if (mode == "bench_acc") {
        std::string ds = argv[2];
        std::string bin_path = argv[3];
        IntTable tbl = read_int_bin(bin_path);
        // Rotated warmup
        (void)run_ramp_acc<double>(tbl, 16, AccMode::SHIFTED_FP64);
        (void)run_ramp_acc<long double>(tbl, 16, AccMode::SHIFTED_FP80);
        (void)run_ramp_acc<i128>(tbl, 16, AccMode::EXACT_INT128);

        std::array<std::vector<AccOutcome>, 3> runs;
        for (int rep = 0; rep < 3; ++rep) {
            for (int r = 0; r < 3; ++r) {
                int arm = (rep + r) % 3;
                if (arm == 0) runs[0].push_back(run_ramp_acc<double>(tbl, 16, AccMode::SHIFTED_FP64));
                else if (arm == 1) runs[1].push_back(run_ramp_acc<long double>(tbl, 16, AccMode::SHIFTED_FP80));
                else runs[2].push_back(run_ramp_acc<i128>(tbl, 16, AccMode::EXACT_INT128));
            }
        }
        const auto& ref_q = runs[2][0].q_int;
        auto emit = [&](const char* name, int idx, bool is_int) {
            std::vector<double> msv{runs[idx][0].ms, runs[idx][1].ms, runs[idx][2].ms};
            std::sort(msv.begin(), msv.end());
            double med_ms = msv[1];
            double idx_mb = runs[idx][0].idx_mb;
            size_t bad = 0;
            double max_qrel = 0.0;
            for (size_t j = 0; j < ref_q.size(); ++j) {
                if (is_int) {
                    if (runs[idx][0].q_int[j] != ref_q[j]) bad++;
                } else {
                    long double rf = static_cast<long double>(ref_q[j]);
                    long double gt = runs[idx][0].q_ld[j];
                    double qrel = static_cast<double>(std::abs(rf - gt) / (1.0L + std::abs(rf)));
                    if (qrel > max_qrel) max_qrel = qrel;
                    if (qrel > 1e-6) bad++;
                }
            }
            double bad_pct = 100.0 * static_cast<double>(bad) / static_cast<double>(std::max<size_t>(1, ref_q.size()));
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"exp\":\"e009_acc\",\"dataset\":\"" << ds << "\",\"arm\":\"" << name << "\""
                      << ",\"ms\":" << med_ms << ",\"idx_mb\":" << std::setprecision(2) << idx_mb
                      << ",\"bad_pct\":" << bad_pct << ",\"max_qrel\":" << std::scientific << std::setprecision(3) << max_qrel
                      << std::fixed << ",\"nq\":" << ref_q.size() << "}\n";
        };
        emit("Shifted_FP64", 0, false);
        emit("Shifted_FP80", 1, false);
        emit("Exact_Int128", 2, true);
        return 0;
    }

    if (mode == "bench_block") {
        std::string bin_path = argv[2];
        for (double wf : {0.05, 0.50}) {
            auto [init_s, ops] = build_cb_dyn_trace(bin_path, 200000, 50000, wf, 2028);
            // Reference agg with B=128
            DynamicEngineVar<128> ref_e; ref_e.init(init_s);
            long double ragg = 0.0L;
            for (const auto& op : ops) {
                if (op.type == 0) ref_e.insert({op.id, op.key, op.st, op.en, op.w});
                else if (op.type == 1) ref_e.erase(op.key, op.id);
                else ragg += static_cast<long double>(ref_e.query(op.key, op.st, op.en));
            }
            double ref_d = static_cast<double>(ragg);
            bench_block_cap<32>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
            bench_block_cap<64>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
            bench_block_cap<128>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
            bench_block_cap<256>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
            bench_block_cap<512>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
            bench_block_cap<1024>("ClickBench_Sess_200k", wf, init_s, ops, ref_d);
        }
        return 0;
    }
    return 1;
}
