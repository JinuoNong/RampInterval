// ramp_dynamic_bench.cpp — Online Insert/Delete/Query Dynamic Update Crossover Benchmark (e008)
// Compiles: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_dynamic_bench.cpp -o ramp_dynamic_bench
//
// Evaluates 4 exact partitioned interval-overlap engines under mixed INSERT(S) / DELETE(S) / QUERY(R) streams:
//   1) Static_Ramp_BatchRebuild   : O(1) lazy dirty marking per partition; full O(m log m) sorted 4-ramp rebuild on query if dirty
//   2) Dynamic_BlockFenwick_Ramp  : Online B=128 sorted leaf blocks + pure-addition reverse Fenwick over block sums (O(log m + B) upd/qry, 0 rebuild)
//   3) Dynamic_HINT_Incremental   : Hierarchical domain index (m=10) with O(1) slot-tracked bucket append/swap-remove + pre-agg inner counters
//   4) Dynamic_LazyScan           : O(1) unsorted partitioned array + full partition scan per query (strong at tiny m or heavy writes)

#include <algorithm>
#include <array>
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
#include <unordered_map>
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

struct DynOp {
    uint8_t type; // 0 = INSERT, 1 = DELETE, 2 = QUERY
    uint32_t id;  // interval id for INSERT/DELETE, unused for QUERY
    int64_t key;
    int64_t st;
    int64_t en;
    double w;
};

struct RawInterval {
    uint32_t id;
    int64_t key;
    int64_t st;
    int64_t en;
    double w;
};

struct DynWorkload {
    std::string name;
    double write_frac;
    std::vector<RawInterval> init_S;
    std::vector<DynOp> ops;
};

// ============================================================================
// 1. Static_Ramp_BatchRebuild
// ============================================================================
struct BatchRebuildEngine {
    struct Part {
        std::vector<RawInterval> live;
        std::unordered_map<uint32_t, size_t> pos;
        bool dirty = true;
        int64_t t_origin = 0;
        std::vector<int64_t> xc, yc;
        std::vector<long double> swx, swzx, swy, swzy;
    };
    std::unordered_map<int64_t, Part> parts;

    void init(const std::vector<RawInterval>& S0) {
        parts.clear();
        for (const auto& iv : S0) insert(iv);
    }

    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key];
        p.pos[iv.id] = p.live.size();
        p.live.push_back(iv);
        p.dirty = true;
    }

    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key);
        if (it == parts.end()) return;
        auto& p = it->second;
        auto pit = p.pos.find(id);
        if (pit == p.pos.end()) return;
        size_t idx = pit->second;
        size_t last = p.live.size() - 1;
        if (idx != last) {
            p.live[idx] = p.live[last];
            p.pos[p.live[idx].id] = idx;
        }
        p.live.pop_back();
        p.pos.erase(pit);
        p.dirty = true;
    }

    void rebuild_part(Part& p) {
        size_t m = p.live.size();
        p.dirty = false;
        if (m == 0) {
            p.xc.clear(); p.yc.clear();
            p.swx.assign(1, 0.0L); p.swzx.assign(1, 0.0L);
            p.swy.assign(1, 0.0L); p.swzy.assign(1, 0.0L);
            return;
        }
        int64_t orig = p.live[0].st;
        for (size_t i = 1; i < m; ++i) orig = std::min(orig, p.live[i].st);
        p.t_origin = orig;
        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp(m), yp(m);
        for (size_t i = 0; i < m; ++i) {
            xp[i] = {p.live[i].st - orig, p.live[i].w};
            yp[i] = {p.live[i].en - orig, p.live[i].w};
        }
        std::sort(xp.begin(), xp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
        std::sort(yp.begin(), yp.end(), [](const Pt& a, const Pt& b) { return a.z < b.z; });
        p.xc.resize(m); p.yc.resize(m);
        p.swx.resize(m + 1); p.swzx.resize(m + 1); p.swy.resize(m + 1); p.swzy.resize(m + 1);
        p.swx[m] = 0.0L; p.swzx[m] = 0.0L; p.swy[m] = 0.0L; p.swzy[m] = 0.0L;
        for (size_t i = m; i-- > 0;) {
            p.xc[i] = xp[i].z;
            p.swx[i] = p.swx[i + 1] + static_cast<long double>(xp[i].w);
            p.swzx[i] = p.swzx[i + 1] + static_cast<long double>(xp[i].w) * static_cast<long double>(xp[i].z);
            p.yc[i] = yp[i].z;
            p.swy[i] = p.swy[i + 1] + static_cast<long double>(yp[i].w);
            p.swzy[i] = p.swzy[i + 1] + static_cast<long double>(yp[i].w) * static_cast<long double>(yp[i].z);
        }
    }

    double query(int64_t key, int64_t rs, int64_t re) {
        if (re <= rs) return 0.0;
        auto it = parts.find(key);
        if (it == parts.end()) return 0.0;
        auto& p = it->second;
        if (p.live.empty()) return 0.0;
        if (p.dirty) rebuild_part(p);
        int64_t A = rs - p.t_origin, Bp = re - p.t_origin;
        auto eval_ramp = [](const std::vector<int64_t>& c, const std::vector<long double>& sw,
                            const std::vector<long double>& swz, int64_t t) -> long double {
            size_t idx = static_cast<size_t>(std::upper_bound(c.begin(), c.end(), t) - c.begin());
            return swz[idx] - static_cast<long double>(t) * sw[idx];
        };
        long double rA = eval_ramp(p.yc, p.swy, p.swzy, A) - eval_ramp(p.xc, p.swx, p.swzx, A);
        long double rB = eval_ramp(p.yc, p.swy, p.swzy, Bp) - eval_ramp(p.xc, p.swx, p.swzx, Bp);
        return static_cast<double>(rA - rB);
    }
};

// ============================================================================
// 2. Dynamic_BlockFenwick_Ramp (Leaf Block Size B=128 + Pure-Addition Reverse Fenwick)
// ============================================================================
struct BlockFenwick1D {
    static constexpr size_t SPLIT_THRESH = 256;
    struct Item {
        int64_t z;
        uint32_t id;
        double w;
        bool operator<(const Item& o) const {
            return (z != o.z) ? (z < o.z) : (id < o.id);
        }
    };
    struct KeyTag {
        int64_t z;
        uint32_t id;
        bool operator<(const KeyTag& o) const {
            return (z != o.z) ? (z < o.z) : (id < o.id);
        }
    };
    struct Block {
        std::vector<Item> items;
        long double sw = 0.0L;
        long double swz = 0.0L;
    };

    std::vector<Block> blks;
    std::vector<int64_t> max_z;
    std::vector<KeyTag> max_key;
    std::vector<long double> rbit_sw, rbit_swz; // 1-based reverse Fenwick (no subtraction)

    void rebuild_meta() {
        size_t K = blks.size();
        max_z.resize(K);
        max_key.resize(K);
        rbit_sw.assign(K + 1, 0.0L);
        rbit_swz.assign(K + 1, 0.0L);
        for (size_t b = 0; b < K; ++b) {
            const auto& back = blks[b].items.back();
            max_z[b] = back.z;
            max_key[b] = {back.z, back.id};
            rbit_sw[b + 1] = blks[b].sw;
            rbit_swz[b + 1] = blks[b].swz;
        }
        // O(K) linear downward reverse-Fenwick propagation (matches rbit_add(i -= lsb(i)))
        for (size_t i = K; i >= 1; --i) {
            size_t p = i - (i & (~i + 1));
            if (p >= 1) {
                rbit_sw[p] += rbit_sw[i];
                rbit_swz[p] += rbit_swz[i];
            }
        }
    }

    void rbit_add(size_t b, long double dw, long double dwz) {
        size_t i = b + 1;
        while (i > 0) {
            rbit_sw[i] += dw;
            rbit_swz[i] += dwz;
            i -= i & (~i + 1);
        }
    }

    std::pair<long double, long double> rbit_suffix(size_t b) const {
        long double sw = 0.0L, swz = 0.0L;
        size_t K = blks.size();
        size_t i = b + 1;
        while (i <= K) {
            sw += rbit_sw[i];
            swz += rbit_swz[i];
            i += i & (~i + 1);
        }
        return {sw, swz};
    }

    void insert(int64_t z, uint32_t id, double w) {
        Item it{z, id, w};
        long double ldw = static_cast<long double>(w);
        long double ldwz = ldw * static_cast<long double>(z);
        if (blks.empty()) {
            Block nb;
            nb.items.push_back(it);
            nb.sw = ldw;
            nb.swz = ldwz;
            blks.push_back(std::move(nb));
            rebuild_meta();
            return;
        }
        KeyTag kt{z, id};
        size_t b = static_cast<size_t>(std::lower_bound(max_key.begin(), max_key.end(), kt) - max_key.begin());
        if (b == blks.size()) b = blks.size() - 1;
        auto& blk = blks[b];
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), it);
        blk.items.insert(pos, it);
        blk.sw += ldw;
        blk.swz += ldwz;
        if (blk.items.size() > SPLIT_THRESH) {
            size_t half = blk.items.size() / 2;
            Block right;
            right.items.assign(blk.items.begin() + static_cast<std::ptrdiff_t>(half), blk.items.end());
            blk.items.resize(half);
            blk.sw = 0.0L; blk.swz = 0.0L;
            for (const auto& x : blk.items) {
                blk.sw += static_cast<long double>(x.w);
                blk.swz += static_cast<long double>(x.w) * static_cast<long double>(x.z);
            }
            for (const auto& x : right.items) {
                right.sw += static_cast<long double>(x.w);
                right.swz += static_cast<long double>(x.w) * static_cast<long double>(x.z);
            }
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
        Item probe{z, id, 0.0};
        auto pos = std::lower_bound(blk.items.begin(), blk.items.end(), probe);
        if (pos == blk.items.end() || pos->z != z || pos->id != id) return;
        long double ldw = static_cast<long double>(pos->w);
        long double ldwz = ldw * static_cast<long double>(pos->z);
        blk.items.erase(pos);
        if (blk.items.empty()) {
            blks.erase(blks.begin() + static_cast<std::ptrdiff_t>(b));
            rebuild_meta();
            return;
        }
        blk.sw -= ldw;
        blk.swz -= ldwz;
        max_z[b] = blk.items.back().z;
        max_key[b] = {blk.items.back().z, blk.items.back().id};
        rbit_add(b, -ldw, -ldwz);
    }

    long double eval_ramp(int64_t t) const {
        if (blks.empty()) return 0.0L;
        size_t b = static_cast<size_t>(std::upper_bound(max_z.begin(), max_z.end(), t) - max_z.begin());
        if (b == blks.size()) return 0.0L;
        const auto& items = blks[b].items;
        Item probe{t, std::numeric_limits<uint32_t>::max(), 0.0};
        size_t idx = static_cast<size_t>(std::upper_bound(items.begin(), items.end(), probe) - items.begin());
        long double sw = 0.0L, swz = 0.0L;
        for (size_t i = idx; i < items.size(); ++i) {
            long double lw = static_cast<long double>(items[i].w);
            sw += lw;
            swz += lw * static_cast<long double>(items[i].z);
        }
        if (b + 1 < blks.size()) {
            auto suf = rbit_suffix(b + 1);
            sw += suf.first;
            swz += suf.second;
        }
        return swz - static_cast<long double>(t) * sw;
    }
};

struct DynamicFenwickRampEngine {
    struct Part {
        bool has_origin = false;
        int64_t t_origin = 0;
        std::unordered_map<uint32_t, RawInterval> live;
        BlockFenwick1D X, Y;
    };
    std::unordered_map<int64_t, Part> parts;

    void init(const std::vector<RawInterval>& S0) {
        parts.clear();
        // Pre-group initial intervals so static origin starts at initial partition min_st (cleanly shifts epoch)
        std::unordered_map<int64_t, std::vector<RawInterval>> grp;
        for (const auto& iv : S0) {
            if (iv.en > iv.st) grp[iv.key].push_back(iv);
        }
        for (const auto& kv : grp) {
            auto& p = parts[kv.first];
            int64_t orig = kv.second[0].st;
            for (const auto& iv : kv.second) orig = std::min(orig, iv.st);
            p.t_origin = orig;
            p.has_origin = true;
            for (const auto& iv : kv.second) {
                p.live[iv.id] = iv;
                p.X.insert(iv.st - orig, iv.id, iv.w);
                p.Y.insert(iv.en - orig, iv.id, iv.w);
            }
        }
    }

    void insert(const RawInterval& iv) {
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
        if (it == parts.end() || it->second.live.empty()) return 0.0;
        const auto& p = it->second;
        int64_t A = rs - p.t_origin, Bp = re - p.t_origin;
        long double rA = p.Y.eval_ramp(A) - p.X.eval_ramp(A);
        long double rB = p.Y.eval_ramp(Bp) - p.X.eval_ramp(Bp);
        return static_cast<double>(rA - rB);
    }
};

// ============================================================================
// 3. Dynamic_HINT_Incremental (SIGMOD'22 M=10 hierarchy + O(1) swap-remove + pre-agg inner counters)
// ============================================================================
struct DynamicHintEngine {
    static constexpr int M = 10;
    struct Item { int64_t st; int64_t en; double w; uint32_t id; };
    struct Bucket {
        std::vector<Item> vec;
        long double sum_w = 0.0L;
        long double sum_wl = 0.0L;
    };
    struct SlotRef {
        uint8_t lv;
        uint8_t kind; // 0 = o_in, 1 = o_out, 2 = r_in, 3 = r_out
        uint16_t bid;
        uint32_t idx;
    };
    struct Part {
        int64_t dom_lo = 0, dom_hi = 1;
        uint64_t span = 1;
        std::vector<std::vector<Bucket>> o_in, o_out, r_in, r_out;
        std::unordered_map<uint32_t, std::vector<SlotRef>> id_slots;
    };
    std::unordered_map<int64_t, Part> parts;

    static inline uint32_t to_q(const Part& p, int64_t v) {
        if (v <= p.dom_lo) return 0U;
        if (v >= p.dom_hi) return (1U << M) - 1U;
        double frac = static_cast<double>(v - p.dom_lo) / static_cast<double>(p.span);
        uint32_t q = static_cast<uint32_t>(frac * static_cast<double>((1U << M) - 1U));
        return std::min<uint32_t>(q, (1U << M) - 1U);
    }

    static std::pair<uint32_t, uint32_t> bucket_bounds(const Part& p, int lv, uint32_t b) {
        uint32_t sh = static_cast<uint32_t>(M - lv);
        uint32_t qb_lo = b << sh;
        uint32_t qb_hi = ((b + 1U) << sh) - 1U;
        (void)p;
        return {qb_lo, qb_hi};
    }

    static std::pair<int64_t, int64_t> q_to_time_bounds(const Part& p, uint32_t qb_lo, uint32_t qb_hi) {
        // An interval quantized to [qs, qe] falls in [qb_lo, qb_hi]; check exact endpoints on boundary buckets
        (void)p; (void)qb_lo; (void)qb_hi;
        return {0, 0};
    }

    void init_from_all(const std::vector<RawInterval>& S0, const std::vector<DynOp>& ops) {
        parts.clear();
        struct Bounds { int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min(); };
        std::unordered_map<int64_t, Bounds> dom;
        for (const auto& iv : S0) {
            auto& b = dom[iv.key];
            b.lo = std::min(b.lo, iv.st);
            b.hi = std::max(b.hi, iv.en);
        }
        for (const auto& op : ops) {
            if (op.type == 0) {
                auto& b = dom[op.key];
                b.lo = std::min(b.lo, op.st);
                b.hi = std::max(b.hi, op.en);
            }
        }
        for (const auto& kv : dom) {
            auto& p = parts[kv.first];
            p.dom_lo = kv.second.lo;
            p.dom_hi = std::max(kv.second.lo + 1, kv.second.hi);
            p.span = static_cast<uint64_t>(p.dom_hi - p.dom_lo);
            p.o_in.resize(M + 1); p.o_out.resize(M + 1);
            p.r_in.resize(M + 1); p.r_out.resize(M + 1);
            for (int lv = 0; lv <= M; ++lv) {
                size_t nb = 1ULL << lv;
                p.o_in[lv].resize(nb); p.o_out[lv].resize(nb);
                p.r_in[lv].resize(nb); p.r_out[lv].resize(nb);
            }
        }
        for (const auto& iv : S0) insert(iv);
    }

    void push_to_bucket(Part& p, uint32_t id, uint8_t lv, uint8_t kind, uint16_t bid, const Item& it) {
        Bucket& bk = (kind == 0) ? p.o_in[lv][bid] : ((kind == 1) ? p.o_out[lv][bid] : ((kind == 2) ? p.r_in[lv][bid] : p.r_out[lv][bid]));
        uint32_t idx = static_cast<uint32_t>(bk.vec.size());
        bk.vec.push_back(it);
        bk.sum_w += static_cast<long double>(it.w);
        bk.sum_wl += static_cast<long double>(it.w) * static_cast<long double>(it.en - it.st);
        p.id_slots[id].push_back({lv, kind, bid, idx});
    }

    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto it_p = parts.find(iv.key);
        if (it_p == parts.end()) return;
        auto& p = it_p->second;
        uint32_t l = to_q(p, iv.st), r = to_q(p, iv.en);
        if (l > r) std::swap(l, r);
        Item item{iv.st, iv.en, iv.w, iv.id};
        uint32_t b_l = l, b_r = r;
        int lv = M;
        while (lv >= 0 && b_l <= b_r) {
            uint32_t ql_anc = l >> (M - lv);
            uint32_t qr_anc = r >> (M - lv);
            if (b_l == b_r) {
                uint8_t k = ((b_l == ql_anc) ? 0 : 2) | ((b_l == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_l), item);
                break;
            }
            if (b_l & 1U) {
                uint8_t k = ((b_l == ql_anc) ? 0 : 2) | ((b_l == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_l), item);
                ++b_l;
            }
            if (!(b_r & 1U)) {
                uint8_t k = ((b_r == ql_anc) ? 0 : 2) | ((b_r == qr_anc) ? 0 : 1);
                push_to_bucket(p, iv.id, static_cast<uint8_t>(lv), k, static_cast<uint16_t>(b_r), item);
                if (b_r == 0) break;
                --b_r;
            }
            b_l >>= 1U; b_r >>= 1U; --lv;
        }
    }

    void erase(int64_t key, uint32_t id) {
        auto it_p = parts.find(key);
        if (it_p == parts.end()) return;
        auto& p = it_p->second;
        auto sit = p.id_slots.find(id);
        if (sit == p.id_slots.end()) return;
        auto slots = std::move(sit->second);
        p.id_slots.erase(sit);
        for (const auto& sr : slots) {
            Bucket& bk = (sr.kind == 0) ? p.o_in[sr.lv][sr.bid]
                       : ((sr.kind == 1) ? p.o_out[sr.lv][sr.bid]
                       : ((sr.kind == 2) ? p.r_in[sr.lv][sr.bid] : p.r_out[sr.lv][sr.bid]));
            size_t idx = sr.idx;
            Item victim = bk.vec[idx];
            bk.sum_w -= static_cast<long double>(victim.w);
            bk.sum_wl -= static_cast<long double>(victim.w) * static_cast<long double>(victim.en - victim.st);
            size_t last = bk.vec.size() - 1;
            if (idx != last) {
                Item moved = bk.vec[last];
                bk.vec[idx] = moved;
                auto mit = p.id_slots.find(moved.id);
                if (mit != p.id_slots.end()) {
                    for (auto& msr : mit->second) {
                        if (msr.lv == sr.lv && msr.kind == sr.kind && msr.bid == sr.bid && msr.idx == last) {
                            msr.idx = static_cast<uint32_t>(idx);
                            break;
                        }
                    }
                }
            }
            bk.vec.pop_back();
        }
    }

    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it_p = parts.find(key);
        if (it_p == parts.end()) return 0.0;
        const auto& p = it_p->second;
        uint32_t ql = to_q(p, rs), qr = to_q(p, re);
        if (ql > qr) std::swap(ql, qr);
        long double acc = 0.0L;
        auto scan_bkt = [&](const Bucket& bk) {
            for (const auto& s : bk.vec) {
                int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
            }
        };

        for (int lv = 0; lv <= M; ++lv) {
            uint32_t sh = static_cast<uint32_t>(M - lv);
            uint32_t f = ql >> sh;
            uint32_t l = qr >> sh;
            uint32_t nb = 1U << lv;
            for (uint32_t b = f; b <= std::min(l, nb - 1U); ++b) {
                if (b == f || b == l) {
                    scan_bkt(p.o_in[lv][b]);
                    scan_bkt(p.o_out[lv][b]);
                } else {
                    uint32_t qb_lo = b << sh;
                    uint32_t qb_hi = ((b + 1U) << sh) - 1U;
                    if (ql < qb_lo && qb_hi < qr) {
                        acc += p.o_in[lv][b].sum_wl;
                    } else {
                        scan_bkt(p.o_in[lv][b]);
                    }
                    scan_bkt(p.o_out[lv][b]);
                }
            }
            if (f < nb) {
                scan_bkt(p.r_in[lv][f]);
                scan_bkt(p.r_out[lv][f]);
            }
        }
        return static_cast<double>(acc);
    }
};

// ============================================================================
// 4. Dynamic_LazyScan (O(1) append/swap-remove per partition + scan on query)
// ============================================================================
struct DynamicLazyScanEngine {
    struct Part {
        std::vector<RawInterval> live;
        std::unordered_map<uint32_t, size_t> pos;
    };
    std::unordered_map<int64_t, Part> parts;

    void init(const std::vector<RawInterval>& S0) {
        parts.clear();
        for (const auto& iv : S0) insert(iv);
    }

    void insert(const RawInterval& iv) {
        if (iv.en <= iv.st) return;
        auto& p = parts[iv.key];
        p.pos[iv.id] = p.live.size();
        p.live.push_back(iv);
    }

    void erase(int64_t key, uint32_t id) {
        auto it = parts.find(key);
        if (it == parts.end()) return;
        auto& p = it->second;
        auto pit = p.pos.find(id);
        if (pit == p.pos.end()) return;
        size_t idx = pit->second;
        size_t last = p.live.size() - 1;
        if (idx != last) {
            p.live[idx] = p.live[last];
            p.pos[p.live[idx].id] = idx;
        }
        p.live.pop_back();
        p.pos.erase(pit);
    }

    double query(int64_t key, int64_t rs, int64_t re) const {
        if (re <= rs) return 0.0;
        auto it = parts.find(key);
        if (it == parts.end()) return 0.0;
        long double acc = 0.0L;
        for (const auto& s : it->second.live) {
            int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
            if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
        }
        return static_cast<double>(acc);
    }
};

// ============================================================================
// Workload Generator & Runner
// ============================================================================
static DynWorkload gen_synth_dyn(const std::string& name, size_t n0, size_t n_ops, int64_t parts,
                                 double target_k, double write_frac, uint64_t seed) {
    DynWorkload wl;
    wl.name = name;
    wl.write_frac = write_frac;
    const int64_t L = 10000;
    const double per_part = static_cast<double>(n0) / static_cast<double>(parts);
    const int64_t span = std::max<int64_t>(1000, static_cast<int64_t>(2.0 * L * per_part / std::max(1.0, target_k)));

    wl.init_S.resize(n0);
    std::vector<RawInterval> alive;
    alive.reserve(n0 + n_ops);
    for (size_t i = 0; i < n0; ++i) {
        uint64_t h1 = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
        int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
        double w = 1.0 + static_cast<double>(h1 & 63ULL);
        RawInterval iv{static_cast<uint32_t>(i), k, st, en, w};
        wl.init_S[i] = iv;
        alive.push_back(iv);
    }

    uint32_t next_id = static_cast<uint32_t>(n0);
    wl.ops.reserve(n_ops);
    uint64_t rng = splitmix64(seed ^ 0xdeadbeefULL);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < write_frac) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0);
            if (do_del && alive.size() > n0 / 2) {
                size_t pick = static_cast<size_t>((rng >> 32) % alive.size());
                RawInterval vic = alive[pick];
                alive[pick] = alive.back();
                alive.pop_back();
                wl.ops.push_back({1, vic.id, vic.key, 0, 0, 0.0});
            } else {
                uint64_t h1 = splitmix64(rng ^ 0x123456789abcdef0ULL);
                uint64_t h2 = splitmix64(rng ^ 0xfedcba9876543210ULL);
                int64_t k = static_cast<int64_t>(h1 % static_cast<uint64_t>(parts));
                int64_t st = 1700000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
                int64_t en = st + 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * L));
                double w = 1.0 + static_cast<double>(h1 & 63ULL);
                RawInterval iv{next_id++, k, st, en, w};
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

static DynWorkload build_trace_from_binary(const std::string& path, const std::string& name,
                                           size_t n0, size_t n_ops, double write_frac, uint64_t seed) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    uint64_t ns = 0, nr = 0;
    ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
    ifs.read(reinterpret_cast<char*>(&nr), sizeof(nr));
    std::vector<int64_t> s_k(ns), s_st(ns), s_en(ns), r_k(nr), r_st(nr), r_en(nr);
    std::vector<double> s_w(ns);
    ifs.read(reinterpret_cast<char*>(s_k.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(s_st.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(s_en.data()), ns * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(s_w.data()), ns * sizeof(double));
    ifs.read(reinterpret_cast<char*>(r_k.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(r_st.data()), nr * sizeof(int64_t));
    ifs.read(reinterpret_cast<char*>(r_en.data()), nr * sizeof(int64_t));

    if (ns < n0 + 1000) throw std::runtime_error("Insufficient intervals in binary for dynamic trace");
    DynWorkload wl;
    wl.name = name;
    wl.write_frac = write_frac;
    wl.init_S.reserve(n0);
    std::vector<RawInterval> alive;
    alive.reserve(n0 + n_ops);
    for (size_t i = 0; i < n0; ++i) {
        RawInterval iv{static_cast<uint32_t>(i), s_k[i], s_st[i], s_en[i], s_w[i]};
        wl.init_S.push_back(iv);
        alive.push_back(iv);
    }
    size_t pool_cursor = n0;
    uint32_t next_id = static_cast<uint32_t>(n0);
    size_t q_cursor = 0;
    uint64_t rng = splitmix64(seed);
    wl.ops.reserve(n_ops);
    for (size_t i = 0; i < n_ops; ++i) {
        rng = splitmix64(rng + i);
        double u = static_cast<double>(rng & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        if (u < write_frac) {
            bool do_del = (!alive.empty()) && (((rng >> 25) & 1ULL) != 0) && (alive.size() > n0 / 2);
            if (do_del) {
                size_t pick = static_cast<size_t>((rng >> 32) % alive.size());
                RawInterval vic = alive[pick];
                alive[pick] = alive.back();
                alive.pop_back();
                wl.ops.push_back({1, vic.id, vic.key, 0, 0, 0.0});
            } else {
                size_t src = pool_cursor % ns;
                pool_cursor++;
                RawInterval iv{next_id++, s_k[src], s_st[src], s_en[src], s_w[src]};
                alive.push_back(iv);
                wl.ops.push_back({0, iv.id, iv.key, iv.st, iv.en, iv.w});
            }
        } else {
            size_t qi = q_cursor % nr;
            q_cursor++;
            wl.ops.push_back({2, 0, r_k[qi], r_st[qi], r_en[qi], 0.0});
        }
    }
    return wl;
}

template <typename Engine>
static std::tuple<double, double, uint64_t, double> run_engine(Engine& eng, const std::vector<DynOp>& ops,
                                                                 std::vector<double>* out_q = nullptr, double to_ms = 12000.0) {
    double t0 = now_ms();
    long double agg = 0.0L;
    uint64_t active_q = 0;
    uint64_t n_qry = 0;
    if (out_q) out_q->clear();
    bool timed_out = false;
    for (size_t i = 0; i < ops.size(); ++i) {
        if ((i & 511) == 0 && now_ms() - t0 > to_ms) { timed_out = true; break; }
        const auto& op = ops[i];
        if (op.type == 0) {
            eng.insert({op.id, op.key, op.st, op.en, op.w});
        } else if (op.type == 1) {
            eng.erase(op.key, op.id);
        } else {
            double v = eng.query(op.key, op.st, op.en);
            if (out_q) out_q->push_back(v);
            if (std::abs(v) > 1e-12) active_q++;
            agg += static_cast<long double>(v);
            n_qry++;
        }
    }
    double dt = now_ms() - t0;
    double throughput = (dt > 0.0 && !timed_out) ? (static_cast<double>(ops.size()) / (dt / 1000.0)) : 0.0;
    (void)n_qry;
    return {timed_out ? -dt : dt, static_cast<double>(agg), active_q, throughput};
}

static void assert_vec_parity(const std::string& tag, const std::vector<double>& ref, const std::vector<double>& got) {
    if (ref.size() != got.size()) throw std::runtime_error(tag + " query count mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        double rel = std::abs(ref[i] - got[i]) / (1.0 + std::abs(ref[i]));
        if (rel > 1e-8) {
            std::ostringstream oss;
            oss << std::setprecision(15) << tag << " mismatch at q#" << i << ": ref=" << ref[i] << " got=" << got[i] << " rel=" << rel;
            throw std::runtime_error(oss.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "--self-test";
    if (mode == "--self-test") {
        // Test across dense & duplicate-heavy mixed insert/delete/query trace + negative control!
        for (int trial = 0; trial < 10; ++trial) {
            auto wl = gen_synth_dyn("selftest", 1500, 4000, 4, 24.0, 0.35, 100 + trial);
            BatchRebuildEngine e1; e1.init(wl.init_S);
            DynamicFenwickRampEngine e2; e2.init(wl.init_S);
            DynamicHintEngine e3; e3.init_from_all(wl.init_S, wl.ops);
            DynamicLazyScanEngine e4; e4.init(wl.init_S);
            std::vector<double> q1, q2, q3, q4;
            run_engine(e1, wl.ops, &q1, 60000.0);
            run_engine(e2, wl.ops, &q2, 60000.0);
            run_engine(e3, wl.ops, &q3, 60000.0);
            run_engine(e4, wl.ops, &q4, 60000.0);
            assert_vec_parity("BatchRebuild vs LazyScan", q4, q1);
            assert_vec_parity("BlockFenwick_Ramp vs LazyScan", q4, q2);
            assert_vec_parity("Dynamic_HINT vs LazyScan", q4, q3);
        }
        // Verify O(K) linear reverse-Fenwick rebuild matches element-wise rbit_add for K=1..300
        for (size_t K = 1; K <= 300; K += (K < 32 ? 1 : 27)) {
            BlockFenwick1D bf_lin;
            std::vector<long double> ref_sw(K + 1, 0.0L), ref_swz(K + 1, 0.0L);
            for (size_t b = 0; b < K; ++b) {
                BlockFenwick1D::Block blk;
                int64_t zz = static_cast<int64_t>(b * 10 + 5);
                double ww = static_cast<double>(b + 1);
                blk.items.push_back({zz, static_cast<uint32_t>(b), ww});
                blk.sw = static_cast<long double>(ww);
                blk.swz = blk.sw * static_cast<long double>(zz);
                bf_lin.blks.push_back(std::move(blk));
                for (size_t i = b + 1; i > 0; i -= i & (~i + 1)) {
                    ref_sw[i] += bf_lin.blks[b].sw;
                    ref_swz[i] += bf_lin.blks[b].swz;
                }
            }
            bf_lin.rebuild_meta();
            for (size_t i = 1; i <= K; ++i) {
                if (bf_lin.rbit_sw[i] != ref_sw[i] || bf_lin.rbit_swz[i] != ref_swz[i]) {
                    throw std::runtime_error("O(K) linear reverse-Fenwick parity mismatch!");
                }
            }
        }
        // Negative control: dropping an op must fail parity
        auto wl0 = gen_synth_dyn("neg", 500, 1000, 2, 16.0, 0.2, 999);
        DynamicFenwickRampEngine ef; ef.init(wl0.init_S);
        DynamicLazyScanEngine el; el.init(wl0.init_S);
        std::vector<double> qa, qb;
        run_engine(ef, wl0.ops, &qa);
        auto broken = wl0.ops;
        for (auto& o : broken) if (o.type == 0) { o.w += 10.0; break; }
        run_engine(el, broken, &qb);
        bool caught = false;
        try { assert_vec_parity("neg_ctrl", qb, qa); } catch (const std::exception&) { caught = true; }
        if (!caught) throw std::runtime_error("Negative control failed to catch perturbation!");
        std::cout << "[SELF-TEST] PASS: 10 trials x 4 dynamic engines (per-query max_rel <= 1e-8) + neg ctrl.\n";
        return 0;
    }

    if (mode == "bench") {
        std::string bin_path = (argc >= 3) ? argv[2] : "NONE";
        std::vector<double> wfs = {0.0, 0.001, 0.01, 0.05, 0.20, 0.50, 0.90, 0.98, 0.995};
        auto run_suite = [&](const std::string& ds_name, auto gen_fn) {
            for (double wf : wfs) {
                DynWorkload wl = gen_fn(wf);
                // 4 engines; take median of 3 runs (1 warmup inside loop or re-init each run cleanly)
                auto bench_arm = [&](const std::string& arm, int which) {
                    std::vector<double> ms_v, thr_v;
                    double last_agg = 0.0;
                    uint64_t last_act = 0;
                    bool any_to = false;
                    for (int rep = 0; rep < 3; ++rep) {
                        double dt = 0.0, agg = 0.0, thr = 0.0; uint64_t act = 0;
                        if (which == 0) {
                            BatchRebuildEngine e; e.init(wl.init_S);
                            std::tie(dt, agg, act, thr) = run_engine(e, wl.ops, nullptr, 12000.0);
                        } else if (which == 1) {
                            DynamicFenwickRampEngine e; e.init(wl.init_S);
                            std::tie(dt, agg, act, thr) = run_engine(e, wl.ops, nullptr, 12000.0);
                        } else if (which == 2) {
                            DynamicHintEngine e; e.init_from_all(wl.init_S, wl.ops);
                            std::tie(dt, agg, act, thr) = run_engine(e, wl.ops, nullptr, 12000.0);
                        } else {
                            DynamicLazyScanEngine e; e.init(wl.init_S);
                            std::tie(dt, agg, act, thr) = run_engine(e, wl.ops, nullptr, 12000.0);
                        }
                        if (dt < 0.0) { any_to = true; ms_v.push_back(-dt); thr_v.push_back(0.0); break; }
                        ms_v.push_back(dt); thr_v.push_back(thr); last_agg = agg; last_act = act;
                    }
                    std::sort(ms_v.begin(), ms_v.end());
                    std::sort(thr_v.begin(), thr_v.end());
                    double med_ms = ms_v[ms_v.size() / 2];
                    double med_thr = thr_v[thr_v.size() / 2];
                    std::cout << std::fixed << std::setprecision(3)
                              << "{\"exp\":\"e008\",\"dataset\":\"" << ds_name << "\""
                              << ",\"write_frac\":" << wf
                              << ",\"arm\":\"" << arm << "\""
                              << ",\"timeout\":" << (any_to ? 1 : 0)
                              << ",\"ms\":" << med_ms
                              << ",\"ops_per_sec\":" << std::setprecision(1) << med_thr
                              << ",\"active_q\":" << last_act
                              << ",\"total_agg\":" << std::setprecision(2) << last_agg
                              << "}\n";
                };
                bench_arm("Static_Ramp_BatchRebuild", 0);
                bench_arm("Dynamic_BlockFenwick_Ramp", 1);
                bench_arm("Dynamic_HINT_Incremental", 2);
                bench_arm("Dynamic_LazyScan", 3);
            }
        };

        run_suite("Synth_Dense64_200k", [&](double wf) {
            return gen_synth_dyn("Synth_Dense64_200k", 200000, 50000, 64, 128.0, wf, 2027);
        });
        if (bin_path != "NONE") {
            run_suite("ClickBench_Sess_200k", [&](double wf) {
                return build_trace_from_binary(bin_path, "ClickBench_Sess_200k", 200000, 50000, wf, 2028);
            });
        }
    }
    return 0;
}

