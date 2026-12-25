// ramp_e018_reviewer_controls.cpp — vldb27_ramp_interval_e018 (CPU Suite)
// Reviewer-requested theoretical contract checks, non-enumerating baselines, and isolation sweeps:
//   Suite A (boundary / --self-test):
//     - Exact boundary equality (L_s == tau, L_r == tau, |r cap s| == tau, degenerate eroded points,
//       touching intervals r_e == s_s), Q4(tau=0) & Q7(0, tau_2) positive-overlap convention,
//       out-of-domain query clamping (|r_s| ~ 10^17) within Prop. 2 FP64 significand contract,
//       signed integer weights (2*m_p*W*Delta_p bound), Q8 [1, L_max] minimax & signed-weight bounds,
//       plus mandatory negative controls (unfiltered L_s < tau phantom & unclamped FP64 overflow).
//   Suite B (dyn_augmap):
//     - Dynamic BlockFenwick (B=128) vs PAM-style Weight-Balanced Augmented Ordered Maps (Dynamic_AugMap_WBT)
//       maintaining identical (M_0, M_1, cnt) endpoint moments on Balanced-64 & Global P=1 (200k -> 2M),
//       reporting untainted 3-run median throughput, exact dynamic RAM, and p50/p99/max update & probe latency.
//   Suite C (offline_tausweep):
//     - Online persistent DurationFenwickRamp (C=1024, unsorted ad-hoc probing) vs 16-thread data-sliced
//       Offline_TauSweep_Ramp (non-enumerating threshold-sorted sweep in O(m_p) working RAM).
//     - cached_tausweep reuses sorted S slices, materializes each batch, checks each qid outside timing.
//   Suite D (coalesce_sweep):
//     - Fixed |S|=2M, |R|=200k, P=64 (m_p=31,250), fixed overlap degree k~256, varying unique-endpoint ratio
//       u/m_p in {0.1%, 1%, 10%, 50%, 100%} across Ramp_ShiftRadix, Ramp_NoCoal, TL_ShiftRadix, SS_HINT_PreAgg, ForwardScan.
//
// Compile: g++ -O3 -march=icelake-server -std=c++17 -pthread -Wall -Wextra -Werror ramp_e018_reviewer_controls.cpp -o ramp_e018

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

namespace {

using i128 = __int128_t;
using f128 = __float128;

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline double now_us() {
    using clk = std::chrono::steady_clock;
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count()) * 1e-3;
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

static double pct_vec(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::min<double>(static_cast<double>(v.size() - 1), std::floor(p * static_cast<double>(v.size()))));
    return v[idx];
}

template <typename MapT>
static size_t umap_mem_bytes(const MapT& mp) {
    return mp.bucket_count() * sizeof(void*) + mp.size() * (sizeof(typename MapT::value_type) + 2 * sizeof(void*));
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
// Common Table Loader & Structs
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

// ============================================================================
// 1. Dynamic BlockFenwick1D (B=128 contiguous leaf blocks + reverse Fenwick)
// ============================================================================
struct RawIv { uint32_t id; int64_t key, st, en; double w; };
struct DynOp { uint8_t type; uint32_t id; int64_t key, st, en; double w; }; // 0=INS, 1=DEL, 2=QRY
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
        AccT swz_rel = AccT(0);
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

    int64_t min_coord() const { return blks.empty() ? 0 : blks.front().items.front().raw_z; }
    int64_t max_coord() const { return blks.empty() ? 0 : blks.back().items.back().raw_z; }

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
            Block nb; nb.items.reserve(SPLIT_THRESH + 2);
            nb.items.push_back(it); nb.sw = aw; nb.swz_rel = awz;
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
            Block right; right.items.reserve(SPLIT_THRESH + 2);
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

// ============================================================================
// 2. PAM-Style Weight-Balanced Augmented Ordered Map (AugMapWBT1D)
//    Maintains exact same (M_0, M_1, cnt) endpoint moments with O(log m_p)
//    worst-case balanced rotations (Nievergelt-Reingold / Blelloch-Sun PPoPP'18
//    weight-balance criterion) and arena-pooled nodes (zero malloc thrashing).
// ============================================================================
// e025 single-thread control. Count only during the separate latency replay.
static bool capacity_control = false;
static bool reserve_extra = false;
static bool profile_growth = false;
static size_t growths = 0;
static void observe_growth(size_t size,size_t capacity){
    if(profile_growth && size==capacity) ++growths;
}

template <typename AccT = long double>
struct AugMapWBT1D {
    struct Node {
        int64_t raw_z = 0;
        uint32_t id = 0;
        uint32_t left = 0;  // 0 = null
        uint32_t right = 0; // 0 = null
        uint32_t sz = 1;
        double w = 0.0;
        AccT sub_sw = AccT(0);
        AccT sub_swz = AccT(0); // sum w * (raw_z - t_origin)
    };

    int64_t t_origin = 0;
    uint32_t root = 0;
    std::vector<Node> pool; // 1-indexed; pool[0] is dummy null sentinel
    std::vector<uint32_t> free_list;

    AugMapWBT1D() {
        pool.resize(1);
        pool[0].sz = 0;
    }

    bool empty() const { return root == 0; }

    size_t mem_bytes() const {
        return pool.capacity() * sizeof(Node) + free_list.capacity() * sizeof(uint32_t);
    }

    void reserve_nodes(size_t n) {
        if (pool.capacity() < n + 2) pool.reserve(n + 2);
    }

    int64_t min_coord() const {
        uint32_t u = root;
        while (u && pool[u].left) u = pool[u].left;
        return u ? pool[u].raw_z : 0;
    }
    int64_t max_coord() const {
        uint32_t u = root;
        while (u && pool[u].right) u = pool[u].right;
        return u ? pool[u].raw_z : 0;
    }

    inline uint32_t alloc_node(int64_t z, uint32_t id, double w) {
        uint32_t idx;
        if (!free_list.empty()) {
            idx = free_list.back();
            free_list.pop_back();
        } else {
            idx = static_cast<uint32_t>(pool.size());
            observe_growth(pool.size(),pool.capacity());
            pool.emplace_back();
        }
        AccT aw = static_cast<AccT>(w);
        AccT awz = aw * static_cast<AccT>(z - t_origin);
        pool[idx] = Node{z, id, 0U, 0U, 1U, w, aw, awz};
        return idx;
    }

    inline void pull(uint32_t u) {
        Node& nd = pool[u];
        const Node& L = pool[nd.left];
        const Node& R = pool[nd.right];
        AccT aw = static_cast<AccT>(nd.w);
        AccT awz = aw * static_cast<AccT>(nd.raw_z - t_origin);
        nd.sz = 1U + L.sz + R.sz;
        nd.sub_sw = aw + L.sub_sw + R.sub_sw;
        nd.sub_swz = awz + L.sub_swz + R.sub_swz;
    }

    inline uint32_t rot_left(uint32_t x) {
        uint32_t y = pool[x].right;
        pool[x].right = pool[y].left;
        pool[y].left = x;
        pull(x);
        pull(y);
        return y;
    }

    inline uint32_t rot_right(uint32_t y) {
        uint32_t x = pool[y].left;
        pool[y].left = pool[x].right;
        pool[x].right = y;
        pull(y);
        pull(x);
        return x;
    }

    // Weight-balanced criterion: (sz(heavy) + 1) > 3 * (sz(light) + 1)
    inline uint32_t balance(uint32_t u) {
        pull(u);
        uint32_t L = pool[u].left, R = pool[u].right;
        uint64_t wl = static_cast<uint64_t>(pool[L].sz) + 1ULL;
        uint64_t wr = static_cast<uint64_t>(pool[R].sz) + 1ULL;
        if (wr > 3ULL * wl) {
            uint32_t rl = pool[R].left, rr = pool[R].right;
            if ((static_cast<uint64_t>(pool[rl].sz) + 1ULL) >= 2ULL * (static_cast<uint64_t>(pool[rr].sz) + 1ULL)) {
                pool[u].right = rot_right(R);
            }
            return rot_left(u);
        }
        if (wl > 3ULL * wr) {
            uint32_t ll = pool[L].left, lr = pool[L].right;
            if ((static_cast<uint64_t>(pool[lr].sz) + 1ULL) >= 2ULL * (static_cast<uint64_t>(pool[ll].sz) + 1ULL)) {
                pool[u].left = rot_left(L);
            }
            return rot_right(u);
        }
        return u;
    }

    static inline bool less_key(int64_t z1, uint32_t id1, int64_t z2, uint32_t id2) {
        return (z1 != z2) ? (z1 < z2) : (id1 < id2);
    }

    uint32_t ins_rec(uint32_t u, int64_t z, uint32_t id, double w) {
        if (u == 0) return alloc_node(z, id, w);
        if (less_key(z, id, pool[u].raw_z, pool[u].id)) {
            pool[u].left = ins_rec(pool[u].left, z, id, w);
        } else {
            pool[u].right = ins_rec(pool[u].right, z, id, w);
        }
        return balance(u);
    }

    uint32_t pop_min(uint32_t u, uint32_t& min_node) {
        if (pool[u].left == 0) {
            min_node = u;
            return pool[u].right;
        }
        pool[u].left = pop_min(pool[u].left, min_node);
        return balance(u);
    }

    uint32_t del_rec(uint32_t u, int64_t z, uint32_t id) {
        if (u == 0) return 0;
        if (less_key(z, id, pool[u].raw_z, pool[u].id)) {
            pool[u].left = del_rec(pool[u].left, z, id);
            return balance(u);
        }
        if (less_key(pool[u].raw_z, pool[u].id, z, id)) {
            pool[u].right = del_rec(pool[u].right, z, id);
            return balance(u);
        }
        uint32_t L = pool[u].left, R = pool[u].right;
        free_list.push_back(u);
        if (R == 0) return L;
        if (L == 0) return R;
        uint32_t succ = 0;
        uint32_t new_r = pop_min(R, succ);
        pool[succ].left = L;
        pool[succ].right = new_r;
        return balance(succ);
    }

    uint32_t build_sorted_rec(const std::vector<std::tuple<int64_t, uint32_t, double>>& arr, size_t lo, size_t hi) {
        if (lo >= hi) return 0;
        size_t mid = lo + ((hi - lo) >> 1);
        uint32_t u = alloc_node(std::get<0>(arr[mid]), std::get<1>(arr[mid]), std::get<2>(arr[mid]));
        pool[u].left = build_sorted_rec(arr, lo, mid);
        pool[u].right = build_sorted_rec(arr, mid + 1, hi);
        pull(u);
        return u;
    }

    void bulk_init(std::vector<std::tuple<int64_t, uint32_t, double>>& items, int64_t orig) {
        t_origin = orig;
        pool.resize(1);
        pool[0].sz = 0; pool[0].sub_sw = AccT(0); pool[0].sub_swz = AccT(0);
        free_list.clear();
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return (std::get<0>(a) != std::get<0>(b)) ? (std::get<0>(a) < std::get<0>(b)) : (std::get<1>(a) < std::get<1>(b));
        });
        reserve_nodes(items.size() + 64 + (reserve_extra ? (items.size()+99)/100 : 0));
        root = build_sorted_rec(items, 0, items.size());
    }

    void reanchor(int64_t new_origin) {
        int64_t delta = new_origin - t_origin;
        if (delta == 0) return;
        t_origin = new_origin;
        if (root == 0) return;
        AccT d_acc = static_cast<AccT>(delta);
        for (size_t i = 1; i < pool.size(); ++i) {
            if (pool[i].sz > 0) pool[i].sub_swz -= d_acc * pool[i].sub_sw;
        }
    }

    void insert(int64_t raw_z, uint32_t id, double w) {
        root = ins_rec(root, raw_z, id, w);
    }

    void erase(int64_t raw_z, uint32_t id) {
        root = del_rec(root, raw_z, id);
    }

    // Strict > t_abs suffix ramp in O(log m_p)
    AccT eval_ramp(int64_t t_abs) const {
        uint32_t u = root;
        AccT sw = AccT(0), swz = AccT(0);
        while (u != 0) {
            const Node& nd = pool[u];
            if (nd.raw_z > t_abs) {
                const Node& R = pool[nd.right];
                AccT aw = static_cast<AccT>(nd.w);
                sw += aw + R.sub_sw;
                swz += aw * static_cast<AccT>(nd.raw_z - t_origin) + R.sub_swz;
                u = nd.left;
            } else {
                u = nd.right;
            }
        }
        return swz - static_cast<AccT>(t_abs - t_origin) * sw;
    }

    std::pair<AccT, uint64_t> eval_suffix_wcnt(int64_t t_abs, bool inclusive_ge) const {
        uint32_t u = root;
        AccT sw = AccT(0);
        uint64_t cnt = 0;
        while (u != 0) {
            const Node& nd = pool[u];
            bool take = inclusive_ge ? (nd.raw_z >= t_abs) : (nd.raw_z > t_abs);
            if (take) {
                const Node& R = pool[nd.right];
                sw += static_cast<AccT>(nd.w) + R.sub_sw;
                cnt += 1ULL + static_cast<uint64_t>(R.sz);
                u = nd.left;
            } else {
                u = nd.right;
            }
        }
        return {sw, cnt};
    }
};

// Generic Dynamic 2-Marginal Ramp Engine parameterized by 1D structure (BlockFenwick1D or AugMapWBT1D)
template <template <typename> class Struct1D, typename AccT = long double>
struct DynamicMarginalRampEngine {
    bool is_q4 = false;
    int64_t tau = 0;
    bool enable_reanchor = true;
    int64_t reanchor_thresh = (1LL << 42);
    size_t reanchor_count = 0;

    struct Part {
        bool has_orig = false;
        int64_t t_origin = 0;
        AccT total_w = AccT(0);
        uint64_t total_cnt = 0;
        std::unordered_map<uint32_t, RawIv> live;
        Struct1D<AccT> X, Y;
    };
    std::unordered_map<int64_t, Part> parts;

    size_t mem_bytes() const {
        size_t tot = umap_mem_bytes(parts);
        for (const auto& kv : parts) {
            tot += umap_mem_bytes(kv.second.live) + kv.second.X.mem_bytes() + kv.second.Y.mem_bytes();
        }
        return tot;
    }

    void init(const std::vector<RawIv>& S0, bool q4_mode, int64_t t_val, bool use_bulk_wbt = false) {
        parts.clear();
        is_q4 = q4_mode; tau = t_val;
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
            p.live.reserve(kv.second.size() * 2);
            if constexpr (std::is_same_v<Struct1D<AccT>, AugMapWBT1D<AccT>>) {
                if (use_bulk_wbt) {
                    std::vector<std::tuple<int64_t, uint32_t, double>> xs, ys;
                    xs.reserve(kv.second.size()); ys.reserve(kv.second.size());
                    for (const auto& iv : kv.second) {
                        p.live[iv.id] = iv;
                        p.total_w += static_cast<AccT>(iv.w);
                        p.total_cnt++;
                        xs.emplace_back(iv.st, iv.id, iv.w);
                        ys.emplace_back(iv.en - tau, iv.id, iv.w);
                    }
                    p.X.bulk_init(xs, orig);
                    p.Y.bulk_init(ys, orig);
                    continue;
                }
            }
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
        } else if (enable_reanchor && p.total_cnt > 0) {
            int64_t new_orig = p.X.min_coord();
            int64_t live_span = p.X.max_coord() - new_orig;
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
        // Domain clamping contract (Prop. 2): clamp probe [rs, re) to [min_X, max_Y + tau)
        int64_t dom_lo = p.X.min_coord();
        int64_t dom_hi = p.Y.max_coord() + tau;
        if (is_q4 && tau > 0) {
            if (re - tau < dom_lo || rs > dom_hi - tau) return {0.0, 0};
        } else {
            if (re <= dom_lo || rs >= dom_hi) return {0.0, 0};
        }
        int64_t crs = std::max(rs, dom_lo);
        int64_t cre = std::min(re, dom_hi);
        if (is_q4 ? (tau > 0 ? cre - crs < tau : cre <= crs) : (cre - crs <= tau)) return {0.0, 0};

        int64_t Bp = cre - tau;
        if (is_q4) {
            bool sgt = (tau == 0);
            auto [yw, ycnt] = p.Y.eval_suffix_wcnt(crs, !sgt);
            auto [xw, xcnt] = p.X.eval_suffix_wcnt(Bp, sgt);
            return {static_cast<double>(yw - xw), ycnt - xcnt};
        }
        AccT v = (p.Y.eval_ramp(crs) - p.X.eval_ramp(crs)) - (p.Y.eval_ramp(Bp) - p.X.eval_ramp(Bp));
        return {static_cast<double>(v), 0ULL};
    }
};

// ============================================================================
// 3. Static Coalesced / Uncoalesced RampNode & DurationFenwickRamp (with Clamping!)
// ============================================================================
template <typename AccT = long double>
struct StaticRampNode {
    int64_t t_origin = 0;
    int64_t dom_min_x = 0, dom_max_y = 0;
    size_t orig_m = 0;
    std::vector<int64_t> x_coord, y_coord;
    std::vector<AccT> sw_x, swz_x, sw_y, swz_y;
    std::vector<uint32_t> cnt_x, cnt_y;

    size_t bytes() const {
        return (x_coord.size() + y_coord.size()) * sizeof(int64_t)
             + (sw_x.size() + swz_x.size() + sw_y.size() + swz_y.size()) * sizeof(AccT)
             + (cnt_x.size() + cnt_y.size()) * sizeof(uint32_t);
    }

    static void build_from_slice(const RawInterval* arr, size_t m, int64_t t_orig, StaticRampNode& nd, bool coalesce = true) {
        nd.t_origin = t_orig;
        nd.orig_m = m;
        nd.x_coord.clear(); nd.y_coord.clear();
        nd.sw_x.clear(); nd.swz_x.clear(); nd.cnt_x.clear();
        nd.sw_y.clear(); nd.swz_y.clear(); nd.cnt_y.clear();
        if (m == 0) return;

        struct Pt { int64_t z; double w; };
        std::vector<Pt> xp(m), yp(m);
        nd.dom_min_x = arr[0].st;
        nd.dom_max_y = arr[0].en;
        for (size_t i = 0; i < m; ++i) {
            if (arr[i].st < nd.dom_min_x) nd.dom_min_x = arr[i].st;
            if (arr[i].en > nd.dom_max_y) nd.dom_max_y = arr[i].en;
            xp[i] = Pt{arr[i].st - t_orig, arr[i].w};
            yp[i] = Pt{arr[i].en - t_orig, arr[i].w};
        }
        auto cmp = [](const Pt& a, const Pt& b) { return a.z < b.z; };
        std::sort(xp.begin(), xp.end(), cmp);
        std::sort(yp.begin(), yp.end(), cmp);

        auto build_side = [&](const std::vector<Pt>& pts, std::vector<int64_t>& coord,
                              std::vector<AccT>& sw, std::vector<AccT>& swz, std::vector<uint32_t>& cnt) {
            std::vector<AccT> gw;
            std::vector<uint32_t> gc;
            coord.reserve(pts.size()); gw.reserve(pts.size()); gc.reserve(pts.size());
            if (coalesce) {
                size_t i = 0, n = pts.size();
                while (i < n) {
                    int64_t z = pts[i].z; AccT s = AccT(0); uint32_t c = 0;
                    while (i < n && pts[i].z == z) { s += static_cast<AccT>(pts[i].w); c++; ++i; }
                    coord.push_back(z); gw.push_back(s); gc.push_back(c);
                }
            } else {
                for (const auto& p : pts) {
                    coord.push_back(p.z); gw.push_back(static_cast<AccT>(p.w)); gc.push_back(1U);
                }
            }
            size_t L = coord.size();
            sw.resize(L + 1); swz.resize(L + 1); cnt.resize(L + 1);
            sw[L] = AccT(0); swz[L] = AccT(0); cnt[L] = 0;
            for (size_t k = L; k-- > 0;) {
                sw[k] = sw[k + 1] + gw[k];
                swz[k] = swz[k + 1] + gw[k] * static_cast<AccT>(coord[k]);
                cnt[k] = cnt[k + 1] + gc[k];
            }
        };
        build_side(xp, nd.x_coord, nd.sw_x, nd.swz_x, nd.cnt_x);
        build_side(yp, nd.y_coord, nd.sw_y, nd.swz_y, nd.cnt_y);
    }

    inline AccT eval_q2(int64_t rs, int64_t re, int64_t tau_r, bool clamp_domain = true) const {
        if (orig_m == 0) return AccT(0);
        if (clamp_domain) {
            if (re <= dom_min_x || rs >= dom_max_y) return AccT(0);
            rs = std::max(rs, dom_min_x);
            re = std::min(re, dom_max_y);
        }
        if (re - rs <= tau_r) return AccT(0);
        int64_t A = rs - t_origin, B = re - t_origin;
        int64_t At = A + tau_r, Bt = B - tau_r;
        size_t iyAt = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), At) - y_coord.begin());
        size_t ixA  = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), A)  - x_coord.begin());
        size_t iyB  = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), B)  - y_coord.begin());
        size_t ixBt = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bt) - x_coord.begin());
        // Short-circuit sentinel k == L where sw == 0 to prevent huge unclamped c * 0 issues in FP
        AccT t1 = (iyAt >= y_coord.size()) ? AccT(0) : (swz_y[iyAt] - static_cast<AccT>(At) * sw_y[iyAt]);
        AccT t2 = (ixA  >= x_coord.size()) ? AccT(0) : (swz_x[ixA]  - static_cast<AccT>(A)  * sw_x[ixA]);
        AccT t3 = (iyB  >= y_coord.size()) ? AccT(0) : (swz_y[iyB]  - static_cast<AccT>(B)  * sw_y[iyB]);
        AccT t4 = (ixBt >= x_coord.size()) ? AccT(0) : (swz_x[ixBt] - static_cast<AccT>(Bt) * sw_x[ixBt]);
        return (t1 - t2) - (t3 - t4);
    }

    inline void eval_q4(int64_t rs, int64_t re, int64_t tau_r, AccT& acc, uint64_t& cnt) const {
        if (orig_m == 0) return;
        if (tau_r == 0) {
            if (re <= dom_min_x || rs >= dom_max_y) return;
            rs = std::max(rs, dom_min_x); re = std::min(re, dom_max_y);
            if (re <= rs) return;
            int64_t A = rs - t_origin, B = re - t_origin;
            size_t iyA = static_cast<size_t>(std::upper_bound(y_coord.begin(), y_coord.end(), A) - y_coord.begin());
            size_t ixB = static_cast<size_t>(std::lower_bound(x_coord.begin(), x_coord.end(), B) - x_coord.begin());
            acc += sw_y[iyA] - sw_x[ixB];
            cnt += static_cast<uint64_t>(cnt_y[iyA] - cnt_x[ixB]);
        } else {
            if (re - tau_r < dom_min_x || rs + tau_r > dom_max_y) return;
            rs = std::max(rs, dom_min_x); re = std::min(re, dom_max_y);
            if (re - rs < tau_r) return;
            int64_t A = rs - t_origin, B = re - t_origin;
            int64_t At = A + tau_r, Bt = B - tau_r;
            size_t iyAt = static_cast<size_t>(std::lower_bound(y_coord.begin(), y_coord.end(), At) - y_coord.begin());
            size_t ixBt = static_cast<size_t>(std::upper_bound(x_coord.begin(), x_coord.end(), Bt) - x_coord.begin());
            acc += sw_y[iyAt] - sw_x[ixBt];
            cnt += static_cast<uint64_t>(cnt_y[iyAt] - cnt_x[ixBt]);
        }
    }
};

struct DurationFenwickRamp {
    size_t C = 1024, m = 0, G = 0;
    int64_t t_origin = 0, min_len = 0, max_len = 0;
    std::vector<RawInterval> by_len;
    std::vector<int64_t> slab_min_len;
    StaticRampNode<long double> root;
    std::vector<StaticRampNode<long double>> bit;
    size_t peak_build_bytes = 0;

    size_t persistent_bytes() const {
        size_t tot = by_len.size() * sizeof(RawInterval) + slab_min_len.size() * sizeof(int64_t) + root.bytes();
        for (size_t j = 1; j <= G; ++j) tot += bit[j].bytes();
        return tot;
    }

    void build(ThreadPool* pool_ptr, const std::vector<RawInterval>& src, size_t slab_C) {
        C = std::max<size_t>(1, slab_C);
        m = src.size();
        by_len = src;
        slab_min_len.clear(); bit.clear(); G = 0; peak_build_bytes = 0;
        if (m == 0) return;

        t_origin = src[0].st;
        for (size_t i = 1; i < m; ++i) if (src[i].st < t_origin) t_origin = src[i].st;
        std::sort(by_len.begin(), by_len.end(), [](const RawInterval& a, const RawInterval& b) {
            int64_t la = a.len(), lb = b.len();
            return (la != lb) ? (la > lb) : (a.st < b.st);
        });
        max_len = by_len.front().len();
        min_len = by_len.back().len();

        if (m <= C) {
            StaticRampNode<long double>::build_from_slice(by_len.data(), m, t_origin, root);
            peak_build_bytes = persistent_bytes() + 2 * m * 16;
            return;
        }
        G = (m + C - 1) / C;
        slab_min_len.resize(G + 1, 0);
        for (size_t g = 1; g <= G; ++g) slab_min_len[g] = by_len[std::min(m, g * C) - 1].len();
        bit.resize(G + 1);

        struct BuildJob { size_t idx, beg, len; };
        std::vector<BuildJob> jobs; jobs.reserve(G + 1);
        jobs.push_back(BuildJob{0, 0, m});
        for (size_t j = 1; j <= G; ++j) {
            size_t lsb = j & (~j + 1);
            size_t beg = (j - lsb) * C, end = std::min(m, j * C);
            jobs.push_back(BuildJob{j, beg, end - beg});
        }
        std::sort(jobs.begin(), jobs.end(), [](const BuildJob& a, const BuildJob& b) { return a.len > b.len; });
        int nt = (pool_ptr != nullptr && pool_ptr->size() > 1 && m >= 16384) ? pool_ptr->size() : 1;
        size_t scratch_est = 0;
        for (int k = 0; k < std::min<int>(nt, static_cast<int>(jobs.size())); ++k) scratch_est += jobs[static_cast<size_t>(k)].len * 32;

        if (nt > 1) {
            std::atomic<size_t> next_job{0};
            pool_ptr->run([&](int) {
                while (true) {
                    size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= jobs.size()) break;
                    const auto& jb = jobs[ji];
                    if (jb.idx == 0) StaticRampNode<long double>::build_from_slice(by_len.data(), m, t_origin, root);
                    else StaticRampNode<long double>::build_from_slice(by_len.data() + jb.beg, jb.len, t_origin, bit[jb.idx]);
                }
            });
        } else {
            for (const auto& jb : jobs) {
                if (jb.idx == 0) StaticRampNode<long double>::build_from_slice(by_len.data(), m, t_origin, root);
                else StaticRampNode<long double>::build_from_slice(by_len.data() + jb.beg, jb.len, t_origin, bit[jb.idx]);
            }
        }
        peak_build_bytes = persistent_bytes() + scratch_est;
    }

    inline size_t find_prefix_count(int64_t tau_r, bool strict) const {
        if (m == 0) return 0;
        if (strict ? (min_len > tau_r) : (min_len >= tau_r)) return m;
        if (strict ? (max_len <= tau_r) : (max_len < tau_r)) return 0;
        if (G == 0) {
            size_t lo = 0, hi = m;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (strict ? (by_len[mid].len() > tau_r) : (by_len[mid].len() >= tau_r)) lo = mid + 1; else hi = mid;
            }
            return lo;
        }
        size_t lo = 1, hi = G;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (strict ? (slab_min_len[mid] > tau_r) : (slab_min_len[mid] >= tau_r)) lo = mid + 1; else hi = mid;
        }
        size_t slo = (lo - 1) * C, shi = std::min(m, lo * C);
        while (slo < shi) {
            size_t mid = slo + ((shi - slo) >> 1);
            if (strict ? (by_len[mid].len() > tau_r) : (by_len[mid].len() >= tau_r)) slo = mid + 1; else shi = mid;
        }
        return slo;
    }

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
        for (size_t j = g_full; j > 0; j -= (j & (~j + 1))) acc += bit[j].eval_q2(rs, re, tau_r);
        for (size_t i = g_full * C; i < P; ++i) {
            int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
            if (ov > tau_r) acc += static_cast<long double>(ov - tau_r) * static_cast<long double>(by_len[i].w);
        }
        return acc;
    }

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
                if (ov > 0 && ov >= tau_r) { acc += static_cast<long double>(by_len[i].w); cnt++; }
            }
            return;
        }
        size_t g_full = P / C;
        for (size_t j = g_full; j > 0; j -= (j & (~j + 1))) bit[j].eval_q4(rs, re, tau_r, acc, cnt);
        for (size_t i = g_full * C; i < P; ++i) {
            int64_t ov = std::min(re, by_len[i].en) - std::max(rs, by_len[i].st);
            if (ov > 0 && ov >= tau_r) { acc += static_cast<long double>(by_len[i].w); cnt++; }
        }
    }

    // Unified Q7 band-pass count over positive overlaps: I[|r cap s| > 0 and tau_1 <= |r cap s| < tau_2]
    inline void eval_q7(int64_t rs, int64_t re, int64_t tau1, int64_t tau2, long double& acc, uint64_t& cnt) const {
        if (tau2 <= tau1 || tau2 <= 0) return;
        long double a1 = 0.0L, a2 = 0.0L; uint64_t c1 = 0, c2 = 0;
        eval_q4(rs, re, std::max<int64_t>(0, tau1), a1, c1);
        eval_q4(rs, re, tau2, a2, c2);
        acc += (a1 - a2);
        cnt += (c1 - c2);
    }
};

// ============================================================================
// Suite A: Adversarial Boundary & Mathematical Contract Unit Suite
// ============================================================================
static void run_boundary_contract_suite(bool emit_json) {
    // 1) Boundary equalities (L_s == tau, L_r == tau, |r cap s| == tau, eroded point degeneracy,
    //    touching half-open intervals r_e == s_s, Q4(0), Q7(0, tau_2), signed weights)
    std::vector<RawInterval> S = {
        {10, 15,  7.0},   // len = 5 (exact L_s == tau for tau=5)
        {10, 14, -3.0},   // len = 4 (L_s == tau - 1)
        {10, 16, 11.0},   // len = 6 (L_s == tau + 1)
        {15, 20,  5.0},   // touches [10, 15) at 15!
        {5,  10,  9.0},   // touches [10, 15) at 10!
        {12, 17, -4.0},   // overlaps [10, 15) by 3
        {10, 20, 13.0},   // overlaps [10, 15) by 5 == tau!
        {0,  30,  2.0},   // covers all
        {22, 23,  8.0},   // len = 1 (minimum tick)
    };
    for (size_t i = 0; i < 600; ++i) {
        uint64_t h1 = splitmix64(202701ULL + i);
        uint64_t h2 = splitmix64(202702ULL + i);
        int64_t st = static_cast<int64_t>(h1 % 120ULL) - 20LL;
        int64_t len = 1 + static_cast<int64_t>(h2 % 25ULL);
        int64_t w_int = static_cast<int64_t>((h1 >> 16) % 41ULL) - 20LL;
        if (w_int == 0) w_int = 1;
        S.push_back(RawInterval{st, st + len, static_cast<double>(w_int)});
    }

    std::vector<std::pair<int64_t, int64_t>> R = {
        {10, 15}, // exact L_r == 5 (eroded point A == B_5 == 10!)
        {10, 14}, // L_r == 4 < 5
        {10, 16}, // L_r == 6 > 5
        {15, 20}, // touches [10, 15)
        {5,  15}, // overlaps [10, 15) by 5 == tau
        {22, 23}, // 1-tick exact match
        {-1000, 1000}, // wide cover
        {-500, -100},  // completely left disjoint
        {500, 900},    // completely right disjoint
    };
    for (size_t i = 0; i < 400; ++i) {
        uint64_t h1 = splitmix64(99001ULL + i);
        int64_t rs = static_cast<int64_t>(h1 % 160ULL) - 40LL;
        int64_t rl = 1 + static_cast<int64_t>((h1 >> 16) % 30ULL);
        R.emplace_back(rs, rs + rl);
    }

    DurationFenwickRamp dfr;
    dfr.build(nullptr, S, 16); // small slab C=16 forces multi-slab Fenwick + intra-slab binary search + residual scan!

    uint64_t total_checks = 0;
    for (int64_t tau : std::initializer_list<int64_t>{0, 1, 5, 12}) {
        // Prepare static warm node, cold support-clipped node, BlockFenwick, and AugMapWBT
        std::vector<RawInterval> s_q2, s_q4;
        std::vector<RawIv> dyn_s;
        for (size_t i = 0; i < S.size(); ++i) {
            if (S[i].len() > tau) s_q2.push_back(S[i]);
            if (tau == 0 ? (S[i].len() > 0) : (S[i].len() >= tau)) s_q4.push_back(S[i]);
            dyn_s.push_back(RawIv{static_cast<uint32_t>(i), 0, S[i].st, S[i].en, S[i].w});
        }
        int64_t orig = S[0].st;
        for (const auto& s : S) orig = std::min(orig, s.st);
        StaticRampNode<long double> warm_q2, warm_q4;
        StaticRampNode<long double>::build_from_slice(s_q2.data(), s_q2.size(), orig, warm_q2);
        StaticRampNode<long double>::build_from_slice(s_q4.data(), s_q4.size(), orig, warm_q4);

        // Cold support-clipped Q4 node (testing degenerate eroded point retention A_min == B'_max!)
        int64_t amin = std::numeric_limits<int64_t>::max(), bpmax = std::numeric_limits<int64_t>::min();
        for (const auto& r : R) {
            int64_t rl = r.second - r.first;
            if (tau == 0 ? (rl <= 0) : (rl < tau)) continue;
            amin = std::min(amin, r.first);
            bpmax = std::max(bpmax, r.second - tau);
        }
        std::vector<RawInterval> cold_s_q4;
        for (const auto& s : S) {
            if (tau == 0 ? (s.len() <= 0) : (s.len() < tau)) continue;
            if (tau == 0 ? (s.st >= bpmax || s.en <= amin) : (s.st > bpmax || (s.en - tau) < amin)) continue;
            // Verify cold ShiftRadix invariant: (s.en - tau) - amin >= 0 ALWAYS!
            if ((s.en - tau) - amin < 0) throw std::runtime_error("Cold ShiftRadix Y_p non-negativity invariant violated!");
            cold_s_q4.push_back(s);
        }
        StaticRampNode<long double> cold_q4;
        StaticRampNode<long double>::build_from_slice(cold_s_q4.data(), cold_s_q4.size(), amin, cold_q4);

        DynamicMarginalRampEngine<BlockFenwick1D, long double> dyn_bf_q2, dyn_bf_q4;
        DynamicMarginalRampEngine<AugMapWBT1D, long double> dyn_wbt_q2, dyn_wbt_q4;
        dyn_bf_q2.init(dyn_s, false, tau); dyn_bf_q4.init(dyn_s, true, tau);
        dyn_wbt_q2.init(dyn_s, false, tau); dyn_wbt_q4.init(dyn_s, true, tau);

        for (const auto& r : R) {
            int64_t rs = r.first, re = r.second;
            i128 ref_q2 = 0, ref_q4_w = 0, ref_q7_w = 0;
            uint64_t ref_q4_c = 0, ref_q7_c = 0;
            int64_t tau2 = tau + 5;
            for (const auto& s : S) {
                int64_t ov = std::max<int64_t>(0, std::min(re, s.en) - std::max(rs, s.st));
                int64_t wi = static_cast<int64_t>(std::llround(s.w));
                if (ov > tau) ref_q2 += static_cast<i128>(ov - tau) * static_cast<i128>(wi);
                if (ov > 0 && ov >= tau) { ref_q4_w += wi; ref_q4_c++; }
                if (ov > 0 && ov >= tau && ov < tau2) { ref_q7_w += wi; ref_q7_c++; }
            }

            long double g_warm_q2 = warm_q2.eval_q2(rs, re, tau);
            long double g_dfr_q2  = dfr.eval_q2(rs, re, tau);
            auto [g_bf_q2, c_bf2]   = dyn_bf_q2.query(0, rs, re); (void)c_bf2;
            auto [g_wbt_q2, c_wb2]  = dyn_wbt_q2.query(0, rs, re); (void)c_wb2;

            long double g_warm_q4 = 0.0L, g_cold_q4 = 0.0L, g_dfr_q4 = 0.0L, g_dfr_q7 = 0.0L;
            uint64_t c_warm_q4 = 0, c_cold_q4 = 0, c_dfr_q4 = 0, c_dfr_q7 = 0;
            warm_q4.eval_q4(rs, re, tau, g_warm_q4, c_warm_q4);
            cold_q4.eval_q4(rs, re, tau, g_cold_q4, c_cold_q4);
            dfr.eval_q4(rs, re, tau, g_dfr_q4, c_dfr_q4);
            dfr.eval_q7(rs, re, tau, tau2, g_dfr_q7, c_dfr_q7);
            auto [g_bf_q4, c_bf_q4]   = dyn_bf_q4.query(0, rs, re);
            auto [g_wbt_q4, c_wbt_q4] = dyn_wbt_q4.query(0, rs, re);

            double eq2 = static_cast<double>(ref_q2);
            double eq4 = static_cast<double>(ref_q4_w);
            double eq7 = static_cast<double>(ref_q7_w);
            if (std::llround(g_warm_q2) != static_cast<int64_t>(ref_q2) ||
                std::llround(g_dfr_q2)  != static_cast<int64_t>(ref_q2) ||
                std::llround(g_bf_q2)   != static_cast<int64_t>(ref_q2) ||
                std::llround(g_wbt_q2)  != static_cast<int64_t>(ref_q2)) {
                throw std::runtime_error("Boundary Q2 mismatch at tau=" + std::to_string(tau) + " expected=" + std::to_string(eq2));
            }
            if (c_warm_q4 != ref_q4_c || c_cold_q4 != ref_q4_c || c_dfr_q4 != ref_q4_c ||
                c_bf_q4 != ref_q4_c || c_wbt_q4 != ref_q4_c ||
                std::llround(g_warm_q4) != static_cast<int64_t>(ref_q4_w) ||
                std::llround(g_cold_q4) != static_cast<int64_t>(ref_q4_w) ||
                std::llround(g_dfr_q4)  != static_cast<int64_t>(ref_q4_w) ||
                std::llround(g_bf_q4)   != static_cast<int64_t>(ref_q4_w) ||
                std::llround(g_wbt_q4)  != static_cast<int64_t>(ref_q4_w)) {
                throw std::runtime_error("Boundary Q4 mismatch at tau=" + std::to_string(tau) + " expected=" + std::to_string(eq4));
            }
            if (c_dfr_q7 != ref_q7_c || std::llround(g_dfr_q7) != static_cast<int64_t>(ref_q7_w)) {
                throw std::runtime_error("Boundary Q7 mismatch at tau=" + std::to_string(tau) + " expected=" + std::to_string(eq7));
            }
            total_checks += 10;
        }
    }

    // 2) Proposition 2 Out-of-Domain Query Clamping & Signed-Weight FP64 Contract (+ Mandatory Negative Control!)
    {
        std::vector<RawInterval> sp;
        const int64_t base = 1000000000LL;
        for (size_t i = 0; i < 1000; ++i) {
            uint64_t h = splitmix64(5555ULL + i);
            int64_t st = base + static_cast<int64_t>(h % 100000ULL);
            int64_t en = st + 1 + static_cast<int64_t>((h >> 20) % 50000ULL);
            int64_t wi = static_cast<int64_t>((h >> 40) % 201ULL) - 100LL;
            if (wi == 0) wi = 7;
            sp.push_back(RawInterval{st, en, static_cast<double>(wi)});
        }
        int64_t orig = sp[0].st;
        for (const auto& s : sp) orig = std::min(orig, s.st);
        StaticRampNode<double> nd64;
        StaticRampNode<double>::build_from_slice(sp.data(), sp.size(), orig, nd64);

        std::vector<std::pair<int64_t, int64_t>> huge_probes = {
            {-100000000000000000LL, base + 75000LL},
            {base + 25000LL,  100000000000000000LL},
            {-100000000000000000LL, 100000000000000000LL},
            {-100000000000000000LL, -90000000000000000LL},
            { 90000000000000000LL,  100000000000000000LL},
        };
        bool unclamped_corrupted = false;
        for (const auto& q : huge_probes) {
            i128 exact = 0;
            for (const auto& s : sp) {
                int64_t ov = std::max<int64_t>(0, std::min(q.second, s.en) - std::max(q.first, s.st));
                exact += static_cast<i128>(ov) * static_cast<i128>(std::llround(s.w));
            }
            double clamped_v = nd64.eval_q2(q.first, q.second, 0, true);
            double unclamped_v = nd64.eval_q2(q.first, q.second, 0, false);
            if (clamped_v != static_cast<double>(exact)) {
                throw std::runtime_error("Prop. 2 Clamped FP64 failed exact integer parity on out-of-domain probe!");
            }
            if (std::abs(unclamped_v - static_cast<double>(exact)) > 1e3) unclamped_corrupted = true;
            total_checks++;
        }
        if (!unclamped_corrupted) {
            throw std::runtime_error("Negative control FAILED: unclamped 10^17 probe did not trigger FP64 c*M_0 loss!");
        }
    }

    // 3) Negative Control #2: Unfiltered short interval L_s < tau produces -1 phantom artifact (Sec. 3.1 Walkthrough)
    {
        std::vector<RawInterval> toy = {{1, 8, 1.0}, {4, 5, 1.0}};
        StaticRampNode<double> unfiltered;
        StaticRampNode<double>::build_from_slice(toy.data(), toy.size(), 1, unfiltered);
        double bad_sum = unfiltered.eval_q2(0, 7, 2, false);
        if (std::abs(bad_sum - 3.0) > 1e-9) {
            throw std::runtime_error("Negative control FAILED: expected phantom corrupted sum 3.0 (4 - 1)!");
        }
        DurationFenwickRamp filtered;
        filtered.build(nullptr, toy, 4);
        if (std::abs(static_cast<double>(filtered.eval_q2(0, 7, 2)) - 4.0) > 1e-9) {
            throw std::runtime_error("Filtered walkthrough failed to return 4.0!");
        }
        total_checks += 2;
    }

    // 4) Q8 Minimax [1, L_max] Tick Guarantee & Non-Negative vs Signed Aggregate Error Bound
    {
        const int64_t Lmax = 100000;
        for (int J : {4, 8, 16, 32}) {
            std::vector<int64_t> knots = {0, 1};
            double log_max = std::log(static_cast<double>(Lmax));
            int gsteps = J - 1;
            for (int j = 1; j <= gsteps; ++j) {
                int64_t kv = static_cast<int64_t>(std::llround(std::exp(log_max * static_cast<double>(j) / static_cast<double>(gsteps))));
                if (kv <= knots.back()) kv = knots.back() + 1;
                knots.push_back(kv);
            }
            int K = static_cast<int>(knots.size()) - 1;
            std::vector<double> slopes(K);
            double min_rat = 1.0;
            for (int j = 0; j < K; ++j) {
                double a = static_cast<double>(knots[j]), b = static_cast<double>(knots[j + 1]);
                slopes[j] = (std::sqrt(b) - std::sqrt(a)) / (b - a);
                if (j >= 1) {
                    double tm = std::sqrt(a * b);
                    double sec = std::sqrt(a) + slopes[j] * (tm - a);
                    min_rat = std::min(min_rat, sec / std::sqrt(tm));
                }
            }
            double c_star = 2.0 / (1.0 + min_rat);
            double eps_bound = (1.0 - min_rat) / (1.0 + min_rat);
            std::vector<double> alphas(K);
            alphas[0] = c_star * slopes[0];
            for (int j = 1; j < K; ++j) alphas[j] = c_star * (slopes[j] - slopes[j - 1]);

            double max_pw_rel = 0.0;
            for (int64_t L : std::initializer_list<int64_t>{1, 2, 3, 7, 50, 999, 12345, Lmax}) {
                double approx = 0.0;
                for (int j = 0; j < K; ++j) if (L > knots[j]) approx += alphas[j] * static_cast<double>(L - knots[j]);
                double rel = std::abs(approx - std::sqrt(static_cast<double>(L))) / std::sqrt(static_cast<double>(L));
                max_pw_rel = std::max(max_pw_rel, rel);
            }
            if (max_pw_rel > eps_bound + 1e-12) {
                throw std::runtime_error("Q8 pointwise minimax bound violated on [1, L_max]!");
            }
            total_checks++;
        }
    }

    if (emit_json) {
        std::cout << "{\"suite\":\"A_Boundary_Contracts\",\"status\":\"PASS\",\"total_assertions\":" << total_checks
                  << ",\"negative_controls_verified\":2}\n" << std::flush;
    }
}

// ============================================================================
// Suite B: Dynamic BlockFenwick vs PAM-Style AugMap_WBT (with Tail Latency!)
// ============================================================================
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

template <typename Engine>
static void bench_dyn_pair(const std::string& dsn, bool is_q4, size_t n0, double wf,
                           const std::string& arm, const DynWL& wl, bool use_bulk,
                           std::vector<double>& ref_q, std::vector<uint64_t>& ref_c, bool set_ref) {
    // Pass 1: Parity + Per-Op Tail Latency Profile (separate from untainted throughput runs)
    std::vector<double> upd_us, qry_us, got_q;
    std::vector<uint64_t> got_c;
    double dyn_mb = 0.0, tot_agg = 0.0;
    {
        Engine eng;
        eng.init(wl.init_S, is_q4, wl.tau, use_bulk);
        growths=0; profile_growth=capacity_control;
        upd_us.reserve(wl.ops.size());
        qry_us.reserve(wl.ops.size());
        for (const auto& op : wl.ops) {
            double t0 = now_us();
            if (op.type == 0) {
                eng.insert({op.id, op.key, op.st, op.en, op.w});
                upd_us.push_back(now_us() - t0);
            } else if (op.type == 1) {
                eng.erase(op.key, op.id);
                upd_us.push_back(now_us() - t0);
            } else {
                auto [v, c] = eng.query(op.key, op.st, op.en);
                qry_us.push_back(now_us() - t0);
                got_q.push_back(v);
                got_c.push_back(c);
                tot_agg += v;
            }
        }
        dyn_mb = static_cast<double>(eng.mem_bytes()) / (1024.0 * 1024.0);
    }
    profile_growth=false;
    if(reserve_extra && growths) throw std::runtime_error("reserve growth during replay");
    if(got_q.size()!=qry_us.size() || qry_us.size()+upd_us.size()!=wl.ops.size() ||
       (!set_ref && (got_c.size()!=ref_c.size() || got_q.size()!=ref_q.size())))
        throw std::runtime_error("dynamic output length");
    for (double v:got_q) if(!std::isfinite(v)) throw std::runtime_error("dynamic nonfinite");
    if (set_ref) {
        ref_q = got_q; ref_c = got_c;
    } else {
        for (size_t i = 0; i < ref_q.size(); ++i) {
            double rel = std::abs(got_q[i] - ref_q[i]) / (1.0 + std::abs(ref_q[i]));
            if ((is_q4 && got_c[i] != ref_c[i]) || rel > 1e-8) {
                throw std::runtime_error("Dynamic parity mismatch between BlockFenwick and AugMap_WBT on " + dsn);
            }
        }
    }

    // Pass 2: Untainted 3-run median wall runtime (zero per-op clock calls)
    std::vector<double> msv;
    for (int rep = 0; rep < 3; ++rep) {
        Engine eng;
        eng.init(wl.init_S, is_q4, wl.tau, use_bulk);
        double t0 = now_ms();
        long double sink = 0.0L;
        for (const auto& op : wl.ops) {
            if (op.type == 0) eng.insert({op.id, op.key, op.st, op.en, op.w});
            else if (op.type == 1) eng.erase(op.key, op.id);
            else { auto [v, c] = eng.query(op.key, op.st, op.en); sink += static_cast<long double>(v) + static_cast<long double>(c); }
        }
        double dt = now_ms() - t0;
        if (sink == -1.23456789e30L) std::cerr << sink;
        msv.push_back(dt);
    }
    double med_ms = med_vec(msv);
    double thr = static_cast<double>(wl.ops.size()) / (med_ms / 1000.0);

    std::cout << std::fixed << std::setprecision(2)
              << "{\"suite\":\"B_Dyn_AugMap\",\"dataset\":\"" << dsn << "\",\"query\":\"" << (is_q4 ? "Q4" : "Q1")
              << "\",\"n0\":" << n0 << ",\"write_frac\":" << wf << ",\"arm\":\"" << arm
              << "\",\"ms\":" << med_ms << ",\"ops_per_sec\":" << std::setprecision(1) << thr
              << ",\"dyn_mb\":" << std::setprecision(2) << dyn_mb
              << ",\"upd_p50_us\":" << std::setprecision(3) << pct_vec(upd_us, 0.50)
              << ",\"upd_p99_us\":" << pct_vec(upd_us, 0.99)
              << ",\"upd_max_us\":" << (upd_us.empty() ? 0.0 : upd_us.back())
              << ",\"qry_p50_us\":" << pct_vec(qry_us, 0.50)
              << ",\"qry_p99_us\":" << pct_vec(qry_us, 0.99)
              << ",\"updates\":" << upd_us.size() << ",\"queries\":" << qry_us.size()
              << ",\"node_pool_growths\":" << growths
              << ",\"times_ms\":[" << std::setprecision(6) << msv[0] << "," << msv[1] << "," << msv[2] << "]"
              << ",\"total_agg\":" << std::setprecision(2) << tot_agg << "}\n" << std::flush;
}

static void run_suite_dyn_augmap(bool smoke_only) {
    std::vector<size_t> sizes = smoke_only ? std::vector<size_t>{50000ULL} : std::vector<size_t>{200000ULL, 500000ULL, 1000000ULL, 2000000ULL};
    if(capacity_control && !smoke_only) sizes={2000000ULL};
    size_t n_ops = smoke_only ? 4000ULL : 20000ULL;
    for (const auto& ds : {"Balanced_Dense64", "SinglePart_P1"}) {
        std::string dsn(ds);
        int64_t parts = (dsn == "Balanced_Dense64") ? 64 : 1;
        double tk = (dsn == "Balanced_Dense64") ? 256.0 : 512.0;
        for (bool is_q4 : {false, true}) {
            int64_t tau = is_q4 ? 3000LL : 0LL;
            for (double wf : {0.10, 0.50}) {
                for (size_t n0 : sizes) {
                    DynWL wl = gen_dyn_wl(dsn, n0, n_ops, parts, tk, wf, tau, is_q4, 808 + n0 + (is_q4 ? 17 : 0));
                    std::vector<double> ref_q; std::vector<uint64_t> ref_c;
                    bench_dyn_pair<DynamicMarginalRampEngine<BlockFenwick1D, long double>>(
                        dsn, is_q4, n0, wf, "Dynamic_BlockFenwick", wl, false, ref_q, ref_c, true);
                    bench_dyn_pair<DynamicMarginalRampEngine<AugMapWBT1D, long double>>(
                        dsn, is_q4, n0, wf, "Dynamic_AugMap_WBT", wl, true, ref_q, ref_c, false);
                    if(capacity_control){
                        reserve_extra=true;
                        bench_dyn_pair<DynamicMarginalRampEngine<AugMapWBT1D, long double>>(
                            dsn, is_q4, n0, wf, "Dynamic_AugMap_Reserved", wl, true, ref_q, ref_c, false);
                        reserve_extra=false;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Suite C: Online DurationFenwickRamp vs 16t Steelman Offline_TauSweep_Ramp
// ============================================================================
struct PartitionedData {
    std::vector<int64_t> keys;
    std::vector<std::vector<RawInterval>> parts;
};

static PartitionedData partition_table_S(const IntervalTable& tbl) {
    struct KRec { int64_t k, st, en; double w; };
    std::vector<KRec> all(tbl.ns);
    for (size_t i = 0; i < tbl.ns; ++i) all[i] = KRec{tbl.s_key[i], tbl.s_st[i], tbl.s_en[i], tbl.s_w[i]};
    std::sort(all.begin(), all.end(), [](const KRec& a, const KRec& b) {
        if (a.k != b.k) return a.k < b.k;
        return (a.st != b.st) ? (a.st < b.st) : (a.en < b.en);
    });
    PartitionedData pd;
    size_t i = 0;
    while (i < all.size()) {
        int64_t k = all[i].k; size_t j = i;
        while (j < all.size() && all[j].k == k) ++j;
        pd.keys.push_back(k);
        std::vector<RawInterval> vec; vec.reserve(j - i);
        for (size_t u = i; u < j; ++u) vec.push_back(RawInterval{all[u].st, all[u].en, all[u].w});
        pd.parts.push_back(std::move(vec));
        i = j;
    }
    return pd;
}

struct CachedComparison {
    size_t checked = 0, active = 0;
    double max_abs = 0, max_scaled = 0;
    void compare(size_t qid, double ref, double got, uint64_t ref_count, uint64_t got_count, bool exact) {
        const double err = std::abs(got - ref);
        const double scaled = err / (1.0 + std::abs(ref));
        if (!std::isfinite(ref) || !std::isfinite(got) || !std::isfinite(err) ||
            ref_count != got_count || (exact ? err != 0.0 : scaled > 1e-7)) {
            std::ostringstream msg;
            msg << std::setprecision(17) << "cached_tausweep mismatch qid=" << qid
                << " dfr=" << ref << " offline=" << got << " counts=" << ref_count << "/" << got_count;
            throw std::runtime_error(msg.str());
        }
        ++checked;
        if (ref != 0.0 || ref_count != 0) ++active;
        max_abs = std::max(max_abs, err);
        max_scaled = std::max(max_scaled, scaled);
    }
};

static void run_offline_tausweep_vs_dfr(ThreadPool& pool, const std::string& ds, IntervalTable tbl,
                                        const std::string& tau_mode, size_t max_q, bool cached = false) {
    if (cached && (tau_mode != "rel" || !tbl.ns || !max_q || max_q > tbl.nr ||
                   max_q > std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("cached_tausweep requires rel thresholds and 0 < max_q <= nR");
    if (tbl.nr > max_q) {
        tbl.nr = max_q;
        tbl.r_key.resize(max_q); tbl.r_st.resize(max_q); tbl.r_en.resize(max_q);
    }
    auto pd = partition_table_S(tbl);
    const size_t P = pd.keys.size();
    const int nt = pool.size();

    std::vector<int64_t> q_taus(tbl.nr);
    if (tau_mode == "e012") {
        long double sum_len = 0.0L;
        for (size_t i = 0; i < tbl.ns; ++i) sum_len += static_cast<long double>(tbl.s_en[i] - tbl.s_st[i]);
        int64_t mean_len = std::max<int64_t>(10, static_cast<int64_t>(sum_len / static_cast<long double>(tbl.ns)));
        for (size_t i = 0; i < tbl.nr; ++i) {
            q_taus[i] = static_cast<int64_t>((splitmix64(9001ULL + i) % static_cast<uint64_t>(mean_len * 3 / 2)) + 1ULL);
        }
    } else {
        for (size_t i = 0; i < tbl.nr; ++i) {
            int64_t rl = tbl.r_en[i] - tbl.r_st[i];
            if (rl <= 2) { q_taus[i] = 1; continue; }
            double frac = 0.05 + 0.75 * (static_cast<double>(splitmix64(424242ULL + i) & 0xFFFFULL) / 65535.0);
            q_taus[i] = std::max<int64_t>(1, std::min<int64_t>(rl - 1, static_cast<int64_t>(std::llround(frac * static_cast<double>(rl)))));
        }
    }

    std::vector<int32_t> q_pid(tbl.nr, -1);
    pool.parallel_for(tbl.nr, [&](int, size_t beg, size_t end) {
        for (size_t ri = beg; ri < end; ++ri) {
            if (P == 1) { q_pid[ri] = (tbl.r_key[ri] == pd.keys[0]) ? 0 : -1; continue; }
            auto it = std::lower_bound(pd.keys.begin(), pd.keys.end(), tbl.r_key[ri]);
            if (it != pd.keys.end() && *it == tbl.r_key[ri]) q_pid[ri] = static_cast<int32_t>(it - pd.keys.begin());
        }
    });

    // 1) Persistent Online DurationFenwickRamp (C=1024)
    double tb0 = now_ms();
    std::vector<DurationFenwickRamp> dfrs(P);
    if (P == 1) {
        dfrs[0].build(&pool, pd.parts[0], 1024);
    } else {
        std::vector<size_t> heavy, light;
        for (size_t p = 0; p < P; ++p) {
            if (pd.parts[p].size() >= 65536) heavy.push_back(p); else light.push_back(p);
        }
        pool.parallel_for(light.size(), [&](int, size_t beg, size_t end) {
            for (size_t i = beg; i < end; ++i) dfrs[light[i]].build(nullptr, pd.parts[light[i]], 1024);
        });
        for (size_t p : heavy) dfrs[p].build(&pool, pd.parts[p], 1024);
    }
    double dfr_build_ms = now_ms() - tb0;
    size_t dfr_idx_bytes = 0, dfr_peak_bytes = 0;
    for (size_t p = 0; p < P; ++p) { dfr_idx_bytes += dfrs[p].persistent_bytes(); dfr_peak_bytes += dfrs[p].peak_build_bytes; }

    // Both plans start from the same partitioned S and probe ids. Cache only S,
    // never a sorted query batch, active endpoint tree, or previous result.
    std::vector<std::vector<RawInterval>> cached_s;
    std::vector<int64_t> origins;
    double offline_build_ms = 0.0;
    bool integral = false;
    if (cached) {
        const double t0 = now_ms();
        const size_t groups = P == 1 ? static_cast<size_t>(nt) : P;
        cached_s.resize(groups);
        origins.resize(groups);
        pool.parallel_for(groups, [&](int, size_t beg, size_t end) {
            for (size_t g = beg; g < end; ++g) {
                const auto& src = pd.parts[P == 1 ? 0 : g];
                const size_t first = P == 1 ? g * src.size() / groups : 0;
                const size_t last = P == 1 ? (g + 1) * src.size() / groups : src.size();
                if (first == last) continue;
                origins[g] = src[first].st; // partition_table_S already orders by start.
                auto& dst = cached_s[g];
                dst.assign(src.begin() + first, src.begin() + last);
                std::sort(dst.begin(), dst.end(), [](const RawInterval& a, const RawInterval& b) {
                    return a.len() > b.len();
                });
            }
        });
        offline_build_ms = now_ms() - t0;
        integral = std::all_of(tbl.s_w.begin(), tbl.s_w.end(), [](double w) { return std::trunc(w) == w; });
    }

    for (bool is_q4 : {false, true}) {
        std::string wname = is_q4 ? "Q4_VARYING_TAU" : "Q2_VARYING_TAU";
        std::vector<double> ref_out(tbl.nr, 0.0);
        std::vector<uint64_t> ref_cnt(tbl.nr, 0ULL);

        auto probe_dfr = [&](bool save_ref) -> double {
            double t0 = now_ms();
            if (cached) {
                ref_out.assign(tbl.nr, 0.0);
                ref_cnt.assign(tbl.nr, 0ULL);
            }
            pool.parallel_for(tbl.nr, [&](int, size_t beg, size_t end) {
                for (size_t ri = beg; ri < end; ++ri) {
                    int32_t pid = q_pid[ri];
                    if (pid < 0) continue;
                    long double acc = 0.0L; uint64_t cnt = 0;
                    if (is_q4) dfrs[pid].eval_q4(tbl.r_st[ri], tbl.r_en[ri], q_taus[ri], acc, cnt);
                    else acc = dfrs[pid].eval_q2(tbl.r_st[ri], tbl.r_en[ri], q_taus[ri]);
                    if (save_ref) { ref_out[ri] = static_cast<double>(acc); ref_cnt[ri] = cnt; }
                }
            });
            return now_ms() - t0;
        };
        std::vector<double> dv;
        if (!cached) {
            (void)probe_dfr(true);
            for (int r = 0; r < 3; ++r) dv.push_back(probe_dfr(false));
        }

        // 2) Steelman 16-Thread Offline_TauSweep_Ramp (non-enumerating threshold-sorted sweep in O(m_p) space!)
        //    Requires full batch of |R| queries upfront.
        //    - If P == 1: splits S into `nt` disjoint slices [s_beg, s_end); each thread sorts its S-slice by L_s desc,
        //      sweeps shared tau_r-sorted queries against a thread-local BlockFenwick1D(X, Y), and sums the `nt` partial results.
        //    - If P > 1: groups queries by partition, sorts each partition's S by L_s desc and R_p by tau_r desc, and sweeps in parallel!
        struct QItem { uint32_t qid; int64_t rs, re, tau; };
        auto run_offline_sweep = [&](std::vector<double>& gout, std::vector<uint64_t>& gcnt, size_t& peak_bytes_out) -> std::pair<double, double> {
            double t0 = now_ms();
            gout.assign(tbl.nr, 0.0);
            gcnt.assign(tbl.nr, 0ULL);
            double sort_ms = 0.0, sweep_ms = 0.0;
            if (P == 1) {
                const auto& S0 = pd.parts[0];
                const size_t m = S0.size();
                std::vector<QItem> qs; qs.reserve(tbl.nr);
                for (size_t ri = 0; ri < tbl.nr; ++ri) {
                    if (q_pid[ri] == 0) qs.push_back(QItem{static_cast<uint32_t>(ri), tbl.r_st[ri], tbl.r_en[ri], q_taus[ri]});
                }
                std::sort(qs.begin(), qs.end(), [](const QItem& a, const QItem& b) { return a.tau > b.tau; });

                std::vector<std::vector<RawInterval>> fresh_slices(cached ? 0 : static_cast<size_t>(nt));
                if (!cached) pool.run([&](int tid) {
                    size_t beg = (static_cast<size_t>(tid) * m) / static_cast<size_t>(nt);
                    size_t end = (static_cast<size_t>(tid + 1) * m) / static_cast<size_t>(nt);
                    auto& sl = fresh_slices[static_cast<size_t>(tid)];
                    sl.assign(S0.begin() + static_cast<std::ptrdiff_t>(beg), S0.begin() + static_cast<std::ptrdiff_t>(end));
                    std::sort(sl.begin(), sl.end(), [](const RawInterval& a, const RawInterval& b) { return a.len() > b.len(); });
                });
                const auto& slices = cached ? cached_s : fresh_slices;
                double t1 = now_ms();
                sort_ms = t1 - t0;

                std::vector<std::vector<double>> loc_out(static_cast<size_t>(nt), std::vector<double>(tbl.nr, 0.0));
                std::vector<std::vector<uint64_t>> loc_cnt(static_cast<size_t>(nt), std::vector<uint64_t>(tbl.nr, 0ULL));
                std::vector<size_t> loc_mem(static_cast<size_t>(nt), 0);

                pool.run([&](int tid) {
                    const auto& sl = slices[static_cast<size_t>(tid)];
                    auto& lo = loc_out[static_cast<size_t>(tid)];
                    auto& lc = loc_cnt[static_cast<size_t>(tid)];
                    if (sl.empty() || qs.empty()) return;
                    int64_t orig = cached ? origins[tid] : sl[0].st;
                    if (!cached) for (const auto& s : sl) orig = std::min(orig, s.st);
                    BlockFenwick1D<long double> bx, by;
                    bx.t_origin = orig; by.t_origin = orig;
                    size_t si = 0;
                    for (const auto& q : qs) {
                        bool strict = (!is_q4) || (q.tau == 0);
                        while (si < sl.size() && (strict ? (sl[si].len() > q.tau) : (sl[si].len() >= q.tau))) {
                            bx.insert(sl[si].st, static_cast<uint32_t>(si), sl[si].w);
                            by.insert(sl[si].en, static_cast<uint32_t>(si), sl[si].w);
                            ++si;
                        }
                        if (si == 0 || (strict ? (q.re - q.rs <= q.tau) : (q.re - q.rs < q.tau))) continue;
                        if (is_q4) {
                            auto [yw, yc] = by.eval_suffix_wcnt(q.rs + q.tau, !strict);
                            auto [xw, xc] = bx.eval_suffix_wcnt(q.re - q.tau, strict);
                            lo[q.qid] = static_cast<double>(yw - xw);
                            lc[q.qid] = yc - xc;
                        } else {
                            long double t1v = by.eval_ramp(q.rs + q.tau);
                            long double t2v = bx.eval_ramp(q.rs);
                            long double t3v = by.eval_ramp(q.re);
                            long double t4v = bx.eval_ramp(q.re - q.tau);
                            lo[q.qid] = static_cast<double>((t1v - t2v) - (t3v - t4v));
                        }
                    }
                    if (!cached) loc_mem[static_cast<size_t>(tid)] = sl.capacity() * sizeof(RawInterval) + bx.mem_bytes() + by.mem_bytes()
                                                      + lo.capacity() * sizeof(double) + (is_q4 ? lc.capacity() * sizeof(uint64_t) : 0);
                });
                pool.parallel_for(tbl.nr, [&](int, size_t beg, size_t end) {
                    for (size_t ri = beg; ri < end; ++ri) {
                        double sv = 0.0; uint64_t sc = 0;
                        for (int tid = 0; tid < nt; ++tid) { sv += loc_out[static_cast<size_t>(tid)][ri]; sc += loc_cnt[static_cast<size_t>(tid)][ri]; }
                        gout[ri] = sv; gcnt[ri] = sc;
                    }
                });
                sweep_ms = now_ms() - t1;
                size_t tot_m = qs.capacity() * sizeof(QItem);
                for (size_t x : loc_mem) tot_m += x;
                peak_bytes_out = tot_m;
            } else {
                std::vector<std::vector<QItem>> pqs(P);
                for (size_t ri = 0; ri < tbl.nr; ++ri) {
                    int32_t pid = q_pid[ri];
                    if (pid >= 0) pqs[static_cast<size_t>(pid)].push_back(QItem{static_cast<uint32_t>(ri), tbl.r_st[ri], tbl.r_en[ri], q_taus[ri]});
                }
                std::vector<std::vector<RawInterval>> fresh_parts;
                if (!cached) fresh_parts = pd.parts;
                const auto& s_sorted = cached ? cached_s : fresh_parts;
                pool.parallel_for(P, [&](int, size_t beg, size_t end) {
                    for (size_t p = beg; p < end; ++p) {
                        if (pqs[p].empty()) continue;
                        std::sort(pqs[p].begin(), pqs[p].end(), [](const QItem& a, const QItem& b) { return a.tau > b.tau; });
                        if (!cached) std::sort(fresh_parts[p].begin(), fresh_parts[p].end(), [](const RawInterval& a, const RawInterval& b) { return a.len() > b.len(); });
                    }
                });
                double t1 = now_ms();
                sort_ms = t1 - t0;
                std::vector<size_t> t_peak(static_cast<size_t>(nt), 0);
                std::atomic<size_t> next_p{0};
                pool.run([&](int tid) {
                    size_t my_max = 0;
                    while (true) {
                        size_t p = next_p.fetch_add(1, std::memory_order_relaxed);
                        if (p >= P) break;
                        if (pqs[p].empty() || s_sorted[p].empty()) continue;
                        const auto& sl = s_sorted[p];
                        int64_t orig = cached ? origins[p] : sl[0].st;
                        if (!cached) for (const auto& s : sl) orig = std::min(orig, s.st);
                        BlockFenwick1D<long double> bx, by;
                        bx.t_origin = orig; by.t_origin = orig;
                        size_t si = 0;
                        for (const auto& q : pqs[p]) {
                            bool strict = (!is_q4) || (q.tau == 0);
                            while (si < sl.size() && (strict ? (sl[si].len() > q.tau) : (sl[si].len() >= q.tau))) {
                                bx.insert(sl[si].st, static_cast<uint32_t>(si), sl[si].w);
                                by.insert(sl[si].en, static_cast<uint32_t>(si), sl[si].w);
                                ++si;
                            }
                            if (si == 0 || (strict ? (q.re - q.rs <= q.tau) : (q.re - q.rs < q.tau))) continue;
                            if (is_q4) {
                                auto [yw, yc] = by.eval_suffix_wcnt(q.rs + q.tau, !strict);
                                auto [xw, xc] = bx.eval_suffix_wcnt(q.re - q.tau, strict);
                                gout[q.qid] = static_cast<double>(yw - xw);
                                gcnt[q.qid] = yc - xc;
                            } else {
                                long double t1v = by.eval_ramp(q.rs + q.tau);
                                long double t2v = bx.eval_ramp(q.rs);
                                long double t3v = by.eval_ramp(q.re);
                                long double t4v = bx.eval_ramp(q.re - q.tau);
                                gout[q.qid] = static_cast<double>((t1v - t2v) - (t3v - t4v));
                            }
                        }
                        if (!cached) my_max = std::max(my_max, bx.mem_bytes() + by.mem_bytes());
                    }
                    t_peak[static_cast<size_t>(tid)] = my_max;
                });
                sweep_ms = now_ms() - t1;
                size_t tot_m = tbl.ns * sizeof(RawInterval) + tbl.nr * sizeof(QItem);
                for (size_t x : t_peak) tot_m += x;
                peak_bytes_out = tot_m;
            }
            return {sort_ms, sweep_ms};
        };

        std::vector<double> sw_out; std::vector<uint64_t> sw_cnt; size_t sw_peak = 0;
        if (cached) {
            sw_out.resize(tbl.nr);
            sw_cnt.resize(tbl.nr);
            std::vector<double> offline, query_sort, sweep;
            CachedComparison parity;
            constexpr int reps = 3;
            double warm_dfr = 0, warm_offline = 0;
            for (int rep = 0; rep <= reps; ++rep) {
                // Equal-sized reusable output buffers. Both timers include clearing
                // and filling them, including zero answers. No parity work is timed.
                double dt = 0, ot = 0, st = 0;
                auto run_dfr = [&]() { dt = probe_dfr(true); };
                auto run_cached = [&]() {
                    const double t0 = now_ms();
                    st = run_offline_sweep(sw_out, sw_cnt, sw_peak).first;
                    ot = now_ms() - t0; // includes per-batch scratch lifetime and P=1 reduction
                };
                if (rep % 2 == 0) { run_dfr(); run_cached(); }
                else { run_cached(); run_dfr(); }
                for (size_t i = 0; i < tbl.nr; ++i)
                    parity.compare(i, ref_out[i], sw_out[i], ref_cnt[i], sw_cnt[i], integral);
                if (rep == 0) { warm_dfr = dt; warm_offline = ot; continue; }
                dv.push_back(dt);
                offline.push_back(ot);
                query_sort.push_back(st);
                sweep.push_back(ot - st);
            }
            const double dp = med_vec(dv), op = med_vec(offline);
            const double savings = op - dp;
            const double setup_delta = dfr_build_ms - offline_build_ms;
            if (parity.checked != tbl.nr * (reps + 1) || !(dp > 0 && op > 0))
                throw std::runtime_error("Incomplete cached_tausweep measurement");
            std::cout << std::setprecision(15)
                      << "{\"suite\":\"C_Cached_TauSweep\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                      << "\",\"tau_mode\":\"rel\",\"threads\":" << nt << ",\"P\":" << P
                      << ",\"nS\":" << tbl.ns << ",\"nR\":" << tbl.nr << ",\"slab_C\":1024"
                      << ",\"warmups\":1,\"repetitions\":" << reps << ",\"first_arm\":[\"offline\",\"dfr\",\"offline\"]"
                      << ",\"dfr_build_ms\":" << dfr_build_ms << ",\"offline_build_ms\":" << offline_build_ms
                      << ",\"dfr_warmup_ms\":" << warm_dfr << ",\"offline_warmup_ms\":" << warm_offline
                      << ",\"dfr_probe_ms\":" << dp << ",\"offline_sweep_total_ms\":" << op
                      << ",\"offline_query_sort_ms\":" << med_vec(query_sort) << ",\"offline_exec_ms\":" << med_vec(sweep)
                      << ",\"dfr_first_batch_ms\":" << dfr_build_ms + dp << ",\"offline_first_batch_ms\":" << offline_build_ms + op
                      << ",\"online_probe_speedup_vs_offline\":" << op / dp
                      << ",\"amortize_batches\":";
            if (savings > 0) std::cout << std::max(0.0, setup_delta / savings);
            else std::cout << "null";
            auto raw = [](const char* name, const std::vector<double>& times) {
                std::cout << ",\"" << name << "\":[";
                for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
                std::cout << "]";
            };
            raw("dfr_probe_raw_ms", dv);
            raw("offline_sweep_raw_ms", offline);
            raw("offline_query_sort_raw_ms", query_sort);
            raw("offline_exec_raw_ms", sweep);
            std::cout << ",\"checked_qids_including_warmup\":" << parity.checked
                      << ",\"active_q\":" << parity.active / (reps + 1)
                      << ",\"integral_weights\":" << (integral ? "true" : "false")
                      << ",\"max_abs_err\":" << parity.max_abs << ",\"max_scaled_err\":" << parity.max_scaled
                      << ",\"status\":\"PASS\"}\n" << std::flush;
            continue;
        }
        const double dfr_probe_ms = med_vec(dv);
        (void)run_offline_sweep(sw_out, sw_cnt, sw_peak);
        for (size_t ri = 0; ri < tbl.nr; ++ri) {
            double rel = std::abs(sw_out[ri] - ref_out[ri]) / (1.0 + std::abs(ref_out[ri]));
            if ((is_q4 && sw_cnt[ri] != ref_cnt[ri]) || rel > 1e-7) {
                throw std::runtime_error("Offline_TauSweep parity mismatch vs DurationFenwickRamp on " + ds + " q=" + std::to_string(ri));
            }
        }
        std::vector<double> sv_tot, sv_srt, sv_swp;
        for (int r = 0; r < 3; ++r) {
            auto [sm, wm] = run_offline_sweep(sw_out, sw_cnt, sw_peak);
            sv_srt.push_back(sm); sv_swp.push_back(wm); sv_tot.push_back(sm + wm);
        }
        double off_tot = med_vec(sv_tot);
        double breakeven_batches = (off_tot > dfr_probe_ms) ? (dfr_build_ms / (off_tot - dfr_probe_ms)) : -1.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "{\"suite\":\"C_Offline_TauSweep\",\"dataset\":\"" << ds << "\",\"workload\":\"" << wname
                  << "\",\"tau_mode\":\"" << tau_mode << "\",\"nS\":" << tbl.ns << ",\"nR\":" << tbl.nr
                  << ",\"dfr_build_ms\":" << dfr_build_ms << ",\"dfr_probe_ms\":" << dfr_probe_ms
                  << ",\"dfr_idx_mb\":" << (static_cast<double>(dfr_idx_bytes) / (1024.0 * 1024.0))
                  << ",\"dfr_peak_mb\":" << (static_cast<double>(dfr_peak_bytes) / (1024.0 * 1024.0))
                  << ",\"offline_sweep_total_ms\":" << off_tot
                  << ",\"offline_sort_ms\":" << med_vec(sv_srt) << ",\"offline_exec_ms\":" << med_vec(sv_swp)
                  << ",\"offline_peak_mb\":" << (static_cast<double>(sw_peak) / (1024.0 * 1024.0))
                  << ",\"online_probe_speedup_vs_offline\":" << (off_tot / std::max(0.001, dfr_probe_ms))
                  << ",\"amortize_batches\":" << breakeven_batches << "}\n" << std::flush;
    }
}

// ============================================================================
// Suite D: Coalescing-Ratio Isolation Sweep (Fixed |S|=2M, |R|=200k, P=64, k~256)
// ============================================================================
static IntervalTable gen_coalesce_table(size_t nS, size_t nR, size_t parts, double target_k, double u_ratio, uint64_t seed) {
    IntervalTable tbl;
    tbl.ns = nS; tbl.nr = nR;
    tbl.s_key.resize(nS); tbl.s_st.resize(nS); tbl.s_en.resize(nS); tbl.s_w.resize(nS);
    tbl.r_key.resize(nR); tbl.r_st.resize(nR); tbl.r_en.resize(nR);
    const size_t m_p = nS / parts;
    const int64_t span = 2000000000LL;
    // E[|r| + |s|] = 2 * mean_L -> E[k] = m_p * (2 * mean_L) / span = target_k
    const int64_t mean_L = std::max<int64_t>(1000, static_cast<int64_t>(static_cast<double>(span) * target_k / (2.0 * static_cast<double>(m_p))));
    const size_t U = std::max<size_t>(4, std::min<size_t>(m_p, static_cast<size_t>(std::llround(u_ratio * static_cast<double>(m_p)))));

    // Pre-generate U distinct start ticks and U distinct end ticks per partition with identical duration distribution!
    std::vector<std::vector<std::pair<int64_t, int64_t>>> templates(parts, std::vector<std::pair<int64_t, int64_t>>(U));
    for (size_t p = 0; p < parts; ++p) {
        for (size_t g = 0; g < U; ++g) {
            uint64_t h1 = splitmix64(seed ^ (p * 1000003ULL + g * 0x9e3779b97f4a7c15ULL));
            uint64_t h2 = splitmix64(seed ^ (p * 1000003ULL + g * 0xbf58476d1ce4e5b9ULL));
            // Stride + jitter guarantees all U starts and U ends are strictly distinct while spanning [0, span) uniformly
            int64_t slot_w = std::max<int64_t>(4, span / static_cast<int64_t>(U));
            int64_t st = 1700000000000LL + static_cast<int64_t>(g) * slot_w + static_cast<int64_t>(h1 % static_cast<uint64_t>(slot_w - 1));
            int64_t dur = 1 + static_cast<int64_t>(h2 % static_cast<uint64_t>(2 * mean_L));
            int64_t en = st + dur;
            templates[p][g] = {st, en};
        }
    }

    for (size_t i = 0; i < nS; ++i) {
        size_t p = i % parts;
        size_t ord = i / parts;
        size_t g = ord % U;
        uint64_t hw = splitmix64((seed + 33) ^ i);
        tbl.s_key[i] = static_cast<int64_t>(p);
        tbl.s_st[i]  = templates[p][g].first;
        tbl.s_en[i]  = templates[p][g].second;
        tbl.s_w[i]   = 1.0 + static_cast<double>(hw & 63ULL);
    }
    for (size_t i = 0; i < nR; ++i) {
        uint64_t h1 = splitmix64((seed + 77) ^ (i * 0x9e3779b97f4a7c15ULL));
        uint64_t h2 = splitmix64((seed + 77) ^ (i * 0xbf58476d1ce4e5b9ULL));
        tbl.r_key[i] = static_cast<int64_t>(h1 % parts);
        int64_t st = 1700000000000LL + static_cast<int64_t>(h2 % static_cast<uint64_t>(span));
        int64_t dur = 1 + static_cast<int64_t>((h2 >> 32) % static_cast<uint64_t>(2 * mean_L));
        tbl.r_st[i] = st;
        tbl.r_en[i] = st + dur;
    }
    return tbl;
}

static void run_suite_coalesce_sweep(ThreadPool& pool, bool smoke_only) {
    size_t nS = smoke_only ? 128000ULL : 2000000ULL;
    size_t nR = smoke_only ? 16000ULL  : 200000ULL;
    const size_t parts = 64;
    const double target_k = smoke_only ? 64.0 : 256.0;

    for (double ur : {0.001, 0.01, 0.10, 0.50, 1.00}) {
        IntervalTable tbl = gen_coalesce_table(nS, nR, parts, target_k, ur, 202700 + static_cast<uint64_t>(ur * 10000));
        auto pd = partition_table_S(tbl);
        std::vector<std::vector<size_t>> rq(parts);
        for (size_t ri = 0; ri < nR; ++ri) rq[static_cast<size_t>(tbl.r_key[ri])].push_back(ri);

        // Measure actual unique-endpoint ratio & actual mean overlap k (sampled over 4096 queries)
        size_t sum_ux = 0, sum_m = 0;
        for (size_t p = 0; p < parts; ++p) {
            StaticRampNode<long double> nd;
            StaticRampNode<long double>::build_from_slice(pd.parts[p].data(), pd.parts[p].size(), pd.parts[p][0].st, nd, true);
            sum_ux += nd.x_coord.size() + nd.y_coord.size();
            sum_m += 2 * pd.parts[p].size();
        }
        double actual_u_ratio = static_cast<double>(sum_ux) / static_cast<double>(std::max<size_t>(1, sum_m));

        std::atomic<uint64_t> tot_hits{0}, tot_qs{0};
        pool.parallel_for(std::min<size_t>(nR, 4096), [&](int, size_t beg, size_t end) {
            uint64_t lh = 0, lq = 0;
            for (size_t ri = beg; ri < end; ++ri) {
                size_t p = static_cast<size_t>(tbl.r_key[ri]);
                int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri];
                uint64_t h = 0;
                for (const auto& s : pd.parts[p]) {
                    if (s.st >= re) break;
                    if (s.en > rs) h++;
                }
                lh += h; lq++;
            }
            tot_hits.fetch_add(lh, std::memory_order_relaxed);
            tot_qs.fetch_add(lq, std::memory_order_relaxed);
        });
        double actual_k = static_cast<double>(tot_hits.load()) / static_cast<double>(std::max<uint64_t>(1, tot_qs.load()));

        // Arm 1 & 2: Ramp_Coalesced vs Ramp_Uncoalesced (Warm + Cold Build)
        std::vector<double> ref_out(nR, 0.0);
        for (bool coal : {true, false}) {
            std::vector<StaticRampNode<long double>> nodes(parts);
            auto bld_fn = [&]() -> double {
                double t0 = now_ms();
                pool.parallel_for(parts, [&](int, size_t beg, size_t end) {
                    for (size_t p = beg; p < end; ++p) {
                        StaticRampNode<long double>::build_from_slice(pd.parts[p].data(), pd.parts[p].size(), pd.parts[p][0].st, nodes[p], coal);
                    }
                });
                return now_ms() - t0;
            };
            (void)bld_fn();
            std::vector<double> bv, pv;
            for (int r = 0; r < 3; ++r) bv.push_back(bld_fn());

            std::vector<double> gout(nR, 0.0);
            auto prb_fn = [&]() -> double {
                double t0 = now_ms();
                pool.parallel_for(parts, [&](int, size_t beg, size_t end) {
                    for (size_t p = beg; p < end; ++p) {
                        for (size_t ri : rq[p]) gout[ri] = static_cast<double>(nodes[p].eval_q2(tbl.r_st[ri], tbl.r_en[ri], 0));
                    }
                });
                return now_ms() - t0;
            };
            (void)prb_fn();
            if (coal) ref_out = gout;
            else {
                for (size_t i = 0; i < nR; ++i) {
                    if (std::abs(gout[i] - ref_out[i]) / (1.0 + std::abs(ref_out[i])) > 1e-8)
                        throw std::runtime_error("Coalesce vs NoCoal parity mismatch!");
                }
            }
            for (int r = 0; r < 3; ++r) pv.push_back(prb_fn());
            size_t idx_b = 0;
            for (const auto& nd : nodes) idx_b += nd.bytes();
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"D_Coalesce_Isolation\",\"target_u_ratio\":" << ur
                      << ",\"actual_u_ratio\":" << actual_u_ratio << ",\"actual_k\":" << std::setprecision(1) << actual_k
                      << ",\"arm\":\"" << (coal ? "Ramp_Coalesced" : "Ramp_Uncoalesced")
                      << "\",\"build_ms\":" << std::setprecision(2) << med_vec(bv)
                      << ",\"warm_probe_ms\":" << std::setprecision(3) << med_vec(pv)
                      << ",\"cold_sum_ms\":" << std::setprecision(2) << (med_vec(bv) + med_vec(pv))
                      << ",\"idx_mb\":" << (static_cast<double>(idx_b) / (1024.0 * 1024.0)) << "}\n" << std::flush;
        }

        // Arm 3: ForwardScan on same start-sorted partitions
        {
            std::vector<double> gout(nR, 0.0);
            auto fs_fn = [&]() -> double {
                double t0 = now_ms();
                pool.parallel_for(parts, [&](int, size_t beg, size_t end) {
                    for (size_t p = beg; p < end; ++p) {
                        const auto& sp = pd.parts[p];
                        for (size_t ri : rq[p]) {
                            int64_t rs = tbl.r_st[ri], re = tbl.r_en[ri];
                            long double acc = 0.0L;
                            for (const auto& s : sp) {
                                if (s.st >= re) break;
                                int64_t ov = std::min(re, s.en) - std::max(rs, s.st);
                                if (ov > 0) acc += static_cast<long double>(ov) * static_cast<long double>(s.w);
                            }
                            gout[ri] = static_cast<double>(acc);
                        }
                    }
                });
                return now_ms() - t0;
            };
            (void)fs_fn();
            for (size_t i = 0; i < nR; ++i) {
                if (std::abs(gout[i] - ref_out[i]) / (1.0 + std::abs(ref_out[i])) > 1e-8)
                    throw std::runtime_error("Coalesce sweep ForwardScan parity mismatch!");
            }
            std::vector<double> fv;
            for (int r = 0; r < 3; ++r) fv.push_back(fs_fn());
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"suite\":\"D_Coalesce_Isolation\",\"target_u_ratio\":" << ur
                      << ",\"actual_u_ratio\":" << actual_u_ratio << ",\"actual_k\":" << std::setprecision(1) << actual_k
                      << ",\"arm\":\"ForwardScan\",\"build_ms\":0.00"
                      << ",\"warm_probe_ms\":" << std::setprecision(3) << med_vec(fv)
                      << ",\"cold_sum_ms\":" << std::setprecision(2) << med_vec(fv)
                      << ",\"idx_mb\":0.00}\n" << std::flush;
        }
    }
}

static int run_self_test() {
    run_boundary_contract_suite(false);
    run_suite_dyn_augmap(true);
    ThreadPool pool(4);
    for (int which = 0; which < 3; ++which) {
        bool rejected = false;
        try {
            CachedComparison test;
            test.compare(1, 5.0, which == 0 ? 6.0 : (which == 1 ? std::numeric_limits<double>::quiet_NaN() : 5.0),
                         3, which == 2 ? 2 : 3, true);
        } catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) throw std::runtime_error("cached_tausweep negative control failed");
    }
    auto synth_vt = gen_coalesce_table(20000, 2000, 4, 32.0, 0.25, 12345);
    run_offline_tausweep_vs_dfr(pool, "SelfTest_MultiPart", synth_vt, "rel", 2000);
    run_offline_tausweep_vs_dfr(pool, "SelfTest_MultiPart", synth_vt, "rel", 2000, true);
    for (auto& k : synth_vt.s_key) k = 0;
    for (auto& k : synth_vt.r_key) k = 0;
    run_offline_tausweep_vs_dfr(pool, "SelfTest_P1", synth_vt, "rel", 2000);
    run_offline_tausweep_vs_dfr(pool, "SelfTest_P1", synth_vt, "rel", 2000, true);
    run_suite_coalesce_sweep(pool, true);
    std::cout << "[SELF-TEST] PASS: Suite A (Boundary/Clamping/Q8 + 2 Negative Controls), Suite B (AugMap_WBT vs BlockFenwick), Suite C (Offline_TauSweep and Cached_TauSweep P=1 & MultiPart + 3 Negative Controls), Suite D (Coalesce Isolation).\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string mode = argv[1];
    if (mode == "--self-test"){
        profile_growth=true; observe_growth(2,3); observe_growth(3,3);
        profile_growth=false; observe_growth(3,3);
        if(growths!=1) throw std::runtime_error("growth monitor negative controls");
        growths=0;
        int status=run_self_test();
        if(status) return status;
        capacity_control=true;
        run_suite_dyn_augmap(true);
        return 0;
    }
    if (mode == "dyn_capacity") {
        capacity_control=true;
        run_suite_dyn_augmap(argc>=3 && std::string(argv[2])=="smoke");
        return 0;
    }
    if (mode == "boundary") {
        run_boundary_contract_suite(true);
        return 0;
    }
    if (mode == "dyn_augmap") {
        bool smoke = (argc >= 3 && std::string(argv[2]) == "smoke");
        run_suite_dyn_augmap(smoke);
        return 0;
    }
    // cached_tausweep <threads> <bin_path> <ds_name> rel <max_q>
    if (mode == "offline_tausweep" || mode == "cached_tausweep") {
        if (argc != 7) return 2;
        int nt = std::stoi(argv[2]);
        if (nt < 1) return 2;
        IntervalTable tbl = load_binary(argv[3]);
        std::string ds = argv[4];
        std::string tau_mode = argv[5];
        size_t max_q = std::stoull(argv[6]);
        ThreadPool pool(nt);
        run_offline_tausweep_vs_dfr(pool, ds, std::move(tbl), tau_mode, max_q, mode == "cached_tausweep");
        return 0;
    }
    if (mode == "coalesce_sweep") {
        int nt = std::stoi(argv[2]);
        bool smoke = (argc >= 4 && std::string(argv[3]) == "smoke");
        ThreadPool pool(nt);
        run_suite_coalesce_sweep(pool, smoke);
        return 0;
    }
    return 2;
}
