#!/usr/bin/env python3
"""Generate publication figures fig3-fig6 from canonical e012 and e013 JSON outputs."""

from __future__ import annotations

import os
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
RUNS_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "RampInterval": "#1B4F72",
    "TL_Coal": "#148F77",
    "SS_HINT_PreAgg": "#D35400",
    "SS_HINT": "#B7950B",
    "RangeTree2D_FC": "#7D3C98",
    "IntervalTree": "#7E5109",
    "ForwardScan": "#566573",
    "Unindexed_HashScan": "#884EA0",
    "Dynamic_BlockFenwick": "#1B4F72",
    "SS_HINT_Hybrid_Delta": "#D35400",
    "Dynamic_HINT_Inc": "#148F77",
    "Dynamic_LazyScan": "#7D3C98",
    "Static_BatchRebuild": "#566573",
}


def load_json(name: str) -> dict:
    return json.loads((RUNS_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_main(e12: dict) -> None:
    cold_map = {}
    for row in e12["suite_main"] + e12["suite_global_p1"]:
        cold_map[(row["dataset"], row["workload"], row["arm"])] = row

    warm_map = {}
    for row in e12["suite_warm_adhoc"]:
        warm_map[(row["suite"], row["dataset"], row["workload"], int(row["threads"]), row["arm"])] = row

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 2.75), gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.25}
    )

    cold_groups = [
        ("CB-S\nQ1", "ClickBench_Sess_1M", "Q1_PRORATA"),
        ("CB-S\nQ4", "ClickBench_Sess_1M", "Q4_DUR_COUNT"),
        ("BKS\nQ1", "AARHUS_BOOKS_20k", "Q1_PRORATA"),
        ("BKS\nQ4", "AARHUS_BOOKS_20k", "Q4_DUR_COUNT"),
        ("LN\nQ1", "TPCH_ByLineNum_6Mx200k", "Q1_PRORATA"),
        ("SF5\nQ1", "TPCH_SF5_30Mx200k", "Q1_PRORATA"),
        ("CB-G\nQ1", "ClickBench_Global_P1_1M", "Q1_PRORATA"),
    ]
    cold_arms = [
        ("RampInterval", "RampInterval (Ours)"),
        ("TL_Coal", "TL-Coal (Q1-Q3)"),
        ("SS_HINT_PreAgg", r"$\mathrm{SS\text{-}HINT}^m$+PreAgg"),
        ("RangeTree2D_FC", "RangeTree2D-FC"),
        ("IntervalTree", "IntervalTree"),
        ("ForwardScan", "ForwardScan"),
    ]

    x = np.arange(len(cold_groups), dtype=float)
    width = 0.13
    for i, (arm, label) in enumerate(cold_arms):
        offsets = x + (i - (len(cold_arms) - 1) / 2.0) * width
        vals = []
        xpos = []
        for idx, (_, ds, wl) in enumerate(cold_groups):
            rec = cold_map.get((ds, wl, arm))
            if rec is not None:
                vals.append(rec["ms"])
                xpos.append(offsets[idx])
        ax1.bar(
            xpos,
            vals,
            width=width * 0.92,
            color=COLORS[arm],
            label=label,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(18, 160000)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in cold_groups])
    ax1.set_ylabel("Cold End-to-End Runtime (ms, log)")
    ax1.set_title("(a) Cold 16t Batch Join (Sort + Build)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    warm_groups = [
        ("B1k\nQ1", "C_Warm_QN", "BOOKS_qn1K", "Q1_PRORATA"),
        ("B10k\nQ1", "C_Warm_QN", "BOOKS_qn10K", "Q1_PRORATA"),
        ("B20k\nQ1", "C_Warm_QN", "BOOKS_qn20K" if False else "BOOKS_20k_orig", "Q1_PRORATA"),
        ("B100k\nQ1", "C_Warm_QN", "BOOKS_qn100K", "Q1_PRORATA"),
        ("B20k\nQ4", "C_Warm_QN", "BOOKS_20k_orig", "Q4_DUR_COUNT"),
        ("CBS\nQ1", "C_Warm_CB", "ClickBench_Sess_1M", "Q1_PRORATA"),
        ("CBS\nQ4", "C_Warm_CB", "ClickBench_Sess_1M", "Q4_DUR_COUNT"),
        ("CBG\nQ1", "C_Warm_CB", "ClickBench_Global_P1_1M", "Q1_PRORATA"),
        ("CBG\nQ4", "C_Warm_CB", "ClickBench_Global_P1_1M", "Q4_DUR_COUNT"),
    ]
    warm_arms = [
        ("RampInterval", "RampInterval (Ours)"),
        ("TL_Coal", "TL-Coal (Q1-Q3)"),
        ("RangeTree2D_FC", "RangeTree2D-FC"),
        ("SS_HINT_PreAgg", r"$\mathrm{SS\text{-}HINT}^m$+PreAgg"),
        ("SS_HINT", r"$\mathrm{SS\text{-}HINT}^m$"),
    ]

    xw = np.arange(len(warm_groups), dtype=float)
    ww = 0.155
    for i, (arm, label) in enumerate(warm_arms):
        offsets = xw + (i - (len(warm_arms) - 1) / 2.0) * ww
        vals = []
        xpos = []
        for idx, (_, suite, ds, wl) in enumerate(warm_groups):
            rec = warm_map.get((suite, ds, wl, 16, arm))
            if rec is not None:
                vals.append(max(rec["probe_ms"], 0.1))
                xpos.append(offsets[idx])
        ax2.bar(
            xpos,
            vals,
            width=ww * 0.92,
            color=COLORS[arm],
            label=label,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 240000)
    ax2.set_xticks(xw)
    ax2.set_xticklabels([g[0] for g in warm_groups])
    ax2.set_ylabel("Warm Ad-Hoc Probe Time (ms, log)")
    ax2.set_title("(b) Warm Ad-Hoc Probing (16 Threads)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    save_fig(fig, "fig3_main_results")


def plot_fig4_crossover(e12: dict) -> None:
    by_cell = {}
    for row in e12["suite_crossover"]:
        by_cell.setdefault((int(row["nR"]), float(row["target_k"])), {})[row["arm"]] = row["ms"]

    nr_vals = [1000, 4000, 20000, 100000, 500000, 2000000]
    k_vals = [0.0, 2.0, 8.0, 32.0, 256.0, 2048.0]
    nr_labels = ["1k", "4k", "20k", "100k", "500k", "2M"]
    k_labels = ["0", "2", "8", "32", "256", "2048"]

    mat = np.zeros((len(nr_vals), len(k_vals)), dtype=float)
    ann = [["" for _ in k_vals] for _ in nr_vals]
    short_arm = {"ForwardScan": "FS", "Unindexed_HashScan": "UH", "SS_HINT_PreAgg": "HPA"}

    for r_i, nr in enumerate(nr_vals):
        for c_i, tk in enumerate(k_vals):
            d = by_cell[(nr, tk)]
            ri = d["RampInterval"]
            best_arm = min(("ForwardScan", "Unindexed_HashScan", "SS_HINT_PreAgg"), key=lambda a: d[a])
            ratio = d[best_arm] / ri
            mat[r_i, c_i] = np.log2(ratio)
            if ratio >= 1.0:
                ann[r_i][c_i] = f"{ratio:.2f}x"
            else:
                ann[r_i][c_i] = f"{ratio:.2f}x\n({short_arm[best_arm]})"

    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    vmax = 2.6
    cmap = plt.get_cmap("RdBu")
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    for r_i in range(len(nr_vals)):
        for c_i in range(len(k_vals)):
            rect = plt.Rectangle(
                (c_i - 0.5, r_i - 0.5),
                1.0,
                1.0,
                facecolor=cmap(norm(mat[r_i, c_i])),
                edgecolor="white",
                linewidth=0.45,
            )
            ax.add_patch(rect)
    ax.set_xlim(-0.5, len(k_vals) - 0.5)
    ax.set_ylim(len(nr_vals) - 0.5, -0.5)
    im = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    im.set_array([])

    ax.set_xticks(np.arange(len(k_vals)))
    ax.set_xticklabels(k_labels, fontsize=8.4)
    ax.set_yticks(np.arange(len(nr_vals)))
    ax.set_yticklabels(nr_labels, fontsize=8.4)
    ax.set_xlabel("Target Overlap Degree k per Query", fontsize=8.8)
    ax.set_ylabel("Query Batch Size |R|", fontsize=8.8)
    ax.set_title("Cold Speedup vs. Best Baseline (|S|=2M, 64p)", fontsize=9.0)

    for r_i in range(len(nr_vals)):
        for c_i in range(len(k_vals)):
            v = mat[r_i, c_i]
            txt_color = "white" if abs(v) > 1.3 else "#111111"
            weight = "bold" if v >= 0 else "normal"
            ax.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center", color=txt_color, fontsize=8.2, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    cbar.set_ticklabels(["0.25x", "0.5x", "1x", "2x", "4x"])
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("min(FS, UH, HPA) / Ramp", fontsize=8.5)

    save_fig(fig, "fig4_crossover_boundary")


def plot_fig5_scaling_precision(e12: dict, e13: dict) -> None:
    th_map = {}
    ds_map = {}
    for row in e12["suite_scaling"]:
        if row["suite"] == "E_Thread_Scaling":
            th_map[(row["dataset"], int(row["threads"]), row["arm"])] = row
        elif row["suite"] == "E_Data_Scaling":
            ds_map[(row["dataset"], row["arm"])] = row

    prec_map = {}
    for row in e13["suite_a_synth"] + e13["suite_a_real"]:
        if "query" in row:
            prec_map[(row["query"], row["dataset"], row["arm"])] = row

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(9.7, 2.65), gridspec_kw={"width_ratios": [1.0, 1.0, 1.2], "wspace": 0.36}
    )

    # Panel (a): Thread scaling on CB-Sess & BOOKS
    threads = [1, 2, 4, 8, 16, 32]
    tx = np.arange(len(threads))
    for arm, label, marker in [
        ("RampInterval", "RampInterval (CB-Sess)", "o"),
        ("TL_Coal", "TL-Coal (CB-Sess)", "s"),
        ("SS_HINT_PreAgg", r"$\mathrm{SS\text{-}HINT}^m$+PreAgg (CB-Sess)", "^"),
        ("ForwardScan", "ForwardScan (CB-Sess)", "D"),
    ]:
        ys = [th_map[("ClickBench_Sess_1M", t, arm)]["ms"] for t in threads]
        ax1.plot(tx, ys, marker=marker, markersize=4.5, linewidth=1.7, color=COLORS[arm], label=label)

    # Add P=1 AARHUS-BOOKS curves dashed for RampInterval & ForwardScan
    ax1.plot(
        tx,
        [th_map[("AARHUS_BOOKS_20k", t, "RampInterval")]["ms"] for t in threads],
        marker="o",
        markersize=3.8,
        linewidth=1.3,
        linestyle="--",
        color=COLORS["RampInterval"],
        label="RampInterval (BOOKS P=1)",
    )
    ax1.plot(
        tx,
        [th_map[("AARHUS_BOOKS_20k", t, "ForwardScan")]["ms"] for t in threads],
        marker="D",
        markersize=3.8,
        linewidth=1.3,
        linestyle="--",
        color=COLORS["ForwardScan"],
        label="ForwardScan (BOOKS P=1)",
    )

    ax1.set_yscale("log")
    ax1.set_ylim(85, 320000)
    ax1.set_xticks(tx)
    ax1.set_xticklabels([str(t) for t in threads])
    ax1.set_xlabel("Worker Threads")
    ax1.set_ylabel("Cold Runtime (ms, log)")
    ax1.set_title("(a) Thread Scaling (1-32t, Q1)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.6, ncol=1, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    # Panel (b): Cardinality scaling 1M -> 30M
    scales = [("Scale_1M", "1M"), ("Scale_3M", "3M"), ("Scale_6M", "6M"), ("Scale_15M", "15M"), ("Scale_30M", "30M")]
    sx = np.arange(len(scales))
    for arm, label, marker in [
        ("RampInterval", "RampInterval (Total)", "o"),
        ("TL_Coal", "TL-Coal (Total)", "s"),
        ("SS_HINT_PreAgg", r"$\mathrm{SS\text{-}HINT}^m$+PreAgg", "^"),
        ("ForwardScan", "ForwardScan (Total)", "D"),
    ]:
        ys = [ds_map[(s[0], arm)]["ms"] for s in scales]
        ax2.plot(sx, ys, marker=marker, markersize=4.5, linewidth=1.7, color=COLORS[arm], label=label)

    p3_ys = [ds_map[(s[0], "RampInterval")]["p3_crit_ms"] for s in scales]
    ax2.plot(
        sx,
        p3_ys,
        marker="v",
        markersize=4.2,
        linewidth=1.5,
        linestyle=":",
        color="#117A65",
        label="RampInterval (Probe p3)",
    )

    ax2.set_yscale("log")
    ax2.set_ylim(4, 30000)
    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[1] for s in scales])
    ax2.set_xlabel("|S| Intervals (64 Parts, |R|=200k)")
    ax2.set_ylabel("Runtime (ms, log)")
    ax2.set_title("(b) Uniform Scaling (1M-30M)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.0, ncol=1, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    # Panel (c): 3-tier Precision & Q3 corruption
    regimes = [
        ("Q1\nMil", "Q1_PRORATA", "Millis_1e12"),
        ("Q1\nNs", "Q1_PRORATA", "Nanos_1e18_20ms"),
        ("Q1\n1h", "Q1_PRORATA", "Span_1Hour_Ns_Can"),
        ("Q1\n1yr", "Q1_PRORATA", "Span_1Year_Ns_Pos"),
        ("Q3\n1h", "Q3_REL_UNCERTAIN", "Span_1Hour_Ns_Can"),
        ("Q3\n1yr", "Q3_REL_UNCERTAIN", "Span_1Year_Ns_Pos"),
        ("Q3\nBKS", "Q3_REL_UNCERTAIN", "AARHUS_BOOKS_20k"),
    ]
    px = np.arange(len(regimes), dtype=float)
    pw = 0.20

    tier_specs = [
        ("Unshifted FP64 (16B)", "Unshifted_FP64", "Unshifted_FP64w_FP64acc", "#C0392B"),
        ("Shifted FP64 (16B)", "Shifted_FP64", "Shifted_FP64w_FP64acc", "#E67E22"),
        ("Shifted FP80 (32B)", "Shifted_FP80", "Shifted_FP80w_FP80acc", "#2980B9"),
        ("Int128 / Float128 (32B)", "Exact_Int128", "Shifted_Float128", "#1E8449"),
    ]
    for i, (label, q1_arm, q3_arm, col) in enumerate(tier_specs):
        offs = px + (i - 1.5) * pw
        vals = []
        for _, wl, ds in regimes:
            arm_k = q1_arm if wl == "Q1_PRORATA" else q3_arm
            vals.append(prec_map[(wl, ds, arm_k)]["corrupted_pct"])
        bars = ax3.bar(offs, vals, width=pw * 0.90, color=col, label=label, edgecolor="white", linewidth=0.4, zorder=3)
        for b, v in zip(bars, vals):
            if v == 0.0:
                ax3.text(b.get_x() + b.get_width() / 2.0, 1.5, "0", ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")

    ax3.set_ylim(0, 134)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_xticks(px)
    ax3.set_xticklabels([r[0] for r in regimes])
    ax3.set_ylabel("Corrupted (%)")
    ax3.set_title("(c) Q1/Q3 Precision vs. Oracle")
    ax3.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax3.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    save_fig(fig, "fig5_scaling_precision")


def plot_fig6_ablation_dynamic(e13: dict) -> None:
    cyc_rows = e13["suite_b_cycles"]
    cyc_map = {(round(r["target_k"], 1), r["arm"]): r for r in cyc_rows}
    tks = [2.0, 16.0, 128.0, 1024.0]
    act_ks = [cyc_map[(tk, "RampInterval")]["actual_k"] for tk in tks]

    dyn_map = {}
    for row in e13["suite_c_dyn"]:
        if row["suite"] == "C_Dyn_Xover":
            dyn_map[(row["dataset"], float(row["write_frac"]), row["arm"])] = row

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(9.7, 2.65), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.36}
    )

    # Panel (a): 1t RDTSCP cycles/query vs actual_k (64 partitions, m_p=15,625)
    cx = np.arange(len(tks))
    for arm, label, marker in [
        ("RampInterval", "RampInterval (57.0-57.9 tch/q)", "o"),
        ("SS_HINT_PreAgg", r"$\mathrm{SS\text{-}HINT}^m$+PreAgg (52-820 tch/q)", "^"),
        ("ForwardScan", "ForwardScan (24-1024 tch/q)", "D"),
    ]:
        ys = [cyc_map[(tk, arm)]["probe_cyc_per_q"] for tk in tks]
        ax1.plot(cx, ys, marker=marker, markersize=4.8, linewidth=1.8, color=COLORS[arm], label=label)

    ax1.set_yscale("log")
    ax1.set_ylim(100, 16000)
    ax1.set_xticks(cx)
    ax1.set_xticklabels([f"{ak:.1f}" if ak < 10 else f"{int(round(ak))}" for ak in act_ks])
    ax1.set_xlabel("Actual Mean Overlap Degree k (64 Parts)")
    ax1.set_ylabel("Probe Cycles / Query (1t RDTSCP, log)")
    ax1.set_title("(a) Probe Cycles vs. k (1t)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    wfs = [0.0, 0.001, 0.01, 0.05, 0.2, 0.5, 0.9, 0.98, 0.995]
    wf_labels = ["0", ".1", "1", "5", "20", "50", "90", "98", "99.5"]
    wx = np.arange(len(wfs))

    dyn_arms = [
        ("Dynamic_BlockFenwick", "BlockFenwick (Ours)", "o"),
        ("SS_HINT_Hybrid_Delta", "SS-HINT+Delta", "^"),
        ("Dynamic_HINT_Inc", "HINT-Inc", "s"),
        ("Dynamic_LazyScan", "LazyScan", "D"),
        ("Static_BatchRebuild", "BatchRebuild", "x"),
    ]

    for ax, ds, title in [
        (ax2, "ClickBench_Sess_200k", "(b) Dynamic: CB-Sess (200k)"),
        (ax3, "AARHUS_BOOKS_200k", "(c) Dynamic: BOOKS (200k)"),
    ]:
        for arm, label, marker in dyn_arms:
            xs_ok, ys_ok = [], []
            xs_to = []
            for idx, wf in enumerate(wfs):
                rec = dyn_map[(ds, wf, arm)]
                if rec["timeout"]:
                    xs_to.append(idx)
                else:
                    xs_ok.append(idx)
                    ys_ok.append(rec["ops_per_sec"])
            if xs_ok:
                ax.plot(xs_ok, ys_ok, marker=marker, markersize=4.2, linewidth=1.6, color=COLORS[arm], label=label)
            if xs_to:
                ax.scatter(
                    xs_to,
                    [1550.0] * len(xs_to),
                    marker="v",
                    s=24,
                    color=COLORS[arm],
                    alpha=0.85,
                    zorder=5,
                )

        ax.axhline(2000.0, linestyle=":", linewidth=0.9, color="#7F8C8D", alpha=0.7)
        ax.text(0.15, 2300.0, "12s Timeout (below line)", fontsize=7.6, color="#566573")
        ax.set_yscale("log")
        ax.set_ylim(1100, 12000000)
        ax.set_xticks(wx)
        ax.set_xticklabels(wf_labels)
        ax.set_xlabel("Write Fraction (%)")
        ax.set_ylabel("Throughput (ops/s, log)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.67, -0.04),
        ncol=5,
        fontsize=8.6,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )

    save_fig(fig, "fig6_ablation_dynamic")


def main() -> None:
    e12 = load_json("e012_fair_static_results.json")
    e13 = load_json("e013_prec_cyc_dyn_results.json")
    plot_fig3_main(e12)
    plot_fig4_crossover(e12)
    plot_fig5_scaling_precision(e12, e13)
    plot_fig6_ablation_dynamic(e13)
    print("Generated fig3_main_results, fig4_crossover_boundary, fig5_scaling_precision, fig6_ablation_dynamic (.pdf + .png).")


if __name__ == "__main__":
    main()
