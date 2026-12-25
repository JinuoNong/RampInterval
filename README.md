# RampInterval: Intervals Without Pairs

Official code and reproducibility artifact for:

> **Intervals Without Pairs: When Do Endpoints Suffice for Overlap Aggregation?**
> Jinuo Nong\*, Wenjuan Wang\*, Rui Xie\*, Jiawei Cheng\*, and Yibo Shang\*
> *Proceedings of the VLDB Endowment (PVLDB), Volume 20 (VLDB 2027)*
> (\*Equal contribution)

## Overview

A database can count intersecting intervals from two sorted lists of endpoints without identifying matching pairs. This repository investigates what overlap-length aggregates remain recoverable once start–end pairing is discarded and only weighted endpoint distributions above preselected duration thresholds are retained:

- **Exact Recovery & Sharp Minimax Bound (Section 3):** On integer timestamps, a score of overlap length is exactly recoverable for every input if and only if it is affine within each threshold band (Theorem 1). A cyclic end-reassignment yields a sharp worst-case relative error bound over all algorithms (including nonlinear decoders) for any positive score with nonnegative weights (Theorem 2 & Corollary 1), plus a greedy algorithm choosing the minimum number of bands for a target accuracy.
- **Physical Operators (Section 4):**
  - **Two-search union layout (`ramp_e019_joint.cpp`):** Returns both qualifying count (Q4) and excess duration (Q2) in two searches per threshold, and folds fixed piecewise-affine scores (e.g., Q8 $\sqrt{L}$) into two prefix columns without storing an extra column.
  - **Static & adaptive cold joins (`ramp_e012_fair_static_bench.cpp`, `ramp_e015_radix_adaptive_bench.cpp`):** Separate-array endpoint marginals with narrow-bit `ShiftRadix` sorting and cost-based `RampJoin-Auto` cold plan selection.
  - **Runtime thresholds & generalized integrals (`ramp_e014_vartau_general_bench.cpp`):** Blocked `DurationFenwickRamp` for per-probe thresholds $\tau_r$, caps (Q6), band-pass counts (Q7), and weighted time densities (Q5).
  - **Dynamic maintenance (`ramp_e013_prec_cyc_dyn_bench.cpp`, `ramp_e018_reviewer_controls.cpp`):** `BlockFenwick` vs. augmented weight-balanced trees (`AugMap-WBT`) and incremental `HINT`.
  - **Engine & GPU integration (`ramp_duckdb_ext.cpp`, `ramp_e017_gpu_bench.cu`, `ramp_e018_gpu_warp_bench.cu`):** Native DuckDB C-API table function and A100 CUDA double-double kernels compared against 1-thread and 32-lane warp-cooperative scans.

## Repository Structure

```text
RampInterval/
├── README.md
├── REPRODUCE.md                      # Step-by-step build, data prep, and replay instructions
├── LICENSE                           # MIT License
├── src/                              # Core C++17 & CUDA kernels for all paper tables/figures
│   ├── ramp_e019_joint.cpp           # Table 2: two-search joint Q2+Q4 & Q8 compiled bands
│   ├── ramp_e012_fair_static_bench.cpp   # Tables 3 & 4a: cold/warm static join baselines
│   ├── ramp_e013_prec_cyc_dyn_bench.cpp  # Tables 9 & 10a: precision tiers, cycles, dynamic
│   ├── ramp_e014_vartau_general_bench.cpp # Table 5 & Fig. 6: runtime thresholds & Q5-Q7
│   ├── ramp_e015_radix_adaptive_bench.cpp # Table 4b & Fig. 5: ShiftRadix & RampJoin-Auto
│   ├── ramp_e018_reviewer_controls.cpp    # Tables 6 & 10b, Fig. 8: cached sweep, WBT, controls
│   ├── ramp_duckdb_ext.cpp           # Table 7: DuckDB 1.5.6 C-API extension
│   ├── ramp_e017_gpu_bench.cu        # Table 8a: A100 resident & CUB cold GPU kernels
│   ├── ramp_e018_gpu_warp_bench.cu   # Table 8b & Fig. 7: GPU warp-cooperative scan comparison
│   └── archive/                      # Earlier exploration and ablation kernels (e001-e011)
├── scripts/                          # Dataset builders, math checkers, runners, & verifiers
│   ├── datasets.py                   # Canonical ClickBench, AARHUS-BOOKS, & TPC-H generator
│   ├── check_e019_minimax.py         # Exact minimax partition enumeration & certificate checker
│   ├── check_e019_positive.py        # General positive-score 3-point bound vs. DP checker
│   ├── verify_e019_e023.py           # Offline audit for e019-e023 recorded logs
│   ├── verify_e024.py                # Offline audit for e024 packed Q8 comparison
│   ├── verify_e025.py                # Offline audit for e025 dynamic maintenance
│   ├── run_e012.py ... run_e020_sql.py # Benchmark driver scripts
│   ├── plot_figures.py               # Figure plotting script
│   └── archive/                      # Earlier experiment runners (e001-e011)
└── results/                          # Clean recorded JSON & log outputs (e001-e025)
```

## Quick Start: Offline Audit & Mathematical Self-Tests

No external datasets or C++ compiler are needed to audit the recorded results and verify the minimax theorems (Python 3.9+ standard library only):

```bash
python3 scripts/verify_e019_e023.py --self-test
python3 scripts/verify_e019_e023.py
python3 scripts/verify_e024.py --self-test
python3 scripts/verify_e024.py
python3 scripts/verify_e025.py
python3 scripts/check_e019_minimax.py --self-test
python3 scripts/check_e019_positive.py --self-test
```

For full compilation, dataset preparation (ClickBench, AARHUS-BOOKS, TPC-H), DuckDB extension build, and benchmark replay, see [REPRODUCE.md](REPRODUCE.md).

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
