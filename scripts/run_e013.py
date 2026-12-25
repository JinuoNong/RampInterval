#!/usr/bin/env python3
"""Unified Precision, Instrumented Cycles/LOO, and Dynamic Re-Anchoring Runner (vldb27_ramp_interval_e013)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
CANON = TMP / "ramp_canon"
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_e013_bin"


def run_cpp(args: list[str], out_list: list):
    out = subprocess.check_output([str(BIN)] + args, text=True)
    for line in out.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        print("   ", s, flush=True)
        out_list.append(json.loads(s))


def main():
    sys.path.insert(0, str(SCRIPT_DIR))
    import datasets

    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[0/5] Ensuring deterministic canonical binaries & compiling ramp_e013...")
    datasets.prepare_all(force=False)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_e013_prec_cyc_dyn_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    suite_a_synth = []
    suite_a_real = []
    suite_b_cycles = []
    suite_b_loo = []
    suite_c_dyn = []

    try:
        print("[1/5] Running Suite A (Synth): Unified 16t 200k x 10k Q1 (__int128) & Q3 (__float128) precision...")
        run_cpp(["suite_a_synth"], suite_a_synth)

        print("[2/5] Running Suite A (Real): Real-data Q3 precision & Q1 integer footprint...")
        for bname, ds, maxq, cents in [
            ("cb_sess.bin", "ClickBench_Sess_1M", "10000", "0"),
            ("tpch_ln.bin", "TPCH_ByLineNum_6Mx200k", "5000", "1"),
            ("books_20k.bin", "AARHUS_BOOKS_20k", "5000", "0"),
        ]:
            run_cpp(["suite_a_real", str(CANON / bname), ds, maxq, cents], suite_a_real)

        print("[3/5] Running Suite B (Cycles): Comparator-instrumented 1t RDTSCP & memory touches (64 parts)...")
        run_cpp(["suite_b_cycles"], suite_b_cycles)

        print("[4/5] Running Suite B (LOO): 16t Leave-One-Out ablation across 6 datasets...")
        for ds, bname in [
            ("ClickBench_Sess_1M", "cb_sess.bin"),
            ("ClickBench_Region_1M", "cb_region.bin"),
            ("TPCH_ByLineNum_6Mx200k", "tpch_ln.bin"),
            ("AARHUS_BOOKS_20k", "books_20k.bin"),
            ("Adv_ZeroOverlap_2Mx2M", "SYNTH"),
            ("Adv_TinyPart_2M", "SYNTH"),
        ]:
            bpath = "SYNTH" if bname == "SYNTH" else str(CANON / bname)
            run_cpp(["suite_b_loo", ds, bpath], suite_b_loo)

        print("[5/5] Running Suite C (Dynamic): Write-fraction crossover, Q1/Q4 2M scaling, Hybrid Delta, & nanosecond drift...")
        run_cpp(["suite_c_dyn", str(CANON / "cb_sess.bin"), str(CANON / "books_20k.bin")], suite_c_dyn)

        out_path = OUT_DIR / "e013_prec_cyc_dyn_results.json"
        out_path.write_text(
            json.dumps({
                "suite_a_synth": suite_a_synth,
                "suite_a_real": suite_a_real,
                "suite_b_cycles": suite_b_cycles,
                "suite_b_loo": suite_b_loo,
                "suite_c_dyn": suite_c_dyn,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"Saved e013 results to {out_path}")
    finally:
        BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
