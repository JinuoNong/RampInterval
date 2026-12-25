#!/usr/bin/env python3
"""Runner for vldb27_ramp_interval_e015: Origin-Shifted Radix Build & Cost-Guided RampJoin_Auto."""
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
BIN = TMP / "ramp_e015_bin"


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

    print("[0/4] Preparing canonical binaries & compiling ramp_e015...", flush=True)
    datasets.prepare_all(force=False)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_e015_radix_adaptive_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    suite_main = []
    suite_scale = []
    suite_xover = []

    try:
        print("[1/4] Suite A: Real & Adversarial Cold Benchmarks (16t, Ramp_CmpSort vs Ramp_ShiftRadix vs RampJoin_Auto vs TL_ShiftRadix vs SS-HPA vs ForwardScan)...", flush=True)
        for ds, bname, tex, tcn, wls in [
            ("ClickBench_Sess_1M", "cb_sess.bin", "1800", "1800", "q1,q2,q3,q4"),
            ("ClickBench_Region_1M", "cb_region.bin", "1800", "1800", "q1,q2,q3,q4"),
            ("AARHUS_BOOKS_20k", "books_20k.bin", "604800", "604800", "q1,q2,q3,q4"),
            ("TPCH_ByLineNum_6Mx200k", "tpch_ln.bin", "864000", "864000", "q1,q2,q3,q4"),
            ("TPCH_SF5_30Mx200k", "tpch_sf5.bin", "864000", "864000", "q1,q4"),
            ("ClickBench_Global_P1_1M", "cb_global.bin", "1800", "1800", "q1,q4"),
            ("TPCH_Global_P1_6M", "tpch_global.bin", "864000", "864000", "q1,q4"),
            ("TPCH_BySupp_6Mx600k", "tpch_supp.bin", "864000", "864000", "q1,q4"),
        ]:
            run_cpp(["cold", "A_Main_Radix", "16", str(CANON / bname), ds, tex, tcn, "cmp,radix,auto,tl,hpa,fs", wls], suite_main)
        run_cpp(["synth", "A_Main_Radix", "16", "2000000", "2000000", "200", "0.0", "Adv_ZeroOverlap_2Mx2M", "cmp,radix,auto,tl,hpa,fs", "q1", "111"], suite_main)
        run_cpp(["synth", "A_Main_Radix", "16", "2000000", "1000000", "500000", "8.0", "Adv_TinyPart_2M", "cmp,radix,auto,tl,hpa,fs", "q1", "222"], suite_main)

        print("[2/4] Suite B: 1M..30M Uniform Scaling & 1..32 Thread Scaling on BOOKS/CB-Sess...", flush=True)
        for label, nS in [("Scale_1M", "1000000"), ("Scale_3M", "3000000"), ("Scale_6M", "6000000"),
                          ("Scale_15M", "15000000"), ("Scale_30M", "30000000")]:
            run_cpp(["synth", "B_Data_Scaling", "16", nS, "200000", "64", "1024.0", label, "cmp,radix,auto,tl,hpa,fs", "q1", "808"], suite_scale)
        for th in ["1", "2", "4", "8", "16", "32"]:
            run_cpp(["cold", "B_Thread_Scaling", th, str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "604800", "604800", "cmp,radix,tl,hpa,fs", "q1"], suite_scale)
            run_cpp(["cold", "B_Thread_Scaling", th, str(CANON / "cb_sess.bin"), "ClickBench_Sess_1M", "1800", "1800", "cmp,radix,tl,hpa,fs", "q1"], suite_scale)

        print("[3/4] Suite C: 6x6 Crossover Grid (CmpSort vs ShiftRadix vs RampJoin_Auto vs Baselines)...", flush=True)
        run_cpp(["crossover_6x6", "16"], suite_xover)

        out_path = OUT_DIR / "e015_radix_adaptive_results.json"
        out_path.write_text(
            json.dumps({
                "suite_main": suite_main,
                "suite_scale": suite_scale,
                "suite_xover": suite_xover,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[4/4] Saved e015 results to {out_path}", flush=True)
    finally:
        BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
