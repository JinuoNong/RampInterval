#!/usr/bin/env python3
"""Runner for vldb27_ramp_interval_e014: Duration-Fenwick VarTau & Generalized Kernels."""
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
BIN = TMP / "ramp_e014_bin"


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

    print("[0/4] Preparing canonical binaries & compiling ramp_e014...", flush=True)
    datasets.prepare_all(force=False)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_e014_vartau_general_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    suite_vartau = []
    suite_slab_sweep = []
    suite_general = []

    try:
        print("[1/4] Suite A1: Arbitrary Runtime Varying-tau_r (e012 continuity + query-relative 100% active)...", flush=True)
        # Continuity with e012 (10k queries, e012 tau distribution)
        run_cpp(["vartau", "A_VarTau_e012", "16", str(CANON / "cb_global.bin"), "CB_Global_VarTau_e012", "e012", "1024", "1", "10000"], suite_vartau)
        run_cpp(["vartau", "A_VarTau_e012", "16", str(CANON / "books_20k.bin"), "BOOKS_VarTau_e012", "e012", "1024", "1", "10000"], suite_vartau)

        # Realistic query-relative varying tau_r (100% valid queries, all distinct tau_r!)
        run_cpp(["vartau", "A_VarTau_Rel", "16", str(CANON / "cb_global.bin"), "CB_Global_200k", "rel", "1024", "1", "200000"], suite_vartau)
        run_cpp(["vartau", "A_VarTau_Rel", "16", str(CANON / "cb_sess.bin"), "CB_Sess_200k", "rel", "1024", "1", "200000"], suite_vartau)
        run_cpp(["vartau", "A_VarTau_Rel", "16", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "rel", "1024", "1", "20000"], suite_vartau)
        run_cpp(["vartau", "A_VarTau_Rel", "16", str(CANON / "tpch_global.bin"), "TPCH_Global_50k", "rel", "1024", "1", "50000"], suite_vartau)

        print("[2/4] Suite A2: Duration-Fenwick Slab-Size C Sensitivity Sweep (C in {256..4096})...", flush=True)
        for C in ["256", "512", "1024", "2048", "4096"]:
            run_cpp(["vartau", "A_Slab_Sweep", "16", str(CANON / "cb_global.bin"), "CB_Global_200k", "rel", C, "0", "200000"], suite_slab_sweep)
            run_cpp(["vartau", "A_Slab_Sweep", "16", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "rel", C, "0", "20000"], suite_slab_sweep)

        print("[3/4] Suite B: Generalized Kernels (Q5a Centroid, Q5b ExpDecay, Q5c ToD Tariff, Q6 Capped, Q7 BandPass, Q8 Sqrt Spline)...", flush=True)
        run_cpp(["general", "16", str(CANON / "cb_global.bin"), "CB_Global_200k", "200000"], suite_general)
        run_cpp(["general", "16", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "20000"], suite_general)

        out_path = OUT_DIR / "e014_vartau_general_results.json"
        out_path.write_text(
            json.dumps({
                "suite_vartau": suite_vartau,
                "suite_slab_sweep": suite_slab_sweep,
                "suite_general": suite_general,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[4/4] Saved e014 results to {out_path}", flush=True)
    finally:
        BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
