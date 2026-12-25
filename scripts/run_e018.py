#!/usr/bin/env python3
"""Runner for vldb27_ramp_interval_e018: Reviewer Non-Enumerating Controls, Boundary Contracts & GPU Warp Scan."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
CANON = TMP / "ramp_canon"
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SMOKE_DIR = OUT_DIR / "smoke"
SCRIPT_DIR = ROOT / "src"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SMOKE_DIR.mkdir(parents=True, exist_ok=True)

CPU_BIN = TMP / "ramp_e018_cpu_bin"
GPU_BIN = TMP / "ramp_e018_gpu_bin"


def run_bin(bin_path: Path, args: list[str], out_list: list):
    out = subprocess.check_output([str(bin_path)] + args, text=True)
    for line in out.strip().splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            print("   ", s, flush=True)
            continue
        print("   ", s, flush=True)
        row = json.loads(s)
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                raise RuntimeError(f"Non-finite value in {k}={v}: {row}")
        out_list.append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run remote small-sample CPU+GPU smoke validation.")
    args = ap.parse_args()

    sys.path.insert(0, str(SCRIPT_DIR))
    import datasets

    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[0/6] Preparing canonical binaries & compiling CPU + CUDA e018 binaries...", flush=True)
    datasets.prepare_all(force=False)

    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_e018_reviewer_controls.cpp"), "-o", str(CPU_BIN),
    ])
    subprocess.check_call([
        "/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_80", "-std=c++17", "-Xcompiler", "-Wall,-Wextra",
        str(SCRIPT_DIR / "ramp_e018_gpu_warp_bench.cu"), "-o", str(GPU_BIN),
    ])

    try:
        print("[1/6] Running CPU & GPU --self-test (incl. negative controls)...", flush=True)
        subprocess.check_call([str(CPU_BIN), "--self-test"])
        subprocess.check_call([str(GPU_BIN), "--self-test"])

        suite_boundary = []
        suite_dyn_augmap = []
        suite_offline_tausweep = []
        suite_coalesce_sweep = []
        suite_gpu_real = []
        suite_gpu_sweep = []

        run_bin(CPU_BIN, ["boundary"], suite_boundary)

        if args.smoke:
            print("[SMOKE] Running small-sample CPU & GPU smoke verification...", flush=True)
            run_bin(CPU_BIN, ["dyn_augmap", "smoke"], suite_dyn_augmap)
            run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "books_20k.bin"), "BOOKS_Smoke", "e012", "2000"], suite_offline_tausweep)
            run_bin(CPU_BIN, ["coalesce_sweep", "16", "smoke"], suite_coalesce_sweep)
            run_bin(GPU_BIN, ["real", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "604800", "1"], suite_gpu_real)
            run_bin(GPU_BIN, ["skew_sweep", "smoke"], suite_gpu_sweep)
            smoke_path = SMOKE_DIR / "e018_smoke_results.json"
            payload = {
                "suite_boundary": suite_boundary,
                "suite_dyn_augmap": suite_dyn_augmap,
                "suite_offline_tausweep": suite_offline_tausweep,
                "suite_coalesce_sweep": suite_coalesce_sweep,
                "suite_gpu_real": suite_gpu_real,
                "suite_gpu_sweep": suite_gpu_sweep,
            }
            for k, rows in payload.items():
                if not rows:
                    raise RuntimeError(f"Empty smoke output for {k}!")
            smoke_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[SMOKE PASS] Saved verified smoke payload to {smoke_path}", flush=True)
            return

        print("[2/6] Suite B: Dynamic BlockFenwick vs PAM-Style AugMap_WBT (200k -> 2M, incl. p50/p99/max tail latency)...", flush=True)
        run_bin(CPU_BIN, ["dyn_augmap"], suite_dyn_augmap)

        print("[3/6] Suite C: Online DurationFenwickRamp vs 16t Steelman Offline_TauSweep_Ramp...", flush=True)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "cb_global.bin"), "CB_Global_VarTau_e012", "e012", "10000"], suite_offline_tausweep)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "books_20k.bin"), "BOOKS_VarTau_e012", "e012", "10000"], suite_offline_tausweep)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "cb_global.bin"), "CB_Global_200k", "rel", "200000"], suite_offline_tausweep)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "cb_sess.bin"), "CB_Sess_200k", "rel", "200000"], suite_offline_tausweep)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "rel", "20000"], suite_offline_tausweep)
        run_bin(CPU_BIN, ["offline_tausweep", "16", str(CANON / "tpch_global.bin"), "TPCH_Global_50k", "rel", "50000"], suite_offline_tausweep)

        print("[4/6] Suite D: Coalescing-Ratio Isolation Sweep (|S|=2M, |R|=200k, P=64, k~256, u/m_p=0.1%..100%)...", flush=True)
        run_bin(CPU_BIN, ["coalesce_sweep", "16"], suite_coalesce_sweep)

        print("[5/6] Suite E: A100 GPU 32-Thread Warp-Cooperative ForwardScan (GPU_FS_Warp) + Intra-Warp Step Spread + Cold CUB Scratch...", flush=True)
        run_bin(GPU_BIN, ["real", str(CANON / "cb_global.bin"), "CB_Global_1Mx200k", "1800", "1"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "604800", "1"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_100k", "86400", "1", str(CANON / "books_qn100K.qbin")], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "tpch_global.bin"), "TPCH_Global_6Mx200k", "864000", "1"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "cb_sess.bin"), "ClickBench_Sess_1M", "1800", "0"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "cb_region.bin"), "ClickBench_Region_1M", "1800", "0"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "tpch_ln.bin"), "TPCH_ByLineNum_6Mx200k", "864000", "0"], suite_gpu_real)
        run_bin(GPU_BIN, ["real", str(CANON / "tpch_sf5.bin"), "TPCH_SF5_30Mx200k", "864000", "0"], suite_gpu_real)

        run_bin(GPU_BIN, ["skew_sweep"], suite_gpu_sweep)

        out_path = OUT_DIR / "e018_reviewer_controls_results.json"
        out_path.write_text(
            json.dumps({
                "suite_boundary": suite_boundary,
                "suite_dyn_augmap": suite_dyn_augmap,
                "suite_offline_tausweep": suite_offline_tausweep,
                "suite_coalesce_sweep": suite_coalesce_sweep,
                "suite_gpu_real": suite_gpu_real,
                "suite_gpu_sweep": suite_gpu_sweep,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[6/6] Saved e018 results to {out_path}", flush=True)
    finally:
        CPU_BIN.unlink(missing_ok=True)
        GPU_BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
