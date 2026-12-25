#!/usr/bin/env python3
"""Runner for vldb27_ramp_interval_e017: NVIDIA A100 Lockstep SIMT GPU Benchmark (P=1 & CSR Multi-Partition)."""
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
BIN = TMP / "ramp_e017_gpu_bin"


def run_gpu(args: list[str], out_list: list):
    out = subprocess.check_output([str(BIN)] + args, text=True)
    for line in out.strip().splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            print("   ", s, flush=True)
            continue
        print("   ", s, flush=True)
        out_list.append(json.loads(s))


def main():
    sys.path.insert(0, str(SCRIPT_DIR))
    import datasets

    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    datasets.prepare_all(force=False)

    print("[0/3] Compiling ramp_e017_gpu_bench.cu for A100 (sm_80)...", flush=True)
    subprocess.check_call([
        "/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_80", "-std=c++17", "-Xcompiler", "-Wall,-Wextra",
        str(SCRIPT_DIR / "ramp_e017_gpu_bench.cu"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    rows_real = []
    rows_sweep = []
    try:
        print("[1/3] Suite A: Real P=1 + Multi-Partition CSR Workloads (Warm GPU-Resident + Cold PCIe E2E)...", flush=True)
        # P=1 global tables (with SS-HINT-PreAgg & Cold PCIe CUB narrow-bit build)
        run_gpu(["real", str(CANON / "cb_global.bin"), "CB_Global_1Mx200k", "1800", "1", "1"], rows_real)
        run_gpu(["real", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "604800", "1", "1"], rows_real)
        run_gpu(["real", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_100k", "86400", "1", "1", str(CANON / "books_qn100K.qbin")], rows_real)
        run_gpu(["real", str(CANON / "tpch_global.bin"), "TPCH_Global_6Mx200k", "864000", "1", "1"], rows_real)

        # Multi-partition CSR tables (warm probing)
        run_gpu(["real", str(CANON / "cb_sess.bin"), "ClickBench_Sess_1M", "1800", "1", "0"], rows_real)
        run_gpu(["real", str(CANON / "cb_region.bin"), "ClickBench_Region_1M", "1800", "0", "0"], rows_real)
        run_gpu(["real", str(CANON / "tpch_ln.bin"), "TPCH_ByLineNum_6Mx200k", "864000", "1", "0"], rows_real)
        run_gpu(["real", str(CANON / "tpch_sf5.bin"), "TPCH_SF5_30Mx200k", "864000", "0", "0"], rows_real)

        print("[2/3] Suite B: Uniform vs Skewed Overlap Divergence Sweep (k = 4..4096, 2M x 200k)...", flush=True)
        run_gpu(["skew_sweep"], rows_sweep)

        out_path = OUT_DIR / "e017_gpu_a100_results.json"
        out_path.write_text(
            json.dumps({
                "suite_gpu_real": rows_real,
                "suite_gpu_divergence_sweep": rows_sweep,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[3/3] Saved e017 results to {out_path}", flush=True)
    finally:
        BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
