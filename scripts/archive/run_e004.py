#!/usr/bin/env python3
"""L2 Numerical Precision & Timestamp Scale Stress Runner (vldb27_ramp_interval_e004)."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_precision_bench_bin"


def main():
    os.environ["TMPDIR"] = str(TMP)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_precision_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])
    out = subprocess.check_output([str(BIN)], text=True)
    rows = []
    for line in out.strip().splitlines():
        print("   ", line)
        rows.append(json.loads(line))
    out_path = OUT_DIR / "e004_precision_results.json"
    out_path.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    print(f"Saved precision results to {out_path}")
    BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
