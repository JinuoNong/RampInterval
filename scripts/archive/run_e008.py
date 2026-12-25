#!/usr/bin/env python3
"""L3 Dynamic Insert/Delete/Query Crossover Runner (vldb27_ramp_interval_e008)."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_dynamic_bench_bin"


def setup_duckdb():
    import duckdb
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute("PRAGMA threads=16;")
    return con


def write_interval_bin(path: Path, s_k, s_st, s_en, s_w, r_k, r_st, r_en):
    import numpy as np
    with open(path, "wb") as f:
        f.write(np.uint64(len(s_k)).tobytes())
        f.write(np.uint64(len(r_k)).tobytes())
        f.write(np.ascontiguousarray(s_k, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_st, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_en, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_w, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(r_k, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(r_st, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(r_en, dtype=np.int64).tobytes())


def main():
    os.environ["TMPDIR"] = str(TMP)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_dynamic_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    con = setup_duckdb()
    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT COALESCE(CounterID, 0)::BIGINT AS ck,
               MIN(EventTime)::BIGINT AS st,
               GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
               COUNT(*)::DOUBLE AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, UserID
        ORDER BY MIN(EventTime);
    """)
    con.execute("CREATE TABLE cb_q AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess USING SAMPLE 200000 ROWS (reservoir, 7);")
    cbs = con.execute("SELECT ck, st, en, w FROM cb_sess").fetchnumpy()
    cbq = con.execute("SELECT rk, st, en FROM cb_q").fetchnumpy()
    con.close()

    cb_bin = TMP / "p3_cb_dyn.bin"
    write_interval_bin(cb_bin, cbs["ck"], cbs["st"], cbs["en"], cbs["w"], cbq["rk"], cbq["st"], cbq["en"])

    print("[e008] Running 4-arm dynamic write/read mix crossover (w=0..99.5%)...")
    out = subprocess.check_output([str(BIN), "bench", str(cb_bin)], text=True)
    rows = []
    for line in out.strip().splitlines():
        print("   ", line)
        rows.append(json.loads(line))
    out_path = OUT_DIR / "e008_dynamic_results.json"
    out_path.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")
    cb_bin.unlink(missing_ok=True)
    BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
