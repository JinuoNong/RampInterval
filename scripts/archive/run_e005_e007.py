#!/usr/bin/env python3
"""Phase 3 Runner: Subtraction Audit (e005), 2D Crossover Grid (e006), & RDTSCP/Perf (e007)."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_phase3_bench_bin"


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
        str(SCRIPT_DIR / "ramp_phase3_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    # Prepare ClickBench_Sess_1M and TPCH binaries for e005 ablation
    con = setup_duckdb()
    try:
        con.execute("LOAD tpch;")
    except Exception:
        con.execute("INSTALL tpch; LOAD tpch;")
    con.execute("CALL dbgen(sf=1);")
    con.execute("""
        CREATE TABLE tpch_iv AS
        SELECT l_suppkey::BIGINT AS sk, l_linenumber::BIGINT AS lk,
               epoch(l_shipdate)::BIGINT AS st, epoch(l_receiptdate)::BIGINT AS en,
               l_extendedprice::DOUBLE AS w
        FROM lineitem WHERE l_shipdate < l_receiptdate;
    """)
    con.execute("CREATE TABLE tpch_q200 AS SELECT lk AS rk, st, en FROM tpch_iv USING SAMPLE 200000 ROWS (reservoir, 42);")
    s1 = con.execute("SELECT lk, st, en, w FROM tpch_iv").fetchnumpy()
    q1 = con.execute("SELECT rk, st, en FROM tpch_q200").fetchnumpy()
    ln_bin = TMP / "p3_tpch_ln200k.bin"
    write_interval_bin(ln_bin, s1["lk"], s1["st"], s1["en"], s1["w"], q1["rk"], q1["st"], q1["en"])

    con.execute("CREATE TABLE tpch_sq AS SELECT sk AS rk, st, en FROM tpch_iv LIMIT 600000;")
    s2 = con.execute("SELECT sk, st, en, w FROM tpch_iv").fetchnumpy()
    q2 = con.execute("SELECT rk, st, en FROM tpch_sq").fetchnumpy()
    sp_bin = TMP / "p3_tpch_supp600k.bin"
    write_interval_bin(sp_bin, s2["sk"], s2["st"], s2["en"], s2["w"], q2["rk"], q2["st"], q2["en"])

    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT COALESCE(CounterID, 0)::BIGINT AS ck, MIN(EventTime)::BIGINT AS st,
               GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
               COUNT(*)::DOUBLE AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, UserID;
    """)
    con.execute("CREATE TABLE cb_q AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess USING SAMPLE 200000 ROWS (reservoir, 7);")
    cbs = con.execute("SELECT ck, st, en, w FROM cb_sess").fetchnumpy()
    cbq = con.execute("SELECT rk, st, en FROM cb_q").fetchnumpy()
    cb_bin = TMP / "p3_cb_sess.bin"
    write_interval_bin(cb_bin, cbs["ck"], cbs["st"], cbs["en"], cbs["w"], cbq["rk"], cbq["st"], cbq["en"])
    con.close()

    # e005: Leave-One-Out Subtraction Audit
    print("[e005] Running Leave-One-Out Subtraction Audit (16t, rotated median-of-3)...")
    e005_rows = []
    for label, path in [
        ("ClickBench_Sess_1M", str(cb_bin)),
        ("TPCH_ByLineNum_6Mx200k", str(ln_bin)),
        ("TPCH_BySupp_6Mx600k", str(sp_bin)),
        ("Adv_ZeroOverlap_2Mx2M", "NONE"),
        ("Adv_TinyPart_2M_P500k", "NONE"),
    ]:
        out = subprocess.check_output([str(BIN), "e005_ablation", label, path], text=True)
        for line in out.strip().splitlines():
            print("   ", line)
            e005_rows.append(json.loads(line))
    (OUT_DIR / "e005_ablation_results.json").write_text(json.dumps({"results": e005_rows}, indent=2), encoding="utf-8")

    for p in (cb_bin, ln_bin, sp_bin):
        p.unlink(missing_ok=True)

    # e006: 6 x 6 2D Crossover Grid
    print("[e006] Running 6x6 2D Crossover Boundary Grid (|S|=2M, 16t)...")
    e006_rows = []
    out6 = subprocess.check_output([str(BIN), "e006_crossover"], text=True)
    for line in out6.strip().splitlines():
        print("   ", line)
        e006_rows.append(json.loads(line))
    (OUT_DIR / "e006_crossover_results.json").write_text(json.dumps({"results": e006_rows}, indent=2), encoding="utf-8")

    # e007: RDTSCP Cycle & Work-Counter Attribution + Optional perf stat probe
    print("[e007] Running RDTSCP cycle & work-counter attribution (1t)...")
    e007_rows = []
    out7 = subprocess.check_output([str(BIN), "e007_cycles"], text=True)
    for line in out7.strip().splitlines():
        print("   ", line)
        e007_rows.append(json.loads(line))

    perf_info = {"available": False, "output": ""}
    try:
        pcheck = subprocess.run(
            ["perf", "stat", "-e", "cycles,instructions,branches,branch-misses,cache-references,cache-misses",
             str(BIN), "--self-test"],
            capture_output=True, text=True, timeout=15
        )
        perf_info = {"available": pcheck.returncode == 0, "stderr": pcheck.stderr.strip(), "returncode": pcheck.returncode}
        print("[e007] perf check:", perf_info["returncode"], perf_info["stderr"][:300])
    except Exception as ex:
        perf_info = {"available": False, "error": str(ex)}

    (OUT_DIR / "e007_cycles_results.json").write_text(
        json.dumps({"results": e007_rows, "perf_probe": perf_info}, indent=2),
        encoding="utf-8",
    )
    BIN.unlink(missing_ok=True)
    print("Saved e005, e006, e007 results successfully.")


if __name__ == "__main__":
    main()
