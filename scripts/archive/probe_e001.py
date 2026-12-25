#!/usr/bin/env python3
"""L1 Diagnostic Probe Runner for ramp_interval (vldb27_ramp_interval_e001)."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_interval_bench_bin"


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
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra",
        str(SCRIPT_DIR / "ramp_interval_bench.cpp"), "-o", str(BIN)
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    con = setup_duckdb()
    duck_rows = []
    try:
        con.execute("LOAD tpch;")
    except Exception:
        con.execute("INSTALL tpch; LOAD tpch;")
    con.execute("CALL dbgen(sf=1);")

    # 1) TPC-H SF=1 active shipping intervals [shipdate, receiptdate]
    print("[1/4] Preparing TPC-H SF=1 (6M) shipping intervals...")
    con.execute("""
        CREATE TABLE tpch_iv AS
        SELECT l_suppkey::BIGINT AS sk, l_linenumber::BIGINT AS lk,
               epoch(l_shipdate)::BIGINT AS st, epoch(l_receiptdate)::BIGINT AS en,
               l_extendedprice::DOUBLE AS w
        FROM lineitem
        WHERE l_shipdate < l_receiptdate;
    """)

    # 1a) Coarse partitions ByLineNum (7 partitions): 6M x 20k for DuckDB sanity + 6M x 200k for C++
    con.execute("CREATE TABLE tpch_q20k AS SELECT lk AS rk, st, en FROM tpch_iv LIMIT 20000;")
    t0 = time.perf_counter()
    res_ln = con.execute("""
        SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
            FROM tpch_q20k q JOIN tpch_iv s ON q.rk = s.lk AND q.st < s.en AND s.st < q.en
            GROUP BY q.rowid
        )
    """).fetchall()
    dt_ln = (time.perf_counter() - t0) * 1000.0
    duck_rows.append({"dataset": "TPCH_ByLineNum_6Mx20k", "workload": "Q1_PRORATA", "threads": 16,
                      "ms": round(dt_ln, 3), "active_q": int(res_ln[0][0]), "total_agg": float(res_ln[0][1])})
    print(f"    DuckDB (16t) TPCH_ByLineNum_6Mx20k Q1_PRORATA: {dt_ln:8.1f} ms | act={res_ln[0][0]} sum={res_ln[0][1]:.2f}")

    # Export ByLineNum_6Mx20k AND ByLineNum_6Mx200k
    s_np = con.execute("SELECT lk, st, en, w FROM tpch_iv").fetchnumpy()
    q20_np = con.execute("SELECT rk, st, en FROM tpch_q20k").fetchnumpy()
    ln20_bin = TMP / "ramp_tpch_ln20k.bin"
    write_interval_bin(ln20_bin, s_np["lk"], s_np["st"], s_np["en"], s_np["w"],
                       q20_np["rk"], q20_np["st"], q20_np["en"])

    con.execute("CREATE TABLE tpch_q200k AS SELECT lk AS rk, st, en FROM tpch_iv USING SAMPLE 200000 ROWS (reservoir, 42);")
    q200_np = con.execute("SELECT rk, st, en FROM tpch_q200k").fetchnumpy()
    ln200_bin = TMP / "ramp_tpch_ln200k.bin"
    write_interval_bin(ln200_bin, s_np["lk"], s_np["st"], s_np["en"], s_np["w"],
                       q200_np["rk"], q200_np["st"], q200_np["en"])

    # 1b) Fine partitions BySupp (10k partitions): 6M x 600k
    con.execute("CREATE TABLE tpch_supp_q600k AS SELECT sk AS rk, st, en FROM tpch_iv LIMIT 600000;")
    t0 = time.perf_counter()
    res_sp = con.execute("""
        SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
            FROM tpch_supp_q600k q JOIN tpch_iv s ON q.rk = s.sk AND q.st < s.en AND s.st < q.en
            GROUP BY q.rowid
        )
    """).fetchall()
    dt_sp = (time.perf_counter() - t0) * 1000.0
    duck_rows.append({"dataset": "TPCH_BySupp_6Mx600k", "workload": "Q1_PRORATA", "threads": 16,
                      "ms": round(dt_sp, 3), "active_q": int(res_sp[0][0]), "total_agg": float(res_sp[0][1])})
    print(f"    DuckDB (16t) TPCH_BySupp_6Mx600k  Q1_PRORATA: {dt_sp:8.1f} ms | act={res_sp[0][0]} sum={res_sp[0][1]:.2f}")

    s_sp_np = con.execute("SELECT sk, st, en, w FROM tpch_iv").fetchnumpy()
    q_sp_np = con.execute("SELECT rk, st, en FROM tpch_supp_q600k").fetchnumpy()
    sp_bin = TMP / "ramp_tpch_supp600k.bin"
    write_interval_bin(sp_bin, s_sp_np["sk"], s_sp_np["st"], s_sp_np["en"], s_sp_np["w"],
                       q_sp_np["rk"], q_sp_np["st"], q_sp_np["en"])
    con.execute("DROP TABLE tpch_iv; DROP TABLE tpch_q20k; DROP TABLE tpch_q200k; DROP TABLE tpch_supp_q600k;")

    # 2) ClickBench 5M User Session Intervals by CounterID
    print("[2/4] Preparing ClickBench 5M User Sessions -> Interval overlap join...")
    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT
            CounterID::BIGINT AS ck,
            MIN(EventTime)::BIGINT AS st,
            GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
            COUNT(*)::DOUBLE AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, UserID;
    """)
    con.execute("""
        CREATE TABLE cb_q AS
        SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en
        FROM cb_sess
        USING SAMPLE 200000 ROWS (reservoir, 7);
    """)
    t0 = time.perf_counter()
    res_cb = con.execute("""
        SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
            FROM cb_q q JOIN cb_sess s ON q.rk = s.ck AND q.st < s.en AND s.st < q.en
            GROUP BY q.rowid
        )
    """).fetchall()
    dt_cb = (time.perf_counter() - t0) * 1000.0
    duck_rows.append({"dataset": "ClickBench_Sess_1M", "workload": "Q1_PRORATA", "threads": 16,
                      "ms": round(dt_cb, 3), "active_q": int(res_cb[0][0]), "total_agg": float(res_cb[0][1])})
    print(f"    DuckDB (16t) ClickBench_Sess_1M   Q1_PRORATA: {dt_cb:8.1f} ms | act={res_cb[0][0]} sum={res_cb[0][1]:.2f}")

    cbs_np = con.execute("SELECT ck, st, en, w FROM cb_sess").fetchnumpy()
    cbq_np = con.execute("SELECT rk, st, en FROM cb_q").fetchnumpy()
    cb_bin = TMP / "ramp_cb_sess.bin"
    write_interval_bin(cb_bin, cbs_np["ck"], cbs_np["st"], cbs_np["en"], cbs_np["w"],
                       cbq_np["rk"], cbq_np["st"], cbq_np["en"])
    con.close()

    cpp_rows = []
    # Match tau_excess = 864000s (10 days for TPC-H, 1800s for ClickBench)
    bins = [
        ("TPCH_ByLineNum_6Mx20k", ln20_bin, 864000, 864000, (16, 1)),
        ("TPCH_ByLineNum_6Mx200k", ln200_bin, 864000, 864000, (16,)),
        ("TPCH_BySupp_6Mx600k", sp_bin, 864000, 864000, (16, 1)),
        ("ClickBench_Sess_1M", cb_bin, 1800, 1800, (16, 1)),
    ]
    print("[3/4] Running C++ real-world interval benchmarks...")
    for label, path, tex, tcn, ths in bins:
        for th in ths:
            out = subprocess.check_output([str(BIN), "bench_bin", str(th), str(path), label, str(tex), str(tcn)], text=True)
            for line in out.strip().splitlines():
                print("   ", line)
                cpp_rows.append(json.loads(line))

    print("[4/4] Running C++ adversarial boundaries (ZeroOverlap 2Mx2M & TinyPart P=500k)...")
    out = subprocess.check_output([str(BIN), "bench_synth", "16"], text=True)
    for line in out.strip().splitlines():
        print("   ", line)
        cpp_rows.append(json.loads(line))

    out_path = OUT_DIR / "e001_ramp_results.json"
    out_path.write_text(json.dumps({"duckdb": duck_rows, "cpp": cpp_rows}, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")

    for p in (BIN, ln20_bin, ln200_bin, sp_bin, cb_bin):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
