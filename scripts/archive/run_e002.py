#!/usr/bin/env python3
"""L2 6-Arm Fair Rotated-Warmup Benchmark Runner for ramp_interval (vldb27_ramp_interval_e002)."""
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
BIN = TMP / "ramp_l2_bench_bin"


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
    def as_i64(arr, label):
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite values in integer column {label} before int64 cast!")
        if np.ma.isMaskedArray(a) and np.ma.is_masked(a):
            raise ValueError(f"Masked NULL values in integer column {label}!")
        return np.ascontiguousarray(a, dtype=np.int64)
    with open(path, "wb") as f:
        f.write(np.uint64(len(s_k)).tobytes())
        f.write(np.uint64(len(r_k)).tobytes())
        f.write(as_i64(s_k, "s_k").tobytes())
        f.write(as_i64(s_st, "s_st").tobytes())
        f.write(as_i64(s_en, "s_en").tobytes())
        f.write(np.ascontiguousarray(s_w, dtype=np.float64).tobytes())
        f.write(as_i64(r_k, "r_k").tobytes())
        f.write(as_i64(r_st, "r_st").tobytes())
        f.write(as_i64(r_en, "r_en").tobytes())


def bench_duckdb_4q(con, ds_name: str, s_tbl: str, q_tbl: str, s_key: str, q_key: str, tau_ex: int, tau_cn: int, duck_rows: list):
    queries = [
        ("Q1_PRORATA", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s ON q.{q_key} = s.{s_key} AND q.st < s.en AND s.st < q.en
                WHERE q.en > q.st AND s.en > s.st
                GROUP BY q.rowid
            )
        """),
        ("Q2_EXCESS_TAU", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st) - {tau_ex})::DOUBLE * s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s
                  ON q.{q_key} = s.{s_key} AND q.st + {tau_ex} < s.en AND s.st + {tau_ex} < q.en
                WHERE q.en - q.st > {tau_ex} AND s.en - s.st > {tau_ex}
                GROUP BY q.rowid
            )
        """),
        ("Q3_REL_UNCERTAIN", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM(((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE / (s.en - s.st)::DOUBLE) * s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s ON q.{q_key} = s.{s_key} AND q.st < s.en AND s.st < q.en
                WHERE q.en > q.st AND s.en > s.st
                GROUP BY q.rowid
            )
        """),
        ("Q4_DUR_COUNT", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM(s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s
                  ON q.{q_key} = s.{s_key} AND q.st + {tau_cn} <= s.en AND s.st + {tau_cn} <= q.en
                WHERE q.en - q.st >= {tau_cn} AND s.en - s.st >= {tau_cn}
                GROUP BY q.rowid
            )
        """),
    ]
    for wname, sql in queries:
        t0 = time.perf_counter()
        res = con.execute(sql).fetchall()
        dt = (time.perf_counter() - t0) * 1000.0
        row = {
            "dataset": ds_name,
            "workload": wname,
            "threads": 16,
            "arm": "DuckDB_1_5_6_SQL",
            "ms": round(dt, 3),
            "active_q": int(res[0][0]),
            "total_agg": float(res[0][1]),
        }
        duck_rows.append(row)
        print(f"    DuckDB (16t) {ds_name:24s} {wname:17s}: {dt:9.2f} ms | act={res[0][0]} sum={res[0][1]:.2f}")


def main():
    import sys
    only_region = "--only-region" in sys.argv
    os.environ["TMPDIR"] = str(TMP)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_l2_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    con = setup_duckdb()
    duck_rows = []
    ln200_bin = TMP / "ramp_e002_tpch_ln200k.bin"
    sp_bin = TMP / "ramp_e002_tpch_supp600k.bin"
    if not only_region:
        try:
            con.execute("LOAD tpch;")
        except Exception:
            con.execute("INSTALL tpch; LOAD tpch;")
        con.execute("CALL dbgen(sf=1);")

        # 1) TPC-H SF=1 shipping intervals: ByLineNum (6Mx200k; DuckDB capped on 20k) + BySupp (6Mx600k)
        print("[1/4] Preparing TPC-H SF=1 (ByLineNum 6Mx200k & BySupp 6Mx600k)...")
        con.execute("""
            CREATE TABLE tpch_iv AS
            SELECT l_suppkey::BIGINT AS sk, l_linenumber::BIGINT AS lk,
                   epoch(l_shipdate)::BIGINT AS st, epoch(l_receiptdate)::BIGINT AS en,
                   l_extendedprice::DOUBLE AS w
            FROM lineitem
            WHERE l_shipdate < l_receiptdate;
        """)
        con.execute("CREATE TABLE tpch_q200k AS SELECT lk AS rk, st, en FROM tpch_iv USING SAMPLE 200000 ROWS (reservoir, 42);")
        con.execute("CREATE TABLE tpch_q20k AS SELECT rk, st, en FROM tpch_q200k LIMIT 20000;")
        bench_duckdb_4q(con, "TPCH_ByLineNum_6Mx20k", "tpch_iv", "tpch_q20k", "lk", "rk", 864000, 864000, duck_rows)

        s_np = con.execute("SELECT lk, st, en, w FROM tpch_iv").fetchnumpy()
        q200_np = con.execute("SELECT rk, st, en FROM tpch_q200k").fetchnumpy()
        write_interval_bin(ln200_bin, s_np["lk"], s_np["st"], s_np["en"], s_np["w"],
                           q200_np["rk"], q200_np["st"], q200_np["en"])

        con.execute("CREATE TABLE tpch_supp_q600k AS SELECT sk AS rk, st, en FROM tpch_iv LIMIT 600000;")
        bench_duckdb_4q(con, "TPCH_BySupp_6Mx600k", "tpch_iv", "tpch_supp_q600k", "sk", "rk", 864000, 864000, duck_rows)

        s_sp_np = con.execute("SELECT sk, st, en, w FROM tpch_iv").fetchnumpy()
        q_sp_np = con.execute("SELECT rk, st, en FROM tpch_supp_q600k").fetchnumpy()
        write_interval_bin(sp_bin, s_sp_np["sk"], s_sp_np["st"], s_sp_np["en"], s_sp_np["w"],
                           q_sp_np["rk"], q_sp_np["st"], q_sp_np["en"])
        con.execute("DROP TABLE tpch_iv; DROP TABLE tpch_q200k; DROP TABLE tpch_q20k; DROP TABLE tpch_supp_q600k;")

    # 2) ClickBench Sessions (CounterID coarse) & ClickBench Region (non-NULL CounterID, RegionID!)
    print("[2/4] Preparing ClickBench Sessions (CounterID) & ClickBench Region ((CounterID, RegionID))...")
    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT
            COALESCE(CounterID, 0)::BIGINT AS ck,
            (COALESCE(CounterID, 0)::BIGINT * 1048576 + MOD(ABS(COALESCE(RegionID, 0)::BIGINT), 1048576))::BIGINT AS crk,
            MIN(EventTime)::BIGINT AS st,
            GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
            COUNT(*)::DOUBLE AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, RegionID, UserID;
    """)
    cbs_np = con.execute("SELECT ck, crk, st, en, w FROM cb_sess").fetchnumpy()
    cb_bin = TMP / "ramp_e002_cb_sess.bin"
    if not only_region:
        con.execute("""
            CREATE TABLE cb_q_sess AS
            SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en
            FROM cb_sess
            USING SAMPLE 200000 ROWS (reservoir, 7);
        """)
        bench_duckdb_4q(con, "ClickBench_Sess_1M", "cb_sess", "cb_q_sess", "ck", "rk", 1800, 1800, duck_rows)
        cbq_np = con.execute("SELECT rk, st, en FROM cb_q_sess").fetchnumpy()
        write_interval_bin(cb_bin, cbs_np["ck"], cbs_np["st"], cbs_np["en"], cbs_np["w"],
                           cbq_np["rk"], cbq_np["st"], cbq_np["en"])

    con.execute("""
        CREATE TABLE cb_q_reg AS
        SELECT crk AS rk, st - 1800 AS st, en + 1800 AS en
        FROM cb_sess
        USING SAMPLE 200000 ROWS (reservoir, 19);
    """)
    bench_duckdb_4q(con, "ClickBench_Region_1M", "cb_sess", "cb_q_reg", "crk", "rk", 1800, 1800, duck_rows)
    cbqr_np = con.execute("SELECT rk, st, en FROM cb_q_reg").fetchnumpy()
    cbr_bin = TMP / "ramp_e002_cb_region.bin"
    write_interval_bin(cbr_bin, cbs_np["crk"], cbs_np["st"], cbs_np["en"], cbs_np["w"],
                       cbqr_np["rk"], cbqr_np["st"], cbqr_np["en"])
    con.close()

    # 3) Run 5-Arm Fair Rotated-Warmup C++ Benchmarks (16t)
    print("[3/4] Running 5-Arm Fair Rotated-Warmup C++ Benchmarks (16t)...")
    cpp_rows = []
    if only_region:
        bins = [("ClickBench_Region_1M", cbr_bin, 1800, 1800, 1)]
    else:
        bins = [
            ("ClickBench_Sess_1M", cb_bin, 1800, 1800, 1),
            ("ClickBench_Region_1M", cbr_bin, 1800, 1800, 1),
            ("TPCH_ByLineNum_6Mx200k", ln200_bin, 864000, 864000, 1),
            ("TPCH_BySupp_6Mx600k", sp_bin, 864000, 864000, 1),
        ]
    for label, path, tex, tcn, hall in bins:
        out = subprocess.check_output(
            [str(BIN), "bench_bin", "16", str(path), label, str(tex), str(tcn), str(hall)],
            text=True,
        )
        for line in out.strip().splitlines():
            print("   ", line)
            cpp_rows.append(json.loads(line))

    if only_region:
        old_path = OUT_DIR / "e002_ramp_l2_results.json"
        old = json.loads(old_path.read_text(encoding="utf-8"))
        new_duck = [r for r in old["duckdb"] if r["dataset"] != "ClickBench_Region_1M"] + duck_rows
        new_cpp = [r for r in old["cpp"] if r["dataset"] != "ClickBench_Region_1M"] + cpp_rows
        old_path.write_text(json.dumps({"duckdb": new_duck, "cpp": new_cpp}, indent=2), encoding="utf-8")
        print(f"Merged fixed ClickBench_Region_1M into {old_path}")
        for p in (BIN, cbr_bin):
            p.unlink(missing_ok=True)
        return

    print("[4/4] Running Fair Rotated-Warmup Adversarial Boundaries (ZeroOverlap 2Mx2M & TinyPart P=500k)...")
    out = subprocess.check_output([str(BIN), "bench_synth", "16"], text=True)
    for line in out.strip().splitlines():
        print("   ", line)
        cpp_rows.append(json.loads(line))

    out_path = OUT_DIR / "e002_ramp_l2_results.json"
    out_path.write_text(json.dumps({"duckdb": duck_rows, "cpp": cpp_rows}, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")

    for p in (BIN, ln200_bin, sp_bin, cb_bin, cbr_bin):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
