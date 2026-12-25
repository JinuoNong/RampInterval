#!/usr/bin/env python3
"""L3 Reviewer-Proof Benchmark Runner (vldb27_ramp_interval_e010):
  Suite A: Unpartitioned Global Temporal Overlap (P=1, all keys=0) on ClickBench 1M & TPC-H 6M
  Suite B: Partitioned Comparison incl. Willard 1985 RangeTree2D_Morsel vs RampInterval_Morsel & HINT_PreAgg_Morsel
  Suite C: Symmetric 1..32 Thread Skew Scaling Elimination (Key vs Morsel across ClickBench & TPC-H LineNum)
"""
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
BIN = TMP / "ramp_e010_bench_bin"


def setup_duckdb(threads=16):
    import duckdb
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute(f"PRAGMA threads={threads};")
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


def bench_duckdb_global_2k(con, ds_name: str, s_tbl: str, q_tbl: str, tau: int, duck_rows: list):
    queries = [
        ("Q1_PRORATA", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s ON q.st < s.en AND s.st < q.en
                WHERE q.en > q.st AND s.en > s.st
                GROUP BY q.rowid
            )
        """),
        ("Q4_DUR_COUNT", f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM(s.w) AS pr
                FROM {q_tbl} q JOIN {s_tbl} s ON q.st + {tau} <= s.en AND s.st + {tau} <= q.en
                WHERE q.en - q.st >= {tau} AND s.en - s.st >= {tau}
                GROUP BY q.rowid
            )
        """),
    ]
    for wname, sql in queries:
        t0 = time.perf_counter()
        res = con.execute(sql).fetchall()
        dt = (time.perf_counter() - t0) * 1000.0
        row = {
            "suite": "A_Global_P1_DuckDB_2k",
            "dataset": ds_name,
            "workload": wname,
            "threads": 16,
            "arm": "DuckDB_1_5_6_SQL_2kSub",
            "ms": round(dt, 3),
            "active_q": int(res[0][0]),
            "total_agg": float(res[0][1]),
        }
        duck_rows.append(row)
        print(f"    DuckDB (16t, 2k sub) {ds_name:24s} {wname}: {dt:8.2f} ms | act={res[0][0]}")


def run_cmd(suite: str, th: int, bin_path: Path, ds: str, tau_ex: int, tau_cn: int, arms: str, wls: str, out_list: list):
    print(f"    [{suite}] {ds} (t={th}) arms=[{arms}] wls=[{wls}]")
    out = subprocess.check_output(
        [str(BIN), "bench", suite, str(th), str(bin_path), ds, str(tau_ex), str(tau_cn), arms, wls],
        text=True,
    )
    for line in out.strip().splitlines():
        print("     ", line)
        out_list.append(json.loads(line))


def main():
    import numpy as np
    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_morsel_2d_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    temp_bins = []
    duck_rows = []
    cpp_rows = []
    try:
        con = setup_duckdb(16)
        try:
            con.execute("LOAD tpch;")
        except Exception:
            con.execute("INSTALL tpch; LOAD tpch;")

        print("[1/4] Generating ClickBench binary tables...")
        # Partitioned matches e002 (CounterID, RegionID, UserID)
        con.execute("""
            CREATE TABLE cb_sess2 AS
            SELECT
                COALESCE(CounterID, 0)::BIGINT AS ck,
                (COALESCE(CounterID, 0)::BIGINT * 1048576 + MOD(ABS(COALESCE(RegionID, 0)::BIGINT), 1048576))::BIGINT AS crk,
                MIN(EventTime)::BIGINT AS st,
                GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
                COUNT(*)::DOUBLE AS w
            FROM read_parquet('data/clickbench/hits_*.parquet')
            GROUP BY CounterID, RegionID, UserID;
        """)
        cbs2 = con.execute("SELECT ck, crk, st, en, w FROM cb_sess2").fetchnumpy()
        con.execute("CREATE TABLE cb_q_sess2 AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess2 USING SAMPLE 200000 ROWS (reservoir, 7);")
        con.execute("CREATE TABLE cb_q_sess2_2k AS SELECT st, en FROM cb_q_sess2 LIMIT 2000;")
        bench_duckdb_global_2k(con, "ClickBench_Global_P1_1Mx2k", "cb_sess2", "cb_q_sess2_2k", 1800, duck_rows)

        cbq2 = con.execute("SELECT rk, st, en FROM cb_q_sess2").fetchnumpy()
        con.execute("CREATE TABLE cb_q_reg2 AS SELECT crk AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess2 USING SAMPLE 200000 ROWS (reservoir, 19);")
        cbqr2 = con.execute("SELECT rk, st, en FROM cb_q_reg2").fetchnumpy()

        # Thread scaling matches e003 (CounterID, UserID -> 74 parts)
        con.execute("""
            CREATE TABLE cb_sess3 AS
            SELECT COALESCE(CounterID, 0)::BIGINT AS ck,
                   MIN(EventTime)::BIGINT AS st,
                   GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
                   COUNT(*)::DOUBLE AS w
            FROM read_parquet('data/clickbench/hits_*.parquet')
            GROUP BY CounterID, UserID;
        """)
        con.execute("CREATE TABLE cb_q_sess3 AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess3 USING SAMPLE 200000 ROWS (reservoir, 7);")
        cbs3 = con.execute("SELECT ck, st, en, w FROM cb_sess3").fetchnumpy()
        cbq3 = con.execute("SELECT rk, st, en FROM cb_q_sess3").fetchnumpy()
        con.execute("DROP TABLE cb_sess2; DROP TABLE cb_q_sess2; DROP TABLE cb_q_sess2_2k; DROP TABLE cb_q_reg2; DROP TABLE cb_sess3; DROP TABLE cb_q_sess3;")

        cb_glob_bin = TMP / "ramp_e010_cb_glob.bin"
        cb_sess2_bin = TMP / "ramp_e010_cb_sess2.bin"
        cb_reg2_bin = TMP / "ramp_e010_cb_reg2.bin"
        cb_sess3_bin = TMP / "ramp_e010_cb_sess3.bin"
        temp_bins.extend([cb_glob_bin, cb_sess2_bin, cb_reg2_bin, cb_sess3_bin])

        write_interval_bin(cb_glob_bin, np.zeros_like(cbs2["ck"]), cbs2["st"], cbs2["en"], cbs2["w"],
                           np.zeros_like(cbq2["rk"]), cbq2["st"], cbq2["en"])
        write_interval_bin(cb_sess2_bin, cbs2["ck"], cbs2["st"], cbs2["en"], cbs2["w"],
                           cbq2["rk"], cbq2["st"], cbq2["en"])
        write_interval_bin(cb_reg2_bin, cbs2["crk"], cbs2["st"], cbs2["en"], cbs2["w"],
                           cbqr2["rk"], cbqr2["st"], cbqr2["en"])
        write_interval_bin(cb_sess3_bin, cbs3["ck"], cbs3["st"], cbs3["en"], cbs3["w"],
                           cbq3["rk"], cbq3["st"], cbq3["en"])

        print("[2/4] Generating TPC-H SF=1 binary tables...")
        con.execute("CALL dbgen(sf=1);")
        con.execute("""
            CREATE TABLE tpch_iv AS
            SELECT l_linenumber::BIGINT AS lk, epoch(l_shipdate)::BIGINT AS st,
                   epoch(l_receiptdate)::BIGINT AS en, l_extendedprice::DOUBLE AS w
            FROM lineitem WHERE l_shipdate < l_receiptdate;
        """)
        con.execute("CREATE TABLE tpch_q200 AS SELECT lk AS rk, st, en FROM tpch_iv USING SAMPLE 200000 ROWS (reservoir, 42);")
        con.execute("CREATE TABLE tpch_q2k AS SELECT st, en FROM tpch_q200 LIMIT 2000;")
        bench_duckdb_global_2k(con, "TPCH_Global_P1_6Mx2k", "tpch_iv", "tpch_q2k", 864000, duck_rows)

        ts_np = con.execute("SELECT lk, st, en, w FROM tpch_iv").fetchnumpy()
        tq_np = con.execute("SELECT rk, st, en FROM tpch_q200").fetchnumpy()
        con.close()

        tpch_glob_bin = TMP / "ramp_e010_tpch_glob.bin"
        tpch_ln_bin = TMP / "ramp_e010_tpch_ln.bin"
        temp_bins.extend([tpch_glob_bin, tpch_ln_bin])
        write_interval_bin(tpch_glob_bin, np.zeros_like(ts_np["lk"]), ts_np["st"], ts_np["en"], ts_np["w"],
                           np.zeros_like(tq_np["rk"]), tq_np["st"], tq_np["en"])
        write_interval_bin(tpch_ln_bin, ts_np["lk"], ts_np["st"], ts_np["en"], ts_np["w"],
                           tq_np["rk"], tq_np["st"], tq_np["en"])

        print("[3/4] Running Suite A (Global P=1) & Suite B (Partitioned 2D RangeTree vs 1D Ramp) at 16t...")
        run_cmd("A_Global_P1", 16, cb_glob_bin, "ClickBench_Global_P1_1Mx200k", 1800, 1800,
                "RAMP_KEY,RAMP_MORSEL,HPA_MORSEL,RT2D_MORSEL", "Q1,Q4", cpp_rows)
        run_cmd("A_Global_P1", 16, cb_glob_bin, "ClickBench_Global_P1_1Mx200k", 1800, 1800,
                "RAMP_MORSEL,HPA_MORSEL,RT2D_MORSEL", "Q2,Q3", cpp_rows)
        run_cmd("A_Global_P1", 16, tpch_glob_bin, "TPCH_Global_P1_6Mx200k", 864000, 864000,
                "RAMP_MORSEL,HPA_MORSEL,RT2D_MORSEL", "Q1,Q4", cpp_rows)

        run_cmd("B_Part_2D_16t", 16, cb_sess2_bin, "ClickBench_Sess_1M", 1800, 1800,
                "RAMP_KEY,RAMP_MORSEL,HPA_KEY,HPA_MORSEL,RT2D_MORSEL", "Q1,Q4", cpp_rows)
        run_cmd("B_Part_2D_16t", 16, cb_reg2_bin, "ClickBench_Region_1M", 1800, 1800,
                "RAMP_KEY,RAMP_MORSEL,HPA_KEY,HPA_MORSEL,RT2D_MORSEL", "Q1,Q4", cpp_rows)
        run_cmd("B_Part_2D_16t", 16, tpch_ln_bin, "TPCH_ByLineNum_6Mx200k", 864000, 864000,
                "RAMP_KEY,RAMP_MORSEL,HPA_KEY,HPA_MORSEL,RT2D_MORSEL", "Q1,Q4", cpp_rows)

        print("[4/4] Running Suite C (1..32 Thread Symmetric Skew Scaling)...")
        for ds_name, bpath, tex, tcn in [
            ("ClickBench_Sess_1M_e003", cb_sess3_bin, 1800, 1800),
            ("TPCH_ByLineNum_6Mx200k", tpch_ln_bin, 864000, 864000),
        ]:
            for th in [1, 2, 4, 8, 16, 32]:
                run_cmd("C_Thread_Skew", th, bpath, ds_name, tex, tcn,
                        "RAMP_KEY,RAMP_MORSEL,HPA_KEY,HPA_MORSEL", "Q1", cpp_rows)

        out_path = OUT_DIR / "e010_morsel_2d_results.json"
        out_path.write_text(json.dumps({"duckdb_2k": duck_rows, "cpp": cpp_rows}, indent=2), encoding="utf-8")
        print(f"Saved e010 results to {out_path}")
    finally:
        BIN.unlink(missing_ok=True)
        for p in temp_bins:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
