#!/usr/bin/env python3
"""Runner for vldb27_ramp_interval_e016: Native DuckDB 1.5.6 Loadable C++ Extension Benchmark."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
CANON = TMP / "ramp_canon"
CAPI_DIR = TMP / "duckdb_capi"
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SO_PATH = TMP / "libramp_interval.so"
EXT_PATH = TMP / "ramp_interval.duckdb_extension"


def read_bin_to_np(path: Path, q_limit: int | None = None):
    import numpy as np
    with open(path, "rb") as f:
        ns = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        nr = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        sk = np.frombuffer(f.read(ns * 8), dtype=np.int64)
        ss = np.frombuffer(f.read(ns * 8), dtype=np.int64)
        se = np.frombuffer(f.read(ns * 8), dtype=np.int64)
        sw = np.frombuffer(f.read(ns * 8), dtype=np.float64)
        rk = np.frombuffer(f.read(nr * 8), dtype=np.int64)
        rs = np.frombuffer(f.read(nr * 8), dtype=np.int64)
        re = np.frombuffer(f.read(nr * 8), dtype=np.int64)
    if q_limit is not None and q_limit < nr:
        rk, rs, re = rk[:q_limit], rs[:q_limit], re[:q_limit]
    return sk, ss, se, sw, rk, rs, re


def build_extension():
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-shared", "-fPIC", "-pthread",
        "-Wall", "-Wextra", "-Wno-missing-field-initializers",
        f"-I{CAPI_DIR}",
        str(SCRIPT_DIR / "ramp_duckdb_ext.cpp"),
        "-o", str(SO_PATH),
    ])
    subprocess.check_call([
        sys.executable, str(CAPI_DIR / "append_extension_metadata.py"),
        "-l", str(SO_PATH),
        "-n", "ramp_interval",
        "-o", str(EXT_PATH),
        "-p", "linux_amd64",
        "-dv", "v1.2.0",
        "-ev", "v0.1.0",
        "--abi-type", "C_STRUCT",
    ])
    print(f"Built native DuckDB extension: {EXT_PATH} ({EXT_PATH.stat().st_size} bytes)", flush=True)


def run_self_test():
    import duckdb
    import numpy as np
    import pyarrow as pa

    con = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{EXT_PATH}';")
    # Small deterministic table with edge cases (touching intervals [0,5) & [5,10), exact tau hit, multiple keys)
    s_tbl = pa.table({
        "k": np.array([1, 1, 1, 2, 2], dtype=np.int64),
        "st": np.array([0, 5, 2, 10, 15], dtype=np.int64),
        "en": np.array([5, 10, 12, 20, 25], dtype=np.int64),
        "w": np.array([2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
    })
    q_tbl = pa.table({
        "k": np.array([1, 1, 2], dtype=np.int64),
        "st": np.array([0, 5, 12], dtype=np.int64),
        "en": np.array([5, 11, 22], dtype=np.int64),
    })
    con.register("sv", s_tbl)
    con.register("qv", q_tbl)
    con.execute("CREATE TABLE s_tbl AS SELECT * FROM sv; CREATE TABLE q_tbl AS SELECT * FROM qv;")

    tests = [
        ("Q1", 0, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en GROUP BY q.rowid)"""),
        ("Q2", 3, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st) - 3)::DOUBLE * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + 3 < s.en AND s.st + 3 < q.en
            WHERE q.en - q.st > 3 AND s.en - s.st > 3 GROUP BY q.rowid)"""),
        ("Q3", 0, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid, SUM(((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE / (s.en - s.st)::DOUBLE) * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en GROUP BY q.rowid)"""),
        ("Q4", 3, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid, SUM(s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + 3 <= s.en AND s.st + 3 <= q.en
            WHERE q.en - q.st >= 3 AND s.en - s.st >= 3 GROUP BY q.rowid)"""),
        ("Q4", 0, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid, SUM(s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en GROUP BY q.rowid)"""),
    ]
    for qk, tau, sql in tests:
        ref = con.execute(sql).fetchone()
        got = con.execute(f"SELECT COUNT(*), COALESCE(SUM(agg_val), 0.0) FROM ramp_overlap_agg('s_tbl', 'q_tbl', '{qk}', {tau})").fetchone()
        assert ref[0] == got[0], f"Self-test count mismatch {qk} tau={tau}: {ref} vs {got}"
        assert abs(ref[1] - got[1]) <= 1e-8 * (1.0 + abs(ref[1])), f"Self-test sum mismatch {qk} tau={tau}: {ref} vs {got}"
    con.close()
    print("[SELF-TEST] PASS: Native DuckDB 1.5.6 C++ extension loaded and matched native SQL on Q1/Q2/Q3/Q4 (tau=0 & tau>0).", flush=True)


def bench_dataset(con, ds_name: str, bin_path: Path, tau_ex: int, tau_cn: int,
                  q_limit: int | None, wls: list[str], run_native_sql: bool, out_rows: list):
    import pyarrow as pa

    con.execute("DROP TABLE IF EXISTS s_tbl; DROP TABLE IF EXISTS q_tbl;")
    sk, ss, se, sw, rk, rs, re = read_bin_to_np(bin_path, q_limit=q_limit)
    con.register("s_view", pa.table({"k": sk, "st": ss, "en": se, "w": sw}))
    con.register("q_view", pa.table({"k": rk, "st": rs, "en": re}))
    con.execute("CREATE TABLE s_tbl AS SELECT * FROM s_view;")
    con.execute("CREATE TABLE q_tbl AS SELECT * FROM q_view;")
    con.unregister("s_view")
    con.unregister("q_view")

    sql_map = {
        "Q1": (0, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en
            WHERE q.en > q.st AND s.en > s.st GROUP BY q.rowid)"""),
        "Q2": (tau_ex, f"""SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st) - {tau_ex})::DOUBLE * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + {tau_ex} < s.en AND s.st + {tau_ex} < q.en
            WHERE q.en - q.st > {tau_ex} AND s.en - s.st > {tau_ex} GROUP BY q.rowid)"""),
        "Q3": (0, """SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM(((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE / (s.en - s.st)::DOUBLE) * s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en
            WHERE q.en > q.st AND s.en > s.st GROUP BY q.rowid)"""),
        "Q4": (tau_cn, f"""SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
            SELECT q.rowid AS qid, SUM(s.w) AS pr
            FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + {tau_cn} <= s.en AND s.st + {tau_cn} <= q.en
            WHERE q.en - q.st >= {tau_cn} AND s.en - s.st >= {tau_cn} GROUP BY q.rowid)"""),
    }

    for wl in wls:
        tau, native_sql = sql_map[wl]
        ext_sql = f"SELECT COUNT(*), COALESCE(SUM(agg_val), 0.0) FROM ramp_overlap_agg('s_tbl', 'q_tbl', '{wl}', {tau})"

        # Warmup + 3-run median for DuckDB + RampInterval Extension
        _ = con.execute(ext_sql).fetchone()
        ext_times, scan_times, exec_times = [], [], []
        ext_res = None
        for _ in range(3):
            t0 = time.perf_counter()
            ext_res = con.execute(ext_sql).fetchone()
            dt = (time.perf_counter() - t0) * 1000.0
            tm = con.execute("SELECT scan_ms, exec_ms, total_ms FROM ramp_last_timing()").fetchone()
            ext_times.append(dt)
            scan_times.append(float(tm[0]))
            exec_times.append(float(tm[1]))
        ext_times.sort(); scan_times.sort(); exec_times.sort()

        row = {
            "dataset": ds_name,
            "workload": wl,
            "nS": int(len(sk)),
            "nR": int(len(rk)),
            "ext_sql_ms": round(ext_times[1], 3),
            "ext_scan_ms": round(scan_times[1], 3),
            "ext_exec_ms": round(exec_times[1], 3),
            "ext_emit_ms": round(max(0.0, ext_times[1] - scan_times[1] - exec_times[1]), 3),
            "active_q": int(ext_res[0]),
            "total_agg": float(ext_res[1]),
        }

        if run_native_sql:
            _ = con.execute(native_sql).fetchone()
            nat_times = []
            nat_res = None
            for _ in range(3):
                t0 = time.perf_counter()
                nat_res = con.execute(native_sql).fetchone()
                dt = (time.perf_counter() - t0) * 1000.0
                nat_times.append(dt)
                if dt > 25000.0:
                    while len(nat_times) < 3:
                        nat_times.append(dt)
                    break
            nat_times.sort()
            assert int(nat_res[0]) == int(ext_res[0]), f"Parity active_q fail {ds_name} {wl}: {nat_res[0]} vs {ext_res[0]}"
            rel = abs(float(nat_res[1]) - float(ext_res[1])) / (1.0 + abs(float(nat_res[1])))
            assert rel < 1e-7, f"Parity agg fail {ds_name} {wl}: rel={rel}"
            row["native_sql_ms"] = round(nat_times[1], 3)
            row["speedup_vs_duckdb"] = round(nat_times[1] / max(0.001, ext_times[1]), 2)
        else:
            row["native_sql_ms"] = None
            row["speedup_vs_duckdb"] = None

        out_rows.append(row)
        print("   ", json.dumps(row), flush=True)


def main():
    import duckdb
    sys.path.insert(0, str(SCRIPT_DIR))
    import datasets

    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    datasets.prepare_all(force=False)
    build_extension()
    run_self_test()

    con = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute("PRAGMA threads=16;")
    con.execute(f"LOAD '{EXT_PATH}';")

    rows = []
    # Full parity vs Stock DuckDB 1.5.6 SQL (both full tables and subsets where native SQL is intractable)
    bench_dataset(con, "ClickBench_Sess_1M", CANON / "cb_sess.bin", 1800, 1800, None, ["Q1", "Q2", "Q3", "Q4"], True, rows)
    bench_dataset(con, "ClickBench_Region_1M", CANON / "cb_region.bin", 1800, 1800, None, ["Q1", "Q2", "Q3", "Q4"], True, rows)
    bench_dataset(con, "TPCH_BySupp_6Mx600k", CANON / "tpch_supp.bin", 864000, 864000, None, ["Q1", "Q4"], True, rows)
    bench_dataset(con, "TPCH_ByLineNum_20kSub", CANON / "tpch_ln.bin", 864000, 864000, 20000, ["Q1", "Q2", "Q3", "Q4"], True, rows)
    bench_dataset(con, "AARHUS_BOOKS_2kSub", CANON / "books_20k.bin", 604800, 604800, 2000, ["Q1", "Q4"], True, rows)
    bench_dataset(con, "CB_Global_2kSub", CANON / "cb_global.bin", 1800, 1800, 2000, ["Q1", "Q4"], True, rows)

    # Full-scale SQL execution inside DuckDB + RampInterval Extension (where native DuckDB SQL exceeds minutes!)
    bench_dataset(con, "TPCH_ByLineNum_6Mx200k_Full", CANON / "tpch_ln.bin", 864000, 864000, None, ["Q1", "Q2", "Q3", "Q4"], False, rows)
    bench_dataset(con, "AARHUS_BOOKS_20k_Full", CANON / "books_20k.bin", 604800, 604800, None, ["Q1", "Q2", "Q3", "Q4"], False, rows)
    bench_dataset(con, "CB_Global_1Mx200k_Full", CANON / "cb_global.bin", 1800, 1800, None, ["Q1", "Q4"], False, rows)
    bench_dataset(con, "TPCH_SF5_30Mx200k_Full", CANON / "tpch_sf5.bin", 864000, 864000, None, ["Q1", "Q4"], False, rows)
    con.close()

    out_path = OUT_DIR / "e016_duckdb_ext_results.json"
    out_path.write_text(json.dumps({"duckdb_extension": rows}, indent=2), encoding="utf-8")
    print(f"Saved e016 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
