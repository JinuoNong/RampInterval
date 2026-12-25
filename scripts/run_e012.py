#!/usr/bin/env python3
"""Unified Fair-Baseline Static & Warm-Index Benchmark Runner (vldb27_ramp_interval_e012)."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
CANON = TMP / "ramp_canon"
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_e012_bin"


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


def bench_duckdb_warm_med3(ds_name: str, bin_path: Path, tau_ex: int, tau_cn: int,
                           q_limit: int | None, wls: list[str], out_rows: list):
    import duckdb
    import pyarrow as pa
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute("PRAGMA threads=16;")

    sk, ss, se, sw, rk, rs, re = read_bin_to_np(bin_path, q_limit=q_limit)
    con.register("s_view", pa.table({"k": sk, "st": ss, "en": se, "w": sw}))
    con.register("q_view", pa.table({"k": rk, "st": rs, "en": re}))
    con.execute("CREATE TABLE s_tbl AS SELECT * FROM s_view;")
    con.execute("CREATE TABLE q_tbl AS SELECT * FROM q_view;")

    sql_map = {
        "Q1_PRORATA": """
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE * s.w) AS pr
                FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en
                WHERE q.en > q.st AND s.en > s.st
                GROUP BY q.rowid
            )""",
        "Q2_EXCESS_TAU": f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM((LEAST(q.en, s.en) - GREATEST(q.st, s.st) - {tau_ex})::DOUBLE * s.w) AS pr
                FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + {tau_ex} < s.en AND s.st + {tau_ex} < q.en
                WHERE q.en - q.st > {tau_ex} AND s.en - s.st > {tau_ex}
                GROUP BY q.rowid
            )""",
        "Q3_REL_UNCERTAIN": """
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM(((LEAST(q.en, s.en) - GREATEST(q.st, s.st))::DOUBLE / (s.en - s.st)::DOUBLE) * s.w) AS pr
                FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st < s.en AND s.st < q.en
                WHERE q.en > q.st AND s.en > s.st
                GROUP BY q.rowid
            )""",
        "Q4_DUR_COUNT": f"""
            SELECT COUNT(*), COALESCE(SUM(pr), 0.0) FROM (
                SELECT q.rowid AS qid, SUM(s.w) AS pr
                FROM q_tbl q JOIN s_tbl s ON q.k = s.k AND q.st + {tau_cn} <= s.en AND s.st + {tau_cn} <= q.en
                WHERE q.en - q.st >= {tau_cn} AND s.en - s.st >= {tau_cn}
                GROUP BY q.rowid
            )""",
    }

    for wl in wls:
        sql = sql_map[wl]
        # 1 untimed warmup + 3 timed runs -> median (symmetric with C++ protocol!)
        try:
            _ = con.execute(sql).fetchall()
            times = []
            res = None
            for _ in range(3):
                t0 = time.perf_counter()
                res = con.execute(sql).fetchall()
                dt = (time.perf_counter() - t0) * 1000.0
                times.append(dt)
                if dt > 25000.0:
                    while len(times) < 3:
                        times.append(dt)
                    break
            times.sort()
            med = times[1]
            out_rows.append({
                "dataset": ds_name,
                "workload": wl,
                "threads": 16,
                "q_eval": int(len(rk)),
                "arm": "DuckDB_1_5_6_SQL",
                "ms": round(med, 3),
                "active_q": int(res[0][0]),
                "total_agg": float(res[0][1]),
            })
            print(f"    DuckDB (warm+med3) {ds_name:24s} {wl:17s} nQ={len(rk)}: {med:9.2f} ms | act={res[0][0]}")
        except Exception as e:
            print(f"    DuckDB ERR {ds_name} {wl}: {e}")
    con.close()


def run_cpp(args: list[str], out_list: list):
    out = subprocess.check_output([str(BIN)] + args, text=True)
    for line in out.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        print("   ", s, flush=True)
        out_list.append(json.loads(s))


def main():
    import sys
    sys.path.insert(0, str(SCRIPT_DIR))
    import datasets

    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[0/6] Ensuring deterministic canonical binaries & compiling ramp_e012...")
    datasets.prepare_all(force=False)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_e012_fair_static_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    duck_rows = []
    suite_main = []
    suite_global = []
    suite_warm = []
    suite_msweep = []
    suite_scale = []
    suite_xover = []

    try:
        print("[1/6] Running DuckDB 1.5.6 fair baseline (1 warmup + 3-run median, prefiltered SQL)...")
        bench_duckdb_warm_med3("ClickBench_Sess_1M", CANON / "cb_sess.bin", 1800, 1800, None,
                               ["Q1_PRORATA", "Q2_EXCESS_TAU", "Q3_REL_UNCERTAIN", "Q4_DUR_COUNT"], duck_rows)
        bench_duckdb_warm_med3("ClickBench_Region_1M", CANON / "cb_region.bin", 1800, 1800, None,
                               ["Q1_PRORATA", "Q2_EXCESS_TAU", "Q3_REL_UNCERTAIN", "Q4_DUR_COUNT"], duck_rows)
        bench_duckdb_warm_med3("TPCH_BySupp_6Mx600k", CANON / "tpch_supp.bin", 864000, 864000, None, ["Q1_PRORATA"], duck_rows)
        bench_duckdb_warm_med3("TPCH_ByLineNum_6Mx20kSub", CANON / "tpch_ln.bin", 864000, 864000, 20000,
                               ["Q1_PRORATA", "Q2_EXCESS_TAU", "Q3_REL_UNCERTAIN", "Q4_DUR_COUNT"], duck_rows)
        bench_duckdb_warm_med3("AARHUS_BOOKS_2kSub", CANON / "books_20k.bin", 604800, 604800, 2000, ["Q1_PRORATA", "Q4_DUR_COUNT"], duck_rows)
        bench_duckdb_warm_med3("ClickBench_Global_P1_2kSub", CANON / "cb_global.bin", 1800, 1800, 2000, ["Q1_PRORATA", "Q4_DUR_COUNT"], duck_rows)

        print("[2/6] Running Suite A: Cold End-to-End Fair Comparison (16t, rotated 3-run median)...")
        for ds, bname, tex, tcn, arms, wls in [
            ("ClickBench_Sess_1M", "cb_sess.bin", "1800", "1800", "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q2,q3,q4"),
            ("ClickBench_Region_1M", "cb_region.bin", "1800", "1800", "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q2,q3,q4"),
            ("TPCH_ByLineNum_6Mx200k", "tpch_ln.bin", "864000", "864000", "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q2,q3,q4"),
            ("TPCH_SF5_30Mx200k", "tpch_sf5.bin", "864000", "864000", "ramp,tl,hpa,hint,it,fs", "q1,q4"),
            ("AARHUS_BOOKS_20k", "books_20k.bin", "604800", "604800", "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q2,q3,q4"),
            ("TPCH_BySupp_6Mx600k", "tpch_supp.bin", "864000", "864000", "ramp,tl,hpa,hint,it,fs", "q1,q3,q4"),
        ]:
            run_cpp(["cold", "A_Main_Cold", "16", str(CANON / bname), ds, tex, tcn, arms, wls], suite_main)
        run_cpp(["synth", "A_Main_Cold", "16", "2000000", "2000000", "200", "0.0", "Adv_ZeroOverlap_2Mx2M", "ramp,tl,hpa,hint,it,fs", "q1", "111"], suite_main)
        run_cpp(["synth", "A_Main_Cold", "16", "2000000", "1000000", "500000", "8.0", "Adv_TinyPart_2M", "ramp,tl,hpa,hint,it,fs", "q1", "222"], suite_main)

        print("[3/6] Running Suite B: Global Unpartitioned P=1 Tables (16t Morsel)...")
        run_cpp(["cold", "B_Global_P1", "16", str(CANON / "cb_global.bin"), "ClickBench_Global_P1_1M", "1800", "1800",
                 "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q2,q3,q4"], suite_global)
        run_cpp(["cold", "B_Global_P1", "16", str(CANON / "tpch_global.bin"), "TPCH_Global_P1_6M", "864000", "864000",
                 "ramp,tl,hpa,hint,rt2d,it,fs", "q1,q4"], suite_global)

        print("[4/6] Running Suite C: Warm Persistent Index + Unsorted Ad-Hoc Queries (BOOKS qe/qn + CB + tau + varying tau_r)...")
        # Warm 16t & 1t batch size sweep on AARHUS-BOOKS
        for qtag, qfile, qlim in [
            ("BOOKS_qn1", "NONE", "1"),
            ("BOOKS_qn100", "NONE", "100"),
            ("BOOKS_qn1K", "books_qn1K.qbin", "0"),
            ("BOOKS_qn5K", "books_qn5K.qbin", "0"),
            ("BOOKS_qn10K", "books_qe0.1pct.qbin", "0"),
            ("BOOKS_qn50K", "books_qn50K.qbin", "0"),
            ("BOOKS_qn100K", "books_qn100K.qbin", "0"),
            ("BOOKS_20k_orig", "NONE", "0"),
        ]:
            qf_arg = str(CANON / qfile) if qfile != "NONE" else "NONE"
            for th in ("16", "1"):
                if qtag not in ("BOOKS_qn100K", "BOOKS_20k_orig") and th == "1":
                    continue
                arms_w = "ramp,tl,hpa,hint,it,scan" if qtag in ("BOOKS_qn1", "BOOKS_qn100") else "ramp,tl,hpa,hint,rt2d,it"
                run_cpp(["warm", "C_Warm_QN", th, str(CANON / "books_20k.bin"), qtag, "604800", "604800",
                         arms_w, "q1,q4", qf_arg, "0", qlim], suite_warm)

        # Official BOOKS query-extent sweep (qe = 0.01%..1%, 10K queries) on Q1 (tau=0) & Q4 (tau=86400)
        for qtag, qfile in [
            ("BOOKS_qe0.01pct", "books_qe0.01pct.qbin"),
            ("BOOKS_qe0.05pct", "books_qe0.05pct.qbin"),
            ("BOOKS_qe0.1pct",  "books_qe0.1pct.qbin"),
            ("BOOKS_qe0.5pct",  "books_qe0.5pct.qbin"),
            ("BOOKS_qe1pct",    "books_qe1pct.qbin"),
        ]:
            run_cpp(["warm", "C_Warm_QE", "16", str(CANON / "books_20k.bin"), qtag, "86400", "86400",
                     "ramp,tl,hpa,hint,rt2d,it", "q1,q4", str(CANON / qfile)], suite_warm)

        # Warm CB-Global & CB-Sess (16t & 1t)
        for ds, bname in [("ClickBench_Global_P1_1M", "cb_global.bin"), ("ClickBench_Sess_1M", "cb_sess.bin")]:
            for th in ("16", "1"):
                run_cpp(["warm", "C_Warm_CB", th, str(CANON / bname), ds, "1800", "1800",
                         "ramp,tl,hpa,hint,rt2d,it", "q1,q4"], suite_warm)

        # Tau threshold sweep on BOOKS (tau / mean_s_len in 0..1.2) and CB-Sess (tau in 0..7200)
        for tau_v in [0, 86400, 302400, 604800, 1209600, 2592000]:
            run_cpp(["warm", "C_Tau_Sweep", "16", str(CANON / "books_20k.bin"), f"BOOKS_tau_{tau_v}",
                     str(tau_v), str(tau_v), "ramp,tl,hpa,it", "q2,q4"], suite_warm)
        for tau_v in [0, 300, 900, 1800, 3600, 7200]:
            run_cpp(["warm", "C_Tau_Sweep", "16", str(CANON / "cb_sess.bin"), f"CBSess_tau_{tau_v}",
                     str(tau_v), str(tau_v), "ramp,tl,hpa,it", "q2,q4"], suite_warm)

        # Ad-hoc per-query varying tau_r benchmark
        run_cpp(["varying_tau", "16", str(CANON / "books_20k.bin"), "AARHUS_BOOKS_VarTau", "10000"], suite_warm)
        run_cpp(["varying_tau", "16", str(CANON / "cb_global.bin"), "CB_Global_VarTau", "10000"], suite_warm)

        print("[5/6] Running Suite D: HINT Bit-Depth m Sweep (m = 6, 8, 10, 12, 14, 16)...")
        for ds, bname, tex, tcn in [
            ("AARHUS_BOOKS_20k", "books_20k.bin", "604800", "604800"),
            ("ClickBench_Global_P1_1M", "cb_global.bin", "1800", "1800"),
            ("ClickBench_Sess_1M", "cb_sess.bin", "1800", "1800"),
            ("TPCH_ByLineNum_6Mx200k", "tpch_ln.bin", "864000", "864000"),
        ]:
            for hm in ["6", "8", "10", "12", "14", "16"]:
                run_cpp(["cold", "D_HINT_m_Sweep", "16", str(CANON / bname), ds, tex, tcn, "hpa,hint", "q1,q4", "NONE", hm], suite_msweep)
                if ds in ("AARHUS_BOOKS_20k", "ClickBench_Global_P1_1M"):
                    run_cpp(["warm", "D_HINT_m_Sweep_Warm", "16", str(CANON / bname), ds, tex, tcn, "hpa,hint", "q1,q4", "NONE", hm], suite_msweep)

        print("[6/6] Running Suite E & F: 1..32 Thread Scaling, 1M..30M Data Scaling, & Fair 6x6 Crossover...")
        for th in ["1", "2", "4", "8", "16", "32"]:
            run_cpp(["cold", "E_Thread_Scaling", th, str(CANON / "cb_sess.bin"), "ClickBench_Sess_1M", "1800", "1800",
                     "ramp,tl,hpa,fs", "q1"], suite_scale)
            run_cpp(["cold", "E_Thread_Scaling", th, str(CANON / "books_20k.bin"), "AARHUS_BOOKS_20k", "604800", "604800",
                     "ramp,tl,hpa,fs", "q1"], suite_scale)
            run_cpp(["cold", "E_Thread_Scaling", th, str(CANON / "tpch_ln.bin"), "TPCH_ByLineNum_6Mx200k", "864000", "864000",
                     "ramp,tl,hpa,fs", "q1"], suite_scale)

        for label, nS in [("Scale_1M", "1000000"), ("Scale_3M", "3000000"), ("Scale_6M", "6000000"),
                          ("Scale_15M", "15000000"), ("Scale_30M", "30000000")]:
            run_cpp(["synth", "E_Data_Scaling", "16", nS, "200000", "64", "1024.0", label, "ramp,tl,hpa,fs", "q1", "808"], suite_scale)

        run_cpp(["crossover_6x6", "16"], suite_xover)

        out_path = OUT_DIR / "e012_fair_static_results.json"
        out_path.write_text(
            json.dumps({
                "duckdb": duck_rows,
                "suite_main": suite_main,
                "suite_global_p1": suite_global,
                "suite_warm_adhoc": suite_warm,
                "suite_hint_m_sweep": suite_msweep,
                "suite_scaling": suite_scale,
                "suite_crossover": suite_xover,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"Saved e012 results to {out_path}")
    finally:
        BIN.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
