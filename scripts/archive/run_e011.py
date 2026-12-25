#!/usr/bin/env python3
"""L3 Reviewer-Vulnerability Audit Runner (vldb27_ramp_interval_e011):
  Suite A: Fubini Duality & TimelineIntegral (Uncoalesced/Coalesced) vs RampInterval / RampInterval_Coalesced (16t, Q1-Q4)
  Suite B: Q3 Non-Integer Relevance (w_s / |s|) Precision Audit vs Pairwise __float128 Oracle (Real & Synthetic)
  Suite C: Dynamic BlockFenwick (O(K) linear rebuild, B=128) Scaling from 200k to 2M on Balanced-64 & Global P=1
"""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN_E011 = TMP / "ramp_e011_bench_bin"
BIN_DYN = TMP / "ramp_e011_dyn_selftest_bin"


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


def run_json_cmd(args: list, out_list: list):
    out = subprocess.check_output(args, text=True)
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        print(" ", line)
        out_list.append(json.loads(line))


def main():
    import numpy as np
    os.environ["TMPDIR"] = str(TMP)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[0/4] Compiling & self-testing e011 + synced dynamic kernel...")
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_dynamic_bench.cpp"), "-o", str(BIN_DYN),
    ])
    subprocess.check_call([str(BIN_DYN), "--self-test"])

    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_reviewer_audit_bench.cpp"), "-o", str(BIN_E011),
    ])
    subprocess.check_call([str(BIN_E011), "--self-test"])

    temp_bins = []
    suite_a_rows = []
    suite_b_rows = []
    suite_c_rows = []
    try:
        con = setup_duckdb(16)
        try:
            con.execute("LOAD tpch;")
        except Exception:
            con.execute("INSTALL tpch; LOAD tpch;")

        print("[1/4] Preparing ClickBench & TPC-H SF=1 binary tables...")
        con.execute("""
            CREATE TABLE cb_sess2 AS
            SELECT
                COALESCE(CounterID, 0)::BIGINT AS ck,
                MIN(EventTime)::BIGINT AS st,
                GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
                COUNT(*)::DOUBLE AS w
            FROM read_parquet('data/clickbench/hits_*.parquet')
            GROUP BY CounterID, RegionID, UserID;
        """)
        cbs2 = con.execute("SELECT ck, st, en, w FROM cb_sess2").fetchnumpy()
        con.execute("CREATE TABLE cb_q_sess2 AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess2 USING SAMPLE 200000 ROWS (reservoir, 7);")
        cbq2 = con.execute("SELECT rk, st, en FROM cb_q_sess2").fetchnumpy()
        con.execute("DROP TABLE cb_sess2; DROP TABLE cb_q_sess2;")

        cb_sess2_bin = TMP / "ramp_e011_cb_sess2.bin"
        cb_glob_bin = TMP / "ramp_e011_cb_glob.bin"
        temp_bins.extend([cb_sess2_bin, cb_glob_bin])
        write_interval_bin(cb_sess2_bin, cbs2["ck"], cbs2["st"], cbs2["en"], cbs2["w"],
                           cbq2["rk"], cbq2["st"], cbq2["en"])
        write_interval_bin(cb_glob_bin, np.zeros_like(cbs2["ck"]), cbs2["st"], cbs2["en"], cbs2["w"],
                           np.zeros_like(cbq2["rk"]), cbq2["st"], cbq2["en"])

        con.execute("CALL dbgen(sf=1);")
        con.execute("""
            CREATE TABLE tpch_iv AS
            SELECT l_linenumber::BIGINT AS lk, epoch(l_shipdate)::BIGINT AS st,
                   epoch(l_receiptdate)::BIGINT AS en, l_extendedprice::DOUBLE AS w
            FROM lineitem WHERE l_shipdate < l_receiptdate;
        """)
        con.execute("CREATE TABLE tpch_q200 AS SELECT lk AS rk, st, en FROM tpch_iv USING SAMPLE 200000 ROWS (reservoir, 42);")
        ts_np = con.execute("SELECT lk, st, en, w FROM tpch_iv").fetchnumpy()
        tq_np = con.execute("SELECT rk, st, en FROM tpch_q200").fetchnumpy()
        con.close()

        tpch_ln_bin = TMP / "ramp_e011_tpch_ln.bin"
        temp_bins.append(tpch_ln_bin)
        write_interval_bin(tpch_ln_bin, ts_np["lk"], ts_np["st"], ts_np["en"], ts_np["w"],
                           tq_np["rk"], tq_np["st"], tq_np["en"])

        print("[2/4] Running Suite A (Fubini Duality & TimelineIntegral vs RampInterval, 16t)...")
        run_json_cmd([str(BIN_E011), "timeline", "16", str(cb_sess2_bin), "ClickBench_Sess_1M", "1800", "1800", "0"], suite_a_rows)
        run_json_cmd([str(BIN_E011), "timeline", "16", str(tpch_ln_bin), "TPCH_ByLineNum_6Mx200k", "864000", "864000", "0"], suite_a_rows)
        run_json_cmd([str(BIN_E011), "timeline", "16", str(cb_glob_bin), "ClickBench_Global_P1_1M", "1800", "1800", "1"], suite_a_rows)

        print("[3/4] Running Suite B (Q3 __float128 Oracle Precision Audit: Real & Synthetic)...")
        run_json_cmd([str(BIN_E011), "q3prec_real", "16", str(cb_sess2_bin), "ClickBench_Sess_1M_20kSub", "20000"], suite_b_rows)
        run_json_cmd([str(BIN_E011), "q3prec_real", "16", str(tpch_ln_bin), "TPCH_ByLineNum_6M_5kSub", "5000"], suite_b_rows)
        run_json_cmd([str(BIN_E011), "q3prec_synth", "16"], suite_b_rows)

        print("[4/4] Running Suite C (Dynamic BlockFenwick O(K) Linear Rebuild 200k -> 2M Scaling)...")
        run_json_cmd([str(BIN_E011), "dynscale"], suite_c_rows)

        out_path = OUT_DIR / "e011_reviewer_audit_results.json"
        out_path.write_text(
            json.dumps({
                "suite_a_timeline": suite_a_rows,
                "suite_b_q3_prec": suite_b_rows,
                "suite_c_dyn_scale": suite_c_rows,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"Saved e011 results to {out_path}")
    finally:
        BIN_E011.unlink(missing_ok=True)
        BIN_DYN.unlink(missing_ok=True)
        for p in temp_bins:
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
