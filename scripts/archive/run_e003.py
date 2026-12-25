#!/usr/bin/env python3
"""L2 Thread Scaling (1..32t) & Data Scale (1M..30M) Runner for ramp_interval (vldb27_ramp_interval_e003)."""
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


def main():
    os.environ["TMPDIR"] = str(TMP)
    subprocess.check_call([
        "g++", "-O3", "-march=icelake-server", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
        str(SCRIPT_DIR / "ramp_l2_bench.cpp"), "-o", str(BIN),
    ])

    con = setup_duckdb(16)
    try:
        con.execute("LOAD tpch;")
    except Exception:
        con.execute("INSTALL tpch; LOAD tpch;")

    # 1) Thread Scaling on ClickBench_Sess_1M & TPCH_ByLineNum_6Mx200k
    print("[1/3] Preparing datasets for thread scaling (1, 2, 4, 8, 16, 32 threads)...")
    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT COALESCE(CounterID, 0)::BIGINT AS ck,
               MIN(EventTime)::BIGINT AS st,
               GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
               COUNT(*)::DOUBLE AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, UserID;
    """)
    con.execute("CREATE TABLE cb_q AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess USING SAMPLE 200000 ROWS (reservoir, 7);")
    cbs_np = con.execute("SELECT ck, st, en, w FROM cb_sess").fetchnumpy()
    cbq_np = con.execute("SELECT rk, st, en FROM cb_q").fetchnumpy()
    cb_bin = TMP / "ramp_e003_cb.bin"
    write_interval_bin(cb_bin, cbs_np["ck"], cbs_np["st"], cbs_np["en"], cbs_np["w"],
                       cbq_np["rk"], cbq_np["st"], cbq_np["en"])
    con.execute("DROP TABLE cb_sess; DROP TABLE cb_q;")

    con.execute("CALL dbgen(sf=1);")
    con.execute("""
        CREATE TABLE tpch_iv1 AS
        SELECT l_linenumber::BIGINT AS lk, epoch(l_shipdate)::BIGINT AS st,
               epoch(l_receiptdate)::BIGINT AS en, l_extendedprice::DOUBLE AS w
        FROM lineitem WHERE l_shipdate < l_receiptdate;
    """)
    con.execute("CREATE TABLE tpch_q200 AS SELECT lk AS rk, st, en FROM tpch_iv1 USING SAMPLE 200000 ROWS (reservoir, 42);")
    s1 = con.execute("SELECT lk, st, en, w FROM tpch_iv1").fetchnumpy()
    q1 = con.execute("SELECT rk, st, en FROM tpch_q200").fetchnumpy()
    ln_bin = TMP / "ramp_e003_tpch6m.bin"
    write_interval_bin(ln_bin, s1["lk"], s1["st"], s1["en"], s1["w"], q1["rk"], q1["st"], q1["en"])
    con.execute("DROP TABLE lineitem; DROP TABLE orders; DROP TABLE customer; DROP TABLE supplier; DROP TABLE nation; DROP TABLE region; DROP TABLE part; DROP TABLE partsupp; DROP TABLE tpch_iv1; DROP TABLE tpch_q200;")
    con.close()

    thread_rows = []
    for ds_name, bpath, tex, tcn in [
        ("ClickBench_Sess_1M", cb_bin, 1800, 1800),
        ("TPCH_ByLineNum_6Mx200k", ln_bin, 864000, 864000),
    ]:
        for th in [1, 2, 4, 8, 16, 32]:
            print(f"    Thread sweep {ds_name} threads={th}...")
            out = subprocess.check_output(
                [str(BIN), "bench_bin", str(th), str(bpath), ds_name, str(tex), str(tcn), "0"],
                text=True,
            )
            for line in out.strip().splitlines():
                r = json.loads(line)
                if r["workload"] in ("Q1_PRORATA", "Q4_DUR_COUNT"):
                    print("     ", line)
                thread_rows.append(r)

    cb_bin.unlink(missing_ok=True)
    ln_bin.unlink(missing_ok=True)

    # 2) Data Scale Sweep |S| in {1M, 3M, 6M, 15M, 30M} on SDU (synthetic dense-overlap + real TPC-H SF=5)
    print("[2/3] Running synthetic dense-overlap scale sweep (1M -> 30M intervals, 200k queries, 16t)...")
    scale_rows = []
    for label, nS in [("Scale_1M", 1000000), ("Scale_3M", 3000000), ("Scale_6M", 6000000),
                      ("Scale_15M", 15000000), ("Scale_30M", 30000000)]:
        print(f"    Running {label} (nS={nS}, nR=200000, 64 partitions, 16t)...")
        out = subprocess.check_output(
            [str(BIN), "bench_synth_scale", "16", str(nS), "200000", "64", "2000000", "200000", label],
            text=True,
        )
        for line in out.strip().splitlines():
            print("     ", line)
            scale_rows.append(json.loads(line))

    # 3) Real TPC-H SF=5 (30M rows) Check vs DuckDB (16t, 20k queries capped for DuckDB or 200k)
    print("[3/3] Preparing real TPC-H SF=5 (~30M shipping intervals) x 200k queries...")
    con5 = setup_duckdb(16)
    try:
        con5.execute("LOAD tpch;")
    except Exception:
        con5.execute("INSTALL tpch; LOAD tpch;")
    con5.execute("CALL dbgen(sf=5);")
    con5.execute("""
        CREATE TABLE tpch5 AS
        SELECT l_linenumber::BIGINT AS lk, epoch(l_shipdate)::BIGINT AS st,
               epoch(l_receiptdate)::BIGINT AS en, l_extendedprice::DOUBLE AS w
        FROM lineitem WHERE l_shipdate < l_receiptdate;
    """)
    con5.execute("CREATE TABLE tpch5_q200 AS SELECT lk AS rk, st, en FROM tpch5 USING SAMPLE 200000 ROWS (reservoir, 55);")
    s5 = con5.execute("SELECT lk, st, en, w FROM tpch5").fetchnumpy()
    q5 = con5.execute("SELECT rk, st, en FROM tpch5_q200").fetchnumpy()
    sf5_bin = TMP / "ramp_e003_tpch30m.bin"
    write_interval_bin(sf5_bin, s5["lk"], s5["st"], s5["en"], s5["w"], q5["rk"], q5["st"], q5["en"])
    con5.close()

    out5 = subprocess.check_output(
        [str(BIN), "bench_bin", "16", str(sf5_bin), "TPCH_SF5_30Mx200k", "864000", "864000", "0"],
        text=True,
    )
    tpch5_rows = []
    for line in out5.strip().splitlines():
        print("   ", line)
        tpch5_rows.append(json.loads(line))

    sf5_bin.unlink(missing_ok=True)
    BIN.unlink(missing_ok=True)

    out_path = OUT_DIR / "e003_scaling_results.json"
    out_path.write_text(
        json.dumps({"thread_scaling": thread_rows, "data_scaling": scale_rows, "tpch_sf5": tpch5_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
