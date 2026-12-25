#!/usr/bin/env python3
"""L3 Sensitivity & Real-Data Accumulator Footprint Runner (vldb27_ramp_interval_e009)."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT_DIR = Path(os.environ.get("RAMP_OUT", ROOT / "results"))
SCRIPT_DIR = ROOT / "src/archive"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = TMP / "ramp_sensitivity_bench_bin"


def setup_duckdb():
    import duckdb
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute("PRAGMA threads=16;")
    return con


def write_int_bin(path: Path, s_k, s_st, s_en, s_w, r_k, r_st, r_en):
    import numpy as np
    for arr, nm in [(s_k, "s_k"), (s_st, "s_st"), (s_en, "s_en"), (s_w, "s_w"), (r_k, "r_k"), (r_st, "r_st"), (r_en, "r_en")]:
        if np.isnan(arr).any():
            raise ValueError(f"Non-finite {nm}")
    with open(path, "wb") as f:
        f.write(np.uint64(len(s_k)).tobytes())
        f.write(np.uint64(len(r_k)).tobytes())
        f.write(np.ascontiguousarray(s_k, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_st, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_en, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(s_w, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(r_k, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(r_st, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(r_en, dtype=np.int64).tobytes())


def write_dbl_bin(path: Path, s_k, s_st, s_en, s_w, r_k, r_st, r_en):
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
        str(SCRIPT_DIR / "ramp_sensitivity_bench.cpp"), "-o", str(BIN),
    ])
    subprocess.check_call([str(BIN), "--self-test"])

    con = setup_duckdb()
    rows_acc = []
    # 1) ClickBench_Sess_1M (integer counts, small weights -> m*W*Delta < 2^53)
    con.execute("""
        CREATE TABLE cb_sess AS
        SELECT COALESCE(CounterID, 0)::BIGINT AS ck,
               MIN(EventTime)::BIGINT AS st,
               GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
               COUNT(*)::BIGINT AS w
        FROM read_parquet('data/clickbench/hits_*.parquet')
        GROUP BY CounterID, UserID
        ORDER BY MIN(EventTime);
    """)
    con.execute("CREATE TABLE cb_q AS SELECT ck AS rk, st - 1800 AS st, en + 1800 AS en FROM cb_sess USING SAMPLE 200000 ROWS (reservoir, 7);")
    cbs = con.execute("SELECT ck, st, en, w FROM cb_sess").fetchnumpy()
    cbq = con.execute("SELECT rk, st, en FROM cb_q").fetchnumpy()
    cb_ibin = TMP / "e009_cb_int.bin"
    cb_dbin = TMP / "e009_cb_dbl.bin"
    write_int_bin(cb_ibin, cbs["ck"], cbs["st"], cbs["en"], cbs["w"], cbq["rk"], cbq["st"], cbq["en"])
    write_dbl_bin(cb_dbin, cbs["ck"], cbs["st"], cbs["en"], cbs["w"].astype("float64"), cbq["rk"], cbq["st"], cbq["en"])
    out_cb = subprocess.check_output([str(BIN), "bench_acc", "ClickBench_Sess_1M", str(cb_ibin)], text=True)
    for line in out_cb.strip().splitlines():
        print("  ", line)
        rows_acc.append(json.loads(line))
    cb_ibin.unlink(missing_ok=True)

    # 2) TPC-H SF1 ByLineNum (integer dollar/cent weights -> crosses 2^53 boundary on real data!)
    con.execute("CALL dbgen(sf=1);")
    con.execute("""
        CREATE TABLE tpch_ln AS
        SELECT l_linenumber::BIGINT AS ck,
               EPOCH(l_shipdate::TIMESTAMP)::BIGINT AS st,
               EPOCH(l_receiptdate::TIMESTAMP)::BIGINT AS en,
               ROUND(l_extendedprice * 100.0)::BIGINT AS w_cents
        FROM lineitem
        WHERE l_receiptdate > l_shipdate;
    """)
    con.execute("CREATE TABLE tpch_q AS SELECT ck AS rk, st - 2592000 AS st, en + 2592000 AS en FROM tpch_ln USING SAMPLE 200000 ROWS (reservoir, 42);")
    ts = con.execute("SELECT ck, st, en, w_cents FROM tpch_ln").fetchnumpy()
    tq = con.execute("SELECT rk, st, en FROM tpch_q").fetchnumpy()
    con.close()

    tpch_bin_d = TMP / "e009_tpch_dollars.bin"
    w_dollars = (ts["w_cents"] + 50) // 100
    write_int_bin(tpch_bin_d, ts["ck"], ts["st"], ts["en"], w_dollars, tq["rk"], tq["st"], tq["en"])
    out_tpch_d = subprocess.check_output([str(BIN), "bench_acc", "TPCH_LineNum_Dollars_6M", str(tpch_bin_d)], text=True)
    for line in out_tpch_d.strip().splitlines():
        print("  ", line)
        rows_acc.append(json.loads(line))
    tpch_bin_d.unlink(missing_ok=True)

    tpch_bin = TMP / "e009_tpch_cents.bin"
    write_int_bin(tpch_bin, ts["ck"], ts["st"], ts["en"], ts["w_cents"], tq["rk"], tq["st"], tq["en"])
    out_tpch = subprocess.check_output([str(BIN), "bench_acc", "TPCH_LineNum_Cents_6M", str(tpch_bin)], text=True)
    for line in out_tpch.strip().splitlines():
        print("  ", line)
        rows_acc.append(json.loads(line))
    tpch_bin.unlink(missing_ok=True)

    # Part B: Dynamic block size sweep B in {32, 64, 128, 256, 512, 1024}
    out_blk = subprocess.check_output([str(BIN), "bench_block", str(cb_dbin)], text=True)
    rows_blk = []
    for line in out_blk.strip().splitlines():
        print("  ", line)
        rows_blk.append(json.loads(line))
    cb_dbin.unlink(missing_ok=True)
    BIN.unlink(missing_ok=True)

    out_path = OUT_DIR / "e009_sensitivity_results.json"
    out_path.write_text(json.dumps({"acc_footprint": rows_acc, "block_sensitivity": rows_blk}, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
