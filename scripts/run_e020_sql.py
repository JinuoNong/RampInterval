#!/usr/bin/env python3
"""DuckDB wall times for per-probe SQL results, checked against native SQL by rowid."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import struct
import time

import numpy as np


ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
OUT = Path(os.environ.get("RAMP_OUT", ROOT / "results")) / "e020"
EXT = TMP / "ramp_interval.duckdb_extension"
ORDERS = (("extension", "native"), ("native", "extension"), ("extension", "native"))


def statements(kind, tau):
    overlap = "(LEAST(q.en, s.en) - GREATEST(q.st, s.st))"
    value = {
        "Q1": f"{overlap}::DOUBLE * s.w",
        "Q2": f"({overlap} - {tau})::DOUBLE * s.w",
        "Q3": f"({overlap}::DOUBLE / (s.en - s.st)::DOUBLE) * s.w",
        "Q4": "s.w",
    }[kind]
    op = "<=" if kind == "Q4" and tau > 0 else "<"
    native = f"""SELECT q.rowid AS qid, SUM({value}) AS agg_val
        FROM q_tbl q JOIN s_tbl s ON q.k = s.k
        AND q.st + {tau} {op} s.en AND s.st + {tau} {op} q.en
        WHERE q.st + {tau} {op} q.en AND s.st + {tau} {op} s.en
        GROUP BY q.rowid"""
    ext = f"SELECT qid, agg_val FROM ramp_overlap_agg('s_tbl','q_tbl','{kind}',{tau})"
    return {"extension": ext, "native": native}


def aligned(result, nr):
    ids, vals = result["qid"], result["agg_val"]
    if np.ma.is_masked(ids) or np.ma.is_masked(vals):
        raise ValueError("NULL in SQL output")
    ids, vals = np.asarray(ids), np.asarray(vals)
    if ids.dtype.kind not in "iu" or ids.ndim != 1 or ids.shape != vals.shape:
        raise ValueError("Invalid qid or result shape")
    if not np.isfinite(vals).all() or np.any(ids < 0) or np.any(ids >= nr):
        raise ValueError("Invalid qid or non-finite aggregate")
    order = np.argsort(ids)
    ids = ids[order]
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError("Duplicate qid")
    return ids, vals[order]


def compare(results, nr, exact):
    ids, ref = aligned(results["native"], nr)
    got_ids, got = aligned(results["extension"], nr)
    if not np.array_equal(ids, got_ids):
        diff = np.setxor1d(ids, got_ids, assume_unique=True)
        raise ValueError(f"Different active qids, first differences {diff[:5]}")
    if not len(ids):
        raise ValueError("Expected a nonempty benchmark result")
    delta = np.abs(got - ref)
    rel = delta / np.where(ref == 0, 1.0, np.abs(ref))
    worst = int(np.argmax(rel))
    return {
        "active_q": len(ids), "absent_both": nr - len(ids),
        "unequal_values": int(np.count_nonzero(delta)),
        "max_abs_err": float(np.max(delta)), "max_rel_err": float(rel[worst]),
        "worst_rel_qid": int(ids[worst]), "native_at_worst": float(ref[worst]),
        "extension_at_worst": float(got[worst]),
        "pass": bool(np.all(delta == 0) if exact else np.all(rel <= 1e-7)),
    }


def self_test():
    def rows(ids, vals):
        return {"qid": np.array(ids), "agg_val": np.array(vals, dtype=float)}

    ref = rows([2, 0], [10, 20])
    pair = {"native": ref, "extension": rows([0, 2], [20, 10])}
    check = compare(pair, 3, True)
    if not check["pass"] or check["absent_both"] != 1:
        raise RuntimeError("Unordered result alignment failed")
    for bad in (rows([0, 2], [10, 20]), rows([0, 1], [20, 10]),
                rows([0, 0], [20, 10]), rows([0, 3], [20, 10]),
                rows([0, 2], [20, np.nan]), rows([0, 2], [np.inf, 10])):
        try:
            accepted = compare({"native": ref, "extension": bad}, 3, True)["pass"]
        except ValueError:
            continue
        if accepted:
            raise RuntimeError(f"Negative control accepted {bad}")
    pair["extension"] = rows([0, 2], [20, 10 + 1e-8])
    if compare(pair, 3, True)["pass"] or not compare(pair, 3, False)["pass"]:
        raise RuntimeError("Exact/tolerant comparison failed")
    if " <= " not in statements("Q4", 864000)["native"] or " <= " in statements("Q2", 1800)["native"]:
        raise RuntimeError("Threshold equality semantics failed")
    print("[SELF-TEST] PASS: qid alignment, exact/tolerant errors, 6 negative controls", flush=True)


def load_tables(con, filename, smoke):
    import pyarrow as pa

    path = TMP / "ramp_canon" / filename
    with path.open("rb") as stream:
        ns, nr = struct.unpack("<QQ", stream.read(16))
    if not ns or not nr or path.stat().st_size != 16 + 8 * (4 * ns + 3 * nr):
        raise ValueError(f"Invalid canonical input {path}")
    offset = 16
    sizes = []
    for table, count, names, cap in (("s_tbl", ns, ("k", "st", "en", "w"), 32768),
                                     ("q_tbl", nr, ("k", "st", "en"), 2048)):
        cols = {}
        for name in names:
            dtype = "<f8" if name == "w" else "<i8"
            col = np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=(count,))
            offset += 8 * count
            cols[name] = col[::max(1, count // cap)][:cap].copy() if smoke else col
        if np.any(cols["en"] <= cols["st"]) or ("w" in cols and not np.isfinite(cols["w"]).all()):
            raise ValueError(f"Invalid data in {filename}")
        con.register("src", pa.table(cols))
        try:
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM src")
        finally:
            con.unregister("src")
        size = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if size != len(cols["k"]):
            raise RuntimeError(f"Wrong row count in {table}")
        sizes.append(size)
    return sizes


def run_case(con, case, checkpoint):
    kind, tau = case["workload"], case["tau"]
    sql = statements(kind, tau)
    exact = kind in ("Q1", "Q2")
    case.update(sql=sql, exact_required=exact, runs=[])
    for rep, order in enumerate((("native", "extension"),) + ORDERS):
        record = {"rep": rep, "warmup": rep == 0, "order": order}
        case["runs"].append(record)
        result = {}
        for arm in order:
            print(f"{case['dataset']} {kind} rep={rep} {arm} starting", flush=True)
            start = time.perf_counter_ns()
            result[arm] = con.execute(sql[arm]).fetchnumpy()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            record[arm + "_ms"] = elapsed
            if arm == "extension":
                scan, execute, ns, nr = con.execute(
                    "SELECT scan_ms, exec_ms, ns, nr FROM ramp_last_timing()"
                ).fetchone()
                if (ns, nr) != (case["nS"], case["nR"]):
                    raise RuntimeError("Extension scanned unexpected input cardinalities")
                record.update(scan_ms=scan, exec_ms=execute)
            print(f"{arm} {elapsed:.3f} ms", flush=True)
            checkpoint()
        record["parity"] = compare(result, case["nR"], exact)
        checkpoint()
        print(json.dumps(record, allow_nan=False), flush=True)
        if not record["parity"]["pass"]:
            raise RuntimeError(f"Per-query mismatch in {kind}, rep={rep}")
    for key in ("native_ms", "extension_ms", "scan_ms", "exec_ms"):
        case["median_" + key] = median(row[key] for row in case["runs"][1:])
    case["speedup"] = case["median_native_ms"] / case["median_extension_ms"]
    print(f"{kind} native/extension={case['speedup']:.4f}x", flush=True)
    checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Local checks without DuckDB")
    mode.add_argument("--smoke", action="store_true", help="Use small deterministic subsets")
    parser.add_argument("--include-q3", action="store_true", help="Also time CB-Sess Q3")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return

    os.environ["TMPDIR"] = str(TMP)
    import duckdb

    folder = OUT / "smoke" if args.smoke else OUT
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sql_results.json"
    report = {
        "status": "running", "smoke": args.smoke, "duckdb": duckdb.__version__,
        "extension_sha256": hashlib.sha256(EXT.read_bytes()).hexdigest(),
        "threads": 16, "warmups": 1, "repetitions": 3,
        "clock": "perf_counter_ns, execute + fetchnumpy of active (qid, agg_val), no sort",
        "reference": "native SQL by q.rowid, exact Q1/Q2, relative error <=1e-7 otherwise, absolute at zero",
        "cases": [],
    }

    def checkpoint():
        tmp = path.with_name(".tmp_e020_sql.json")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    cb = [("Q1", 0), ("Q2", 1800)]
    if args.include_q3:
        cb.append(("Q3", 0))
    datasets = [("ClickBench_Sess_1M", "cb_sess.bin", cb),
                ("TPCH_BySupp_6Mx600k", "tpch_supp.bin", [("Q4", 864000)])]
    checkpoint()
    try:
        with duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"}) as con:
            for name, sub in (("temp_directory", "duckdb_tmp"), ("home_directory", "duckdb_home"),
                              ("extension_directory", "duckdb_ext")):
                con.execute(f"SET {name}='{TMP / sub}'")
            con.execute("PRAGMA threads=16")
            con.execute(f"LOAD '{EXT}'")
            for dataset, filename, queries in datasets:
                ns, nr = load_tables(con, filename, args.smoke)
                for kind, tau in queries:
                    case = {"dataset": dataset, "workload": kind, "tau": tau, "nS": ns, "nR": nr}
                    report["cases"].append(case)
                    run_case(con, case, checkpoint)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        checkpoint()
        raise
    report["status"] = "passed"
    checkpoint()
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
