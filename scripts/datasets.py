#!/usr/bin/env python3
"""Canonical, 100% deterministic dataset preparation for ramp_interval benchmarks (SDU).

Eliminates non-deterministic DuckDB parallel sampling / SQL key-grouping drift by:
  1. Sorting base tables deterministically before selecting query indices with fixed PCG64 seeds.
  2. Writing canonical binary tables to TMP/ramp_canon/ so e012 and e013 share byte-identical inputs.
  3. Loading the official SIGMOD'22 / EDBT'24 AARHUS-BOOKS 2013 real interval dataset & queries.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("RAMP_ROOT", Path(__file__).resolve().parents[1]))
TMP = Path(os.environ.get("TMPDIR", ROOT / "tmp"))
CANON = TMP / "ramp_canon"
HINT_DIR = ROOT / "data/hint_benchmarks"


def setup_duckdb(threads: int = 16):
    import duckdb
    (TMP / "duckdb_tmp").mkdir(parents=True, exist_ok=True)
    (TMP / "duckdb_home").mkdir(parents=True, exist_ok=True)
    (TMP / "duckdb_ext").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET temp_directory='{TMP}/duckdb_tmp';")
    con.execute(f"SET home_directory='{TMP}/duckdb_home';")
    con.execute(f"SET extension_directory='{TMP}/duckdb_ext';")
    con.execute(f"PRAGMA threads={threads};")
    return con


def write_interval_bin(path: Path, s_k, s_st, s_en, s_w, r_k, r_st, r_en) -> dict:
    import numpy as np
    s_k = np.ascontiguousarray(s_k, dtype=np.int64)
    s_st = np.ascontiguousarray(s_st, dtype=np.int64)
    s_en = np.ascontiguousarray(s_en, dtype=np.int64)
    s_w = np.ascontiguousarray(s_w, dtype=np.float64)
    r_k = np.ascontiguousarray(r_k, dtype=np.int64)
    r_st = np.ascontiguousarray(r_st, dtype=np.int64)
    r_en = np.ascontiguousarray(r_en, dtype=np.int64)
    assert len(s_k) == len(s_st) == len(s_en) == len(s_w)
    assert len(r_k) == len(r_st) == len(r_en)
    assert np.all(s_en > s_st), "Found non-positive data interval length!"
    assert np.all(r_en > r_st), "Found non-positive query interval length!"
    assert np.all(np.isfinite(s_w)), "Non-finite weight!"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(np.uint64(len(s_k)).tobytes())
        f.write(np.uint64(len(r_k)).tobytes())
        f.write(s_k.tobytes())
        f.write(s_st.tobytes())
        f.write(s_en.tobytes())
        f.write(s_w.tobytes())
        f.write(r_k.tobytes())
        f.write(r_st.tobytes())
        f.write(r_en.tobytes())
    uniq_k = int(len(np.unique(s_k)))
    return {
        "path": str(path),
        "nS": int(len(s_k)),
        "nR": int(len(r_k)),
        "uniq_s_keys": uniq_k,
        "mean_s_len": float(np.mean(s_en - s_st)),
        "mean_r_len": float(np.mean(r_en - r_st)),
        "domain_span": int(s_en.max() - s_st.min()),
    }


def det_sample_indices(n: int, k: int, seed: int):
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(seed))
    k = min(k, n)
    idx = rng.choice(n, size=k, replace=False)
    return idx


def prepare_all(force: bool = False) -> dict:
    import numpy as np
    os.environ["TMPDIR"] = str(TMP)
    CANON.mkdir(parents=True, exist_ok=True)
    meta_path = CANON / "canon_meta.json"
    required = [
        "cb_sess.bin", "cb_region.bin", "cb_global.bin",
        "tpch_ln.bin", "tpch_supp.bin", "tpch_global.bin", "tpch_sf5.bin",
        "books_20k.bin",
    ]
    if not force and meta_path.exists() and all((CANON / f).exists() for f in required):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"Reusing canonical datasets from {CANON}")
        return meta

    meta: dict[str, dict] = {}
    con = setup_duckdb(16)
    try:
        try:
            con.execute("LOAD tpch;")
        except Exception:
            con.execute("INSTALL tpch; LOAD tpch;")

        print("[canon 1/4] Building deterministic ClickBench Sessions / Region / Global...")
        con.execute("""
            CREATE TABLE cb_raw AS
            SELECT
                COALESCE(CounterID, 0)::BIGINT AS ck,
                (COALESCE(CounterID, 0)::BIGINT * 1048576 + MOD(ABS(COALESCE(RegionID, 0)::BIGINT), 1048576))::BIGINT AS crk,
                COALESCE(UserID, 0)::BIGINT AS uid,
                MIN(EventTime)::BIGINT AS st,
                GREATEST(MIN(EventTime)::BIGINT + 1, MAX(EventTime)::BIGINT)::BIGINT AS en,
                COUNT(*)::DOUBLE AS w
            FROM read_parquet('data/clickbench/hits_*.parquet')
            GROUP BY CounterID, RegionID, UserID
            ORDER BY ck, crk, uid, st, en;
        """)
        cb = con.execute("SELECT ck, crk, st, en, w FROM cb_raw").fetchnumpy()
        con.execute("DROP TABLE cb_raw;")
        n_cb = len(cb["ck"])
        qidx_sess = det_sample_indices(n_cb, 200000, seed=42)
        qidx_reg = det_sample_indices(n_cb, 200000, seed=19)

        meta["ClickBench_Sess_1M"] = write_interval_bin(
            CANON / "cb_sess.bin",
            cb["ck"], cb["st"], cb["en"], cb["w"],
            cb["ck"][qidx_sess], cb["st"][qidx_sess] - 1800, cb["en"][qidx_sess] + 1800,
        )
        meta["ClickBench_Global_P1_1M"] = write_interval_bin(
            CANON / "cb_global.bin",
            np.zeros(n_cb, dtype=np.int64), cb["st"], cb["en"], cb["w"],
            np.zeros(len(qidx_sess), dtype=np.int64), cb["st"][qidx_sess] - 1800, cb["en"][qidx_sess] + 1800,
        )
        meta["ClickBench_Region_1M"] = write_interval_bin(
            CANON / "cb_region.bin",
            cb["crk"], cb["st"], cb["en"], cb["w"],
            cb["crk"][qidx_reg], cb["st"][qidx_reg] - 1800, cb["en"][qidx_reg] + 1800,
        )
        del cb

        print("[canon 2/4] Building deterministic TPC-H SF=1 (LineNum / Supp / Global)...")
        con.execute("CALL dbgen(sf=1);")
        tp1 = con.execute("""
            SELECT
                l_linenumber::BIGINT AS lk,
                l_suppkey::BIGINT AS sk,
                epoch(l_shipdate)::BIGINT AS st,
                epoch(l_receiptdate)::BIGINT AS en,
                l_extendedprice::DOUBLE AS w
            FROM lineitem
            WHERE l_shipdate < l_receiptdate
            ORDER BY l_orderkey, l_linenumber, l_suppkey, st, en;
        """).fetchnumpy()
        con.execute("DROP TABLE lineitem; DROP TABLE orders; DROP TABLE customer; DROP TABLE supplier; DROP TABLE nation; DROP TABLE region; DROP TABLE part; DROP TABLE partsupp;")
        n_tp1 = len(tp1["lk"])
        qidx_ln = det_sample_indices(n_tp1, 200000, seed=42)
        qidx_sp = det_sample_indices(n_tp1, 600000, seed=77)
        meta["TPCH_ByLineNum_6Mx200k"] = write_interval_bin(
            CANON / "tpch_ln.bin",
            tp1["lk"], tp1["st"], tp1["en"], tp1["w"],
            tp1["lk"][qidx_ln], tp1["st"][qidx_ln], tp1["en"][qidx_ln],
        )
        meta["TPCH_Global_P1_6M"] = write_interval_bin(
            CANON / "tpch_global.bin",
            np.zeros(n_tp1, dtype=np.int64), tp1["st"], tp1["en"], tp1["w"],
            np.zeros(len(qidx_ln), dtype=np.int64), tp1["st"][qidx_ln], tp1["en"][qidx_ln],
        )
        meta["TPCH_BySupp_6Mx600k"] = write_interval_bin(
            CANON / "tpch_supp.bin",
            tp1["sk"], tp1["st"], tp1["en"], tp1["w"],
            tp1["sk"][qidx_sp], tp1["st"][qidx_sp], tp1["en"][qidx_sp],
        )
        del tp1

        print("[canon 3/4] Building deterministic TPC-H SF=5 (30M x 200k)...")
        con.execute("CALL dbgen(sf=5);")
        tp5 = con.execute("""
            SELECT
                l_linenumber::BIGINT AS lk,
                epoch(l_shipdate)::BIGINT AS st,
                epoch(l_receiptdate)::BIGINT AS en,
                l_extendedprice::DOUBLE AS w
            FROM lineitem
            WHERE l_shipdate < l_receiptdate
            ORDER BY l_orderkey, l_linenumber, st, en;
        """).fetchnumpy()
        n_tp5 = len(tp5["lk"])
        qidx_5 = det_sample_indices(n_tp5, 200000, seed=55)
        meta["TPCH_SF5_30Mx200k"] = write_interval_bin(
            CANON / "tpch_sf5.bin",
            tp5["lk"], tp5["st"], tp5["en"], tp5["w"],
            tp5["lk"][qidx_5], tp5["st"][qidx_5], tp5["en"][qidx_5],
        )
        del tp5
    finally:
        con.close()

    print("[canon 4/4] Building canonical AARHUS-BOOKS 2013 binary tables...")
    dat_gz = HINT_DIR / "AARHUS-BOOKS_2013.dat.gz"
    qry_20k = HINT_DIR / "AARHUS-BOOKS_2013_20k.qry"
    if not dat_gz.exists() or not qry_20k.exists():
        raise FileNotFoundError(f"Missing BOOKS files in {HINT_DIR}")
    sts, ens = [], []
    with gzip.open(dat_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                s = int(p[0])
                e = max(s + 1, int(p[1]))  # normalize zero-length closed ticks to half-open [s, s+1)
                sts.append(s)
                ens.append(e)
    s_st = np.array(sts, dtype=np.int64)
    s_en = np.array(ens, dtype=np.int64)
    n_bk = len(s_st)
    s_k = np.zeros(n_bk, dtype=np.int64)
    # Deterministic positive weights in [1, 100] seeded from interval endpoints (BOOKS raw data is unweighted)
    u_st = s_st.astype(np.uint64)
    u_en = s_en.astype(np.uint64)
    s_w = (1 + ((u_st * np.uint64(2654435761) ^ (u_en * np.uint64(11400714819323198485))) % np.uint64(100))).astype(np.float64)

    def parse_qry(qp: Path):
        rs, re = [], []
        with open(qp, "rt", encoding="utf-8", errors="replace") as qf:
            for line in qf:
                p = line.split()
                if len(p) >= 2:
                    a = int(p[0])
                    b = max(a + 1, int(p[1]))
                    rs.append(a)
                    re.append(b)
        r_st = np.array(rs, dtype=np.int64)
        r_en = np.array(re, dtype=np.int64)
        r_k = np.zeros(len(r_st), dtype=np.int64)
        return r_k, r_st, r_en

    rk, r_st, r_en = parse_qry(qry_20k)
    meta["AARHUS_BOOKS_20k"] = write_interval_bin(
        CANON / "books_20k.bin", s_k, s_st, s_en, s_w, rk, r_st, r_en
    )

    # Also store standalone normalized S and normalized binary query files for fast qe/qn sweeps
    books_variants = [
        ("books_qe0.01pct", "BOOKS_qe0.01pct_qn10K.qry"),
        ("books_qe0.05pct", "BOOKS_qe0.05pct_qn10K.qry"),
        ("books_qe0.1pct",  "BOOKS_qe0.1pct_qn10K.qry"),
        ("books_qe0.5pct",  "BOOKS_qe0.5pct_qn10K.qry"),
        ("books_qe1pct",    "BOOKS_qe1pct_qn10K.qry"),
        ("books_qn1K",      "BOOKS_qe0.1pct_qn1K.qry"),
        ("books_qn5K",      "BOOKS_qe0.1pct_qn5K.qry"),
        ("books_qn50K",     "BOOKS_qe0.1pct_qn50K.qry"),
        ("books_qn100K",    "BOOKS_qe0.1pct_qn100K.qry"),
    ]
    for stem, qfn in books_variants:
        qp = HINT_DIR / qfn
        if qp.exists():
            vk, vst, ven = parse_qry(qp)
            qout_bin = CANON / f"{stem}.qbin"
            with open(qout_bin, "wb") as f:
                f.write(np.uint64(len(vk)).tobytes())
                f.write(np.ascontiguousarray(vk, dtype=np.int64).tobytes())
                f.write(np.ascontiguousarray(vst, dtype=np.int64).tobytes())
                f.write(np.ascontiguousarray(ven, dtype=np.int64).tobytes())
            meta[stem] = {"path": str(qout_bin), "nR": int(len(vk)), "mean_r_len": float(np.mean(ven - vst))}

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved canonical manifest to {meta_path}")
    return meta


if __name__ == "__main__":
    import sys
    m = prepare_all(force="--force" in sys.argv)
    print(json.dumps(m, indent=2))
