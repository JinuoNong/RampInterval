#!/usr/bin/env python3
"""Offline audit of the six full-run artifacts for vldb27_ramp_interval_e019..e023.

Python 3.9+, standard library only. Checks recorded comparisons and independently
recomputes timing summaries, samples, spline boundaries and error certificates.
Raw query answers and the source tables are not present in these logs.
"""
import os
import argparse
import hashlib
import json
import math
import re
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "results"
FILES = ("e019/joint_v2.log", "e019/minimax.json", "e020/sql_results.json",
         "e021/verify.log", "e022/cached.log", "e023/matched.log")
PAIR = {"unique": (1000000, 200000, 128), "cb_global": (1102628, 200000, 1800),
        "books_20k": (2312602, 20000, 1), "tpch_global": (6001215, 200000, 864000)}
HEIGHT = {"cb_global": 2576177, "books_20k": 31406400}
SIZES = {"CB_Global_200k": (1102628, 200000, 1), "CB_Sess_200k": (1102628, 200000, 76),
         "AARHUS_BOOKS_20k": (2312602, 20000, 1), "TPCH_Global_50k": (6001215, 50000, 1)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expect(row, **values):
    name = "/".join(str(row[k]) for k in ("dataset", "workload", "arm", "target") if k in row)
    for k, v in values.items():
        check(type(row[k]) is type(v) and row[k] == v, f"{name} {k}: {row[k]!r} != {v!r}")


def parse(text):
    def finite(token):
        x = float(token)
        check(math.isfinite(x), f"non-finite JSON number {token}")
        return x

    def unique(items):
        obj = dict(items)
        check(len(items) == len(obj), "duplicate JSON field")
        return obj

    return json.loads(text, parse_float=finite, parse_constant=finite, object_pairs_hook=unique)


def indexed(rows, fields, expected):
    out = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        check(key not in out, f"duplicate setting {key}")
        out[key] = row
    diff = out.keys() ^ set(expected)
    check(not diff, f"missing or unexpected settings {diff}")
    return out


def positive(*values):
    check(all(type(x) in (int, float) and x > 0 and math.isfinite(x) for x in values),
          f"invalid positive values {values}")


def close(got, wanted, name, atol=0.0):
    check(math.isclose(got, wanted, rel_tol=1e-13, abs_tol=atol), f"{name}: {got} != {wanted}")


def timing(raw, count, logged, name):
    check(isinstance(raw, list) and len(raw) == count, f"{name}: expected {count} repeats")
    positive(*raw)
    value = median(raw)
    check(value == logged, f"{name}: median {value} != {logged}")
    return value


def errors(absolute, relative, exact, name):
    check(0 <= relative <= (0 if exact else 1e-7) and absolute >= 0 and
          (absolute == 0) == (relative == 0), f"{name}: errors {absolute}, {relative}")


def worst_point(a, b):
    k = math.isqrt(a * b)
    return k + int(a * b > k * (k + 1))


def cell_error(a, b):
    # Evaluate the balanced secant at its integer minimum relative to sqrt.
    c = worst_point(a, b)
    ratio = (c + Decimal(a * b).sqrt()) / (Decimal(a * c).sqrt() + Decimal(b * c).sqrt())
    return (1 - ratio) / (1 + ratio)


def greedy_cells(limit, budget, num, den, shared=False):
    # Exact integer comparison of secant(c)/sqrt(c) >= (den-num)/(den+num).
    # After squaring, the only radical left is sqrt(ab).
    plus, minus = (den + num) ** 2, (den - num) ** 2
    cells, a = [], 1
    for _ in range(budget):
        lo, hi = a, limit + 1
        while lo + 1 < hi:
            b = (lo + hi) // 2
            c = worst_point(a, b)
            x = minus * c * (a + b) - plus * (c*c + a*b)
            if x <= 0 or x*x <= a*b * (2*c * (plus - minus)) ** 2:
                lo = b
            else:
                hi = b
        cells.append((a, lo))
        if lo == limit:
            return cells
        a = lo if shared else lo + 1
    return None


def minimax(data):
    expect(data, experiment="vldb27_ramp_interval_e019", status="PASS", self_test=False)
    expect(data["negative_controls"], corrupt_endpoint_rejected=True, extra_guard_distinguishes=True,
           duration_equality_count=[1, 0], jump_omission=[14, 3])
    expect(data["exhaustive"], max_L=16, partitions=65535, budget_cases=136)
    check(0 <= data["exhaustive"]["max_abs_error_gap"] < 1e-15, "exhaustive gap")
    settings = [(h, j) for h in (10**6, 10**9) for j in (8, 16, 32)]
    integer = indexed(data["integer"], ("Lmax", "J"), settings)
    continuous = indexed(data["continuous"], ("Lmax", "J"), settings)
    cases = []
    for (h, j), row in integer.items():
        cert = row["certificate"]
        lo, hi, den = (int(cert[k]) for k in ("infeasible_numerator", "feasible_numerator", "denominator"))
        check(den == 2**64 and 0 <= lo == hi - 1 < den, "minimax bracket")
        cells = greedy_cells(h, j, hi, den)
        check(cells and greedy_cells(h, j, lo, den) is None, "minimax feasibility")
        expect(row, cells_used=j)
        check(len(cells) == len(row["cells"]) == j, "integer cells")
        lengths = set()
        for (a, b), w in zip(cells, row["cells"]):
            c = worst_point(a, b)
            n = b - a if a < c < b else 0
            expect(w, a=a, b=b, c=c, materialized_per_input=n if n <= 65536 else 0)
            if n:
                expect(w, n_per_input=n, shift=c - a)
            close(w["lower_bound"], float(cell_error(a, b)), "integer witness", 1e-15)
            lengths.update(x for x in (a-1, a, a+1, c, b-1, b, b+1) if 1 <= x <= h)
        close(row["minimax_error"], hi / den, "integer minimax", 1e-15)
        p, m = row["probes"], len(lengths)
        expect(p, rows_per_weight_scheme=4*m, probes_per_scheme=3*m+2, pairs_per_scheme=4*m*(3*m+2),
               signed_affine_mismatches=0, empty_probes=2)
        check(0 <= p["max_fit_vs_direct_over_truth"] < 1e-10 and
              0 <= p["max_fit_vs_sqrt_relative"] <= hi / den + 1e-10, "minimax probe errors")
        w = continuous[h, j]
        expect(w, positive_segments=j-1, materialized_per_input=8192)
        a, b, k, n = w["a"], w["b"], w["shift"], w["materialized_per_input"]
        check(1 < a < b < h ** (1 / (j-1)) and k == round(n / (1 + math.sqrt(b/a))), "continuous cell")
        f, g = math.sqrt(n * ((n-k)*a + k*b)), (n-k)*math.sqrt(a) + k*math.sqrt(b)
        close(w["finite_lower_bound"], (f-g)/(f+g), "continuous witness", 1e-15)
        close(w["continuous_limit"], math.tanh(math.log(h)/(8*(j-1)))**2, "continuous limit")
        close(w["gap"], w["continuous_limit"] - w["finite_lower_bound"], "witness gap")
        check(0 <= w["gap"] < 1e-6, "continuous gap")
        cases.append(dict(Lmax=h, J=j, minimax_error=row["minimax_error"], continuous_limit=w["continuous_limit"]))
    all_cells = [c for row in integer.values() for c in row["cells"]]
    probes = [row["probes"] for row in integer.values()]
    expect(data["totals"], integer_cells=len(all_cells),
           integer_cells_materialized=sum(c["materialized_per_input"] > 0 for c in all_cells),
           integer_rows_materialized_per_input=sum(c["materialized_per_input"] for c in all_cells),
           probes_per_scheme=sum(p["probes_per_scheme"] for p in probes),
           pairs_per_scheme=sum(p["pairs_per_scheme"] for p in probes), signed_affine_mismatches=0,
           max_fit_vs_direct_over_truth=max(p["max_fit_vs_direct_over_truth"] for p in probes),
           max_continuous_witness_gap=max(w["gap"] for w in continuous.values()))
    return dict(cases=cases, totals=data["totals"])


def pairs(rows):
    arms = ("separate", "timeline_bits", "joint")
    settings = [(ds, t) for ds, (_, _, tau) in PAIR.items() for t in (0, tau)]
    table = indexed(rows, ("dataset", "tau", "arm"), [(ds, t, a) for ds, t in settings for a in arms])
    result = []
    for ds, t in settings:
        ns, nq, _ = PAIR[ds]
        ref = table[ds, t, "separate"]
        check(0 < ref["active"] <= nq and (t or ref["active"] == nq), "pair coverage")
        ms, build, payload = {}, {}, {}
        for arm in arms:
            row = table[ds, t, arm]
            expect(row, ns=ns, nq=nq, independent_scans=128, errors=0, active=ref["active"],
                   sorted_input_ms=ref["sorted_input_ms"])
            positive(row["sorted_input_ms"], row["layout_ms"], row["payload_bytes"])
            ms[arm] = timing(row["times_ms"], 9, row["median_ms"], (ds, t, arm))
            build[arm] = row["sorted_input_ms"] + row["layout_ms"]
            payload[arm] = row["payload_bytes"]
        result.append(dict(dataset=ds, tau=t, ns=ns, nq=nq, active=ref["active"], independent_scans=128,
                           median_ms=ms, build_including_sort_ms=build, payload_bytes=payload,
                           joint_speedup={a: ms[a]/ms["joint"] for a in arms[:2]}))
    return result


def spline(h, eps, scheme):
    if scheme == "geometric":
        for j in range(2, 513):
            knots = [0, 1]
            for i in range(1, j):
                x = math.floor(math.exp(math.log(h) * i / (j-1)) + 0.5)
                knots.append(min(h, max(knots[-1] + 1, x)))
                if knots[-1] == h:
                    break
            worst = max(cell_error(a, b) for a, b in zip(knots[1:], knots[2:]))
            if worst <= eps:
                return knots, worst
        raise ValueError("geometric budget")
    shared = scheme == "chord"
    cells = greedy_cells(h, 512, *eps.as_integer_ratio(), shared=shared)
    check(cells, "spline budget")
    return ([0, 1] if shared else []) + [b for a, b in cells], max(cell_error(a, b) for a, b in cells)


def certificate(worst, groups, h, eps):
    rounding = Decimal(groups * (h + 1)) / (Decimal(h).sqrt() * 2**57)
    total = worst + rounding
    check(total <= eps, f"2^56 coefficient rounding exceeds tolerance: {total} > {eps}")
    return dict(rounding_bound=float(rounding), certified_bound=float(total), slack=float(eps - total))


def scores(rows, previous=None):
    arms = ["geometric_timeline", "integer_joint", "integer_compiled"]
    if previous is not None:
        arms += ["geometric_compiled", "chord_compiled"]
    settings = [(ds, target) for ds in HEIGHT for target in (0.01, 0.001)]
    table = indexed(rows, ("dataset", "target", "arm"), [(d, t, a) for d, t in settings for a in arms])
    result = []
    for ds, target in settings:
        h, nq, eps = HEIGHT[ds], PAIR[ds][1], Decimal(str(target))
        fits = {s: spline(h, eps, s) for s in {a.split("_")[0] for a in arms}}
        metrics = {}
        for arm in arms:
            key = ds, target, arm
            row = table[key]
            scheme = arm.split("_")[0]
            bounds, worst = fits[scheme]
            j = len(bounds) - int(scheme != "integer")
            expect(row, H=h, nq=nq, active=nq, groups=j, boundaries=bounds)
            close(row["bound"], float(worst), f"{key} bound")
            positive(row["build_ms"], row["payload_bytes"])
            ms = timing(row["times_ms"], 3*len(arms), row["median_ms"], key)
            m = dict(median_ms=ms, **{k: row[k] for k in
                     ("groups", "bound", "mean_error", "max_error", "payload_bytes", "build_ms")})
            if arm.endswith("_compiled"):
                m.update(certificate(worst, j, h, eps))
            limit = m.get("certified_bound", float(worst))
            # C++ writes 14 significant digits. This allowance applies to the
            # printed observed errors only, never to the rounding certificate.
            check(0 <= row["mean_error"] <= row["max_error"] <= min(target, limit + 1e-15), f"{key} errors")
            if previous is not None and key in previous:
                for k in ("payload_bytes", "max_error", "mean_error", "bound", "boundaries"):
                    check(row[k] == previous[key][k], f"{key} e019/e023 mismatch {k}")
            metrics[arm] = m
        for fixed, original in (("integer_compiled", "integer_joint"), ("geometric_compiled", "geometric_timeline")):
            if fixed in metrics:
                for k in ("max_error", "mean_error"):
                    close(metrics[fixed][k], metrics[original][k], f"{ds} {fixed} {k}", 1e-10)
        base = metrics["integer_compiled"]["median_ms"]
        result.append(dict(dataset=ds, H=h, nq=nq, target=target, repetitions=3*len(arms), arms=metrics,
                           integer_compiled_speedup={a: metrics[a]["median_ms"]/base for a in arms if a != "integer_compiled"}))
    return result, table


def sql(data):
    expect(data, status="passed", smoke=False, threads=16, warmups=1, repetitions=3,
           clock="perf_counter_ns, execute + fetchnumpy of active (qid, agg_val), no sort")
    check(re.fullmatch("[0-9a-f]{64}", data["extension_sha256"]) and data["duckdb"], "SQL environment")
    length = "(LEAST(q.en, s.en) - GREATEST(q.st, s.st))"
    sums = {"Q1": length + "::DOUBLE * s.w", "Q2": f"({length} - 1800)::DOUBLE * s.w",
            "Q3": f"({length}::DOUBLE / (s.en - s.st)::DOUBLE) * s.w", "Q4": "s.w"}
    table = indexed(data["cases"], ("workload",), [(q,) for q in sums])
    cases = []
    for q, expr in sums.items():
        row = table[q,]
        ds, ns, nr = ("TPCH_BySupp_6Mx600k", 6001215, 600000) if q == "Q4" else ("ClickBench_Sess_1M", 1102628, 200000)
        tau, op, exact = {"Q2": 1800, "Q4": 864000}.get(q, 0), "<=" if q == "Q4" else "<", q in ("Q1", "Q2")
        expect(row, dataset=ds, nS=ns, nR=nr, tau=tau, exact_required=exact)
        native = (f"SELECT q.rowid AS qid, SUM({expr}) AS agg_val FROM q_tbl q JOIN s_tbl s ON q.k = s.k "
                  f"AND q.st + {tau} {op} s.en AND s.st + {tau} {op} q.en "
                  f"WHERE q.st + {tau} {op} q.en AND s.st + {tau} {op} s.en GROUP BY q.rowid")
        ext = f"SELECT qid, agg_val FROM ramp_overlap_agg('s_tbl','q_tbl','{q}',{tau})"
        check({k: " ".join(v.split()) for k, v in row["sql"].items()} == {"native": native, "extension": ext},
              f"{q} statements")
        runs = row["runs"]
        check(len(runs) == 4, f"{q} runs")
        active = runs[0]["parity"]["active_q"]
        check(0 < active <= nr, f"{q} coverage")
        for i, r in enumerate(runs):
            expect(r, rep=i, warmup=i == 0, order=["extension", "native"] if i % 2 else ["native", "extension"])
            positive(r["native_ms"], r["extension_ms"], r["scan_ms"], r["exec_ms"])
            check(r["scan_ms"] + r["exec_ms"] <= r["extension_ms"], f"{q} component times")
            p = r["parity"]
            expect(p, active_q=active, absent_both=nr-active)
            check(p["pass"] is True and 0 <= p["worst_rel_qid"] < nr and
                  0 <= p["unequal_values"] <= active and (p["unequal_values"] == 0) == (p["max_abs_err"] == 0),
                  f"{q} parity rep={i}")
            errors(p["max_abs_err"], p["max_rel_err"], exact, q)
            ref = p["native_at_worst"]
            delta = abs(p["extension_at_worst"] - ref)
            check(delta <= p["max_abs_err"], f"{q} worst absolute error")
            close(p["max_rel_err"], delta / (abs(ref) or 1), f"{q} worst relative error")
        ms = {k: timing([r[k] for r in runs[1:]], 3, row["median_" + k], q)
              for k in ("native_ms", "extension_ms", "scan_ms", "exec_ms")}
        ratio = ms["native_ms"] / ms["extension_ms"]
        close(row["speedup"], ratio, q)
        cases.append(dict(dataset=ds, workload=q, tau=tau, nS=ns, nR=nr, active_q=active,
                          median=ms, native_over_extension=ratio,
                          max_abs_err=max(r["parity"]["max_abs_err"] for r in runs),
                          max_rel_err=max(r["parity"]["max_rel_err"] for r in runs)))
    return dict(duckdb=data["duckdb"], extension_sha256=data["extension_sha256"],
                repetitions=3, warmups=1, errors_include_warmup=True, cases=cases)


def sample(nr, seed=20261225, n=128):
    # Sparse partial Fisher-Yates, with the unsigned SplitMix64 draws used in C++.
    mask, swaps, ids = 2**64 - 1, {}, []
    for j in range(n):
        x = (seed + j + 0x9e3779b97f4a7c15) & mask
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        k = j + (x ^ (x >> 31)) % (nr-j)
        ids.append(swaps.get(k, k))
        swaps[k] = swaps.get(j, j)
    return ids


def general(rows):
    workloads = ("Q5a_Centroid_M1", "Q5b_ExpDecay", "Q5c_ToD_Tariff", "Q6_Capped_Runtime", "Q7_BandPass_Runtime")
    settings = [(ds, q, arm) for ds in ("CB_Global_200k", "AARHUS_BOOKS_20k") for q in workloads
                for arm in (("Ramp_Measure", "TL_Measure") if q.startswith("Q5") else ("Ramp_VarTau",))]
    table = indexed(rows, ("dataset", "workload", "arm"), settings)
    cases = []
    for (ds, q, arm), row in table.items():
        ns, nr, _ = SIZES[ds]
        ids, band = sample(nr), q.startswith("Q7")
        expect(row, suite="verify_general", smoke=False, seed=20261225, nS=ns, nR_input=nr, nR=128, qids=ids,
               status="PASS", false_positive=0, false_negative=0, nonfinite=0, count_mismatches=0,
               bad_values=0, q7_count_checked=128 if band else 0)
        check(row["worst_abs_qid"] in ids and row["worst_rel_qid"] in ids, f"{ds} {q} worst qid")
        errors(row["max_abs_err"], row["max_rel_err"], q != "Q5b_ExpDecay", (ds, q, arm))
        ref = table[ds, workloads[0], "Ramp_Measure"]
        check(0 < row["nonzero_ref"] <= 128 and row["zero_ref"] + row["nonzero_ref"] == 128 and
              row["nonzero_ref"] <= row["ref_pairs"] <= ref["ref_pairs"] <= 128*ns, f"{ds} {q} ref counts")
        if not band:
            expect(row, nonzero_ref=ref["nonzero_ref"], ref_pairs=ref["ref_pairs"])
        cases.append({k: row[k] for k in ("dataset", "workload", "arm", "nS", "nR_input", "nR", "zero_ref",
                                          "ref_pairs", "max_abs_err", "max_rel_err", "q7_count_checked")})
    return dict(cases=cases, distinct_probes=2*128, arm_probe_checks=len(rows)*128,
                q7_count_checks=sum(r["q7_count_checked"] for r in rows),
                max_rel_err=max(r["max_rel_err"] for r in rows))


def crossover(db, ob, dp, op):
    # Total cost for b identical batches is build + b * median. A tie does
    # not count as a win. Use decimal values to handle exact integral ties.
    db, ob, dp, op = map(lambda x: Decimal(str(x)), (db, ob, dp, op))
    if op <= dp:
        return None, None
    point = max(Decimal(0), (db - ob) / (op - dp))
    first = int(point) + 1
    check(db + first*dp < ob + first*op and (first == 1 or db + (first-1)*dp >= ob + (first-1)*op),
          "invalid first faster batch")
    return float(point), first


def cached(rows):
    settings = [(ds, q + "_VARYING_TAU") for ds in SIZES for q in ("Q2", "Q4")]
    table = indexed(rows, ("dataset", "workload"), settings)
    cases = []
    for (ds, q), row in table.items():
        ns, nr, partitions = SIZES[ds]
        exact = ds != "TPCH_Global_50k"
        expect(row, suite="C_Cached_TauSweep", tau_mode="rel", threads=16, P=partitions, nS=ns, nR=nr,
               slab_C=1024, warmups=1, repetitions=3, first_arm=["offline", "dfr", "offline"],
               checked_qids_including_warmup=4*nr, integral_weights=exact, status="PASS")
        check(0 < row["active_q"] <= nr, f"{ds} {q} active")
        errors(row["max_abs_err"], row["max_scaled_err"], exact, (ds, q))
        db, ob = row["dfr_build_ms"], row["offline_build_ms"]
        positive(db, ob, row["dfr_warmup_ms"], row["offline_warmup_ms"])
        expect(table[ds, "Q2_VARYING_TAU"], dfr_build_ms=db, offline_build_ms=ob)
        dp, op, _, _ = [timing(row[k + "_raw_ms"], 3, row[k + ("_total_ms" if k == "offline_sweep" else "_ms")], k)
                        for k in ("dfr_probe", "offline_sweep", "offline_query_sort", "offline_exec")]
        for total, sort, run in zip(row["offline_sweep_raw_ms"], row["offline_query_sort_raw_ms"], row["offline_exec_raw_ms"]):
            close(total, sort + run, f"{ds} {q} offline breakdown")
        close(row["dfr_first_batch_ms"], db + dp, "dfr first batch")
        close(row["offline_first_batch_ms"], ob + op, "offline first batch")
        close(row["online_probe_speedup_vs_offline"], op / dp, "probe speedup")
        point, first = crossover(db, ob, dp, op)
        if point is None:
            check(row["amortize_batches"] is None, "no amortization")
        else:
            close(row["amortize_batches"], point, "crossover")
        cases.append(dict(dataset=ds, workload=q, nS=ns, nR=nr, active_q=row["active_q"],
                          dfr_build_ms=db, offline_build_ms=ob, dfr_probe_ms=dp, offline_sweep_total_ms=op,
                          dfr_first_batch_ms=db + dp, offline_first_batch_ms=ob + op,
                          offline_over_dfr_first_batch=(ob + op)/(db + dp), offline_over_dfr_probe=op/dp,
                          amortize_batches=point, first_strictly_faster_batch=first,
                          max_abs_err=row["max_abs_err"], max_scaled_err=row["max_scaled_err"]))
    return dict(cases=cases, checked_qids_including_warmup=sum(r["checked_qids_including_warmup"] for r in rows),
                scaled_error="abs(offline - dfr) / (1 + abs(dfr))",
                crossover_model="one build + batch count * median over three measured repeats")


def verify(root):
    digests, inputs = {}, []
    for name in FILES:
        raw = (root / name).read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8-sig")
        if name.endswith(".json"):
            inputs.append(parse(text))
            continue
        lines = text.splitlines()
        if name in (FILES[0], FILES[-1]):
            check(lines and lines.pop(0) == "PASS self-test 1309 joint probes and two negative controls", name)
        inputs.append([parse(line) for line in lines])
    joint, theory, duckdb, probes, sweep, matched = inputs
    check(all(("tau" in r) != ("target" in r) for r in joint), "e019 mixed schema")
    fixed = pairs([r for r in joint if "tau" in r])
    initial, table = scores([r for r in joint if "target" in r])
    final, _ = scores(matched, table)
    certs = [m for r in final for m in r["arms"].values() if "slack" in m]
    return dict(status="PASS", inputs_sha256=digests,
                scope="Full-run log checks and independent recomputation of statistics and certificates. "
                      "Per-query comparisons are reported by the original runners.",
                e019=dict(pairs=fixed, independent_scans=sum(r["independent_scans"] for r in fixed),
                          scores=initial, minimax=minimax(theory)),
                e020=sql(duckdb), e021=general(probes), e022=cached(sweep),
                e023=dict(cases=final, coefficient_scale=2**56, compiled_certificates=len(certs),
                          rounding_bound="J*(H+1)/(sqrt(H)*2^57)", min_slack=min(m["slack"] for m in certs)))


def self_test():
    check(timing([6, 1, 3], 3, 3, "test") == 3, "median")
    check(crossover(10, 2, 1, 5) == (2.0, 3) and crossover(10, 2, 5, 5) == (None, None), "crossover")
    check(sample(200000)[:3] == [111750, 175400, 55887], "sample")
    check(greedy_cells(4, 2, 0, 1) == [(1, 2), (3, 4)] and greedy_cells(5, 2, 0, 1) is None, "greedy")
    eps = Decimal("0.01")
    certificate(eps - Decimal("1e-10"), 63, 31406400, eps)
    bad = [lambda: parse('{"x":[NaN]}'), lambda: parse('{"x":1e999}'), lambda: parse('{"x":0,"x":1}'),
           lambda: indexed([{"a": 1}]*2, ("a",), [(1,)]), lambda: indexed([], ("a",), [(1,)]),
           lambda: timing([1, 2, 3], 3, 1, "bad median"), lambda: timing([1, 2], 3, 1, "short"),
           lambda: timing([-2, 1, 3], 3, 1, "negative"), lambda: errors(1, 1e-12, True, "exact"),
           lambda: errors(1, 1.01e-7, False, "tolerance"),
           lambda: certificate(eps - Decimal("1e-13"), 63, 31406400, eps)]
    for i, case in enumerate(bad):
        try:
            case()
        except ValueError:
            continue
        raise RuntimeError(f"negative control {i} accepted")
    print(f"PASS self-test, {len(bad)} negative controls rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing e019 through e023")
    parser.add_argument("--out", type=Path, help="Output JSON (default stdout)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks without any files")
    args = parser.parse_args()
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            if args.self_test:
                self_test()
                return
            report = verify(args.root)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            check(args.out.resolve() not in {(args.root / f).resolve() for f in FILES}, "output would overwrite input")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload + "\n", encoding="utf-8")
            print(f"PASS {args.out}")
        else:
            print(payload)
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"FAIL {exc}\n")


if __name__ == "__main__":
    main()
