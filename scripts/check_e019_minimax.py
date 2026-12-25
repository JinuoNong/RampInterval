#!/usr/bin/env python3
"""Independent checks for vldb27_ramp_interval_e019. Python 3.9+, no packages.

The summary consists of separate raw-weight start and end marginals for each
duration guard d >= a. Integer cells [a,b] cover all positive lengths 1..Lmax.
One cell uses one guard and both a hinge and an inclusive step. A cyclic shift
of ends gives two inputs with the same summary but different sqrt aggregates.
The lower bound is worst-case over input sizes and assumes nonnegative weights.

For the continuous calculation we use the manuscript's geometric spline with
J segments including [0,1], hence J-1 positive segments. Its limiting lower
bound concerns positive lengths in [1,Lmax]. The finite witnesses lie strictly
inside a segment. They do not establish optimality on the integer lattice.

Examples:
  python check_e019_minimax.py --self-test
  python check_e019_minimax.py --out results/e019_minimax.json
"""
import os
import argparse
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def worst_point(a, b):
    # The continuous minimum of secant(x)/sqrt(x) is at sqrt(ab).
    # Comparing its floor q and q+1 gives the exact switch at ab=q(q+1).
    q = math.isqrt(a * b)
    return q if a * b <= q * (q + 1) else q + 1


def cell_error(a, b):
    c = worst_point(a, b)
    # Rationalize both differences of square roots in (1-m)/(1+m).
    return ((c - a) * (b - c) /
            ((math.sqrt(c) + math.sqrt(a)) * (math.sqrt(c) + math.sqrt(b))) ** 2)


def greedy(limit, budget, numerator, denominator):
    """Longest feasible integer cells for an exact rational error threshold."""
    plus = (denominator + numerator) ** 2
    minus = (denominator - numerator) ** 2

    def feasible(a, b):
        # m=(c+sqrt(ab))/(sqrt(c)*(sqrt(a)+sqrt(b))) >= (1-e)/(1+e).
        # Square once, then compare X + Y sqrt(ab) >= 0 using integers.
        c = worst_point(a, b)
        x = plus * (c * c + a * b) - minus * c * (a + b)
        y = 2 * c * (plus - minus)
        return x >= 0 or y * y * a * b >= x * x

    cells = []
    a = 1
    while a <= limit and len(cells) < budget:
        lo, hi = a, limit + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if feasible(a, mid):
                lo = mid
            else:
                hi = mid
        cells.append((a, lo))
        a = lo + 1
    return cells if a > limit else None


def optimize(limit, budget):
    # Bisection with an exact feasible/infeasible certificate, even when
    # adjacent rational endpoints of the bracket round to the same double.
    scale = 1 << 64
    lo, hi = -1, scale
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if greedy(limit, budget, mid, scale) is None:
            lo = mid
        else:
            hi = mid
    cells = greedy(limit, budget, hi, scale)
    check(cells is not None and len(cells) <= budget, "infeasible upper certificate")
    check(lo < 0 or greedy(limit, budget, lo, scale) is None, "feasible lower certificate")
    value = max(cell_error(a, b) for a, b in cells)
    check(abs(value - hi / scale) < 1e-15, "wrong certificate or cell error")
    return cells, value, {"infeasible_numerator": None if lo < 0 else str(lo),
                          "feasible_numerator": str(hi), "denominator": str(scale)}


def enumerate_small(maximum=16):
    """Independent secant scan at every integer, then every subset of cuts."""
    errors = {}
    max_gap = 0.0
    partitions = budgets = 0
    for limit in range(1, maximum + 1):
        for a in range(1, limit + 1):
            b = limit
            m = min((math.sqrt(a) + (c - a) / (math.sqrt(a) + math.sqrt(b))) /
                    math.sqrt(c) for c in range(a, b + 1))
            errors[a, b] = (1 - m) / (1 + m)
            check(abs(errors[a, b] - cell_error(a, b)) < 1e-15, "wrong worst point")
        best = [math.inf] * (limit + 1)
        for mask in range(1 << (limit - 1)):
            a, count, error = 1, 0, 0.0
            for b in range(1, limit + 1):
                if b == limit or mask & (1 << (b - 1)):
                    error = max(error, errors[a, b])
                    a = b + 1
                    count += 1
            best[count] = min(best[count], error)
            partitions += 1
        for budget in range(1, limit + 1):
            _, value, _ = optimize(limit, budget)
            max_gap = max(max_gap, abs(value - min(best[1:budget + 1])))
            budgets += 1
    check(max_gap < 1e-15, "greedy disagrees with exhaustive partition search")
    return {"max_L": maximum, "partitions": partitions, "budget_cases": budgets,
            "max_abs_error_gap": max_gap}


def marginals(rows, guard):
    starts, ends = Counter(), Counter()
    for x, y, w in rows:
        if y - x >= guard:
            starts[x] += w
            ends[y] += w
    return dict(starts), dict(ends)


def cyclic_pair(a, step, n, k):
    c = a + k * step
    left = [(i * step, i * step + c, 1) for i in range(n)]
    right = [(i * step, ((i - k) % n) * step + c, 1) for i in range(n)]
    return left, right


def verify_pair(left, right, guard, next_guard):
    # Both inputs entirely inside one cell imply that every other guard
    # retains either all rows or none. The probe spans every interval.
    for rows in (left, right):
        check(all(guard <= y - x < next_guard for x, y, _ in rows), "wrong guard")
    check(marginals(left, guard) == marginals(right, guard), "different marginals")
    f, g = (math.fsum(w * math.sqrt(y - x) for x, y, w in rows) for rows in (left, right))
    check(f > g > 0, "missing separation")
    return (f - g) / (f + g)


def integer_witness(a, b):
    c = worst_point(a, b)
    n, k = b - a, c - a
    # Check the attaining line independently at both knots and the discrete
    # minimum of secant(x)/sqrt(x), including singleton and two-point cells.
    scale = 1 + cell_error(a, b)
    for x in (a, c, b):
        fitted = scale * (math.sqrt(a) + (x - a) / (math.sqrt(a) + math.sqrt(b)))
        signed_error = cell_error(a, b) * (1 if x in (a, b) else -1)
        check(abs(fitted / math.sqrt(x) - 1 - signed_error) < 1e-15, "unbalanced fit")
    if k == 0 or k == n:
        check(cell_error(a, b) == 0, "invalid zero error cell")
        return {"a": a, "b": b, "c": c, "lower_bound": 0.0, "materialized_per_input": 0}
    # x_i=i, y_i=i+c. For large n verify the two contiguous runs of
    # permuted end indices symbolically. No arrays of length 10^9 are built.
    runs = [(0, k, n - k), (k, n, -k)]
    images = sorted((lo + d, hi + d) for lo, hi, d in runs)
    check(images == [(0, n - k), (n - k, n)], "non-bijective cyclic runs")
    check([c + d for _, _, d in runs] == [b, a], "incorrect witness lengths")
    f = n * math.sqrt(c)
    g = (n - k) * math.sqrt(a) + k * math.sqrt(b)
    lower = (f - g) / (f + g)
    check(abs(lower - cell_error(a, b)) < 1e-15, "wrong two-input lower bound")
    materialized = 0
    if n <= 65536:
        actual = verify_pair(*cyclic_pair(a, 1, n, k), a, b + 1)
        check(abs(actual - lower) < 1e-15, "explicit and symbolic pairs disagree")
        materialized = n
    return {"a": a, "b": b, "c": c, "n_per_input": n, "shift": k,
            "materialized_per_input": materialized, "lower_bound": lower}


def continuous_witness(limit, segments, n):
    positive = segments - 1
    log_width = math.log(limit) / positive
    # Represent endpoints in units of 1/(scale*n). Choose a,b strictly
    # inside the first geometric cell (1, Lmax**(1/(J-1))).
    scale = 10 ** 12
    a = scale + 1
    b = math.floor(math.exp(log_width) * scale) - 1
    check(scale < a < b and b ** positive < limit * scale ** positive, "cell crossing")
    k = round(n / (1 + math.sqrt(b / a)))
    left, right = cyclic_pair(n * a, b - a, n, k)
    lower = verify_pair(left, right, n * a, n * b + 1)
    bound = math.tanh(log_width / 8) ** 2
    check(-1e-15 <= bound - lower < 1e-6, "continuous witness failed")
    return {"Lmax": limit, "J": segments, "positive_segments": positive,
            "materialized_per_input": n, "shift": k, "a": a / scale, "b": b / scale,
            "finite_lower_bound": lower, "continuous_limit": bound, "gap": bound - lower}


def build_moments(rows, guard, strict=False):
    """At each eroded key keep starts, net mass and net first moment."""
    events = {}
    for x, end, w in rows:
        y = end - guard
        if y < x or (strict and y == x):
            continue
        events.setdefault(x, [0, 0])[0] += w
        events.setdefault(y, [0, 0])[1] += w
    keys = sorted(events)
    prefix = [(0, 0, 0)]
    for z in keys:
        start, net, moment = prefix[-1]
        x, y = events[z]
        prefix.append((start + x, net + x - y, moment + z * (x - y)))
    return guard, keys, prefix


def query_moments(index, left, right):
    guard, keys, prefix = index
    right -= guard
    if right < left:
        return 0, 0
    x0, d0, m0 = prefix[bisect_left(keys, left)]
    x1, d1, m1 = prefix[bisect_right(keys, right)]
    return (right * d1 - m1) - (left * d0 - m0), x1 - (x0 - d0)


def coefficients(lines):
    """Lines are (first integer, slope, value at first integer)."""
    previous, slope, value = 0, 0, 0
    terms = []
    for a, s, v in lines:
        terms.append((s - slope, v - (value + slope * (a - previous))))
        previous, slope, value = a, s, v
    return terms


def readout(indices, terms, left, right, *, exact):
    contributions = []
    for index, (ds, jump) in zip(indices, terms):
        hinge, count = query_moments(index, left, right)
        contributions.append(ds * hinge + jump * count)
    return sum(contributions) if exact else math.fsum(contributions)


def probe_check(cells):
    # Probe a nonnegative sqrt fit and a signed, discontinuous integer score
    # over equal endpoints, exact thresholds, partial overlaps and empty hits.
    starts = [a for a, _ in cells]
    limit = cells[-1][1]
    lengths = sorted({x for a, b in cells for x in
                      (a - 1, a, a + 1, worst_point(a, b), b - 1, b, b + 1) if 1 <= x <= limit})
    offset = 10 ** 18
    rows = [(offset + x, offset + x + d, 1 + (d + x) % 11)
            for d in lengths for x in (-d, -1, 0, 2)]
    signed = [(x, y, (-w if i % 3 == 0 else w)) for i, (x, y, w) in enumerate(rows)]
    indices = [build_moments(rows, a) for a in starts]
    signed_indices = [build_moments(signed, a) for a in starts]
    exact = [(a, i % 7 - 3, (-1) ** i * (i + 1)) for i, a in enumerate(starts)]
    approx = []
    for a, b in cells:
        scale = 1 + cell_error(a, b)
        approx.append((a, scale / (math.sqrt(a) + math.sqrt(b)), scale * math.sqrt(a)))
    exact_terms, fit_terms = coefficients(exact), coefficients(approx)
    probes = [(offset + x, offset + x + d) for d in lengths for x in (-d, 0, 1)]
    probes += [(offset - limit - 1, offset - limit), (offset + limit + 2, offset + limit + 3)]
    error_bound = max(cell_error(a, b) for a, b in cells)
    worst_rel = max_readout_gap = 0.0
    zero = 0
    for left, right in probes:
        # Marginal readout never sees the original interval pairing.
        exact_readout = readout(signed_indices, exact_terms, left, right, exact=True)
        fit_readout = readout(indices, fit_terms, left, right, exact=False)
        expected = 0
        direct, truth = [], []
        for (x, y, w), (_, _, sw) in zip(rows, signed):
            length = min(y, right) - max(x, left)
            if length <= 0:
                continue
            i = bisect_right(starts, length) - 1
            a, s, v = exact[i]
            expected += sw * (v + s * (length - a))
            a, s, v = approx[i]
            direct.append(w * (v + s * (length - a)))
            truth.append(w * math.sqrt(length))
        check(expected == exact_readout, "signed jump/hinge readout disagrees with enumeration")
        target = math.fsum(truth)
        if not target:
            check(fit_readout == 0, "empty probe")
            zero += 1
            continue
        max_readout_gap = max(max_readout_gap, abs(fit_readout - math.fsum(direct)) / target)
        worst_rel = max(worst_rel, abs(fit_readout - target) / target)
    check(max_readout_gap < 1e-10 and worst_rel <= error_bound + 1e-10, "fit error exceeded")
    return {"rows_per_weight_scheme": len(rows), "probes_per_scheme": len(probes),
            "pairs_per_scheme": len(rows) * len(probes), "empty_probes": zero,
            "signed_affine_mismatches": 0, "max_fit_vs_direct_over_truth": max_readout_gap,
            "max_fit_vs_sqrt_relative": worst_rel}


def negative_controls():
    left, right = cyclic_pair(1, 1, 8, 2)
    lower = verify_pair(left, right, 1, 10)
    check(lower > 0 and marginals(left, 4) != marginals(right, 4), "extra guard failed")
    damaged = right.copy()
    damaged[0] = (damaged[0][0], damaged[0][1] - 1, 1)
    try:
        verify_pair(left, damaged, 1, 10)
    except AssertionError as exc:
        check(str(exc) == "different marginals", "unrelated failure in negative control")
    else:
        raise AssertionError("undetected endpoint corruption")
    rows = [(0, 3, 1)]
    good = query_moments(build_moments(rows, 3), 0, 3)
    bad = query_moments(build_moments(rows, 3, strict=True), 0, 3)
    check(good == (0, 1) and bad == (0, 0), "strict duration bug not detected")
    terms = coefficients([(1, 1, 1), (3, 3, 14)])
    first = query_moments(build_moments(rows, 1), 0, 3)
    omitted = terms[0][0] * first[0] + terms[0][1] * first[1] + terms[1][0] * good[0]
    check(omitted == 3 and omitted + terms[1][1] * good[1] == 14, "lost jump undetected")
    return {"corrupt_endpoint_rejected": True, "extra_guard_distinguishes": True,
            "duration_equality_count": [good[1], bad[1]], "jump_omission": [14, omitted]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run a smaller deterministic suite")
    parser.add_argument("--out", type=Path, help="Write JSON to this file (default stdout)")
    args = parser.parse_args()
    report = {"experiment": "vldb27_ramp_interval_e019", "self_test": args.self_test,
              "negative_controls": negative_controls(),
              "exhaustive": enumerate_small(10 if args.self_test else 16),
              "integer": [], "continuous": []}
    cases = [(10**6, 8)] if args.self_test else [(L, J) for L in (10**6, 10**9) for J in (8, 16, 32)]
    for limit, budget in cases:
        cells, error, certificate = optimize(limit, budget)
        witnesses = [integer_witness(a, b) for a, b in cells]
        check(abs(max(w["lower_bound"] for w in witnesses) - error) < 1e-15, "witness gap")
        report["integer"].append({
            "Lmax": limit, "J": budget, "cells_used": len(cells), "minimax_error": error,
            "certificate": certificate, "cells": witnesses, "probes": probe_check(cells)})
        report["continuous"].append(continuous_witness(limit, budget, 1024 if args.self_test else 8192))
    witnesses = [w for row in report["integer"] for w in row["cells"]]
    probes = [row["probes"] for row in report["integer"]]
    report["totals"] = {
        "integer_cells": len(witnesses),
        "integer_cells_materialized": sum(w["materialized_per_input"] > 0 for w in witnesses),
        "integer_rows_materialized_per_input": sum(w["materialized_per_input"] for w in witnesses),
        "probes_per_scheme": sum(p["probes_per_scheme"] for p in probes),
        "pairs_per_scheme": sum(p["pairs_per_scheme"] for p in probes),
        "signed_affine_mismatches": sum(p["signed_affine_mismatches"] for p in probes),
        "max_fit_vs_direct_over_truth": max(p["max_fit_vs_direct_over_truth"] for p in probes),
        "max_continuous_witness_gap": max(r["gap"] for r in report["continuous"]),
    }
    report["status"] = "PASS"
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
        print(f"PASS: {args.out}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
