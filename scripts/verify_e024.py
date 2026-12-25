#!/usr/bin/env python3
"""Audit e024 packed.log and compare the unmodified score plans with e023.

Only the C++ runner sees the per-probe signed 128-bit accumulators. This script
requires its four parity records and checks the logged summaries separately.
Usage: python verify_e024.py [--smoke] [--root RESULTS_DIR] [--out REPORT]
"""
import os
import argparse
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "results"
FULL = {"cb_global": (2576177, 200000), "books_20k": (31406400, 20000)}
SMOKE = {"cb_global": (2528317, 513), "books_20k": (31136400, 513)}
BASE = ("geometric_compiled", "chord_compiled", "integer_compiled")
PACKED = ("geometric_packed", "chord_packed")
ARMS = BASE + PACKED
PARITY = "PASS packed parity {} target={} qids={} rounds=26"
HEADER = "PASS self-test 1309 joint probes and two negative controls"
REPEATS = 25


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(token):
    value = float(token)
    check(math.isfinite(value), f"non-finite number {token}")
    return value


def unique(items):
    row = dict(items)
    check(len(items) == len(row), "duplicate JSON key")
    return row


def read_log(raw, sizes, packed):
    lines = raw.decode("utf-8-sig").splitlines()
    check(lines and lines[0] == HEADER, "missing C++ self-test")
    settings = [(ds, eps) for ds in sizes for eps in (0.01, 0.001)]
    arms = ARMS if packed else BASE + ("integer_joint", "geometric_timeline")
    expected = {(ds, eps, arm) for ds, eps in settings for arm in arms}
    markers = {PARITY.format(ds, eps, sizes[ds][1]) for ds, eps in settings} if packed else set()
    rows = {}
    for line in lines[1:]:
        if line in markers:
            markers.remove(line)
            continue
        check(line.startswith("{"), f"unexpected log entry {line[:100]}")
        row = json.loads(line, object_pairs_hook=unique, parse_float=number, parse_constant=number)
        key = row["dataset"], row["target"], row["arm"]
        check(key in expected and key not in rows, f"unexpected or duplicate arm {key}")
        rows[key] = row
    check(not markers, f"missing signed 128-bit parity evidence {markers}")
    check(rows.keys() == expected, f"missing settings {expected - rows.keys()}")
    return rows


def adjacent_pairs(knots):
    # Last knot closes the final segment and has no hinge. Each run of k
    # consecutive hinge positions yields floor(k/2) disjoint pairs.
    pairs, start = [], 0
    for end in range(1, len(knots)):
        if end == len(knots) - 1 or knots[end] != knots[end-1] + 1:
            pairs.extend((knots[i], knots[i+1]) for i in range(start, end-1, 2))
            start = end
    return pairs


def cell_error(a, b):
    # Closest integer to the minimum of secant(x)/sqrt(x) in ratio order.
    c = math.isqrt(a*b)
    c += int(a*b > c*(c+1))
    ratio = (c + Decimal(a*b).sqrt()) / (Decimal(a*c).sqrt() + Decimal(b*c).sqrt())
    return (1 - ratio) / (1 + ratio)


def rounded_bound(worst, original_groups, h, target):
    # Packing uses already rounded coefficients. Count the original terms,
    # including both members of every pair, in the quantization budget.
    extra = Decimal(original_groups * (h+1)) / (Decimal(h).sqrt() * 2**57)
    total = worst + extra
    slack = Decimal(str(target)) - total
    check(slack >= 0, f"rounded bound {total} exceeds {target}")
    return dict(original_groups=original_groups, rounding_bound=float(extra),
                certified_bound=float(total), slack=float(slack))


def plan(row, h, target, integer):
    knots = row["boundaries"]
    check(isinstance(knots, list) and knots and all(type(x) is int and x >= 0 for x in knots)
          and knots[-1] == h and all(a < b for a, b in zip(knots, knots[1:])), "invalid knots")
    if integer:
        cells = zip([1] + [x+1 for x in knots[:-1]], knots)
        original, pairs = len(knots), []
    else:
        check(knots[:2] == [0, 1], "missing initial hinge")
        cells = zip(knots[1:], knots[2:])
        original, pairs = len(knots)-1, adjacent_pairs(knots)
    worst = max(cell_error(a, b) for a, b in cells)
    check(math.isclose(float(worst), row["bound"], rel_tol=1e-13), "unrounded bound mismatch")
    return pairs, rounded_bound(worst, original, h, target)


def timings(times, logged):
    check(isinstance(times, list) and len(times) == REPEATS and
          all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times), "invalid 25 timings")
    value = median(times)
    check(logged == value, f"bad median {logged} vs {value}")
    return value


def compare(candidate, baseline):
    # Same timed rotation, no sorting of individual measurements before pairing.
    pairs = list(zip(candidate["times_ms"], baseline["times_ms"]))
    wins = sum(x < y for x, y in pairs)
    ties = sum(x == y for x, y in pairs)
    return dict(candidate=candidate["arm"], baseline=baseline["arm"],
                speedup=baseline["median_ms"] / candidate["median_ms"],
                faster_rounds=wins, tied_rounds=ties, slower_rounds=len(pairs)-wins-ties,
                build_speedup=baseline["build_ms"] / candidate["build_ms"],
                payload_reduction_fraction=1-candidate["payload_bytes"]/baseline["payload_bytes"],
                groups_saved=baseline["groups"]-candidate["groups"])


def verify_case(ds, target, h, nq, rows, previous):
    case = {arm: rows[ds, target, arm] for arm in ARMS}
    metrics = {}
    for arm, row in case.items():
        key = ds, target, arm
        packed = arm in PACKED
        base = arm.replace("_packed", "_compiled")
        other = case[base] if packed else previous[key]
        fields = ("boundaries", "bound", "max_error", "mean_error", "nq", "active", "H")
        for k in fields if packed else fields + ("payload_bytes", "groups"):
            check(row[k] == other[k], f"{key}: {k} differs from {'unpacked' if packed else 'e023'}")
        check((row["H"], row["nq"], row["active"]) == (h, nq, nq), f"{key}: input or coverage")
        pairs, cert = plan(row, h, target, arm == "integer_compiled")
        groups = cert["original_groups"] - (len(pairs) if packed else 0)
        check(type(row["groups"]) is int and row["groups"] == groups, f"{key}: expected {groups} groups")
        check(type(row["payload_bytes"]) is int and row["payload_bytes"] > 0 and
              type(row["build_ms"]) in (int, float) and row["build_ms"] > 0, f"{key}: payload/build")
        # Only the observed errors are printed to 14 significant digits.
        limit = min(target, cert["certified_bound"] + 1e-15)
        check(0 <= row["mean_error"] <= row["max_error"] <= limit, f"{key}: observed error")
        ms = timings(row["times_ms"], row["median_ms"])
        metrics[arm] = dict(median_ms=ms, **cert, **{k: row[k] for k in
                            ("groups", "bound", "mean_error", "max_error", "payload_bytes", "build_ms")})
        if packed:
            metrics[arm]["merged_hinges"] = pairs
    # Keep both directions explicit for small differences and ties.
    versus_chord = {arm: compare(case[arm], case["chord_packed"]) for arm in ARMS if arm != "chord_packed"}
    versus_integer = {arm: compare(case["integer_compiled"], case[arm]) for arm in ARMS if arm != "integer_compiled"}
    packing = {arm: compare(case[arm], case[arm.replace("_packed", "_compiled")]) for arm in PACKED}
    return dict(dataset=ds, target=target, H=h, nq=nq, parity_record=PARITY.format(ds, target, nq),
                arms=metrics, packing_vs_original=packing, candidate_vs_chord_packed=versus_chord,
                integer_compiled_vs_baseline=versus_integer, fastest_by_median=min(ARMS, key=lambda a: metrics[a]["median_ms"]))


def inputs(root, smoke):
    suffix = "smoke/" if smoke else ""
    return root / f"e023/{suffix}matched.log", root / f"e024/{suffix}packed.log"


def verify(root, smoke):
    sizes = SMOKE if smoke else FULL
    paths = inputs(root, smoke)
    prior, current = (path.read_bytes() for path in paths)
    previous = read_log(prior, sizes, False)
    rows = read_log(current, sizes, True)
    cases = [verify_case(ds, eps, h, nq, rows, previous) for ds, (h, nq) in sizes.items() for eps in (0.01, 0.001)]
    return dict(status="PASS", smoke=smoke,
                inputs_sha256={p.relative_to(root).as_posix(): hashlib.sha256(data).hexdigest()
                               for p, data in zip(paths, (prior, current))},
                warmups=1, timed_rounds=REPEATS, timed_observations=len(rows)*REPEATS,
                parity_scope="C++ reports equality of geometric and chord signed 128-bit accumulators "
                             "before vs after packing, including warmup. Individual values are not logged.",
                parity_records=len(cases), accumulator_pairs_checked=sum(c["nq"] for c in cases)*26*2,
                coefficient_scale=2**56, rounding_bound="original_groups*(H+1)/(sqrt(H)*2^57)",
                min_slack=min(m["slack"] for c in cases for m in c["arms"].values()),
                speedup_definition="baseline median / candidate median, paired wins compare the same rotation",
                cases=cases)


def self_test():
    check(adjacent_pairs([0, 1]) == [] and adjacent_pairs([0, 1, 2]) == [(0, 1)], "last knot")
    check(adjacent_pairs([0, 1, 2, 4, 5, 6, 7, 9]) == [(0, 1), (4, 5), (6, 7)], "odd and even runs")
    for t in (0, 1, 7):
        for a, b in ((2**56, -2**56), (-17, 3), (0, 9)):
            for x in (0, t, t+1, t+2, 1000):
                before = a*max(0, x-t) + b*max(0, x-t-1)
                after = (a+b)*max(0, x-t-1) + a*(x >= t+1)
                check(before == after, "integer hinge identity")
    test = dict(arm="a", times_ms=[2, 1, 3] + [2]*22, median_ms=2, build_ms=1, payload_bytes=64, groups=2)
    result = compare(test, dict(test, arm="b", times_ms=[2]*25))
    check((result["faster_rounds"], result["slower_rounds"], result["tied_rounds"]) == (1, 1, 23), "ties")
    # A smaller packed group count would incorrectly pass this certificate.
    worst = Decimal("0.01") - Decimal("2.6e-12")
    rounded_bound(worst, 65, 31406400, 0.01)
    controls = [lambda: rounded_bound(worst, 69, 31406400, 0.01),
                lambda: timings([1]*24, 1), lambda: timings([1]*25, 2),
                lambda: timings([1]*24+[0], 1), lambda: timings([1]*24+[math.nan], 1),
                lambda: plan({"boundaries": [0, 1, 1, 8]}, 8, 0.01, False),
                lambda: read_log(HEADER.encode(), FULL, True),
                lambda: unique([("arm", "x"), ("arm", "y")])]
    for i, control in enumerate(controls):
        try:
            control()
        except ValueError:
            continue
        raise RuntimeError(f"negative control {i} accepted")
    print(f"PASS self-test, {len(controls)} negative controls rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            if args.self_test:
                self_test()
                return
            report = verify(args.root, args.smoke)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            check(args.out.resolve() not in {p.resolve() for p in inputs(args.root, args.smoke)}, "unsafe output")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload + "\n", encoding="utf-8")
            print(f"PASS {args.out}")
        else:
            print(payload)
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"FAIL {exc}\n")


if __name__ == "__main__":
    main()
