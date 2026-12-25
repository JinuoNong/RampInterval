#!/usr/bin/env python3
"""Small exact checks for the arbitrary positive-score corollary of e019."""
import os
import argparse
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path


@lru_cache(None)
def triple(v):
    if not v or min(v) <= 0:
        raise ValueError("positive values on a nonempty band required")
    bound = Q(0)
    for i, j, k in combinations(range(len(v)), 3):
        chord = (k-j)*v[i] + (j-i)*v[k]
        center = (k-i)*v[j]
        bound = max(bound, Q(abs(chord-center), chord+center))
    return bound


@lru_cache(None)
def independent(v):
    # Eliminate the intercept, then the slope. Each pair gives a slope
    # interval m0 +/- e*r. Their common intersection is nonempty exactly
    # when each lower end is at most every upper end.
    slopes = [(Q(v[j]-v[i], j-i), Q(v[j]+v[i], j-i))
              for i, j in combinations(range(len(v)), 2)]
    return max((abs(u-vv)/(ru+rv)
                for (u, ru), (vv, rv) in combinations(slopes, 2)), default=Q(0))


def check(v):
    n = len(v)
    bounds = {}
    for i in range(n):
        for j in range(i+1, n+1):
            a, b = triple(v[i:j]), independent(v[i:j])
            if a != b:
                raise ArithmeticError((v, i, j, a, b))
            bounds[i, j] = a
    errors = set(bounds.values())
    for e in errors:
        dp = [0]
        for j in range(1, n+1):
            dp.append(1+min(dp[i] for i in range(j) if bounds[i, j] <= e))
        i, greedy = 0, 0
        while i < n:
            j = i+1
            while j < n and bounds[i, j+1] <= e:
                j += 1
            greedy += 1
            i = j
        if greedy != dp[-1]:
            raise ArithmeticError((v, e, greedy, dp))
    return len(bounds), len(errors)


def self_test():
    for v in [(), (1, 0), (-1, 2, 3)]:
        try:
            triple(v)
        except ValueError:
            continue
        raise RuntimeError("bad input accepted")
    if triple((1, 4, 1)) != Q(3, 5) or independent((1, 2, 3)) != 0:
        raise ArithmeticError("incorrect analytic examples")
    check((1, 2, 3, 1, 4))
    print("PASS: three invalid inputs rejected, two analytic examples checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        functions = bands = budgets = 0
        values = (1, 2, 4, 8)
        for h in range(1, 7):
            for vector in product(values, repeat=h):
                b, k = check(vector)
                functions += 1
                bands += b
                budgets += k
        report = dict(status="PASS", H=[1, 6], values=values, functions=functions,
                      band_comparisons=bands, greedy_vs_dp=budgets,
                      thresholds="all distinct band optima for each function")
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(report)
