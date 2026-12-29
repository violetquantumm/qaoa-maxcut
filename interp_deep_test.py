"""QAOA INTERP deep test -- p=4 and p=5 (Dec 6, 2026).

Dec 5 result: INTERP lost to 24 cold starts by 2.49 points at p=2
but only 1.28 at p=3, using ~23x fewer evals. Hypothesis: INTERP
needs depth before the knob curve has real shape to stretch.

Today: extend both chains to p=4 and p=5 on the same 6-group
MaxCut problem (best 16, random 10).
  cold 24 starts at each p (baseline / ceiling check)
  INTERP 1 start, chained p=1 -> 2 -> 3 -> 4 -> 5
Question: does the INTERP-vs-cold gap keep closing, stall, or widen?
"""

import time

from interp_test import train_from_starts, cold_starts, interp_params, report


def main():
    print("QAOA INTERP deep test: p=4, p=5; best possible 16, random 10.00")
    print()

    cold = {}
    for p in (4, 5):
        t0 = time.time()
        params, avg, evals = train_from_starts(p, cold_starts(p))
        cold[p] = report("cold (24 starts)", p, params, avg, evals,
                         time.time() - t0)
    print()

    # INTERP chain from p=1, same seeds as Dec 5 for comparability.
    t0 = time.time()
    params, avg, evals = train_from_starts(1, cold_starts(1))
    report("INTERP chain seed", 1, params, avg, evals, time.time() - t0)
    total = evals
    results = {}
    for p in (2, 3, 4, 5):
        t0 = time.time()
        seed_params = interp_params(params, p - 1)
        params, avg, ev = train_from_starts(p, [seed_params])
        total += ev
        results[p] = report("interp-1 (1 start)", p, params, avg, ev,
                            time.time() - t0)
    print()
    for p in (4, 5):
        print(f"  interp-1 p={p}: {results[p][0]:.2f} vs cold "
              f"{cold[p][0]:.2f} (difference "
              f"{results[p][0] - cold[p][0]:+.2f}), evals "
              f"{results[p][1]} vs {cold[p][1]} "
              f"({cold[p][1] / results[p][1]:.1f}x fewer)")
    print(f"  interp-1 chain total evals (p=1..5): {total}")


if __name__ == "__main__":
    main()
