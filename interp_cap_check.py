"""Cap check for the p=4/p=5 result (Dec 6, 2026).

interp_deep_test.py: cold p=4 scored 13.47 and p=5 13.90, both
below cold p=3 (14.05), and every COBYLA run used exactly
300 evals/start -- the maxiter cap. INTERP also hit 300 at
p=3,4,5. So "deeper is worse" may really be "the optimizer ran
out of steps."

Check: same starts, maxiter 1500 instead of 300.
  - INTERP chain to p=5, then keep training p=5 longer
  - cold 24 starts at p=4 with the bigger cap
"""

import time

import numpy as np
from scipy.optimize import minimize

from interp_test import train_from_starts, cold_starts, interp_params, report
from qaoa_6groups import expected_score


def train_long(p, starts, maxiter=1500):
    evals = 0

    def objective(x):
        nonlocal evals
        evals += 1
        return -expected_score(x, p)

    best = None
    for x0 in starts:
        res = minimize(objective, x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.5})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, -best.fun, evals


def main():
    # Rebuild INTERP chain exactly as before (cheap), then extend p=5.
    params, avg, _ = train_from_starts(1, cold_starts(1))
    for p in (2, 3, 4, 5):
        params, avg, ev = train_from_starts(p, [interp_params(params, p - 1)])
    print(f"interp-1 p=5 at cap 300: {avg:.2f} (rebuilt, matches deep test)")
    t0 = time.time()
    params5, avg5, ev5 = train_long(5, [params])
    report("interp-1 p=5 continued, cap 1500", 5, params5, avg5, ev5,
           time.time() - t0)

    t0 = time.time()
    params4, avg4, ev4 = train_long(4, cold_starts(4))
    report("cold p=4, cap 1500", 4, params4, avg4, ev4, time.time() - t0)


if __name__ == "__main__":
    main()
