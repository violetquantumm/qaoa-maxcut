"""QAOA warm-start test -- can yesterday's knobs seed today's?

Dec 3 lesson: at 6 groups, p=2 needed 24 random COBYLA restarts
to reach average 13.75; with 8 restarts it got stuck at 11.48.
The classical optimizer, not the circuit, was the bottleneck.

Today's question: instead of 24 blind starts per layer count,
train p=1 once, then seed p=2 from p=1's best knobs, and p=3
from p=2's best. Two seeding recipes: copy-last (new layer
duplicates the last gamma/beta) and zero (new layer starts at
gamma=beta=0, exactly the previous circuit).
Only 4 starts per new layer: the warm seed + 3 small nudges.
Does it reach the same scores for a fraction of the optimizer
work? Work is counted in objective evaluations (each one is a
statevector simulation), not just wall time.

Same 6-group MaxCut problem as qaoa_6groups.py.
"""

import time

import numpy as np
from scipy.optimize import minimize

from qaoa_6groups import expected_score, optimal_probability, all_splits

BEST_SCORE = max(s for _, s in all_splits())


def train_from_starts(p, starts):
    """COBYLA from each start; return best knobs, score, eval count."""
    evals = 0

    def objective(x):
        nonlocal evals
        evals += 1
        return -expected_score(x, p)

    best = None
    for x0 in starts:
        res = minimize(objective, x0, method="COBYLA",
                       options={"maxiter": 300, "rhobeg": 0.5})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, -best.fun, evals


def cold_starts(p, restarts=24, seed=42):
    rng = np.random.default_rng(seed)
    return [rng.uniform(0, np.pi, size=2 * p) for _ in range(restarts)]


def warm_starts(prev_params, p_prev, recipe="copy-last",
                nudges=3, seed=7, sigma=0.2):
    """Extend p_prev knobs to p_prev+1 layers, plus nudged copies.

    copy-last: new layer duplicates the last gamma/beta.
    zero: new layer starts at gamma=beta=0, i.e. exactly the
    previous circuit, and the optimizer grows it from there.
    """
    gammas, betas = prev_params[:p_prev], prev_params[p_prev:]
    if recipe == "copy-last":
        seed_params = np.concatenate(
            [gammas, gammas[-1:], betas, betas[-1:]])
    elif recipe == "zero":
        seed_params = np.concatenate(
            [gammas, [0.0], betas, [0.0]])
    else:
        raise ValueError(recipe)
    rng = np.random.default_rng(seed)
    starts = [seed_params]
    for _ in range(nudges):
        starts.append(seed_params + rng.normal(0, sigma, size=len(seed_params)))
    return starts


def report(label, p, params, avg, evals, seconds):
    p_opt = optimal_probability(params, p, BEST_SCORE)
    print(f"{label} p={p}: average {avg:.2f} / {BEST_SCORE} "
          f"(ratio {avg / BEST_SCORE:.3f}), best-split chance {p_opt:.1%}, "
          f"{evals} optimizer evals, {seconds:.1f}s")
    return avg, evals


def main():
    print("QAOA warm-start test: 6 groups, best possible "
          f"{BEST_SCORE}, random average 10.00")
    print()

    # Baseline: cold 24-restart training at each layer (Dec 3 method).
    cold = {}
    for p in (2, 3):
        t0 = time.time()
        params, avg, evals = train_from_starts(p, cold_starts(p))
        cold[p] = report("cold (24 starts)", p, params, avg, evals,
                         time.time() - t0)

    print()

    # Warm chains: p=1 cold once, then seed each next layer.
    t0 = time.time()
    p1_params, avg, evals = train_from_starts(1, cold_starts(1))
    report("warm chain seed", 1, p1_params, avg, evals, time.time() - t0)
    for recipe in ("copy-last", "zero"):
        params = p1_params
        warm = {}
        total_evals = evals
        for p in (2, 3):
            t0 = time.time()
            params, avg, ev = train_from_starts(
                p, warm_starts(params, p - 1, recipe=recipe))
            total_evals += ev
            warm[p] = report(f"warm {recipe} (4 starts)", p, params,
                             avg, ev, time.time() - t0)
        for p in (2, 3):
            print(f"  {recipe} p={p}: {warm[p][0]:.2f} vs cold "
                  f"{cold[p][0]:.2f} (difference "
                  f"{warm[p][0] - cold[p][0]:+.2f}), evals "
                  f"{warm[p][1]} vs {cold[p][1]} "
                  f"({cold[p][1] / warm[p][1]:.1f}x fewer)")
        print(f"  {recipe} chain total evals (p=1+2+3): {total_evals}")
        print()


if __name__ == "__main__":
    main()
