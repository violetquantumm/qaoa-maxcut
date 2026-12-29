"""QAOA INTERP test -- does the literature's smart seeding beat cold starts?

Dec 4 lesson: naive warm starting (copy-last / zero layer) failed:
~6x cheaper but ~2.3 points worse at 6 groups. Good p=2 knobs are
not near an extension of the p=1 optimum, and COBYLA searches
locally, so the seed became a trap.

Today's question: INTERP initialization (Zhou et al. 2020,
"Quantum Approximate Optimization Algorithm: Performance,
Mechanism, and Implementation on Near-Term Devices").

The idea in plain words: the best knobs at one layer count form
a smooth curve -- gamma grows steadily from layer to layer, beta
shrinks steadily. INTERP stretches that curve to one more layer
by linear interpolation, instead of copying the last layer or
adding a zero layer. The first and last layer keep their values;
the middle layers are blends of their neighbours.

Formula, p -> p+1 layers, i = 1..p+1:
  gamma_i(new) = ((i-1)/p) * gamma_{i-1}(old) + ((p-i+1)/p) * gamma_i(old)
  with gamma_0 = gamma_1 and gamma_{p+1} = gamma_p (same for beta).

Also tested: a hybrid -- the INTERP seed plus a few fully random
cold starts, so the run keeps some exploration instead of betting
everything on one seed. Methods at p=2 and p=3 (same 6-group
MaxCut problem as qaoa_6groups.py, best score 16, random 10):

  cold 24 starts        -- Dec 3/4 baseline (13.75 / 14.05)
  INTERP 1 start        -- the pure literature recipe
  INTERP + 3 nudges     -- seed plus small random wiggles (sigma 0.2)
  hybrid: INTERP + 3 cold random starts -- seed plus exploration

Work is counted in objective evaluations (each one is a
statevector simulation), not just wall time.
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


def interp_params(prev_params, p_prev):
    """Stretch p_prev-layer knobs to p_prev+1 layers by linear
    interpolation of the gamma and beta curves (Zhou et al. 2020).
    Endpoints keep their values; middle layers are blends."""
    gammas = np.concatenate([[prev_params[0]], prev_params[:p_prev],
                            [prev_params[p_prev - 1]]])
    betas = np.concatenate([[prev_params[p_prev]], prev_params[p_prev:],
                           [prev_params[-1]]])
    p_new = p_prev + 1
    new_gammas = np.array([
        ((i - 1) / p_prev) * gammas[i - 1]
        + ((p_prev - i + 1) / p_prev) * gammas[i]
        for i in range(1, p_new + 1)])
    new_betas = np.array([
        ((i - 1) / p_prev) * betas[i - 1]
        + ((p_prev - i + 1) / p_prev) * betas[i]
        for i in range(1, p_new + 1)])
    return np.concatenate([new_gammas, new_betas])


def nudged_starts(seed_params, nudges=3, seed=7, sigma=0.2):
    rng = np.random.default_rng(seed)
    starts = [seed_params]
    for _ in range(nudges):
        starts.append(seed_params + rng.normal(0, sigma,
                                               size=len(seed_params)))
    return starts


def report(label, p, params, avg, evals, seconds):
    p_opt = optimal_probability(params, p, BEST_SCORE)
    print(f"{label} p={p}: average {avg:.2f} / {BEST_SCORE} "
          f"(ratio {avg / BEST_SCORE:.3f}), best-split chance {p_opt:.1%}, "
          f"{evals} optimizer evals, {seconds:.1f}s")
    return avg, evals


def main():
    print("QAOA INTERP test: 6 groups, best possible "
          f"{BEST_SCORE}, random average 10.00")
    print()

    # Baseline: cold 24-restart training at each layer (Dec 3/4 method).
    cold = {}
    for p in (2, 3):
        t0 = time.time()
        params, avg, evals = train_from_starts(p, cold_starts(p))
        cold[p] = report("cold (24 starts)", p, params, avg, evals,
                         time.time() - t0)
    print()

    # INTERP chain: p=1 cold once, then stretch to p=2 and p=3.
    t0 = time.time()
    p1_params, avg, evals = train_from_starts(1, cold_starts(1))
    report("INTERP chain seed", 1, p1_params, avg, evals, time.time() - t0)

    methods = {}
    for method in ("interp-1", "interp-nudged", "hybrid"):
        params = p1_params
        results = {}
        total_evals = evals
        for p in (2, 3):
            t0 = time.time()
            seed_params = interp_params(params, p - 1)
            if method == "interp-1":
                starts = [seed_params]
            elif method == "interp-nudged":
                starts = nudged_starts(seed_params)
            else:  # hybrid: INTERP seed plus 3 fully random cold starts
                starts = [seed_params] + cold_starts(p, restarts=3,
                                                     seed=99)
            params, avg, ev = train_from_starts(p, starts)
            total_evals += ev
            results[p] = report(f"{method} ({len(starts)} starts)", p,
                                params, avg, ev, time.time() - t0)
        methods[method] = (results, total_evals)
        for p in (2, 3):
            print(f"  {method} p={p}: {results[p][0]:.2f} vs cold "
                  f"{cold[p][0]:.2f} (difference "
                  f"{results[p][0] - cold[p][0]:+.2f}), evals "
                  f"{results[p][1]} vs {cold[p][1]} "
                  f"({cold[p][1] / results[p][1]:.1f}x fewer)")
        print(f"  {method} chain total evals (p=1+2+3): {total_evals}")
        print()


if __name__ == "__main__":
    main()
