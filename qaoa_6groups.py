"""QAOA MaxCut, round 2 -- 6 muscle groups, 64 splits.

Dec 2 built the 4-group version (chest, shoulders, back, legs):
random 5.50, QAOA p=1 7.70, p=2 9.21, best 10.
Today's question: add arms + core (6 groups, 2^6 = 64 splits)
and check whether p=2 still finds the best split most of the
time, or whether the bigger search space needs more layers.

Same hand-written QAOA as qaoa_maxcut.py:
  gamma -- how hard the circuit pushes toward good splits
  beta  -- how much it mixes / explores between splits
repeated p times, knobs tuned by COBYLA (classical optimizer).
Training uses exact statevector probabilities (no shot noise);
the final counts are a real 4096-shot Aer sample.

Score of a split = sum of weights of pairs on DIFFERENT days.
Weight = how much that pair should be kept apart.
"""

import itertools
from collections import Counter

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

# --- The problem -------------------------------------------------------
GROUPS = ["chest", "shoulders", "back", "legs", "arms", "core"]
# (group_a, group_b, weight) -- weight = how much they should be apart
EDGES = [
    (0, 1, 3),  # chest-shoulders: both push, keep apart most
    (0, 4, 2),  # chest-arms: triceps already work on chest day
    (1, 2, 2),  # shoulders-back
    (1, 4, 2),  # shoulders-arms: both push/pull helpers
    (2, 3, 3),  # back-legs: both heavy posterior chain
    (2, 4, 2),  # back-arms: biceps already work on back day
    (3, 0, 2),  # legs-chest: two biggest days, spread them out
    (0, 2, 1),  # chest-back: mild preference apart
    (3, 5, 1),  # legs-core: core braces heavy leg lifts
    (2, 5, 1),  # back-core: same bracing overlap
    (4, 5, 1),  # arms-core: mild preference apart
]
N = len(GROUPS)
TOTAL_WEIGHT = sum(w for _, _, w in EDGES)


def cut_score(bits):
    """bits: list of 0/1, one per group. 0 = Day A, 1 = Day B."""
    return sum(w for a, b, w in EDGES if bits[a] != bits[b])


def all_splits():
    return [(bits, cut_score(bits))
            for bits in itertools.product([0, 1], repeat=N)]


def describe(bits):
    day_a = [GROUPS[i] for i in range(N) if bits[i] == 0]
    day_b = [GROUPS[i] for i in range(N) if bits[i] == 1]
    return f"Day A: {', '.join(day_a) or '-'} | Day B: {', '.join(day_b) or '-'}"


# --- The QAOA circuit (same shape as the 4-group version) --------------
def qaoa_circuit(params, p):
    """params = [gamma_1..gamma_p, beta_1..beta_p]. No measurement."""
    gammas, betas = params[:p], params[p:]
    qc = QuantumCircuit(N)
    qc.h(range(N))  # start: every split equally likely
    for layer in range(p):
        for a, b, w in EDGES:
            qc.rzz(-gammas[layer] * w, a, b)
        for q in range(N):
            qc.rx(2 * betas[layer], q)
    return qc


# Precompute every split's score, indexed by bitstring integer.
# Qiskit bit order: qubit 0 is the RIGHTMOST bit.
SCORES = np.zeros(2**N)
for x in range(2**N):
    bits = [(x >> q) & 1 for q in range(N)]
    SCORES[x] = cut_score(bits)


def expected_score(params, p):
    probs = Statevector(qaoa_circuit(params, p)).probabilities()
    return float(probs @ SCORES)


def optimal_probability(params, p, best_score):
    """Exact chance that one measurement gives a best split."""
    probs = Statevector(qaoa_circuit(params, p)).probabilities()
    return float(probs[SCORES == best_score].sum())


def train(p, seed=42, restarts=24):
    """COBYLA from several seeded starts; keep the best knobs.

    24 restarts, not the 8 that were enough for 4 groups: with 8,
    p=2 got stuck at average 11.48; with 24 it reaches 13.75.
    At 6 groups the knob-tuning got harder, not just the circuit.
    """
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = rng.uniform(0, np.pi, size=2 * p)
        res = minimize(
            lambda x: -expected_score(x, p),
            x0,
            method="COBYLA",
            options={"maxiter": 300, "rhobeg": 0.5},
        )
        if best is None or res.fun < best.fun:
            best = res
    return best.x, -best.fun


def sample_counts(params, p, shots=4096, seed=42):
    qc = qaoa_circuit(params, p)
    qc.measure_all()
    sim = AerSimulator(seed_simulator=seed)
    result = sim.run(transpile(qc, sim), shots=shots).result()
    return result.get_counts()


def main():
    splits = all_splits()
    best_score = max(s for _, s in splits)
    optima = [bits for bits, s in splits if s == best_score]
    random_avg = TOTAL_WEIGHT / 2
    dist = Counter(s for _, s in splits)

    print("QAOA MaxCut round 2: split 6 muscle groups into two days")
    print(f"Groups: {', '.join(GROUPS)}  ({2**N} splits)")
    print(f"Total edge weight: {TOTAL_WEIGHT}")
    print(f"Random split average score: {random_avg:.1f}")
    print(f"Best possible (brute force, all {2**N} splits): {best_score}")
    for bits in optima:
        print(f"  {describe(bits)}")
    print(f"Score distribution: {dict(sorted(dist.items()))}")
    print()

    # Sanity check: knobs at zero must give the random average.
    zero = expected_score(np.zeros(2), 1)
    print(f"Sanity check, gamma=beta=0: expected score {zero:.2f} "
          f"(random average is {random_avg:.1f})")
    print()

    for p in (1, 2, 3):
        params, avg = train(p)
        ratio = avg / best_score
        p_opt = optimal_probability(params, p, best_score)
        print(f"QAOA p={p}: average score {avg:.2f} / {best_score} "
              f"(approximation ratio {ratio:.3f})")
        print(f"  knobs gamma={np.round(params[:p], 3)} "
              f"beta={np.round(params[p:], 3)}")
        print(f"  exact chance one measurement is a best split: {p_opt:.1%}")

        counts = sample_counts(params, p)
        best_shots = 0
        for bitstring, count in counts.items():
            bits = [int(bitstring[N - 1 - q]) for q in range(N)]
            if cut_score(bits) == best_score:
                best_shots += count
        print(f"  sampled best splits: {best_shots}/4096 "
              f"({best_shots / 4096:.1%})")
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
        for bitstring, count in top:
            bits = [int(bitstring[N - 1 - q]) for q in range(N)]
            print(f"  measured {bitstring}: {count}/4096 "
                  f"({count / 4096:.1%}), score {cut_score(bits)} "
                  f"-- {describe(bits)}")
        print()


if __name__ == "__main__":
    main()
