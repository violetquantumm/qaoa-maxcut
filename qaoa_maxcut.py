"""QAOA MaxCut, built from scratch -- the bridge to the gym-split optimizer.

The problem in plain words
---------------------------
Split 4 muscle groups into two workout days (Day A / Day B).
Some pairs should NOT share a day because they overlap a lot
(chest + shoulders are both push). Each pair has a weight:
bigger weight = stronger "keep these apart".

Score of a split = sum of weights of pairs that land on
DIFFERENT days. Higher is better. That is exactly MaxCut:
cut = edges crossing between the two groups.

Classical way: try all 2^4 = 16 splits, keep the best.
Quantum way (QAOA): a circuit with two kinds of knobs,
  gamma -- how hard the circuit pushes toward good splits
  beta  -- how much it mixes / explores between splits
repeated p times. A classical optimizer (COBYLA) turns the
knobs to raise the average score. Then we measure: good
splits should show up most often.

No qiskit_algorithms here on purpose: the circuit, the score,
and the training loop are all written out so every piece is
visible. Exact statevector probabilities are used while
training (no shot noise), then a final 4096-shot sample shows
what measuring actually looks like.
"""

import itertools

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

# --- The problem -------------------------------------------------------
GROUPS = ["chest", "shoulders", "back", "legs"]
# (group_a, group_b, weight) -- weight = how much they should be apart
EDGES = [
    (0, 1, 3),  # chest-shoulders: both push, keep apart most
    (1, 2, 2),  # shoulders-back
    (2, 3, 3),  # back-legs: both heavy pull/posterior
    (3, 0, 2),  # legs-chest
    (0, 2, 1),  # chest-back: mild preference apart
]
N = len(GROUPS)
TOTAL_WEIGHT = sum(w for _, _, w in EDGES)


def cut_score(bits):
    """bits: list of 0/1, one per group. 0 = Day A, 1 = Day B."""
    return sum(w for a, b, w in EDGES if bits[a] != bits[b])


def brute_force_best():
    best_bits, best_score = None, -1
    for bits in itertools.product([0, 1], repeat=N):
        s = cut_score(bits)
        if s > best_score:
            best_bits, best_score = bits, s
    return best_bits, best_score


def describe(bits):
    day_a = [GROUPS[i] for i in range(N) if bits[i] == 0]
    day_b = [GROUPS[i] for i in range(N) if bits[i] == 1]
    return f"Day A: {', '.join(day_a) or '-'} | Day B: {', '.join(day_b) or '-'}"


# --- The QAOA circuit --------------------------------------------------
def qaoa_circuit(params, p):
    """params = [gamma_1..gamma_p, beta_1..beta_p]. No measurement."""
    gammas, betas = params[:p], params[p:]
    qc = QuantumCircuit(N)
    qc.h(range(N))  # start: every split equally likely
    for layer in range(p):
        # Cost part: RZZ(-gamma * w) on each edge rewards splits
        # where that pair lands on different days.
        for a, b, w in EDGES:
            qc.rzz(-gammas[layer] * w, a, b)
        # Mixer part: RX(2*beta) lets groups flip days / explore.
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


def train(p, seed=42, restarts=8):
    """COBYLA from several seeded starts; keep the best knobs."""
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
    best_bits, best_score = brute_force_best()
    random_avg = TOTAL_WEIGHT / 2  # a random split cuts half the weight on average

    print("QAOA MaxCut: split 4 muscle groups into two days")
    print(f"Total edge weight: {TOTAL_WEIGHT}")
    print(f"Random split average score: {random_avg:.1f}")
    print(f"Best possible (brute force, all 16 splits): {best_score}")
    print(f"  {describe(best_bits)}")
    print()

    for p in (1, 2):
        params, avg = train(p)
        ratio = avg / best_score
        print(f"QAOA p={p}: average score {avg:.2f} / {best_score} "
              f"(approximation ratio {ratio:.3f})")
        print(f"  knobs gamma={np.round(params[:p], 3)} beta={np.round(params[p:], 3)}")

        counts = sample_counts(params, p)
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
        for bitstring, count in top:
            bits = [int(bitstring[N - 1 - q]) for q in range(N)]
            print(f"  measured {bitstring}: {count}/4096 "
                  f"({count / 4096:.1%}), score {cut_score(bits)} -- {describe(bits)}")
        print()


if __name__ == "__main__":
    main()
