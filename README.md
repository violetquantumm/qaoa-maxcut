# QAOA MaxCut — splitting muscle groups into two days

The bridge project between the classical gym-split optimizer
(Nov 18) and Violet's signature quantum gym-split optimizer.
Same kind of problem, smallest quantum version.

**The idea in one sentence:** split chest, shoulders, back, and
legs into Day A / Day B so overlapping pairs (chest+shoulders,
back+legs) land on different days — QAOA learns knobs that make
the good splits show up most often when you measure.

## How to run it

```bash
python qaoa_maxcut.py
```

About 7 seconds. Qiskit 2.6.2 + Aer + SciPy, all in the shared
venv. No `qiskit_algorithms` — the circuit, score, and training
loop are written out by hand so every piece is visible.

## Results (Dec 2, 2026, verified, reproducible — same numbers on re-run)

| Method | Average score / 10 |
|---|---|
| Random split | 5.50 |
| QAOA p=1 (1 layer, 2 knobs) | 7.70 |
| QAOA p=2 (2 layers, 4 knobs) | 9.21 |
| Best possible (brute force, all 16 splits) | 10 |

Best split: **Day A chest+back, Day B shoulders+legs** (and its
mirror). At p=2, measuring gives one of those two best splits
about 80% of the time (3269/4096 shots); at p=1, about 55%.

Chart: `qaoa_scores.png`.

## The two knobs

- **gamma** — how hard the circuit pushes toward good splits
  (an `RZZ` gate on each pair, angle scaled by the pair's weight).
- **beta** — how much it mixes/explores (`RX` on every qubit).

A classical optimizer (COBYLA, 8 seeded restarts) turns the
knobs. Training uses exact statevector probabilities, so there
is no shot noise while learning; the final counts are a real
4096-shot Aer sample.

## Honest limits

- 16 splits is trivial for brute force — this is **not** quantum
  advantage, and QAOA's average (9.21) still does not reach the
  optimum (10). It is a learning step: the same circuit shape
  scales to the real gym-split problem where brute force dies.
- Sanity check built into the run: with both knobs at zero the
  expected score is exactly 5.5, the random-split average — so
  the improvement really comes from the trained knobs.
- Scores jump 7 → 10 with nothing between: only 2 of 16 splits
  are optimal, which is why p=1 stalls at 7.70.

## Try next

1. Add arms + core (6 groups, 64 splits) and see if p=2 still
   finds the best split most of the time.
2. Change a weight — make legs+back weight 1 — and watch the
   best split change.
3. Then the real step: encode the Nov 18 gym-split scoring
   rules (2x/week, rest days) as a QAOA cost instead of MaxCut.

## Round 2 — 6 groups (Dec 3, 2026)

`qaoa_6groups.py` adds arms + core: 6 groups, 64 splits,
11 weighted pairs, total weight 20. Best split (16/20):
**Day A chest+back+core, Day B shoulders+legs+arms** (and mirror).

```bash
python qaoa_6groups.py
```

About 43 seconds. Verified run, Dec 3, 2026:

| Method | Average / 16 | Best split when measuring |
|---|---|---|
| Random split | 10.00 | 3.1% (2 of 64) |
| QAOA p=1 | 11.07 (ratio 0.692) | 2.5% exact, 98/4096 sampled |
| QAOA p=2 | 13.75 (ratio 0.859) | 30.2% exact, 1261/4096 sampled |
| QAOA p=3 | 14.05 (ratio 0.878) | 41.6% exact, 1715/4096 sampled |

What changed from 4 groups: p=2's ratio fell 0.921 → 0.859 and
its best-split chance fell ~80% → ~30%. More layers help (p=3),
but each layer helps less than the one before.

**The optimizer lesson:** with the 8 restarts that were enough
for 4 groups, p=2 got stuck at average 11.48 — it looked like
the circuit failed. With 24 restarts it reaches 13.75. At
6 groups the knob-tuning got harder, not just the circuit.
Always check the classical optimizer before blaming the quantum
part. Sanity check still holds: knobs at zero = exactly 10.00,
the random average.

Honest limits: 64 splits is still trivial for brute force — no
quantum advantage. This is the scaling step toward the real
gym-split cost, where brute force dies.

## Round 3 — warm-start test (Dec 4, 2026)

`warm_start_test.py` asks whether seeding each layer from the
previous layer's best knobs can replace Dec 3's 24 blind
restarts. Two recipes, 4 starts each (seed + 3 nudges):
copy-last (new layer duplicates last gamma/beta) and zero
(new layer starts at gamma=beta=0, exactly the old circuit).

Verified run, Dec 4, 2026 (~58 s):

| Method | p=2 average / 16 | p=3 average / 16 | Optimizer evals (p=2 / p=3) |
|---|---|---|---|
| Cold, 24 starts | 13.75 | 14.05 | 3870 / 6849 |
| Warm copy-last, 4 starts | 11.44 | 11.98 | 681 / 1046 |
| Warm zero, 4 starts | 11.42 | 11.56 | 493 / 1034 |

**Warm starting failed here.** It used ~6x fewer evaluations
but lost ~2.3 points of average score. The good p=2 knobs do
not live near an extension of the p=1 optimum, and COBYLA only
searches locally, so the warm seed traps it in the p=1 basin.
Cheap is not the same as good — the 24 cold restarts were
buying exploration, not just precision.

Next candidates: INTERP initialization (interpolate the knob
sequence when adding a layer, from the QAOA literature), or a
hybrid — a few warm starts plus some cold ones.

## Round 4 — INTERP test (Dec 5, 2026)

`interp_test.py` tests INTERP initialization (Zhou et al. 2020):
stretch the p-layer knob curve to p+1 layers by linear
interpolation instead of copying the last layer. Three variants
at p=2 and p=3 — pure INTERP (1 start), INTERP + 3 small nudges,
and a hybrid (INTERP seed + 3 random cold starts). Same 6-group
problem, best score 16, random 10.

Verified run, Dec 5, 2026 (~56 s):

| Method | p=2 avg / 16 | p=3 avg / 16 | Evals (p=2 / p=3) |
|---|---|---|---|
| Cold, 24 starts | 13.75 | 14.05 | 3870 / 6849 |
| INTERP, 1 start | 11.25 | 12.77 | 152 / 300 |
| INTERP + 3 nudges | 11.44 | 11.64 | 681 / 1200 |
| Hybrid (INTERP + 3 cold) | 11.30 | 11.88 | 636 / 1069 |

**INTERP also fails at these depths — but the gap shrinks as
p grows.** At p=2 it loses 2.49 points to cold (about the same
as Dec 4's copy-last). At p=3 it loses only 1.28 and reaches
12.77, beating both Dec 4 warm recipes (11.98 / 11.56), while
using ~23x fewer evaluations. The nudges did not help
(11.44 / 11.64), and the hybrid did not help either
(11.30 / 11.88) — 3 cold starts are not enough exploration to
rescue a trapped seed.

Why it likely stalls: INTERP can only stretch what p=1 found,
and this p=1 optimum is weak (11.07, best-split chance 2.5%) —
there is no smooth good curve to stretch yet at these depths.
The p=3 improvement hints the recipe may start paying off
deeper, where the knob curve has real shape.

Next: push the INTERP chain to p=4 and p=5 and see if the gap
to cold keeps closing, or accept that this problem needs cold
restarts and move on to encoding the real gym-split scoring
rules as the cost.

## Round 5 — INTERP deep, p=4 and p=5 (Dec 6, 2026)

`interp_deep_test.py` extends the Dec 5 INTERP chain to p=4/p=5,
same 6-group problem (best 16, random 10). Verified run (~81 s):

| Method | p=4 avg / 16 | p=5 avg / 16 | Evals (p=4 / p=5) |
|---|---|---|---|
| Cold, 24 starts | 13.47 | 13.90 | 7196 / 7200 |
| INTERP, 1 start | 12.78 | 13.01 | 300 / 300 |

**The gap kept closing, then stalled:** INTERP-vs-cold went
-2.49 (p=2) → -1.28 (p=3) → -0.69 (p=4) → -0.89 (p=5), at
~24x fewer evals per layer. Whole INTERP chain p=1..5 cost
2015 evals — less than one cold p=5 run (7200).

**Surprise: cold itself peaked at p=3** (14.05, Dec 3). Deeper
cold runs scored worse (13.47 / 13.90) despite more knobs.
Suspect was the 300-iteration COBYLA cap (every run hit it
exactly), so `interp_cap_check.py` re-ran with cap 1500:
INTERP p=5 barely moved (13.01 → 13.02, 949 evals) and cold
p=4 only reached 13.54 with 24064 evals. The cap is not the
main limit — the knob landscape itself gets harder for local
search as layers add, and both recipes plateau ~13-14.

Verdict: INTERP is the cheap option that gets close at depth
but never catches cold here, and past p=3 depth stops paying
under COBYLA. This seeding question is answered enough for
this problem size. Next: encode the real gym-split scoring
rules as the cost (the original Round 1 step 3), or try a
different classical optimizer (Powell / Nelder-Mead) before
adding more layers.

## Round 6 — real gym-split cost (Dec 7, 2026)

Done in `../qaoa-gym-cost/`: the Nov 18 scoring rules as the
QAOA cost on 16 qubits (4 groups × Mon/Tue/Thu/Fri). p=2 best
week 13.33% vs 0.055% random, 25.07% feasible. See that
folder's README.
