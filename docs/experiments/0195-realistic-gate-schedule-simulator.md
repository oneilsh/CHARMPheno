---
id: 195
slug: realistic-gate-schedule-simulator
status: running
model_class: simulator
# NOT A FIT ON PATIENT DATA. A synthetic world whose structure comes from two public,
# disclosure-cleared sources (the AllOfUs-on-Mondo usage export and the Hugging Face
# LDA topics oneilsh/lda_pasc), run locally (analysis/sim/). It compares background
# timing (start | after_leaves | last) x open-time seed rule (balanced | subtree |
# intersection) for the DAG-gated LDA, global clock, in minibatch mode (subsampling
# 0.1, tau0 64, kappa 0.51, warm 4), alpha 0.5, eta = 1/V, tpn 1, n_bg 30.
---

# 0195: gate schedule variants on a realistic simulated world

**Numbering.** 0195 was earlier reserved for the real-data refit that exp 0194 would
choose. This experiment takes the number instead; the refit, if one is chosen, gets a
later number.

## Why

Spec: [realistic gate-schedule simulator](../superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md).
Plan: [realistic simulator plan](../superpowers/plans/2026-12-26-realistic-sim-plan.md), Task 4.
Code: [analysis/sim/](../../analysis/sim/) (`world.py`, `fit.py`, `score.py`, `run.py`).

Exp [0194](0194-gate-schedule-simulator.md) found that opening the background later
lowers background leak on a planted 19-node DAG. Its decision to refit was held
(maintainer, 2026-12-26), because that world was too tidy: parents' words never
overlapped their children's or the common words, the DAG was 19 nodes deep 3, no
block died, and recovery moved in steps of one planted word. It also never varied the
open-time seed rule, which decides how a newly opened parent competes for the words
its children share against words common to everyone.

This experiment asks the two questions again on a world whose structure is measured
from public sources rather than guessed:

1. **Background timing.** Is `start` or `after_leaves` better, and is `last` worse,
   once the world is realistic?
2. **Open-time seed rule.** `balanced` (today), `subtree` (the documents' mean) or
   `intersection` (the per-word minimum of the children's current rows) at the
   timings still in contention.

The simulator ranks variants; it does not predict real-data numbers. 0194's held
refit decision is resolved here.

**Software.** It runs against the spark-vi clone at branch
`claude/gate-schedule-options` (oneilsh/spark-vi PR #30, not yet merged or vendored;
clone HEAD 17e92d4), on `PYTHONPATH`. After vendoring it runs against `spark-vi/`
unchanged.

## World (default setting, seed 0)

From `build_world(seed=0)` with the defaults (`analysis/sim/world.py`): 30,000
documents, five whole top-level Mondo branches (cardiovascular, digestive system,
respiratory system, endocrine system, psychiatric disorder).

- **Support threshold: 18 documents**, chosen at seed 0 (the kept count nearest the
  middle of 200–400) and fixed for every seed of the setting. Each phase-3 world
  setting gets its own seed-0 threshold, fixed across its seeds.
- **Node set:** 1,797 DAG nodes in the branches (800 more with no persons in their
  subtree left out), 883 reached by some document, **299 kept** after the real prune
  and splice (1,482 pruned, 16 spliced). 22.7% of kept nodes have two or more parents.
- **Kept heights:** 0: 131, 1: 76, 2: 49, 3: 23, 4: 13, 5: 3, 6: 2, 7: 1, 8: 1.
- **Vocabulary:** V = 5,000: 3,669 planted concepts (2,543 of them specific concepts),
  plus 1,331 Hugging Face concepts of highest mass. 95.3% of node concepts and 92.2% of
  real mapped codes also carry Hugging Face mass. 117 nodes padded to 3 specific
  concepts.
- **Common-code overlap:** 33.5% of node-source concept memberships are in the top 500
  by Hugging Face mass (specific 10.7%, shared layers 52.1%, partly shared sets 50.5%;
  12.8% of unique node concepts). Common concepts carry 25.4% of a kept node's planted
  mass on average.
- **Token shares:** background 85.7%, specific 5.7%, shared layers 8.3%, partly shared
  0.3% (disease tokens 14.3% of all tokens). The specific share of a labelled
  document's disease tokens: mean 0.401, median 0.393.
- **Background retention** (each Hugging Face topic's mass inside the vocabulary,
  before renormalising): min 0.292, p10 0.723, median 0.924; 0.935 of the usage-weighted
  background mass is in the vocabulary. **Background on specific concepts:** 0.532 of
  the background distribution's mass falls on planted specific concepts (they are real
  condition codes, which the Hugging Face topics also carry).
- **Documents:** 50% unlabelled; multi-label rate 0.15 of labelled documents (64.4% of
  those across branches); 53.7% of labelled documents labelled only at interior nodes.
  Length log-normal, median 65, mean 77.6, minimum 10.
- **Fixed settings:** n_bg 30, shared-layer share 0.30, partly shared 0.10,
  Dirichlet(1) within each part, background concentration 15, disease share
  Beta(2, 6) capped at 0.9, comorbid floor 0.05, specific concepts 3–8, shared layer 6
  concepts, partly shared set 4 concepts, half of each shared layer and set from the
  common concepts.

### Spikiness check (read-only, not tuned on)

Topic concentration, quantiles over topics. The Hugging Face topics are their top
1,000 concepts, renormalised (V shows the union of concepts); the dashboard demo topics
are shown as full rows and truncated to their top 1,000 the same way. The toy
`gated_demo` model is skipped.

| topics | K | V | top-10 mass p10 / p50 / p90 | entropy (nats) p10 / p50 / p90 |
|---|--:|--:|---|---|
| Hugging Face (top 1,000) | 300 | 39599 | 0.481 / 0.802 / 0.961 | 1.53 / 2.89 / 4.20 |
| cancer | 40 | 5000 | 0.105 / 0.398 / 0.669 | 4.04 / 4.97 / 6.70 |
| cancer, top 1,000 | 40 | 5000 | 0.121 / 0.400 / 0.787 | 3.04 / 4.62 / 6.28 |
| dementia | 40 | 4619 | 0.070 / 0.418 / 0.745 | 3.66 / 5.13 / 8.12 |
| dementia, top 1,000 | 40 | 4619 | 0.087 / 0.644 / 0.867 | 2.49 / 3.68 / 6.38 |
| general | 80 | 5000 | 0.230 / 0.488 / 0.841 | 2.74 / 4.16 / 5.60 |
| general, top 1,000 | 80 | 5000 | 0.234 / 0.490 / 0.898 | 2.53 / 4.10 / 5.52 |
| population_cancer | 60 | 5000 | 0.331 / 0.441 / 0.634 | 3.48 / 4.19 / 4.55 |
| population_cancer, top 1,000 | 60 | 5000 | 0.332 / 0.444 / 0.643 | 3.44 / 4.14 / 4.55 |
| population_eds | 100 | 5000 | 0.412 / 0.586 / 0.780 | 2.79 / 3.71 / 4.19 |
| population_eds, top 1,000 | 100 | 5000 | 0.412 / 0.586 / 0.835 | 2.55 / 3.53 / 4.19 |
| population_glp1 | 110 | 5000 | 0.417 / 0.632 / 0.874 | 2.34 / 3.44 / 4.16 |
| population_glp1, top 1,000 | 110 | 5000 | 0.417 / 0.633 / 0.884 | 2.20 / 3.43 / 4.16 |

The Hugging Face topics are spikier than the dashboard demo topics: median top-10 mass
0.80 against 0.40–0.64, median entropy 2.9 nats against 3.4–4.2 (truncated rows).

## Pass rule (pre-registered, written before phase 1)

Spec call 3, verbatim:

> - **Win condition.** A variant wins if leak or shared-layer capture improves by more
>   than 2 paired standard deviations, *and* the other does not worsen by more than 1
>   paired standard deviation, *and* leaf specific capture does not fall by more than 1
>   paired standard deviation, *and* starved blocks do not rise.
> - **Phase 2 baseline.** The baseline is `balanced` within the same timing.
> - **Still in contention after phase 1:**
>   - `start`, as the baseline;
>   - any timing that wins;
>   - any timing within 1 paired standard deviation of the best timing on both scores.
>
>   At most two timings go on.
> - **Multiplicity.** None is applied beyond the 2-sd bar and the requirement to hold on
>   the other scores. It is a ranking device, not a hypothesis test, and the doc says
>   so.

How it is computed (`analysis/sim/run.py`):

- **Paired.** Per seed, d = variant − baseline; the seeds share the corpus and the
  minibatch draws. Mean and sample sd (ddof 1) of d over seeds.
- **Leak** is `leak`: the share of background-source tokens attributed to node
  blocks, over the documents whose gate holds a node block (the maintainer's ruling).
  `leak_all` (over every background token) is recorded beside it.
- **Shared-layer capture** is `shared_capture`: the mean over kept interior nodes of
  the share of their shared-layer tokens attributed to their own block. Its single-child
  / multi-child and own-documents / no-own-documents splits are reported.
- **Leaf specific capture** is `spec_capture_leaf`.
- **Starved blocks** count the union of the blocks with data mass < 1 and the blocks
  the production flat-block rule would drop (0190's support-fraction threshold 0.9);
  the spec's "Starved blocks" score names both. "Do not rise" means the mean paired
  difference is ≤ 0.
- **Baselines.** Phase 1: `start` + `balanced`. Phase 2: `balanced` at the same
  timing. Phase 3: `start` + `balanced` in the same world setting and warm.
- **Contention ranking.** Winners go first, ranked by their improvement in paired sds;
  then timings within 1 paired sd of the best (best mean per score, ties to the
  simpler), simplest first. Ties and near-ties favour the simpler option: `start` over
  `after_leaves` over `last`, and `balanced` over a new rule.
- **Phase-2 leaders** (what phase 3 runs): for each timing in contention, the rule that
  wins against `balanced` at that timing (the larger paired-sd improvement if both
  win), else `balanced`; `start` + `balanced` is the baseline, not a leader. At most
  two. If this leaves none, phase 3 runs the phase-1/2 variant with the largest
  improvement over `start` + `balanced`, in paired sds, on leak or capture, so phase 3
  still has a comparison.

## Phases

All fits: global clock, minibatch (subsampling 0.1, τ₀ 64, κ 0.51), α 0.5, η = 1/V,
tpn 1, n_bg 30, `LocalRunner(processes=0)`, iterations = warm × levels + 60.

- **Phase 1:** timing {start, after_leaves, last} × balanced, warm 4, default world,
  seeds 0–4 (15 fits).
- **Phase 2:** seed rule {balanced, subtree, intersection} × the timings in
  contention (at most 2), seeds 0–4. Phase 1's balanced fits are reused.
- **Phase 3:** one axis at a time around the default world (multi-label 0.15, warm 4,
  shared share 0.30): multi-label {0, 0.30}, warm {1, 2}, shared share {0.15, 0.45}.
  Each setting runs its own baseline (`start` + `balanced`) and the phase-2 leaders,
  seeds 0–2.

Notes:

- **Jitter.** The intersection seed is placed without jitter. The `balanced` and
  `subtree` seeds carry the engine's ±10% multiplicative jitter. With one topic per
  node the jitter breaks no ties (it exists to separate the topics of one block), so
  it only perturbs the seed shape slightly.
- **Single-child parents.** Under the intersection rule a single-child parent opens as
  a copy of its child; the fit records count these openings.
- **Parallelism.** One fit per worker process (spawn context, 12 workers on a 14-core
  laptop, one BLAS thread each). Per-fit wall times are recorded.
- **Records.** Per-seed JSON (scores, settings, wall times) goes to `data/runs/sim/`
  (gitignored), with each fit's final λ, α, η and gate state beside it (`.npz`), so a
  fit can be re-scored without refitting (`run.py --phase N --rescore`, which rebuilds
  the world and the model and appends the tables again, marked rescored). The tables
  below are written by `run.py`.

## Run

From CHARMPheno:

```bash
export PYTHONPATH=.:/Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi:charmpheno
.venv/bin/python -m analysis.sim.run --phase 1 --out docs/experiments/0195-realistic-gate-schedule-simulator.md
.venv/bin/python -m analysis.sim.run --phase 2 --out docs/experiments/0195-realistic-gate-schedule-simulator.md
.venv/bin/python -m analysis.sim.run --phase 3 --out docs/experiments/0195-realistic-gate-schedule-simulator.md
```

## Run log

- 2026-12-26: world settings, spikiness check, pass rule and phase design written and
  committed before phase 1.
