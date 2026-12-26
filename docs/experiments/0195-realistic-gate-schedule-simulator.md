---
id: 195
slug: realistic-gate-schedule-simulator
status: done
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
- **Node set:** 1,797 DAG nodes in the branches (800 more with no counts in their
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
  blocks, over the documents whose gate holds a node block (an agent ruling, SDD ledger Ruling 8, made while the maintainer was away; for the maintainer to check).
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

From CHARMPheno. The simulator needs the gate-schedule options of spark-vi PR #30.
That PR was merged on 2026-12-26 (4ab1f06) and is vendored, so `PYTHONPATH=.:spark-vi:charmpheno`
works. The runs recorded here used a clone of the PR branch at 17e92d4, whose code paths
are the same; the PR's later commits only added the opt-in `background_init`.

```bash
export PYTHONPATH=.:spark-vi:charmpheno          # vendored spark-vi at 4ab1f06 or later
# inputs (public; fetched into the gitignored data/cache/)
.venv/bin/python scripts/fetch_lda_beta.py                 # Hugging Face oneilsh/lda_pasc topics
git fetch origin claude/mondo-usage-dashboard              # usage export, pinned at 9f2ab1fa in world.py
.venv/bin/python -c "from analysis.sim.world import fetch_inputs; fetch_inputs()"
# the experiment
.venv/bin/python -m analysis.sim.run --phase spikiness
.venv/bin/python -m analysis.sim.run --phase 1
.venv/bin/python -m analysis.sim.run --phase 2
.venv/bin/python -m analysis.sim.run --phase 3
.venv/bin/python -m analysis.sim.run --phase 3 --variants after_leaves+balanced start+subtree   # supplementary (post hoc)
# regenerate any phase's tables from the saved records, without fitting
.venv/bin/python -m analysis.sim.run --phase N --tables-only   # add --variants ... for the supplementary
```

- **Appending.** `--out <doc>` appends a phase's tables to a doc, and refuses to append
  them a second time unless you pass `--force`.
- **Records.** Each record carries a world fingerprint, and a reuse or rescore against
  a different world raises an error. All 97 published records were stamped after
  re-scoring reproduced their stored scores exactly.

## Run log

- **Note on the usage counts.** The usage export's `meta.count_rule` says "distinct
  persons attributed to the most specific mapped Mondo term". Its README at the pinned
  commit describes the counts as diagnoses, summed over Mondo label × source-code
  cells. The simulator uses them only as relative node sizes. Either reading gives the
  real size skew, but "persons" should not be read literally.

- 2026-12-26: world settings, spikiness check, pass rule and phase design written and
  committed before phase 1.
- 2026-12-26: phase 1 run (15 fits, 4.9 min on 12 workers), scored with score.py at
  077322ae (the Task 3 fixes, committed before the run). The phase-1 tables were
  regenerated once from the same per-seed JSON to add the "on leaf landings" column
  (`shared_capture_leaf_landing`); no fit or score changed.
- 2026-12-26: phase 2 run (10 new fits, 2.8 min), same score.py.
- 2026-12-26: phase 3 run (36 fits, 8.6 min), same score.py. Seed-0 thresholds:
  multi-label 0 → 16 (302 kept nodes), multi-label 0.30 → 20 (297), shared share 0.15
  and 0.45 → 18 (299, the labels do not depend on the shared share); warm 1 and 2 use
  the default world (18). Every phase ran its full design; nothing was skipped.
- 2026-12-26: all ten pre-registered verdicts were recomputed independently from the
  per-seed JSON by a reviewer's own script (not `run.py`); every paired mean, sd and
  guard matches.
- 2026-12-26: **supplementary run, outside the pre-registered design (post hoc).** Phase 3's
  fallback answered nothing about `start` against `after_leaves`, which is the
  maintainer's headline question. So phase 3 was re-run with `after_leaves+balanced` and
  `start+subtree` against each setting's `start+balanced` baseline: 54 fits, 9.0 min,
  reusing the baselines. See "Supplementary (post hoc)" below.

## Phase 1 results: background timing × balanced

Default world, warm 4, global clock, seeds 0–4, threshold 18.

Mean ± sd over seeds (n = 5):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.085 ± 0.004 | 0.035 ± 0.002 | 0.278 ± 0.007 | 0.984 ± 0.002 | 0.949 ± 0.013 | 1.0 ± 0.7 | 1.0 ± 0.7 | 0.0 ± 0.0 | 0.206 ± 0.029 | 0.433 ± 0.005 | 150 |
| after_leaves+balanced | 0.083 ± 0.003 | 0.035 ± 0.001 | 0.274 ± 0.007 | 0.984 ± 0.002 | 0.967 ± 0.005 | 0.4 ± 0.5 | 0.4 ± 0.5 | 0.0 ± 0.0 | 0.201 ± 0.025 | 0.436 ± 0.005 | 136 |
| last+balanced | 0.139 ± 0.002 | 0.058 ± 0.001 | 0.266 ± 0.006 | 0.981 ± 0.001 | 0.970 ± 0.004 | 0.4 ± 0.5 | 0.4 ± 0.5 | 0.0 ± 0.0 | 0.201 ± 0.022 | 0.488 ± 0.004 | 127 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.326 ± 0.009 | 0.225 ± 0.018 | 0.289 ± 0.005 | 0.113 ± 0.016 | 0.867 ± 0.008 | 0.080 ± 0.013 | 0.651 ± 0.017 |
| after_leaves+balanced | 0.327 ± 0.009 | 0.213 ± 0.015 | 0.284 ± 0.005 | 0.110 ± 0.019 | 0.868 ± 0.007 | 0.063 ± 0.005 | 0.700 ± 0.010 |
| last+balanced | 0.330 ± 0.009 | 0.193 ± 0.016 | 0.280 ± 0.005 | 0.044 ± 0.025 | 0.865 ± 0.006 | 0.062 ± 0.005 | 0.730 ± 0.004 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| after_leaves+balanced | −0.002 ± 0.002 | −0.001 ± 0.001 | −0.005 ± 0.003 | +0.002 ± 0.001 | −0.011 ± 0.007 | −0.005 ± 0.003 | −0.002 ± 0.010 | −0.001 ± 0.001 | −0.6 ± 0.5 |
| last+balanced | +0.054 ± 0.003 | +0.023 ± 0.001 | −0.013 ± 0.004 | +0.005 ± 0.004 | −0.032 ± 0.007 | −0.009 ± 0.005 | −0.068 ± 0.036 | −0.003 ± 0.002 | −0.6 ± 0.9 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| after_leaves+balanced | no (0.7 sd) | no (−1.5 sd) | yes | no | yes | yes | no win |
| last+balanced | no (−17.1 sd) | no (−3.3 sd) | no | no | no | yes | no win |

(sd figures: improvement in paired sds, positive = better.)

**Timings in contention (spec call 3):** start.

Wall: 15 fits; per fit 138 s mean (89–165) fitting, 167 s with world and scoring; this invocation 0.0 min. (The tables were regenerated from the saved records to add a column; the phase itself took 4.9 min.)

### Reading (phase 1)

No timing beats `start`. `after_leaves` moves leak by −0.002 ± 0.002 (0.7 paired sd)
and shared-layer capture by −0.005 ± 0.003 (1.5 paired sd worse), with 0.6 fewer
starved blocks per fit. `last` raises leak by 0.054 (17 paired sd), lowers capture by
0.013 (3.3 paired sd), most at parents with no documents of their own (−0.068) and
multi-child parents (−0.032), and lowers leaf specific capture by 0.003 (1.5 paired
sd). `after_leaves` is not within 1 paired sd of the best on capture (`start`), so only
`start` goes on to phase 2.


## Phase 2 results: seed rule × timings in contention

Default world, warm 4, global clock, seeds 0–4. Baseline: balanced at the same timing.

### Timing start

Mean ± sd over seeds (n = 5):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.085 ± 0.004 | 0.035 ± 0.002 | 0.278 ± 0.007 | 0.984 ± 0.002 | 0.949 ± 0.013 | 1.0 ± 0.7 | 1.0 ± 0.7 | 0.0 ± 0.0 | 0.206 ± 0.029 | 0.433 ± 0.005 | 150 |
| start+subtree | 0.082 ± 0.006 | 0.034 ± 0.002 | 0.315 ± 0.009 | 0.949 ± 0.007 | 0.843 ± 0.034 | 0.6 ± 0.9 | 0.6 ± 0.9 | 0.0 ± 0.0 | 0.221 ± 0.030 | 0.422 ± 0.008 | 128 |
| start+intersection | 0.093 ± 0.003 | 0.039 ± 0.001 | 0.453 ± 0.014 | 0.788 ± 0.013 | 0.144 ± 0.023 | 1.8 ± 1.1 | 1.8 ± 1.1 | 0.0 ± 0.0 | 0.408 ± 0.039 | 0.484 ± 0.006 | 133 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.326 ± 0.009 | 0.225 ± 0.018 | 0.289 ± 0.005 | 0.113 ± 0.016 | 0.867 ± 0.008 | 0.080 ± 0.013 | 0.651 ± 0.017 |
| start+subtree | 0.368 ± 0.009 | 0.255 ± 0.028 | 0.329 ± 0.006 | 0.103 ± 0.020 | 0.840 ± 0.010 | 0.080 ± 0.012 | 0.577 ± 0.016 |
| start+intersection | 0.473 ± 0.019 | 0.431 ± 0.022 | 0.463 ± 0.012 | 0.301 ± 0.062 | 0.704 ± 0.027 | 0.151 ± 0.014 | 0.350 ± 0.006 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+subtree | −0.002 ± 0.004 | −0.001 ± 0.002 | +0.037 ± 0.007 | +0.042 ± 0.010 | +0.030 ± 0.016 | +0.040 ± 0.006 | −0.010 ± 0.029 | −0.035 ± 0.008 | −0.4 ± 1.3 |
| start+intersection | +0.008 ± 0.005 | +0.003 ± 0.002 | +0.175 ± 0.010 | +0.147 ± 0.027 | +0.206 ± 0.019 | +0.174 ± 0.010 | +0.189 ± 0.071 | −0.196 ± 0.012 | +0.8 ± 1.3 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+subtree | no (0.6 sd) | yes (5.1 sd) | yes | yes | no | yes | no win |
| start+intersection | no (−1.5 sd) | yes (17.1 sd) | no | yes | no | no | no win |

(sd figures: improvement in paired sds, positive = better.)

**Phase-2 leaders:** none; fallback (pre-registered): start+intersection.

Wall: 15 fits; per fit 137 s mean (113–165) fitting, 164 s with world and scoring; this invocation 2.8 min.

(The wall line counts the five reused phase-1 `start+balanced` fits; phase 2 ran 10
new fits.)

### Reading (phase 2)

No seed rule beats `balanced` at `start`. Both raise shared-layer capture by more than
2 paired sd, and both fail the leaf guard:

- `subtree`: capture +0.037 ± 0.007 (5.1 paired sd), leak unchanged (−0.002 ±
  0.004), leaf specific capture −0.035 ± 0.008 (4.4 paired sd), interior specific
  capture 0.949 → 0.843.
- `intersection`: capture +0.175 ± 0.010 (17.1 paired sd), including +0.189 at
  parents with no documents of their own; leak +0.008 ± 0.005 (1.5 paired sd worse);
  leaf specific capture −0.196 ± 0.012; interior specific capture 0.949 → 0.144;
  starved ∪ flat +0.8 ± 1.3 per fit; shared → bg 0.080 → 0.151. Of 162–168 openings
  per fit, 84–91 were single-child parents opening as a copy of their child; none fell
  back to the base seed.

The leader rule leaves no leader (only `start` is in contention, and no rule wins
there), so phase 3 runs the pre-registered fallback, `start+intersection` (capture
+17.1 paired sd, the largest improvement on either score), against `start+balanced`.


## Phase 3 results: robustness, one axis at a time

Variants: start+balanced, start+intersection; seeds 0–2; baseline start+balanced in each setting.

### multilabel 0 (world ml0, warm 4, threshold 16)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.089 ± 0.002 | 0.038 ± 0.001 | 0.273 ± 0.006 | 0.985 ± 0.001 | 0.958 ± 0.007 | 0.7 ± 1.2 | 0.7 ± 1.2 | 0.0 ± 0.0 | 0.177 ± 0.041 | 0.454 ± 0.003 | 141 |
| start+intersection | 0.098 ± 0.005 | 0.042 ± 0.002 | 0.444 ± 0.016 | 0.788 ± 0.035 | 0.149 ± 0.036 | 1.7 ± 1.2 | 1.7 ± 1.2 | 0.0 ± 0.0 | 0.365 ± 0.028 | 0.511 ± 0.019 | 146 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.315 ± 0.010 | 0.227 ± 0.017 | 0.282 ± 0.004 | 0.138 ± 0.038 | 0.867 ± 0.001 | 0.079 ± 0.001 | 0.658 ± 0.006 |
| start+intersection | 0.470 ± 0.026 | 0.416 ± 0.014 | 0.452 ± 0.014 | 0.321 ± 0.041 | 0.697 ± 0.013 | 0.167 ± 0.012 | 0.360 ± 0.028 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.010 ± 0.004 | +0.004 ± 0.002 | +0.171 ± 0.016 | +0.155 ± 0.034 | +0.189 ± 0.020 | +0.170 ± 0.016 | +0.183 ± 0.047 | −0.197 ± 0.034 | +1.0 ± 0.0 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−2.5 sd) | yes (10.6 sd) | no | yes | no | no | no win |

(sd figures: improvement in paired sds, positive = better.)

### multilabel 0.30 (world ml30, warm 4, threshold 20)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.088 ± 0.003 | 0.036 ± 0.002 | 0.280 ± 0.004 | 0.985 ± 0.003 | 0.958 ± 0.006 | 1.7 ± 0.6 | 1.7 ± 0.6 | 0.0 ± 0.0 | 0.200 ± 0.035 | 0.422 ± 0.009 | 146 |
| start+intersection | 0.091 ± 0.001 | 0.037 ± 0.000 | 0.473 ± 0.014 | 0.761 ± 0.006 | 0.165 ± 0.007 | 2.3 ± 1.5 | 2.3 ± 1.5 | 0.0 ± 0.0 | 0.418 ± 0.027 | 0.473 ± 0.009 | 155 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.340 ± 0.011 | 0.212 ± 0.018 | 0.290 ± 0.002 | 0.136 ± 0.039 | 0.868 ± 0.010 | 0.065 ± 0.011 | 0.675 ± 0.005 |
| start+intersection | 0.502 ± 0.021 | 0.440 ± 0.011 | 0.486 ± 0.010 | 0.269 ± 0.074 | 0.690 ± 0.025 | 0.129 ± 0.018 | 0.327 ± 0.001 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.003 ± 0.003 | +0.001 ± 0.001 | +0.193 ± 0.017 | +0.162 ± 0.029 | +0.229 ± 0.008 | +0.197 ± 0.011 | +0.133 ± 0.110 | −0.224 ± 0.007 | +0.7 ± 1.5 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−0.8 sd) | yes (11.6 sd) | yes | yes | no | no | no win |

(sd figures: improvement in paired sds, positive = better.)

### warm 1 (world default, warm 1, threshold 18)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.108 ± 0.004 | 0.045 ± 0.002 | 0.268 ± 0.004 | 0.985 ± 0.002 | 0.957 ± 0.016 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.204 ± 0.027 | 0.471 ± 0.006 | 122 |
| start+intersection | 0.111 ± 0.005 | 0.047 ± 0.002 | 0.428 ± 0.010 | 0.787 ± 0.021 | 0.162 ± 0.024 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.432 ± 0.013 | 0.518 ± 0.012 | 130 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.323 ± 0.006 | 0.206 ± 0.018 | 0.282 ± 0.001 | 0.076 ± 0.005 | 0.873 ± 0.005 | 0.071 ± 0.003 | 0.692 ± 0.003 |
| start+intersection | 0.445 ± 0.017 | 0.408 ± 0.019 | 0.439 ± 0.007 | 0.269 ± 0.026 | 0.708 ± 0.023 | 0.129 ± 0.012 | 0.375 ± 0.012 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.003 ± 0.006 | +0.001 ± 0.003 | +0.160 ± 0.007 | +0.122 ± 0.015 | +0.202 ± 0.004 | +0.158 ± 0.006 | +0.193 ± 0.021 | −0.198 ± 0.022 | +0.0 ± 0.0 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−0.5 sd) | yes (24.4 sd) | yes | yes | no | yes | no win |

(sd figures: improvement in paired sds, positive = better.)

### warm 2 (world default, warm 2, threshold 18)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.098 ± 0.005 | 0.041 ± 0.002 | 0.271 ± 0.003 | 0.985 ± 0.001 | 0.949 ± 0.008 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.204 ± 0.030 | 0.456 ± 0.005 | 137 |
| start+intersection | 0.104 ± 0.004 | 0.043 ± 0.001 | 0.439 ± 0.015 | 0.794 ± 0.013 | 0.163 ± 0.024 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.395 ± 0.002 | 0.500 ± 0.007 | 141 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.323 ± 0.007 | 0.211 ± 0.016 | 0.283 ± 0.001 | 0.088 ± 0.010 | 0.872 ± 0.004 | 0.079 ± 0.014 | 0.670 ± 0.018 |
| start+intersection | 0.469 ± 0.011 | 0.405 ± 0.020 | 0.451 ± 0.012 | 0.265 ± 0.048 | 0.703 ± 0.016 | 0.142 ± 0.010 | 0.365 ± 0.006 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.006 ± 0.004 | +0.002 ± 0.002 | +0.169 ± 0.013 | +0.146 ± 0.018 | +0.194 ± 0.009 | +0.168 ± 0.013 | +0.177 ± 0.057 | −0.191 ± 0.014 | +0.0 ± 0.0 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−1.4 sd) | yes (12.7 sd) | no | yes | no | yes | no win |

(sd figures: improvement in paired sds, positive = better.)

### shared share 0.15 (world sh15, warm 4, threshold 18)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.086 ± 0.005 | 0.036 ± 0.002 | 0.210 ± 0.005 | 0.985 ± 0.001 | 0.959 ± 0.002 | 1.7 ± 0.6 | 1.7 ± 0.6 | 0.0 ± 0.0 | 0.184 ± 0.050 | 0.459 ± 0.006 | 139 |
| start+intersection | 0.094 ± 0.009 | 0.039 ± 0.004 | 0.419 ± 0.015 | 0.778 ± 0.010 | 0.149 ± 0.020 | 2.7 ± 0.6 | 2.7 ± 0.6 | 0.0 ± 0.0 | 0.385 ± 0.029 | 0.507 ± 0.014 | 152 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.258 ± 0.001 | 0.155 ± 0.014 | 0.217 ± 0.003 | 0.108 ± 0.020 | 0.832 ± 0.014 | 0.086 ± 0.009 | 0.738 ± 0.013 |
| start+intersection | 0.443 ± 0.017 | 0.392 ± 0.022 | 0.429 ± 0.012 | 0.290 ± 0.038 | 0.685 ± 0.041 | 0.154 ± 0.009 | 0.359 ± 0.031 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.008 ± 0.006 | +0.003 ± 0.002 | +0.209 ± 0.014 | +0.185 ± 0.017 | +0.237 ± 0.011 | +0.212 ± 0.013 | +0.181 ± 0.020 | −0.207 ± 0.010 | +1.0 ± 1.0 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−1.4 sd) | yes (15.3 sd) | no | yes | no | no | no win |

(sd figures: improvement in paired sds, positive = better.)

### shared share 0.45 (world sh45, warm 4, threshold 18)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.087 ± 0.001 | 0.036 ± 0.001 | 0.330 ± 0.015 | 0.981 ± 0.004 | 0.948 ± 0.001 | 1.3 ± 1.2 | 1.3 ± 1.2 | 0.0 ± 0.0 | 0.227 ± 0.031 | 0.418 ± 0.008 | 149 |
| start+intersection | 0.095 ± 0.004 | 0.040 ± 0.002 | 0.467 ± 0.007 | 0.780 ± 0.018 | 0.155 ± 0.017 | 2.7 ± 1.2 | 2.7 ± 1.2 | 0.0 ± 0.0 | 0.389 ± 0.021 | 0.475 ± 0.010 | 153 |

Shared-layer capture, split (mean ± sd):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.377 ± 0.007 | 0.278 ± 0.029 | 0.347 ± 0.009 | 0.095 ± 0.045 | 0.888 ± 0.006 | 0.068 ± 0.005 | 0.582 ± 0.017 |
| start+intersection | 0.495 ± 0.008 | 0.435 ± 0.025 | 0.482 ± 0.002 | 0.255 ± 0.024 | 0.709 ± 0.049 | 0.147 ± 0.013 | 0.330 ± 0.027 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | +0.008 ± 0.004 | +0.004 ± 0.002 | +0.137 ± 0.009 | +0.118 ± 0.011 | +0.157 ± 0.009 | +0.135 ± 0.007 | +0.161 ± 0.048 | −0.200 ± 0.021 | +1.3 ± 1.2 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+intersection | no (−2.3 sd) | yes (15.6 sd) | no | yes | no | no | no win |

(sd figures: improvement in paired sds, positive = better.)

### Phase 3 summary

| setting | variant | Δ leak | Δ shared capture | verdict |
|---|--:|--:|--:|--:|
| multilabel 0 | start+intersection | +0.0098 ± 0.0040 | +0.1708 ± 0.0162 | no win |
| multilabel 0.30 | start+intersection | +0.0026 ± 0.0035 | +0.1930 ± 0.0166 | no win |
| warm 1 | start+intersection | +0.0030 ± 0.0062 | +0.1598 ± 0.0065 | no win |
| warm 2 | start+intersection | +0.0058 ± 0.0041 | +0.1686 ± 0.0133 | no win |
| shared share 0.15 | start+intersection | +0.0082 ± 0.0058 | +0.2095 ± 0.0137 | no win |
| shared share 0.45 | start+intersection | +0.0085 ± 0.0037 | +0.1366 ± 0.0088 | no win |

Wall: 36 fits; per fit 143 s mean (120–166) fitting, 164 s with world and scoring; this invocation 8.6 min.

### Reading (phase 3)

`start+intersection` does not beat `start+balanced` in any of the six settings.
Everywhere it raises shared-layer capture by 0.14–0.21 (10.6–24.4 paired sd) and
lowers leaf specific capture by 0.19–0.22, which fails the leaf guard in every
setting. Leak is worse by more than 1 paired sd in four settings (multi-label 0,
warm 2, shared share 0.15 and 0.45), and starved ∪ flat blocks rise in four
(multi-label 0 and 0.30, shared share 0.15 and 0.45; at warm 1 and 2 no block is
starved under either rule). The capture gain is smallest at shared share 0.45
(+0.137) and largest at 0.15 (+0.209). For the baseline, `start+balanced` leak rises as
warm falls (0.085 at warm 4, 0.098 at warm 2, 0.108 at warm 1) while capture and leaf
specific capture barely move; capture follows the shared share (0.210, 0.278, 0.330 at
0.15, 0.30, 0.45).



## Supplementary (post hoc): `after_leaves` and `subtree` across the phase-3 settings

This was not pre-registered. It ran after the verdicts above were final, to answer the
question phase 3's fallback could not: does `start` against `after_leaves` hold across
the world settings? The per-setting tables can be regenerated from the records on disk
(see Run). This is the summary, under the same verdict rule:


| setting | variant | Δ leak | Δ shared capture | verdict |
|---|--:|--:|--:|--:|
| multilabel 0 | after_leaves+balanced | −0.0014 ± 0.0012 | −0.0036 ± 0.0013 | no win |
| multilabel 0 | start+subtree | +0.0007 ± 0.0030 | +0.0426 ± 0.0140 | no win |
| multilabel 0.30 | after_leaves+balanced | −0.0060 ± 0.0031 | −0.0020 ± 0.0010 | no win |
| multilabel 0.30 | start+subtree | −0.0034 ± 0.0032 | +0.0347 ± 0.0045 | no win |
| warm 1 | after_leaves+balanced | −0.0112 ± 0.0018 | −0.0015 ± 0.0011 | no win |
| warm 1 | start+subtree | −0.0028 ± 0.0033 | +0.0236 ± 0.0026 | no win |
| warm 2 | after_leaves+balanced | −0.0062 ± 0.0033 | −0.0018 ± 0.0025 | no win |
| warm 2 | start+subtree | −0.0034 ± 0.0060 | +0.0273 ± 0.0118 | no win |
| shared share 0.15 | after_leaves+balanced | −0.0023 ± 0.0049 | −0.0017 ± 0.0017 | no win |
| shared share 0.15 | start+subtree | +0.0007 ± 0.0032 | +0.0386 ± 0.0035 | no win |
| shared share 0.45 | after_leaves+balanced | −0.0018 ± 0.0015 | −0.0029 ± 0.0016 | no win |
| shared share 0.45 | start+subtree | −0.0034 ± 0.0039 | +0.0365 ± 0.0097 | no win |

Wall: 54 fits; per fit 140 s mean (95–228) fitting, 162 s with world and scoring; this invocation 9.0 min.

### Reading (supplementary)

- **`after_leaves` vs `start`: a consistent direction, small in size, vetoed by the
  sd-scaled guard.**
  - Across phase 1 and the six supplementary settings, `after_leaves` has lower leak in
    7 of 7 comparisons and lower shared-layer capture in 7 of 7. Leaf specific capture
    never falls. Phase 1 has 0.6 fewer starved blocks per fit.
  - At warm 4 both effects are about 2% relative: leak −0.002 on 0.085, capture −0.005
    on 0.278.
  - At warm 1 the leak gain is about 10% relative (−0.011 on 0.108), against a capture
    loss of about 0.5% relative (−0.0015). It is vetoed only because that small capture
    loss is 1.4 paired sd with n = 3 (sd 0.0011).
  - Phase 1 excluded `after_leaves` from phase 2 at 1.5 paired sd on capture (n = 5),
    a borderline call. So `after_leaves` × {subtree, intersection} never ran.
  - Decision: `start` stays, by the spec's tie-break toward the simpler option. The
    honest summary is that `after_leaves` reliably trades a little parent capture for
    a little less leak, more so with fewer iterations per level. It is not that the
    two are identical.
- **`subtree` vs `balanced`.** The phase-2 trade repeats in every setting: capture
  +0.02 to +0.04, at a cost to the children's specific capture (no win).

## Conclusion

*(Revised 2026-12-26 after the final whole-branch review: items 3–5 corrected, oracle
reference added.)*

1. **No variant beats `start` + `balanced`** in the pre-registered design or the
   supplementary run.
   - Background timing was compared under the balanced seed; seed rules were compared
     at `start` only.
   - Robustness covered multimorbidity, iterations per level and the shared-layer
     share.
2. **`last` is clearly worse.** It lets 5 points more background into node topics, and
   costs most at parents without documents of their own. In this world, opening the
   background as the level above the root does not pay.
3. **The open-time seed is a trade-off, not a lever.** Rules that hand parents more of
   the shared layer (subtree +0.04, intersection +0.18) cost specificity elsewhere.
   - **Intersection: leaves.** Its leaf specific loss (−0.20) goes largely to
     ancestors: 19% of leaf specific tokens.
   - **Intersection: parents.** Its interior specific collapse (0.95 → 0.14) is not
     about single-child copies. At seed 0 it is 0.164 at single-child parents and
     0.101 at multi-child parents, and 90% of parents' specific tokens go to the
     **background** (under balanced, 91% stay with the node).
     - The cause is the rule's known weakness: a min-of-children seed gives a parent no
       mass on words only its own documents carry.
     - The background already holds those condition codes (0.53 of its mass is on
       planted specific concepts), so it wins them.
4. **The standing gap.**
   - Under every setting, the mean shared-layer capture per parent is 0.21–0.33. Pooled
     over all shared-layer tokens, about 65% end in descendants' blocks and about 8% in
     the background. The capture mean and the pooled shares are different averages, so
     they don't sum to 1.
   - An approximate oracle (λ set to the planted distributions) scores capture of about
     0.89 and leak of about 0.03 on this world. So the model *can* represent far higher
     capture.
   - No tested schedule or seed closes the gap without cost.
   - Untested: whether the fitted solution is an optimisation outcome (a local optimum
     the schedule lands in) or the model's preferred solution. An ELBO comparison of
     planted vs fitted λ would separate the two.
5. **Iterations per level.** With `start` + `balanced`, leak rises as warm falls
   (0.085 / 0.098 / 0.108 at 4 / 2 / 1), so 4 per level stays.
   - Caveat: total iterations change with warm (warm × levels + 60: 96 / 78 / 69), and
     the warm 4 figure has n = 5 while warm 1–2 have n = 3. So per-level warm and total
     iterations are not separated.
6. **Exp 0194's held refit decision is resolved: no refit.** The configuration of record
   (0190: `start` + `balanced`, warm 4) stands.

**Scope of "shared capture":** it also pools the shared layers of pruned and spliced
nodes that land on a parent. At seed 0 that is 4.8k of 178k tokens, captured at 0.38.
"Own documents" means documents whose frontier holds the node.
