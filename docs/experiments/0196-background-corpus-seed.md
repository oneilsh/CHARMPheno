---
id: 196
slug: background-corpus-seed
status: running
model_class: simulator
# NOT A FIT ON PATIENT DATA. The synthetic world of exp 0195 (analysis/sim/), built
# from two public, disclosure-cleared sources, run locally. It compares the background
# seed at iteration 0 (random rows, today, vs the corpus word counts) for the DAG-gated
# LDA at background timing `start` with the balanced seed, global clock, minibatch
# (subsampling 0.1, tau0 64, kappa 0.51), alpha 0.5, eta = 1/V, tpn 1, n_bg 30.
---

# 0196: seeding the background with the corpus word counts

## Why

**The hypothesis (the maintainer's, 2026-12-26).** At iteration 0 the leaf topics
start at their own documents' word counts (the leaf `init_seed`), and those counts are
full of the codes common to everyone. The background topics start nearly flat: the
engine's random Gamma(100, 1/100) rows, identical up to jitter. So in the first steps
a leaf topic out-scores the background on the common words and can claim them before
the background has learned them. Seeding the background at iteration 0 with the corpus
average (all documents' word counts, normalised) could stop specific topics from
claiming very common terms early. The symmetry breaking is the same as today:
near-identical background rows separated by multiplicative jitter. Only the mean
changes.

**It also separates two things exp 0195 confounded.** In 0195 a late background
(`after_leaves`, `last`) was always seeded at opening with the corpus word counts,
while a `start` background was always random. So 0195's timing comparison moved the
timing and the background's starting point together. This experiment holds the timing
at `start` and moves only the starting point.

Builds on [0195](0195-realistic-gate-schedule-simulator.md) (same world, same scores,
same verdict rule; its `start` + `balanced` records are this experiment's baselines).
Code: [analysis/sim/fit.py](../../analysis/sim/fit.py) (`bg_seed`,
`CorpusBackgroundMixin`), [analysis/sim/run.py](../../analysis/sim/run.py)
(`--phase bgseed`).

## Design

**The arm.** `start+balanced+bgcorpus`: as `start+balanced`, except that at
initialisation each background row k is set to

    eta + mass * (c / sum(c)) * jitter_k

where c is the summed word counts of every document in the world, `mass` is the mean
row mass of the leaf rows as seeded at iteration 0, and `jitter_k` is an independent
gamma(100, 1/100) draw per entry (sd 0.1), so the 30 background rows differ. This is
the engine's own `_seed_rows` with the leaf rows as the mass reference: every seed in
the engine is placed at the mean mass of the node rows open when it is seeded, and at
iteration 0 those are the leaves. Every other row of λ is the base initialisation byte
for byte (tested). The leaf seed, the open-time seeds and the schedule are unchanged.

**The comparison.** `start+balanced` (baseline) against `start+balanced+bgcorpus`, in
three settings:

| setting | world | warm | seeds | baseline records |
|---|---|--:|--:|---|
| default | default (multi-label 0.15, shared share 0.30), threshold 18 | 4 | 0–4 | 0195 phase 1 |
| warm 1 | default, threshold 18 | 1 | 0–2 | 0195 phase 3 |
| multilabel 0.30 | ml30, threshold 20 | 4 | 0–2 | 0195 phase 3 |

11 new fits. Iterations = warm × levels + 60, as in 0195. The baseline records are
reused only after `check_record` (the task, including `bg_seed`) and `check_world`
(the world fingerprint) pass.

## Pass rule (pre-registered, before the run)

The pass rule of exp 0195, unchanged: see
[0195, "Pass rule (pre-registered, written before phase 1)"](0195-realistic-gate-schedule-simulator.md#pass-rule-pre-registered-written-before-phase-1)
(spec call 3, verbatim there, computed by `run.verdict`). In short: the arm wins in a
setting if leak or shared-layer capture improves by more than 2 paired sd, the other
does not worsen by more than 1 paired sd, leaf specific capture does not fall by more
than 1 paired sd, and starved blocks (starved ∪ flat) do not rise. No multiplicity
correction; a ranking device, not a hypothesis test.

## What would count

- **Support for the hypothesis:** lower `leak` (background-source tokens attributed to
  node blocks), beyond 2 paired sd, with leaf specific capture not falling by more
  than 1 paired sd (the guard that catches a background that takes the leaves' own
  words), shared-layer capture not worse by more than 1 paired sd, and starved blocks
  not up. A win in the default setting that holds (or at least does not reverse) at
  warm 1 and multilabel 0.30 would make it worth carrying to a real-data fit.
- **Against:** no leak change beyond noise, or a leak gain bought by the leaf guard
  failing (the background absorbing leaf-specific words), or capture falling.
- **Diagnostic, not part of the rule:** `leak_all`, `shared → bg`, interior specific
  capture and the soft-split share, reported in the tables.

## Run

From CHARMPheno, as in 0195 (the simulator needs spark-vi PR #30's gate-schedule
options; clone at 17e92d4 on branch `claude/gate-schedule-options`):

```bash
export SPARK_VI_CLONE=/path/to/spark-vi        # checked out at 17e92d4
export PYTHONPATH=.:$SPARK_VI_CLONE:charmpheno
# the inputs as in 0195's Run section; then
.venv/bin/python -m analysis.sim.run --phase bgseed --workers 12 \
    --out docs/experiments/0196-background-corpus-seed.md
# regenerate the tables from the saved records, without fitting
.venv/bin/python -m analysis.sim.run --phase bgseed --tables-only
```

## Run log

- 2026-12-26: design, pass rule and run commands written and committed before the run.
