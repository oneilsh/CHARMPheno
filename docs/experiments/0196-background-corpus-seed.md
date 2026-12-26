---
id: 196
slug: background-corpus-seed
status: done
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

- 2026-12-26: design, pass rule and run commands written and committed before the run
  (ca4d9ecc).
- 2026-12-26: run (11 new fits, 3.7 min on 11 workers; 22 fits in the tables). The 11
  baseline records of exp 0195 passed the task check and the world-fingerprint check
  before reuse. Every pre-registered setting ran; nothing was skipped.

## Background corpus seed results

Variants: start+balanced (baseline), start+balanced+bgcorpus (background seeded at iteration 0 with the corpus word counts at the leaf-seed mass); global clock.

### default (world default, warm 4, threshold 18, seeds 0–4)

Mean ± sd over seeds (n = 5):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.085 ± 0.004 | 0.035 ± 0.002 | 0.278 ± 0.007 | 0.984 ± 0.002 | 0.949 ± 0.013 | 1.0 ± 0.7 | 1.0 ± 0.7 | 0.0 ± 0.0 | 0.206 ± 0.029 | 0.433 ± 0.005 | 150 |
| start+balanced+bgcorpus | 0.080 ± 0.005 | 0.033 ± 0.002 | 0.274 ± 0.008 | 0.984 ± 0.003 | 0.961 ± 0.007 | 1.2 ± 0.8 | 1.2 ± 0.8 | 0.0 ± 0.0 | 0.207 ± 0.031 | 0.432 ± 0.007 | 159 |

Shared-layer capture, split (mean ± sd; own docs: documents whose frontier holds the node):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.326 ± 0.009 | 0.225 ± 0.018 | 0.289 ± 0.005 | 0.113 ± 0.016 | 0.867 ± 0.008 | 0.080 ± 0.013 | 0.651 ± 0.017 |
| start+balanced+bgcorpus | 0.326 ± 0.009 | 0.215 ± 0.014 | 0.285 ± 0.006 | 0.108 ± 0.021 | 0.869 ± 0.010 | 0.065 ± 0.004 | 0.693 ± 0.017 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | −0.005 ± 0.004 | −0.002 ± 0.002 | −0.004 ± 0.004 | +0.001 ± 0.001 | −0.010 ± 0.009 | −0.004 ± 0.004 | −0.005 ± 0.011 | −0.000 ± 0.001 | +0.2 ± 0.4 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | no (1.2 sd) | no (−0.9 sd) | yes | yes | yes | no | no win |

(sd figures: improvement in paired sds, positive = better.)

### warm 1 (world default, warm 1, threshold 18, seeds 0–2)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.108 ± 0.004 | 0.045 ± 0.002 | 0.268 ± 0.004 | 0.985 ± 0.002 | 0.957 ± 0.016 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.204 ± 0.027 | 0.471 ± 0.006 | 122 |
| start+balanced+bgcorpus | 0.097 ± 0.004 | 0.040 ± 0.002 | 0.266 ± 0.003 | 0.986 ± 0.002 | 0.966 ± 0.009 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.210 ± 0.014 | 0.463 ± 0.005 | 127 |

Shared-layer capture, split (mean ± sd; own docs: documents whose frontier holds the node):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.323 ± 0.006 | 0.206 ± 0.018 | 0.282 ± 0.001 | 0.076 ± 0.005 | 0.873 ± 0.005 | 0.071 ± 0.003 | 0.692 ± 0.003 |
| start+balanced+bgcorpus | 0.323 ± 0.006 | 0.203 ± 0.016 | 0.280 ± 0.001 | 0.071 ± 0.005 | 0.873 ± 0.008 | 0.064 ± 0.006 | 0.707 ± 0.007 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | −0.012 ± 0.002 | −0.005 ± 0.001 | −0.002 ± 0.001 | −0.001 ± 0.000 | −0.003 ± 0.002 | −0.002 ± 0.001 | −0.005 ± 0.004 | +0.001 ± 0.001 | +0.0 ± 0.0 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | yes (6.0 sd) | no (−1.6 sd) | yes | no | yes | yes | no win |

(sd figures: improvement in paired sds, positive = better.)

### multilabel 0.30 (world ml30, warm 4, threshold 20, seeds 0–2)

Mean ± sd over seeds (n = 3):

| variant | leak | leak_all | shared capture | leaf specific | interior specific | starved ∪ flat | starved | flat | soft split (mean) | JS mean | fit s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.088 ± 0.003 | 0.036 ± 0.002 | 0.280 ± 0.004 | 0.985 ± 0.003 | 0.958 ± 0.006 | 1.7 ± 0.6 | 1.7 ± 0.6 | 0.0 ± 0.0 | 0.200 ± 0.035 | 0.422 ± 0.009 | 146 |
| start+balanced+bgcorpus | 0.078 ± 0.001 | 0.031 ± 0.000 | 0.279 ± 0.003 | 0.986 ± 0.003 | 0.967 ± 0.008 | 1.3 ± 0.6 | 1.3 ± 0.6 | 0.0 ± 0.0 | 0.205 ± 0.029 | 0.417 ± 0.007 | 163 |

Shared-layer capture, split (mean ± sd; own docs: documents whose frontier holds the node):

| variant | single-child | multi-child | own docs | no own docs | on leaf landings | shared → bg | shared → desc |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced (baseline) | 0.340 ± 0.011 | 0.212 ± 0.018 | 0.290 ± 0.002 | 0.136 ± 0.039 | 0.868 ± 0.010 | 0.065 ± 0.011 | 0.675 ± 0.005 |
| start+balanced+bgcorpus | 0.340 ± 0.009 | 0.208 ± 0.015 | 0.288 ± 0.000 | 0.133 ± 0.033 | 0.871 ± 0.010 | 0.061 ± 0.009 | 0.688 ± 0.012 |

Paired difference from start+balanced (per seed, then mean ± sd):

| variant | leak | leak_all | shared capture | single-child | multi-child | own | no own | leaf specific | starved ∪ flat |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | −0.010 ± 0.003 | −0.004 ± 0.001 | −0.002 ± 0.001 | −0.000 ± 0.003 | −0.003 ± 0.003 | −0.002 ± 0.002 | −0.003 ± 0.013 | +0.001 ± 0.001 | −0.3 ± 0.6 |

Against the pass rule (spec call 3):

| variant | leak better > 2 sd | capture better > 2 sd | leak not worse > 1 sd | capture not worse > 1 sd | leaf ≥ −1 sd | starved not up | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|
| start+balanced+bgcorpus | yes (3.6 sd) | no (−1.2 sd) | yes | no | yes | yes | no win |

(sd figures: improvement in paired sds, positive = better.)

### Background corpus seed summary

| setting | variant | Δ leak | Δ shared capture | Δ leaf specific | verdict |
|---|--:|--:|--:|--:|--:|
| default | start+balanced+bgcorpus | −0.0052 ± 0.0043 | −0.0042 ± 0.0045 | −0.0004 ± 0.0009 | no win |
| warm 1 | start+balanced+bgcorpus | −0.0116 ± 0.0019 | −0.0019 ± 0.0012 | +0.0009 ± 0.0007 | no win |
| multilabel 0.30 | start+balanced+bgcorpus | −0.0105 ± 0.0029 | −0.0017 ± 0.0015 | +0.0008 ± 0.0006 | no win |

Wall: 22 fits; per fit 146 s mean (113–171) fitting, 176 s with world and scoring; this invocation 3.7 min.

### Reading

**No win in any setting under the pre-registered rule.** The corpus seed lowers leak
everywhere, but each setting fails one guard:

- **Leak goes down.** −0.005 (default, 1.2 paired sd, short of the 2-sd bar), −0.012
  (warm 1, 6.0 sd) and −0.010 (multilabel 0.30, 3.6 sd). It is lower in 10 of the 11
  seed pairs. `leak_all` moves the same way.
- **Leaf specific capture holds** (within ±0.001 in every setting), so the background
  is not taking the leaves' own words. Interior specific capture rises slightly
  (+0.01 in each setting's means).
- **Why each setting fails.** Default: leak short of 2 sd, and starved ∪ flat +0.2
  (one seed had one more starved block). Warm 1 and multilabel 0.30: shared-layer
  capture is lower by 1.6 and 1.2 paired sd, past the 1-sd guard. In absolute terms
  that is −0.002 (the paired sds are small, 0.001–0.0015).
- **Where the shared layer goes.** Less of it goes to the background (shared → bg
  −0.015, −0.007, −0.004) and more to descendants' blocks (shared → desc +0.04,
  +0.015, +0.013), not to the parents. So a corpus-seeded background holds fewer of
  the shared-layer words, and those go down the tree rather than to the parent block
  that should hold them.
- **Against exp 0195.** The signature resembles 0195's `after_leaves` against
  `start` (phase 1: leak −0.002, capture −0.005, shared → bg 0.080 → 0.063, shared →
  desc 0.651 → 0.700), where the late background was also corpus-seeded. That is
  consistent with part of `after_leaves`'s effect coming from its seed rather than
  its timing, but this experiment did not test that directly.

The hypothesis's direction (less background leak into node topics) is supported. The
effect is about one percentage point of leak, and under the rule it does not come
free: it costs a small amount of shared-layer capture. The configuration of record
(0190: `start` + `balanced`, random background) stands under the pre-registered rule.
Whether a 1-point leak drop is worth a 0.2-point capture drop is a judgement the rule
does not make; it is the maintainer's.

