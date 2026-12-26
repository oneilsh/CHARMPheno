---
id: 194
slug: gate-schedule-simulator
status: done
model_class: simulator
# NOT A FIT ON PATIENT DATA. A synthetic planted DAG (spark-vi
# examples/dag_gated_schedule_sim.py), run locally. It compares the gate schedule's
# step clock (global | block) x background timing (start | after_leaves | last),
# 3 seeds each, in minibatch mode (subsampling 0.1, tau0 64, kappa 0.51, warm 4).
---

# 0194: gate schedule variants on a planted DAG

## Why

Spec: [gate schedule clocks and background timing](../superpowers/specs/2026-12-25-gate-schedule-clocks-and-background-timing-design.md).
Plan: [gate schedule plan](../superpowers/plans/2026-12-25-gate-schedule-plan.md), Task 5.

The leaves-first schedule has two asymmetries:

- **Late-opening blocks start with a step size that has already decayed.**
- **The background block is the only sink that is always open.**

spark-vi now has two opt-in options aimed at them (oneilsh/spark-vi#29):

- **A per-block step clock.** Each block's step size starts from its own opening.
- **A later background opening.** The background opens after the leaves, or last, and is seeded with the corpus counts.

Before spending a real-data refit on these, this run asks a cheaper question on a planted DAG where the answer is known. Does either option improve recovery of the interior nodes' words, or keep background words out of node topics, without costing the leaves their words?

The simulator flatters every variant's interior recovery. Its parents' signature words are cleanly separate from their children's, which they aren't in real data. So it ranks the variants against each other and does not predict real numbers.

## Pass rule (pre-registered, written before the run)

The baseline is `global` / `start`, the production schedule. A variant goes to a refit (exp 0195) if, over 3 seeds, it does at least one of these:

- raises `interior_recovery` by more than 2 seed standard deviations of the baseline;
- lowers `background_leak` by more than 2 seed standard deviations of the baseline.

It must also not lower `leaf_recovery` by more than 1 seed standard deviation of the baseline.

At most two variants go to a refit. If more than two pass, take the two with the largest interior-recovery gain, then the largest leak reduction. If none pass, 0195 records "no refit" and the reason.

`dead_blocks`, and the split of interior recovery into interior nodes with and without labelled documents of their own, are read as supporting evidence. They do not enter the rule.

## Run

From CHARMPheno, after the re-vendor:

```bash
PYTHONPATH=spark-vi .venv/bin/python spark-vi/examples/dag_gated_schedule_sim.py
```

## Run log

- 2026-12-25: pass rule written and committed before the simulator's first full run.
- 2026-12-25: first full run, from the spark-vi branch `claude/gate-schedule-options`
  at f43f238. It took 343 s: 3 seeds × 6 variants, about 19 s a fit. The hardening
  commit 8a9049f (it asserts no planted node is dropped, and averages leak only over
  rows with data) reproduces seed 0 global/start bit for bit.

## Simulator

- **The DAG.** There are 19 nodes, with roots A and B and height up to 3. One node
  has two parents. Each node has 5 signature words, and there are 30 background
  words at Zipf rates (exponent 1.0), so V = 125.
- **Documents.** There are 4,000 documents:
  - 10% unlabelled;
  - 15% labelled at two unrelated nodes;
  - 30% of the labelled ones labelled only at interior nodes on the middle levels.
- **Node sizes.** One interior node has about 440 documents. Its two children are
  just above the node-set threshold, at 22 and 25 documents. The roots and one
  level-2 node have no documents of their own.
- **Fit.** Minibatch (subsampling 0.1, τ₀ 64, κ 0.51), 120 iterations, warm 4,
  n_bg 3, tpn 1, α 0.5, η = 1/V. The open seed is balanced, with leaf seeds.
- **Pairing.** All six variants share each seed's corpus.

The metrics:

- **Recovery:** the mean share of a node's 5 planted words among its block's top 5,
  reported for leaves and for interior nodes. Interior nodes are also split into
  those with labelled documents of their own (own) and those without (no own).
- **Background leak:** the mean share of a node block's data mass (λ − η) on the 30
  background words.
- **Dead blocks:** node blocks with data mass < 1.

## Results

Mean ± sd over 3 seeds:

| variant | leaf | interior | interior, own | interior, no own | background leak | dead |
|---|--:|--:|--:|--:|--:|--:|
| global / start (baseline) | 0.919 ± 0.013 | 0.787 ± 0.012 | 0.848 ± 0.016 | 0.644 ± 0.038 | 0.300 ± 0.002 | 0 |
| global / after_leaves | 0.933 ± 0.022 | 0.840 ± 0.040 | 0.886 ± 0.029 | 0.733 ± 0.067 | 0.273 ± 0.004 | 0 |
| global / last | 0.926 ± 0.013 | 0.827 ± 0.061 | 0.848 ± 0.044 | 0.778 ± 0.102 | 0.284 ± 0.003 | 0 |
| block / start | 0.919 ± 0.013 | 0.800 ± 0.000 | 0.857 ± 0.000 | 0.667 ± 0.000 | 0.297 ± 0.002 | 0 |
| block / after_leaves | 0.933 ± 0.022 | 0.853 ± 0.046 | 0.905 ± 0.044 | 0.733 ± 0.067 | 0.270 ± 0.004 | 0 |
| block / last | 0.941 ± 0.013 | 0.840 ± 0.080 | 0.867 ± 0.072 | 0.778 ± 0.102 | 0.278 ± 0.004 | 0 |

Paired difference from the baseline (per seed, then mean ± sd):

| variant | leaf | interior | interior, own | interior, no own | background leak |
|---|--:|--:|--:|--:|--:|
| global / after_leaves | +0.015 ± 0.013 | +0.053 ± 0.042 | +0.038 ± 0.044 | +0.089 ± 0.038 | −0.026 ± 0.003 |
| global / last | +0.007 ± 0.026 | +0.040 ± 0.060 | +0.000 ± 0.057 | +0.133 ± 0.067 | −0.016 ± 0.001 |
| block / start | +0.000 ± 0.000 | +0.013 ± 0.012 | +0.010 ± 0.016 | +0.022 ± 0.038 | −0.003 ± 0.001 |
| block / after_leaves | +0.015 ± 0.013 | +0.067 ± 0.042 | +0.057 ± 0.049 | +0.089 ± 0.038 | −0.029 ± 0.003 |
| block / last | +0.022 ± 0.022 | +0.053 ± 0.081 | +0.019 ± 0.087 | +0.133 ± 0.067 | −0.022 ± 0.002 |

### Against the pass rule

The baseline's seed sds are 0.012 (interior), 0.002 (leak) and 0.013 (leaf). So a variant passes if:

- interior recovery rises by more than 0.024, or leak falls by more than 0.004;
- and leaf recovery falls by no more than 0.013.

| variant | interior > +0.024 | leak < −0.004 | leaf ≥ −0.013 | verdict |
|---|:-:|:-:|:-:|---|
| global / after_leaves | yes (+0.053) | yes | yes | pass |
| global / last | yes (+0.040) | yes | yes | pass |
| block / start | no (+0.013) | no (−0.003) | yes | fail |
| block / after_leaves | yes (+0.067) | yes | yes | pass |
| block / last | yes (+0.053) | yes | yes | pass |

Four variants pass. The tie-break sends at most two to the refit, ranked by interior gain:

1. **block / after_leaves** has the largest gain, +0.067.
2. **global / after_leaves** ties block / last at +0.053, and wins on leak (−0.026 against −0.022).

This pair isolates the clock's effect, given a background that opens after the leaves.

### Reading

- **Opening the background later is the effect; the per-block clock alone is not.**
  - block / start leaves every leaf row as the baseline has it (designed: leaf blocks open at iteration 0, so their clock is the global one). Its interior gain is one planted word in about 80.
  - Every late-background variant lowers background leak in every seed.
  - The gain is largest at interior nodes with no documents of their own: +0.09 to +0.13, a shift of 0.3 to 0.4 planted words per such node.
  - Leaves don't lose words.
- **Caveat: noise.** The rule measures against the baseline's seed sd, which is small because recovery moves in steps of one planted word (0.02 for interior recovery). The paired-difference sds are 0.04 to 0.08, so the interior gains are only about 1 to 1.6 paired sd. The leak reduction is clear on either measure (8 to 16 paired sd).
- **Caveat: two things change together.** A late background opens with a seed of the corpus word counts, while the baseline's background rows keep their random start. The late-background gains can't yet be credited to timing alone.
- **Caveat: dead blocks.** No block died in any fit, threshold children included, so this measure doesn't separate the variants here. The design was not tuned to make blocks die, since that would bias the pre-registered decision.
- **Caveat: the simulator's design.** Parents' signature words are disjoint from their children's, so every variant's interior recovery is flattered (see Why).

~~**Decision:** exp 0195 refits block / after_leaves and global / after_leaves against 0190.~~

**Decision held (maintainer, 2026-12-26).** No refit is chosen yet. A better simulator comes first,
together with a look at how a newly opened block competes with common words. Under
`last`, parents open seeded with their documents' mean, which is mostly common words, and no
background is there to take them. That may be what `after_leaves` is compensating for.
These results stand as the first simulator's record.

**Resolved (2026-12-26) by exp [0195](0195-realistic-gate-schedule-simulator.md): no refit.**
On a realistic simulated world, no timing or seed rule beats `start` + `balanced`.
`after_leaves` vs `start` is a tiny trade, and `last` is worse. This first simulator's
leakage gain did not survive realistic common-code overlap.
