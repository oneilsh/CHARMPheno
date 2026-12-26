---
id: 194
slug: gate-schedule-simulator
status: running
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

## Results

(pending)
