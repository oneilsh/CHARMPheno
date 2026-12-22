# Development history

spark-vi was developed from April 2026 inside a private research repository for
computational phenotyping on electronic health records, where it was the inference
engine for the topic models of that work. It was separated into a standalone
package in November 2026, and on 1 December 2026 this repository became public with
a single snapshot commit of that code. From then on, spark-vi is developed here in
the open, through issues and pull requests.

The earlier history is not in this repository: its commits were interleaved with the
research project's clinical code and records. The design decisions made along the way
are kept in the [design notes](design/README.md). The milestones below are dated from
the decision records they were ported from.

| date | milestone | design note |
|---|---|---|
| 2026-04-29 | the training loop: minibatch sampling and one result format for checkpoints and fitted models | [minibatch sampling](design/minibatch-sampling.md), [persistence](design/persistence.md) |
| 2026-04-30 | online LDA, then its MLlib Estimator / Model stage (2026-05-04) and concentration optimization (2026-05-05) | [LDA](design/lda.md), [MLlib stages](design/mllib-stages.md) |
| 2026-05-06 | online HDP, with concentration updates (2026-05-07) | [HDP](design/hdp.md) |
| 2026-05-11 | NPMI coherence on held-out documents | [coherence](design/coherence.md) |
| 2026-05-29 | the structural topic model: prevalence covariates, Laplace E-step, stochastic-EM M-step, formula covariates | [STM](design/stm.md), [STM covariates](design/stm-covariates.md) |
| 2026-07-01 | STM topic correlation as a block-wise unit-diagonal Σ | [STM](design/stm.md) |
| 2026-08-30 | per-iteration broadcasts destroyed, not unpersisted (long fits filled the driver's disk) | [broadcasts](design/broadcasts.md) |
| 2026-10-27 | one DAG-gated LDA estimator | [DAG-gated LDA](design/dag-gated.md) |
| 2026-10-28 | two engines (Spark and in-memory) under one model contract | [two engines](design/two-engines.md) |
| 2026-11-23 | DAG node ids are strings; the estimators take a user's DAG and labelled documents directly | [DAG-gated LDA](design/dag-gated.md) |
| 2026-11-24 | the package boundary: supervised readouts move to the application | [two engines](design/two-engines.md) |
| 2026-11-25 | one MLlib persistence for every model, without private pyspark API; STM as an MLlib stage | [MLlib stages](design/mllib-stages.md), [STM covariates](design/stm-covariates.md) |
| 2026-11-30 | BLAS thread limit around the E-step; a DAG-gated fit without Spark; crash-safe saves | [BLAS threads](design/blas-threads.md), [persistence](design/persistence.md) |
| 2026-12-01 | public release 0.2.0.dev0; development continues in this repository | |
| 2026-12-14 | release 0.2.0 | [changelog](changelog.md) |

## How the code is written

Much of the code was written with an AI coding assistant (Claude, by Anthropic),
working to the maintainer's direction. The maintainer set the scope and the design,
made the decisions recorded in the design notes, reviewed the work, and directed the
validation against reference implementations and public data (the `benchmarks/` and
`examples/` folders). Commits carry a `Co-Authored-By` line where the assistant
contributed.
