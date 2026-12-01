# spark-vi

**Stochastic variational inference on Spark, with an in-memory engine under the same
model contract.**

!!! warning "Under active development"
    This is a pre-release (0.2.0.dev1). The API may change before 0.2.0, and some
    models are still being validated against reference implementations: see the
    notes on the [HDP](models/hdp.md) and [STM](models/stm.md) pages.

spark-vi fits Bayesian models by stochastic variational inference (SVI; Hoffman, Blei,
Wang and Paisley, 2013). A model is written once, as a `VIModel` with an E-step
(`local_update`) and an M-step (`update_global`). That one model then runs:

- on a **Spark cluster** (`VIRunner`): the E-step runs on the executors, partition by
  partition, and the statistics are tree-reduced to the driver;
- **in memory** (`LocalRunner`): the same E-step, serially or in forked worker
  processes, for corpora that fit on one machine.

Both engines drive the same loop: the step-size schedule, minibatch sampling,
checkpoints and resume, the ELBO trace. So a fit moves between a laptop and a cluster
without changing the model.

## What ships with it

| model | what | MLlib stage |
|---|---|---|
| [LDA](models/lda.md) | latent Dirichlet allocation, online variational Bayes | `OnlineLDAEstimator` |
| [HDP](models/hdp.md) | the hierarchical Dirichlet process topic model (online) | `OnlineHDPEstimator` |
| [STM](models/stm.md) | the structural topic model: document covariates drive topic prevalence | `OnlineSTMEstimator` |
| [DAG-gated LDA](models/dag-gated.md) | LDA whose topics are tied to the nodes of a label DAG | `DagGatedLDAEstimator` |

Each model also has an MLlib `Estimator` / `Model` stage: DataFrames in and out, Params,
`save` / `load`, and use inside a `Pipeline`.

## Where to go next

- [Getting started](getting-started.md): install, then a first fit in memory and on Spark.
- [Concepts](concepts/model-contract.md): the model contract, the engines, the training
  loop, persistence, performance.
- [API reference](api/core.md).
- [Design notes](design/README.md): why the package is built the way it is.
