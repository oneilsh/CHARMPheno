# Two engines, one model contract

## Context

spark-vi fits models by stochastic variational inference (SVI). Every model it
supports has the same shape: global variational parameters, per-row local latent
variables, and sufficient statistics that add across rows. Two costs shaped how the
package runs such a model. A Spark cluster takes time to start and money to run, yet
many corpora fit in the memory of one large machine. And when two code paths run the
same algorithm, they drift apart unless one of them is the other.

## Decision

**One contract.** A model subclasses `VIModel` and implements
`initialize_global`, `local_update` (rows to sufficient statistics), `combine_stats`
(associative and commutative), `update_global` (one damped step toward a target) and
optionally `compute_elbo`. Optional hooks have working defaults:
`broadcast_params` (what the E-step needs, computed once per iteration on the driver;
the topic models ship $\exp(E[\log\beta])$ rather than $\lambda$, as MLlib's online LDA
does), `get_metadata` and `iteration_diagnostics` (see [persistence](persistence.md)),
and `infer_local(row, global_params)` for per-row inference under fixed globals. The
default `infer_local` raises `NotImplementedError` naming the class, so calling
`transform` on a model without local latents fails loudly instead of returning
`None`. `infer_local` is a pure function of its arguments, which is what keeps the
MLlib transforms thin wrappers.

**One loop.** `spark_vi.core.loop.run_svi_loop` holds the step-size schedule, the
rescaling of minibatch statistics, the ELBO trace, diagnostics, checkpoints, resume
and the stopping rule ([minibatch sampling](minibatch-sampling.md)). An engine
supplies only the E-step: given the current globals and a sample seed, return the
aggregated statistics and the batch size. The loop is pure Python and NumPy.

**Two engines.**
- `VIRunner` (Spark): `RDD.sample`, a broadcast of `broadcast_params`,
  `mapPartitions(local_update)` and a `treeReduce(combine_stats)`.
- `LocalRunner` (in memory): draws each minibatch the way `RDD.sample` does (each row
  independently: Poisson copies with replacement, Bernoulli without), splits it into
  chunks, and runs the chunks serially or in forked worker processes that share the
  model and the corpus copy-on-write.

The fidelity target is agreement *in distribution*: same schedule, same model, same
sampling law, different random streams and partition order. A full-batch fit agrees
with Spark up to floating-point summation order. One slow test fits the same small
synthetic corpus with both engines and compares the fitted statistics; the unit tier
does not run Spark.

**Scope.** spark-vi holds variational inference and the intrinsic evaluation of its
models (coherence, held-out predictive likelihood). Supervised readouts, such as
per-label classifiers fitted on document-topic proportions and the ranking metrics
that score them, belong to the application that uses them, not to this package.

## Alternatives considered

- **A local engine that runs full batch only.** Quicker to build, but it would not be
  the same algorithm, so its results would not transfer to a Spark fit.
- **Each engine with its own loop.** Simpler at first, but every fix to scheduling,
  checkpointing or resume would have to land twice.
- **Supervised readout heads inside spark-vi.** They are regularized logistic
  regression, not variational inference, and only one application used them.

## Consequences

- Any state a model's schedule needs (for example, the DAG-gated model's gate round)
  must ride `global_params`, so both engines advance it identically and a resumed fit
  continues it.
- `LocalRunner` forks only on Linux; elsewhere, or with one chunk, it runs serially.
  With several processes, each chunk is seeded from the parent's NumPy stream, so a
  model with content-seeded randomness gives the same fit as one process for a given
  chunk size.
- The MLlib estimators take a Spark DataFrame. The Spark-free path is the engine
  level: build the rows, then call `LocalRunner.fit` (the
  [DAG-gated model](dag-gated.md) also offers `engine="local"` on its estimator).
