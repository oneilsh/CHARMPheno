# Minibatch sampling

## Context

Stochastic variational inference (Hoffman, Blei, Wang and Paisley, 2013) takes a
noisy natural-gradient step on each iteration from a fresh random sample of the
corpus, with a Robbins-Monro step size $\rho_t = (\tau_0 + t)^{-\kappa}$. Processing
the whole corpus on every iteration does not scale, and a decaying step applied to
full-batch updates freezes the parameters before they converge. Spark MLlib's
`OnlineLDAOptimizer` is the reference for doing this on Spark.

## Decision

`VIConfig` carries `mini_batch_fraction` (`None` means full batch),
`sample_with_replacement` (default `True`) and `random_seed`. In minibatch mode each
iteration:

1. draws a batch with `RDD.sample(withReplacement, fraction, seed)`, persisted at
   `MEMORY_AND_DISK` so the count and the E-step do not recompute the sample;
2. counts it; an empty batch leaves the parameters unchanged, but the iteration still
   counts and records a NaN ELBO, so every trace has one entry per iteration;
3. aggregates the batch's sufficient statistics and multiplies them by
   `corpus_size / batch_size`, where `corpus_size` is counted once at the start of the
   fit;
4. passes the rescaled statistics to `update_global` as `target_stats`, and the raw
   ones to `compute_elbo`, whose data terms describe the observed batch;
5. unpersists the batch.

The per-iteration seeds come from one `random.Random(random_seed)`, drawn by the
shared loop so both [engines](two-engines.md) consume the same seed stream; a resumed
fit skips the seeds already used, so checkpoint plus resume draws the same batches as
one uninterrupted fit. The model sees only `target_stats`; it never handles the
scaling.

The step size is $\rho_t = (\tau_0 + t + 1)^{-\kappa}$ with $t$ counted from 0
(Hoffman et al. count from 1; the two forms agree), defaults $\tau_0 = 1$,
$\kappa = 0.7$. **A full-batch fit steps at $\rho = 1$**: batch variational EM. With the
whole corpus each iteration, the target is a deterministic function $T$ of the current
parameters, so a decaying $\rho_t$ moves them by $\rho_t \lVert T(\text{old}) -
\text{old}\rVert$ and stalls them short of the fixed point; the relative-ELBO stopping
test then fires on the shrinking step rather than on convergence.

**Only full-batch fits stop early.** A minibatch ELBO is computed on a random
subsample, and its iteration-to-iteration noise makes a two-point relative-change test
fire on chance closeness. Minibatch fits run `max_iterations`, as MLlib's online LDA
does.

Each Spark action in the E-step runs under `retry_spark_action`, which retries
failures caused by lost executors and fails fast on errors a retry cannot fix. The
sample is a pure function of the input RDD and the seed, so a retry that recomputes
lost partitions draws the same batch. The input RDD must be cached: the runner checks
for cached partitions at the start of the fit and refuses otherwise, because an
uncached input recomputes its whole upstream lineage on every iteration.

## Alternatives considered

- **Scale by `1 / fraction`.** Unbiased without a count, but the realized batch size
  has lower variance and matches MLlib; one count of a cached batch is cheap.
- **Sampling without replacement, or epoch traversal.** With-replacement sampling
  gives the independent draws the Robbins-Monro argument assumes and matches MLlib.
- **Pass `corpus_size` and `batch_size` to `update_global`.** Every model would have
  to implement the same scaling.
- **A decaying step in full batch, with a smaller $\kappa$.** Still stalls at a finite
  budget; $\rho = 1$ is the batch-EM fixed-point iteration.

## Consequences

- Runs are random by default. A fixed `random_seed` makes them reproducible up to
  floating-point variation from partition order.
- Models that learn hyperparameters by Newton steps (concentration parameters) apply
  the same $\rho$, so a full-batch fit takes an undamped Newton step.
- `mini_batch_fraction=1.0` is still a random sample, not the full batch, and gets no
  early stopping; pass `None` for full batch.
- In minibatch mode a fit does not stop early; choose `max_iterations` accordingly.
