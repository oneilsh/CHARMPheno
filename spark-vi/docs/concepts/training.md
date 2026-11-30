# The training loop

Both engines run `spark_vi.core.loop.run_svi_loop`, configured by `VIConfig`:

```python
VIConfig(
    max_iterations=100,
    learning_rate_tau0=1.0,        # tau0
    learning_rate_kappa=0.7,       # kappa
    convergence_tol=1e-4,          # full batch only
    mini_batch_fraction=None,      # None: full batch
    sample_with_replacement=True,
    random_seed=None,
    checkpoint_interval=None,
    checkpoint_dir=None,
    blas_threads=1,
)
```

## Minibatch and full batch

With `mini_batch_fraction=f`, each iteration samples about \(fD\) of the \(D\) rows.
The aggregated statistics are multiplied by \(D / |B_t|\), the realized batch size, so
`update_global` sees an estimate of the full-corpus statistics. The step size follows
the Robbins-Monro schedule

\[
\rho_t = (\tau_0 + t)^{-\kappa}, \qquad t = 1, 2, \ldots
\]

which converges for \(\kappa \in (0.5, 1]\). A larger \(\tau_0\) damps the first,
noisiest steps. A minibatch fit runs `max_iterations`: a two-point ELBO test is too
noisy to stop on.

With `mini_batch_fraction=None`, every iteration uses every row and steps at
\(\rho = 1\): batch variational EM. A decaying step there would freeze the parameters
short of the fixed point. A full-batch fit stops early when the relative ELBO change
falls below `convergence_tol`.

## The ELBO trace and diagnostics

Each iteration records the model's ELBO (or estimate) in `result.elbo_trace`. A model's
`iteration_diagnostics` adds named per-iteration traces, saved with the result. The
`on_iteration(iteration, global_params, elbo_trace)` callback runs after each step:
use it for custom logging or early inspection.

## Reproducibility

`random_seed` seeds the stream of per-iteration sample seeds, so a given engine and
seed draw the same batches. Spark's partitioning can still change floating-point
summation order, so Spark fits are reproducible up to rounding.

## Checkpoints and resume

With `checkpoint_interval=n` and `checkpoint_dir`, the loop saves the current result
every \(n\) iterations; see [saving, checkpoints and resume](persistence.md).
`fit(..., resume_from=dir)` continues from a checkpoint: the step-size counter, the
sample-seed stream and the traces all continue, so a checkpoint plus a resume is the
same fit as an uninterrupted one. `max_iterations` then counts the additional
iterations.
