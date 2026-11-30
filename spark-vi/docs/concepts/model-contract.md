# The model contract

Every model in spark-vi is a subclass of `spark_vi.core.VIModel`. The engines know
nothing about any particular model: they call these methods and move the results
around.

## The variational picture

The models are conditionally conjugate exponential-family models with **global**
latent variables \(\beta\) (shared by all rows, e.g. the topics) and **local** latent
variables \(z_d\) (one set per row, e.g. a document's topic proportions and word
assignments). Mean-field variational inference approximates the posterior by
\(q(\beta \mid \lambda) \prod_d q(z_d \mid \phi_d)\). In such models the optimal
global parameter, given the local ones, has the form

\[
\lambda^\star = \eta + \sum_d t(x_d, \phi_d),
\]

a prior plus a sum over rows of sufficient statistics. Stochastic variational inference
(Hoffman et al., 2013) estimates that sum from a sample of rows, rescaled to the corpus
size, and takes a step toward it:

\[
\lambda_{t+1} = (1 - \rho_t)\,\lambda_t + \rho_t\,\hat\lambda_t,
\qquad
\hat\lambda_t = \eta + \frac{D}{|B_t|} \sum_{d \in B_t} t(x_d, \phi_d).
\]

This step is a natural-gradient step on the ELBO. With \(\rho_t = 1\) on the full
corpus it is one round of batch variational EM.

## The methods

| method | where it runs | what it does |
|---|---|---|
| `initialize_global(data_summary)` | driver | starting global parameters, a dict of arrays |
| `local_update(rows, global_params)` | executors / workers | the E-step over one partition: fit each row's local parameters and return additive sufficient statistics |
| `combine_stats(a, b)` | anywhere | merge two statistics dicts; must be associative and commutative (default: add key by key) |
| `update_global(global_params, target_stats, learning_rate)` | driver | the M-step: from statistics already rescaled to the corpus, take one step of size \(\rho_t\) |
| `compute_elbo(global_params, aggregated_stats)` | driver | optional; the ELBO, or an estimate, for the trace |

The first three of `initialize_global`, `local_update` and `update_global` are required;
the rest have working defaults. Optional hooks:

- `broadcast_params(global_params)`: what the E-step needs, computed once per iteration
  on the driver and shipped to the workers. Default: the global parameters themselves.
  The topic models ship \(\exp E[\log \beta]\) instead of \(\lambda\).
- `infer_local(row, global_params)`: per-row inference under fixed globals, used by
  `transform`. It must be a pure function of its arguments.
- `has_converged`, `iteration_summary`, `iteration_diagnostics`, `get_metadata`: the
  stopping rule, the log line, per-iteration traces, and what the saved result records.

`local_update` returns statistics for its rows only; the loop does the rescaling. So the
same `local_update` serves full-batch and minibatch fits, and both engines.

## Rules a model must keep

- **Additive statistics.** `combine_stats` must not depend on how the rows were split:
  Spark's partitions and LocalRunner's chunks are different splits of the same rows.
- **Small model objects.** The model instance is pickled into every Spark task. Keep
  array-shaped state in `global_params` (shipped once per iteration), not on `self`.
- **Determinism where you want it.** A model that draws random numbers in `local_update`
  should seed them from the row's content, so the result does not depend on how rows
  are grouped.

A guide to writing a model of your own, with a worked example, is planned for these
docs. Until then, `spark_vi.models.topic.CountingModel` is the smallest complete model
(a coin-flip posterior), and `OnlineLDA` the reference topic model.
