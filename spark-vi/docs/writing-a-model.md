# Writing your own model

This page builds a model from scratch on the [model contract](concepts/model-contract.md)
and fits it with both engines. The model is a **mixture of unigrams**: each document
belongs to one of \(K\) clusters, and every word of a document in cluster \(k\) is
drawn from that cluster's word distribution \(\beta_k\). It is small and conditionally
conjugate, and it uses every part of the contract. The complete file is
[`examples/mixture_of_unigrams.py`](https://github.com/oneilsh/spark-vi/blob/main/examples/mixture_of_unigrams.py),
and `tests/test_example_mixture.py` runs the checks described at the end.

## The model and its variational family

\[
\pi \sim \mathrm{Dir}(\alpha_0),\quad
\beta_k \sim \mathrm{Dir}(\eta),\quad
z_d \sim \mathrm{Cat}(\pi),\quad
w_{dn} \mid z_d \sim \mathrm{Cat}(\beta_{z_d}).
\]

Mean field: \(q(\pi) = \mathrm{Dir}(a)\), \(q(\beta_k) = \mathrm{Dir}(\lambda_k)\),
\(q(z_d) = \mathrm{Cat}(r_d)\). The global parameters are \(a\) (length \(K\)) and
\(\lambda\) (\(K \times V\)); the local ones are each document's responsibilities
\(r_d\).

**E-step** (per document, with \(n_{dw}\) the count of word \(w\)):

\[
\log r_{dk} = E[\log \pi_k] + \sum_w n_{dw}\, E[\log \beta_{kw}] + \text{const},
\]

with \(E[\log \pi_k] = \psi(a_k) - \psi(\sum_j a_j)\) and likewise for \(\beta\).

**Sufficient statistics**, additive over documents: the expected number of documents
per cluster, \(N_k = \sum_d r_{dk}\), and the expected word counts per cluster,
\(M_{kw} = \sum_d r_{dk} n_{dw}\).

**Global update.** The optimal \(q\) given the responsibilities is
\(a^\star = \alpha_0 + N\) and \(\lambda^\star = \eta + M\). SVI steps toward the estimate
of it from the (rescaled) statistics:
\(a \leftarrow (1-\rho)\,a + \rho\,(\alpha_0 + N)\), and the same for \(\lambda\).

**ELBO.** Per document, \(\sum_k r_{dk}(\ell_{dk} - \log r_{dk}) = \log\sum_k e^{\ell_{dk}}\),
where \(\ell_{dk}\) is the unnormalized log responsibility. So the document terms are
one log-sum-exp per document, accumulated in the E-step. The rest is the two Dirichlet
KL divergences, computed once on the driver.

## The code

```python
--8<-- "examples/mixture_of_unigrams.py:model"
```

How each method maps to the contract:

- **`initialize_global`** returns the starting globals as a dict of arrays. Random
  \(\lambda\) breaks the symmetry between clusters; with identical clusters, every
  responsibility would stay uniform.
- **`broadcast_params`** computes \(E[\log\pi]\) and \(E[\log\beta]\) once per
  iteration on the driver. The engines ship this, rather than the raw globals, to every
  E-step, so the digamma over \(K \times V\) runs once per iteration, not once per
  partition.
- **`local_update`** sees an iterator over one partition's rows and returns
  statistics for those rows only. It doesn't know the corpus size, the batch size or
  the step size: the loop rescales the statistics and chooses \(\rho\). The ELBO's
  per-document terms go in as one more statistic, `doc_elbo`. That is the pattern for
  any ELBO term that needs local state.
- **`update_global`** receives `target_stats` already rescaled to the corpus, adds the
  prior and takes the damped step. The same code serves minibatch and full-batch fits.
- **`compute_elbo`** gets the raw (not rescaled) statistics and adds the global KL
  terms. In full batch it is the exact ELBO; with minibatches it is a noisy estimate.
- **`infer_local`** gives one row's responsibilities under fixed globals; the engines'
  `transform` calls it.

The default `combine_stats` adds the statistics key by key, which is right here because
every statistic is a sum over documents.

## Fitting it

```python
--8<-- "examples/mixture_of_unigrams.py:fit"
```

With no `mini_batch_fraction` the fit is full batch: each iteration is one round of
variational EM at \(\rho = 1\), and it stops when the ELBO stops improving. For a large
corpus, set `mini_batch_fraction` and the step-size schedule (see
[the training loop](concepts/training.md)); the model does not change. On Spark, the
same model goes to `VIRunner` with a cached RDD of the same rows:

```python
from pyspark import StorageLevel
from spark_vi.core import VIRunner

rdd = spark.sparkContext.parallelize(docs, 8).persist(StorageLevel.MEMORY_AND_DISK)
rdd.count()
result = VIRunner(MixtureOfUnigrams(K=4, vocab_size=40, random_seed=0),
                  VIConfig(max_iterations=30)).fit(rdd)
```

## Checking a new model

`tests/test_example_mixture.py` runs the three checks worth writing for any new
model:

1. **The full-batch ELBO never decreases.** Each full-batch iteration is a
   coordinate-ascent step, so a drop means a wrong statistic, prior term or ELBO term.
   This catches most derivation errors.
2. **It recovers a planted model.** Simulate from the generative process and check that
   the fit finds what was planted.
3. **The statistics don't depend on how the rows are split**, and the two engines give
   the same full-batch fit. `local_update` over two chunks, merged with
   `combine_stats`, must equal one pass over all rows; and `VIRunner` on an RDD must
   match `LocalRunner` up to floating-point summation order. This is what makes the
   model safe to run on Spark.

## Beyond this example

- **Statistics that aren't plain arrays:** override `combine_stats` (the DAG-gated
  model's row-sparse statistics are an example).
- **Large per-iteration tables:** keep them in `global_params`, or compute them in
  `broadcast_params`; never store arrays on the model object, which is pickled into
  every Spark task.
- **Randomness in the E-step:** seed it from the row's content, so the result doesn't
  depend on partitioning.
- **An MLlib stage:** the shims in `spark_vi.mllib` show the pattern: Params, a
  `_fit` that builds the model and a `VIConfig` and calls `VIRunner`, and a `Model`
  whose persistence is `_ResultStagePersistence`. See the design note on
  [MLlib stages](design/mllib-stages.md).
