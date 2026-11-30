# Two engines

`VIRunner` and `LocalRunner` fit the same `VIModel` through the same training loop
(`spark_vi.core.loop.run_svi_loop`). They differ only in how one E-step is computed.

## VIRunner: Spark

```python
VIRunner(model, config).fit(rdd, data_summary=None, resume_from=None, on_iteration=None)
```

Each iteration:

1. draws the minibatch with `RDD.sample` (or uses the whole RDD in full batch);
2. broadcasts `model.broadcast_params(global_params)`;
3. runs `local_update` in `mapPartitions` and merges the partitions' statistics with a
   `treeReduce(combine_stats)`, so the driver receives one merged dict;
4. hands the statistics to the loop, which rescales them and calls `update_global`.

The input RDD must be cached and materialized before `fit` (`persist()`, then an
action such as `count()`): SVI passes over it every iteration, and an uncached RDD
would recompute its whole lineage each time. `fit` refuses an RDD that is not in
Spark's storage. Actions are retried if executors are lost, and each
iteration's broadcast is destroyed once its action has finished.

## LocalRunner: in memory

```python
LocalRunner(model, config, chunk_size=None, processes=1).fit(rows, ...)
```

`rows` is any Python sequence of the rows `local_update` expects. Each iteration draws
the minibatch the way `RDD.sample` does: each row independently, Poisson copies with
replacement or Bernoulli without. It splits the batch into chunks, the in-memory
analogue of partitions. With `processes > 1` (Linux), the chunks run in forked
worker processes that share the model and the corpus copy-on-write, so nothing large is
pickled to them.

LocalRunner pays off when the corpus fits in one machine's memory and a Spark
iteration is mostly overhead: shipping the parameters, scheduling, merging. With many
executor cores and an expensive E-step, Spark's parallelism usually wins.

## How closely they agree

The two engines run the same model, schedule and sampling law, but with different
random streams and partition orders. A minibatch fit on one engine therefore agrees with
the other **in distribution**, not bit for bit. A full-batch fit
(`mini_batch_fraction=None`) agrees up to floating-point summation order, and a test
checks exactly that.

The MLlib stages use `VIRunner`, except `DagGatedLDAEstimator(engine="local")`, which
collects the training documents to the driver once and fits with `LocalRunner`.
