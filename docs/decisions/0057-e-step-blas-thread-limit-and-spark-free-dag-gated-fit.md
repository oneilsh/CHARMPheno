# 0057 — One BLAS thread per E-step worker by default, and a DAG-gated fit with no Spark

**Status:** Accepted
**Date:** 2026-11-30

## Context

Split scoping report WP6. Every model's E-step is many small per-document matrix
operations, and parallelism comes from running many documents at once (Spark
partitions, LocalRunner's forked processes). A multithreaded BLAS splits even those
small operations, so workers sharing a machine contend. Measured 2026-11-25:
- With the thread variables removed on our Dataproc workers (OpenBLAS 0.3.25, 4 vCPUs,
  every core busy), the DAG-gated CAVI ran 4.1-4.8x slower at 150 distinct codes per
  document.
- An STM E-step on a loaded 4-core box ran about 30x slower.

Our clusters happen to set `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` in the
workers' environment; a laptop, a plain Spark install or LocalRunner may not, and
those variables cannot be set once numpy is loaded.

Separately, the DAG-gated estimator's `engine="local"` still ran its leaves-first seed
pass on Spark: `gate_open_seed_counts` only accepted an RDD. So a leaves-first
DAG-gated fit always needed a SparkSession, even with the documents in memory.

## Decision

1. `VIConfig.blas_threads` (default 1; None leaves the BLAS alone).
   - It caps the BLAS pools around `local_update` in VIRunner's tasks, LocalRunner's
     serial and forked workers, and around `LocalRunner.transform`.
   - The cap is applied with `threadpoolctl`, a new required dependency: small, pure
     Python, BSD-3.
   - The previous limits are restored on exit, so the driver's M-step keeps the
     BLAS's own setting.
   - Under a `--py-files` deployment that lacks `threadpoolctl`, it warns once and
     runs uncapped.
2. The seed pass runs over an RDD or an in-memory iterable of documents.
   - Both use the same accumulation functions (`gated_init`).
   - `leaves_first_seeds` returns the `(open_seed, init_seed)` pair that
     `set_gate_schedule` takes; the estimator uses it too.
   - With `engine="local"`, the estimator collects the documents once, then reads
     that list for the seed pass, the α histogram and the fit.
3. A plain-Python recipe is tested end to end in a fresh interpreter with no
   SparkContext started: `fit_node_set`, `NodeSet.frontier`, `DagLayout`,
   `leaves_first_seeds`, then `LocalRunner` over `DagGatedOnlineLDA`.

## Alternatives considered

- **Set `OMP_NUM_THREADS` from the library:** it has no effect once numpy is loaded.
- **Document the variables and leave it to users:** the loss is silent and large.
- **`threadpoolctl` as an optional extra:** most users would not install it and would
  silently lose the 4x.
- **Default to all cores per worker when LocalRunner runs one process:** this gained
  nothing measurable for the per-document operations, and one default is simpler.
- **Make `spark_vi.core` import pyspark lazily, so `pyspark` is not even imported:**
  pyspark is a declared dependency and importing it starts nothing; not worth an API
  change.

## Consequences

- E-steps no longer depend on the environment's thread variables. Fits change only
  at the level of floating-point summation order, which a BLAS's thread count
  affects.
- `transform` UDFs on Spark are not capped. Spark sets `OMP_NUM_THREADS` for its
  Python workers, and a per-row cap would cost more than it saves.
- On the estimator's local engine, the seed and the α histogram are computed from
  the same documents as before and give the same result (the integer counts sum
  exactly). Only the extra Spark passes are gone.
- The estimator itself still takes a Spark DataFrame; the Spark-free path is the
  engine-level recipe, to be documented with the tutorials (WP8).
