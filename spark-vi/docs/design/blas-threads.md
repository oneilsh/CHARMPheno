# BLAS threads

## Context

Every model's E-step is many small per-document matrix operations: the LDA-family
CAVI's products over a document's distinct terms, the STM's $K \times K$ Laplace
solves. Parallelism comes from running many documents at once, in Spark tasks or in
`LocalRunner`'s worker processes. A multithreaded BLAS also splits each small
operation across threads, and when several E-step workers share a machine those
threads only contend.

Measured on cloud Spark workers (OpenBLAS 0.3.25, 4 vCPUs, every core busy) with the
thread variables removed: the DAG-gated CAVI ran 4.1 to 4.8 times slower at 150
distinct terms per document. An STM E-step on a loaded 4-core machine ran about 30
times slower.

Some cluster images set `OMP_NUM_THREADS=1` for their workers; a laptop, a plain Spark
install or `LocalRunner` may not. OpenBLAS and MKL read those variables once, when
NumPy loads, so a library cannot set them for a process that has already imported
NumPy.

## Decision

`VIConfig.blas_threads`, default 1 (`None` leaves the BLAS alone), limits the BLAS
thread pools around `local_update`: in `VIRunner`'s tasks, in `LocalRunner`'s serial
path and forked workers, and around `LocalRunner.transform`. The limit is applied with
`threadpoolctl` (`spark_vi.core.threads.blas_threads`), which changes the running
pools and restores the previous limits on exit, so the driver's M-step keeps the
BLAS's own setting.

`threadpoolctl` is a required dependency: small, pure Python, BSD-3-licensed. Under a
`--py-files` deployment whose environment lacks it, the limit is skipped with one
warning rather than an import error.

## Alternatives considered

- **Set `OMP_NUM_THREADS` from the library.** It has no effect once NumPy is loaded.
- **Document the variables and leave them to users.** The slowdown is silent and
  large.
- **`threadpoolctl` as an optional extra.** Most users would not install it and would
  lose the speedup without knowing.
- **All cores per worker when `LocalRunner` runs one process.** Gained nothing
  measurable for per-document operations; one default is simpler.

## Consequences

- E-steps no longer depend on the environment's thread variables. Fitted values change
  only at the level of floating-point summation order, which a BLAS's thread count
  affects.
- `transform` UDFs on Spark are not limited: Spark sets `OMP_NUM_THREADS` for its
  Python workers, and a per-row limit would cost more than it saves.
- The driver-side M-step, which handles whole $(K, V)$ arrays, still uses every thread
  the BLAS allows.
