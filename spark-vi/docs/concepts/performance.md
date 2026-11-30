# Performance

## BLAS threads

The E-step of every model is many small matrix operations per document. A
multithreaded BLAS (OpenBLAS, MKL) splits even these across threads. When several
E-step workers share a machine (Spark tasks on one executor, LocalRunner's forked
processes), those threads only contend. Measured with all cores per worker on 4-vCPU
Spark workers: the DAG-gated E-step ran about 4x slower, and an STM E-step on a loaded
4-core machine about 30x slower.

`VIConfig.blas_threads` (default 1) caps the BLAS pools around each worker's
`local_update`, using `threadpoolctl`, and restores them afterwards. The driver's
M-step keeps the BLAS's own setting. Set it to `None` to leave the BLAS alone. The cap
does not depend on `OMP_NUM_THREADS`, which a library cannot change once numpy is
loaded. See the design note on [BLAS threads](../design/blas-threads.md).

## Broadcasts and large tables

Each iteration ships `broadcast_params` to the workers once and destroys the broadcast
when the iteration's action is done, so long fits do not accumulate broadcast files on
the driver's disk. Scoring tables too large to broadcast efficiently (the DAG-gated
model's \(K \times V\) table at scale) are shipped instead as memory-mapped `.npy` files,
one copy per executor rather than one per Python worker. See the design note on
[broadcasts](../design/broadcasts.md).

## Engine choice

LocalRunner avoids Spark's per-iteration overhead and is the faster engine when the
corpus fits in memory and the machine has enough cores for the E-step. A Spark cluster
wins when the E-step's compute dominates and there are many more executor cores than
one machine has. See [two engines](engines.md).

## Minibatches

A minibatch fit's iteration costs about `mini_batch_fraction` of a full pass. More
iterations at a smaller fraction usually reach a given ELBO faster than fewer full
passes, which is the point of SVI. The schedule's \(\tau_0\) and \(\kappa\) matter more
the smaller the batch.
