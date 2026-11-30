# Broadcasts

## Context

Every SVI iteration on Spark ships the current global parameters to the executors.
For a topic model that is a $(K, V)$ table: at $K \approx 3{,}800$ topics over
$V \approx 11{,}600$ terms, about 355 MB per iteration. In PySpark,
`sc.broadcast(value)` makes three copies: a pickled temporary file on the driver's
local disk, a copy in the driver's block manager (spilling to the same disk), and the
executor copies fetched on first use. `unpersist()` frees only the executor copies;
the other two survive until `destroy()` or the end of the SparkContext.

Measured on a long clinical-corpus fit at that size: unpersisting the previous
iteration's broadcast leaked about 355 MB × 2 driver-side copies per iteration, about
70 GB over 100 iterations, and runs died with "No space left on device" raised from
`sc.broadcast` itself. The leak hides well: context shutdown deletes the files, so
disk usage looks normal after the crash, and the first error appears wherever the full
disk is hit next.

A second, invisible broadcast exists. PySpark pickles each job's task closure, and a
closure larger than about 1 MB is wrapped in an internal broadcast that returns no
handle, so it can never be destroyed; its driver-side file is removed only at context
shutdown. Measured: a dense `treeAggregate` zero value of about 108 MB pickled into
every pass of a several-hundred-pass job filled a driver disk the same way, with every
explicit broadcast already destroyed.

## Decision

1. **Per-iteration and per-call broadcasts are destroyed**, through one helper,
   `spark_vi.core.broadcast.destroy_broadcast`: `destroy()`, falling back to
   `unpersist()` and a log line on any error, and never raising, because it runs in
   `finally` blocks where a raised cleanup error would replace the real one. Destroy is
   safe at these sites because the consuming action (`treeReduce`, `treeAggregate`,
   `collect`) has returned. The runner creates its broadcast inside the retried
   action, so a retry builds a fresh one instead of reusing blocks lost with the
   executors.
2. **Broadcasts held by a returned lazy object are exempt.** A broadcast captured by
   the closure of a returned RDD or DataFrame (`VIRunner.transform`, the Models'
   `transform` UDFs) must outlive the call, so it is left to Spark's ContextCleaner;
   each such site says so in a comment. There is one per call, not one per iteration.
3. **Nothing array-shaped rides a task closure.** Parameters go in an explicit,
   destroyed broadcast; reduction identities are a `None` sentinel, handled by the
   combiner, with partial results allocated on the executors; every pickled closure
   stays under the 1 MB threshold.
4. **Large read-only arrays at transform time are shipped as files.** PySpark
   unpickles a broadcast separately in every Python worker, so an executor with $c$
   cores holds $c$ copies, and a pickled broadcast is one object capped near 2 GB.
   `ship_array(sc, arr, stem)` saves the array as an `.npy` file and registers it
   with `SparkContext.addFile`, which copies it once per executor; `load_shipped(token)`
   memory-maps it read-only, cached per worker process, so all workers on an executor
   read the same page-cache pages. Values are bit-identical. Measured: a DAG-gated
   $E[\log\beta]$ of about 400 MB ($K \approx 3{,}250$, about 15,500 terms) would take
   about 1.6 GB as broadcasts on a 4-core executor. The STM and DAG-gated `transform`
   ship their large tables this way.

## Alternatives considered

- **Keep `unpersist` and sweep the Spark temporary directory.** It races the files'
  real lifetime and does not touch the block-manager copy.
- **Reuse one broadcast and mutate it.** Broadcasts are immutable; re-broadcasting per
  iteration is correct, it only needs the right release.
- **A larger driver disk.** The leak is linear in iterations; a larger disk postpones
  the failure.
- **`ship_array` for the fit's per-iteration parameters.** Each call adds a file that
  stays on executor disk until the application ends; it suits a one-off transform, not
  one file per iteration.

## Consequences

- Driver disk use stays flat over a fit.
- Tests of the broadcast lifecycle count destroys on every terminal branch of `fit`
  and check that the unpersist fallback did not fire. Their tracking proxies record
  broadcast ids, not broadcast objects: a list of real broadcasts captured in a
  closure is re-shipped with every later task and fails once those broadcasts are
  destroyed, which would wrongly suggest destroy is unsafe.
- A session that calls `transform` many times keeps one shipped file per call on
  executor disk until it ends; the driver's copies live in a temporary directory
  removed at exit.
