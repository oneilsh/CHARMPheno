"""BLAS thread limit around the per-document E-step (docs/design/blas-threads.md).

Why a limit at all: every model's E-step is many small per-document matrix
operations (the LDA-family CAVI's matrix-vector products over a document's distinct
words; STM's K x K Laplace solves). A multithreaded BLAS splits even those across
threads, and when several E-step workers share a machine (LocalRunner's forked
processes, Spark tasks on one executor VM) the threads only contend. Measured
2026-11-25: on Spark cluster workers with the thread variables removed, OpenBLAS took all
4 cores per process and the DAG-gated CAVI ran ~4x slower at 150 distinct codes per
document; an STM E-step on a loaded 4-core box ran ~30x slower. The parallelism the
engines want is across documents (processes, partitions), not inside one product.

Why here and not an environment variable: OpenBLAS / MKL read OMP_NUM_THREADS once,
when numpy loads, so a library cannot set it for a process that already imported
numpy. `threadpoolctl` changes the running pools' limits and restores them on exit,
which also leaves the driver's own BLAS (the M-step, the summaries) untouched.

`threadpoolctl` is a declared dependency; under a `--py-files` deployment whose
environment lacks it the limit is skipped with one warning, not an import error.
"""
from __future__ import annotations

import contextlib
import logging

logger = logging.getLogger(__name__)

_WARNED = False


@contextlib.contextmanager
def blas_threads(limit: int | None):
    """Limit the BLAS thread pools to `limit` threads inside the block.

    `None` leaves them as they are. The previous limits are restored on exit, so
    wrapping one E-step does not change the caller's BLAS afterwards."""
    if limit is None:
        yield
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        global _WARNED
        if not _WARNED:
            _WARNED = True
            logger.warning(
                "threadpoolctl is not importable: the E-step runs with the BLAS's "
                "own thread count (set OMP_NUM_THREADS=1 before numpy loads, or "
                "install threadpoolctl)")
        yield
        return
    with threadpool_limits(limits=int(limit), user_api="blas"):
        yield
