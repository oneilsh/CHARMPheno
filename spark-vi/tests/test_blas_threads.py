"""The E-step's BLAS thread limit (`spark_vi.core.threads`, `VIConfig.blas_threads`).

The test session runs one BLAS thread (conftest), so the limit under test is 3: what
must hold is that `local_update` runs under the configured count, in LocalRunner's
serial and forked paths and in VIRunner's tasks, and that the caller's BLAS is
restored afterwards.
"""
import numpy as np
import pytest
from threadpoolctl import threadpool_info

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.core.threads import blas_threads
from spark_vi.models.topic.counting import CountingModel


def _blas_threads_now() -> int:
    return max(p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas")


class _RecordsThreads(CountingModel):
    """Adds the BLAS thread count seen inside local_update to the statistics (the
    default combine sums it, so the merged value is chunks x threads)."""

    def local_update(self, rows, global_params):
        stats = super().local_update(rows, global_params)
        stats["blas"] = np.array(float(_blas_threads_now()))
        return stats


def test_context_limits_and_restores():
    base = _blas_threads_now()
    with blas_threads(3):
        assert _blas_threads_now() == 3
    assert _blas_threads_now() == base
    with blas_threads(None):
        assert _blas_threads_now() == base


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2"])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError, match="blas_threads"):
        VIConfig(blas_threads=bad)


@pytest.mark.parametrize("processes", [1, 2])
def test_local_runner_runs_local_update_under_the_limit(processes):
    rows = [1, 0, 1, 1] * 5
    runner = LocalRunner(_RecordsThreads(), VIConfig(max_iterations=1, blas_threads=3),
                         processes=processes, chunk_size=10)
    params = runner.model.initialize_global(None)
    stats = runner._aggregate(rows, params)
    assert float(stats["blas"]) == 2 * 3          # two chunks of 10, each at 3 threads
    assert _blas_threads_now() == 1               # the caller's BLAS is untouched


def test_local_runner_none_leaves_blas_alone():
    runner = LocalRunner(_RecordsThreads(), VIConfig(max_iterations=1, blas_threads=None),
                         processes=1)
    stats = runner._aggregate([1, 0], runner.model.initialize_global(None))
    assert float(stats["blas"]) == _blas_threads_now()


def test_vi_runner_tasks_run_under_the_limit(spark):
    from pyspark import StorageLevel

    from spark_vi.core import VIRunner
    model = _RecordsThreads()
    seen = []
    model.update_global = (lambda gp, stats, learning_rate, _u=model.update_global:
                           (seen.append(float(stats["blas"])), _u(gp, stats, learning_rate))[1])
    rdd = spark.sparkContext.parallelize([1, 0, 1, 1] * 5, 2).persist(StorageLevel.MEMORY_ONLY)
    rdd.count()
    try:
        VIRunner(model, VIConfig(max_iterations=1, blas_threads=3)).fit(rdd)
    finally:
        rdd.unpersist()
    assert seen == [2 * 3]                        # two partitions, each at 3 threads
