"""examples/mixture_of_unigrams.py, the model the "writing your own model" guide
builds: the checks a model author should run on a new model.

1. In full batch every iteration is a coordinate-ascent step (local, then global at
   rho = 1), so the ELBO must never decrease: a wrong statistic, a wrong prior term or
   a wrong ELBO term shows up as a drop.
2. It recovers a planted mixture.
3. The two engines give the same full-batch fit (up to summation order), which checks
   that the statistics are additive and the model is safe to ship to Spark.
"""
import importlib.util
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from spark_vi.core import LocalRunner, VIConfig

_PATH = Path(__file__).resolve().parents[1] / "examples" / "mixture_of_unigrams.py"
_spec = importlib.util.spec_from_file_location("mixture_of_unigrams", _PATH)
mou = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mou)


def _fit(docs, **cfg):
    model = mou.MixtureOfUnigrams(K=4, vocab_size=40, random_seed=0)
    cfg = {"max_iterations": 15, "convergence_tol": 1e-12, **cfg}
    return model, LocalRunner(model, VIConfig(**cfg)).fit(docs)


def test_full_batch_elbo_never_decreases_and_the_planted_mixture_is_recovered():
    docs, z_true = mou.planted_corpus(D=200, seed=1)
    model, res = _fit(docs)
    elbo = np.array(res.elbo_trace)
    assert np.all(np.isfinite(elbo))
    assert np.all(np.diff(elbo) >= -1e-6 * np.abs(elbo[1:])), elbo
    z_hat = np.array([model.infer_local(d, res.global_params).argmax() for d in docs])
    acc = max(np.mean(np.array(p)[z_hat] == z_true) for p in permutations(range(4)))
    assert acc > 0.98


def test_statistics_do_not_depend_on_the_split():
    """combine_stats over chunks equals one pass: what Spark's partitions rely on."""
    docs, _ = mou.planted_corpus(D=120, seed=2)
    model = mou.MixtureOfUnigrams(K=4, vocab_size=40, random_seed=0)
    p = model.broadcast_params(model.initialize_global(None))
    whole = model.local_update(iter(docs), p)
    parts = model.combine_stats(model.local_update(iter(docs[:50]), p),
                                model.local_update(iter(docs[50:]), p))
    for k in whole:
        np.testing.assert_allclose(parts[k], whole[k], rtol=1e-12)


@pytest.mark.slow
def test_spark_and_local_engines_agree_in_full_batch(spark):
    from pyspark import StorageLevel
    from spark_vi.core import VIRunner
    docs, _ = mou.planted_corpus(D=300, seed=3)
    cfg = VIConfig(max_iterations=6, convergence_tol=1e-12)
    local = LocalRunner(mou.MixtureOfUnigrams(4, 40, random_seed=0), cfg).fit(docs)
    rdd = spark.sparkContext.parallelize(docs, 3).persist(StorageLevel.MEMORY_ONLY)
    rdd.count()                       # cached and materialized, as VIRunner requires
    try:
        remote = VIRunner(mou.MixtureOfUnigrams(4, 40, random_seed=0), cfg).fit(rdd)
    finally:
        rdd.unpersist()
    np.testing.assert_allclose(remote.global_params["lambda"],
                               local.global_params["lambda"], rtol=1e-9)
    np.testing.assert_allclose(remote.elbo_trace, local.elbo_trace, rtol=1e-9)
