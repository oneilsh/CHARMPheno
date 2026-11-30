"""OnlineLDA against MLlib's online LDA: spark-vi's check against an external
implementation.

The same synthetic corpus goes to `OnlineLDAEstimator` and to
`pyspark.ml.clustering.LDA(optimizer="online")` with matched settings (K, iterations,
seed, subsampling rate, MLlib's step-size schedule tau0 = 1024, kappa = 0.51,
fixed alpha on MLlib's side). The fitted topic-word distributions are matched up by
the best permutation and compared by Jensen-Shannon divergence. A math regression on
our side (a sign flip, an update in the wrong direction, a missing exp E[log beta]
factor) moves the topics away from the reference and fails the test.

The threshold has about 5% headroom over the deterministic value this corpus gives
(about 0.21 nats with OnlineLDA's per-document seeding). The value also moves with
the partitioning of the input (0.21 to 0.23 nats when the rows are repartitioned), so
a failure after a change to how data reach the fit is not necessarily a math error.
"""
from itertools import permutations

import numpy as np
import pytest


def _js_divergence_matrix(A, B):
    """Pairwise Jensen-Shannon divergence (nats) between the rows of A and B."""
    def kl(p, q):
        m = p > 0
        return float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))
    out = np.zeros((A.shape[0], B.shape[0]))
    for i, p in enumerate(A):
        for j, q in enumerate(B):
            mix = 0.5 * (p + q)
            out[i, j] = 0.5 * (kl(p, mix) + kl(q, mix))
    return out


@pytest.mark.slow
def test_online_lda_matches_mllib_on_a_well_separated_corpus(spark):
    from pyspark.ml.clustering import LDA as MLlibLDA
    from pyspark.ml.linalg import SparseVector, VectorUDT
    from pyspark.sql.types import IntegerType, StructField, StructType

    from spark_vi.mllib import OnlineLDAEstimator

    K, V, D = 3, 60, 500
    rng = np.random.default_rng(42)
    true_beta = rng.dirichlet(np.full(V, 0.05), size=K)
    rows = []
    for d in range(D):
        theta = rng.dirichlet(np.full(K, 0.3))
        zs = rng.choice(K, size=max(1, int(rng.poisson(50))), p=theta)
        ws = np.array([rng.choice(V, p=true_beta[z]) for z in zs])
        idx, cnt = np.unique(ws, return_counts=True)
        rows.append((d, SparseVector(V, idx.astype(int).tolist(),
                                     cnt.astype(float).tolist())))
    schema = StructType([StructField("doc_id", IntegerType(), False),
                         StructField("features", VectorUDT(), False)])
    # The baseline depends on how the rows are partitioned (the minibatches are
    # sampled per partition): repartitioning moved it from 0.21 to 0.23 nats. These
    # two constructions are the ones the baseline was measured with.
    df_mllib = spark.createDataFrame(rows, schema=schema)
    df_ours = spark.createDataFrame(
        spark.sparkContext.parallelize([(r[1],) for r in rows], numSlices=2),
        schema=StructType([StructField("features", VectorUDT(), False)]))

    ours = OnlineLDAEstimator(k=K, maxIter=80, seed=0, learningOffset=1024.0,
                              learningDecay=0.51, subsamplingRate=0.05).fit(df_ours)
    mllib = (MLlibLDA().setK(K).setMaxIter(80).setOptimizer("online").setSeed(0)
             .setSubsamplingRate(0.05).setOptimizeDocConcentration(False)
             .setFeaturesCol("features")).fit(df_mllib)

    def topics(model):
        tm = model.topicsMatrix().toArray().T          # (K, V)
        return tm / tm.sum(axis=1, keepdims=True)

    M = _js_divergence_matrix(topics(ours), topics(mllib))
    best = min(float(np.mean([M[i, perm[i]] for i in range(K)]))
               for perm in permutations(range(K)))
    assert best < 0.22, (
        f"OnlineLDA and MLlib LDA diverge: best-permutation mean JS = {best:.4f} nats "
        f"(threshold 0.22, baseline about 0.21)")
