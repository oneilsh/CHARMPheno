"""Quickstart: fit LDA on Spark with the MLlib estimator.

The same planted corpus as quickstart_local.py, as a DataFrame with a SparseVector
`features` column (what pyspark.ml's CountVectorizer produces). OnlineLDAEstimator
behaves like pyspark.ml.clustering.LDA: fit, describeTopics, transform, save / load,
and it works inside a Pipeline.
"""
import tempfile

import numpy as np
from pyspark.ml.linalg import Vectors
from pyspark.sql import SparkSession

from spark_vi.mllib import OnlineLDAEstimator, OnlineLDAModel

spark = SparkSession.builder.master("local[2]").appName("spark-vi quickstart").getOrCreate()

K, V, D = 5, 50, 2000
rng = np.random.default_rng(0)
beta = np.full((K, V), 0.1 / (V - 10))
for k in range(K):
    beta[k, 10 * k:10 * k + 10] = 0.9 / 10
rows = []
for d in range(D):
    theta = rng.dirichlet(np.full(K, 0.2))
    idx, cnt = np.unique(rng.choice(V, size=60, p=theta @ beta), return_counts=True)
    rows.append((d, Vectors.sparse(V, idx.tolist(), cnt.astype(float).tolist())))
df = spark.createDataFrame(rows, ["doc_id", "features"])

lda = OnlineLDAEstimator(k=K, maxIter=60, subsamplingRate=0.2, learningOffset=16.0,
                         seed=0)
model = lda.fit(df)

for row in model.describeTopics(maxTermsPerTopic=10).collect():
    print(f"topic {row.topic}: top words {sorted(row.termIndices)}")

scored = model.transform(df)                         # adds topicDistribution
scored.select("doc_id", "topicDistribution").show(3, truncate=False)

with tempfile.TemporaryDirectory() as tmp:           # MLlib persistence
    model.save(f"{tmp}/lda")
    same = OnlineLDAModel.load(f"{tmp}/lda")
    assert np.allclose(same.topicsMatrix().toArray(), model.topicsMatrix().toArray())

spark.stop()
