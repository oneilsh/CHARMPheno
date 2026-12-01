"""LDA on 20 Newsgroups with the MLlib estimator, on local Spark.

Fits 20 topics to the training posts, prints each topic's top words, and scores the
topics on the held-out test posts: each topic's coherence (NPMI of its top words) and
the log perplexity bound of the test posts' words.

    python examples/lda_newsgroups.py            # full corpus: about 11,000 posts
    python examples/lda_newsgroups.py --small    # 4 newsgroups, 400 posts (tests)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import SparkSession  # noqa: E402

from data_newsgroups import SMALL_CATEGORIES, load_newsgroups, to_dataframe  # noqa: E402
from spark_vi.mllib import OnlineLDAEstimator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--small", action="store_true", help="a few hundred posts, for tests")
args = ap.parse_args()

spark = (SparkSession.builder.master("local[*]").appName("spark-vi LDA example")
         .config("spark.driver.memory", "4g")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# --8<-- [start:fit]
if args.small:
    X, vocab, _, _ = load_newsgroups("train", categories=SMALL_CATEGORIES, max_docs=400,
                                     vocab_size=1000, min_df=3)
    K, iters, rate = 4, 30, 0.25
else:
    X, vocab, _, _ = load_newsgroups("train")
    K, iters, rate = 20, 200, 0.1
train = to_dataframe(spark, X, num_partitions=8).cache()

# MLlib's schedule defaults (learningOffset 1024, learningDecay 0.51) take small steps
# from the start; tau0 = 64, kappa = 0.7 learns faster on a corpus this size.
lda = OnlineLDAEstimator(k=K, maxIter=iters, subsamplingRate=rate, seed=0,
                         learningOffset=64.0, learningDecay=0.7)
t0 = time.time()
model = lda.fit(train)
print(f"fitted {K} topics to {X.shape[0]} posts, {len(vocab)} words, "
      f"in {time.time() - t0:.0f} s")

for row in model.describeTopics(maxTermsPerTopic=8).collect():
    print(f"topic {row.topic:2d}: {' '.join(vocab[i] for i in row.termIndices)}")
# --8<-- [end:fit]

# --8<-- [start:heldout]
# Coherence of each topic's top words on the held-out test posts (NPMI, -1 to 1).
import numpy as np  # noqa: E402

from spark_vi.eval.topic import compute_npmi_coherence  # noqa: E402
from spark_vi.models.topic import BOWDocument  # noqa: E402

Xt, _, _, _ = load_newsgroups("test", categories=SMALL_CATEGORIES if args.small else None,
                              max_docs=200 if args.small else None, vocabulary=vocab)
ref = spark.sparkContext.parallelize(
    [BOWDocument(Xt[d].indices.astype(np.int32), Xt[d].data.astype(np.float64),
                 int(Xt[d].data.sum())) for d in range(Xt.shape[0])], 8).cache()
beta = model.topicsMatrix().toArray().T                  # (K, V)
report = compute_npmi_coherence(beta / beta.sum(axis=1, keepdims=True), ref, top_n=10)
print(f"held-out NPMI on {Xt.shape[0]} test posts: mean {report.mean:.3f}, "
      f"median {report.median:.3f} over {K - report.n_topics_unrated} topics")
# and how well the topics predict the test posts' words (lower is better)
print(f"held-out log perplexity bound: {model.logPerplexity(to_dataframe(spark, Xt)):.3f}")
# --8<-- [end:heldout]

spark.stop()
