"""The HDP topic model on 20 Newsgroups: the data choose how many topics to use.

Fits the online HDP with a corpus-level truncation of 50 topics, reports how many
topics carry most of the corpus's mass, and prints the most-used topics' top words.

    python examples/hdp_newsgroups.py            # full corpus: about 11,000 posts
    python examples/hdp_newsgroups.py --small    # 4 newsgroups, 400 posts (tests)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from data_newsgroups import SMALL_CATEGORIES, load_newsgroups, to_dataframe  # noqa: E402
from spark_vi.mllib import OnlineHDPEstimator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--small", action="store_true", help="a few hundred posts, for tests")
args = ap.parse_args()

spark = (SparkSession.builder.master("local[*]").appName("spark-vi HDP example")
         .config("spark.driver.memory", "4g")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# --8<-- [start:fit]
if args.small:
    X, vocab, _, _ = load_newsgroups("train", categories=SMALL_CATEGORIES, max_docs=400,
                                     vocab_size=1000, min_df=3)
    T, iters, rate = 20, 30, 0.25
else:
    X, vocab, _, _ = load_newsgroups("train")
    T, iters, rate = 50, 200, 0.1
train = to_dataframe(spark, X, num_partitions=8).cache()

# Wang, Paisley and Blei's (2011) settings: fixed concentrations and a schedule that
# learns quickly. Learning the corpus concentration from the start, with MLlib's slow
# default schedule, let a few broad topics take all the weight.
hdp = OnlineHDPEstimator(k=T, docTruncation=15, maxIter=iters, subsamplingRate=rate,
                         learningOffset=64.0, learningDecay=0.6,
                         optimizeDocConcentration=False,
                         optimizeCorpusConcentration=False, seed=0)
t0 = time.time()
model = hdp.fit(train)
print(f"fitted the HDP (truncation {T}) to {X.shape[0]} posts in {time.time() - t0:.0f} s")

weights = model.corpusStickWeights()                 # expected corpus topic weights
used = model.activeTopicCount(mass_threshold=0.95)   # topics holding 95% of the mass
print(f"{used} of {T} topics hold 95% of the corpus weight")
top = {row.topic: row.termIndices for row in model.describeTopics(8).collect()}
for t in np.argsort(weights)[::-1][:min(used, 10)]:
    print(f"topic {t:2d} (weight {weights[t]:.3f}): {' '.join(vocab[i] for i in top[t])}")
# --8<-- [end:fit]

spark.stop()
