"""DAG-gated LDA on PubMed abstracts labelled with MeSH (branch C14, Cardiovascular
Diseases).

Each abstract is labelled with its MeSH descriptors in the branch; the label DAG is
the branch's descriptor hierarchy (see data_pubmed_mesh.py, which downloads both on
first use). The featurizer turns the token and label arrays into a count-vector
column and a labels column; the estimator learns which descriptors have enough
abstracts for a topic block, fits, and reports, per descriptor, what its abstracts
say beyond what its ancestors' and the shared background topics explain.

    python dag_gated_pubmed.py            # 4,000 abstracts, a few minutes
    python dag_gated_pubmed.py --small    # 400 abstracts, a handful of iterations
"""
import argparse
import time

import numpy as np
from pyspark.sql import SparkSession

from data_pubmed_mesh import load
from spark_vi.eval.topic.gated_npmi import npmi_from_counts
from spark_vi.mllib import DagGatedFeaturizer, DagGatedLDAEstimator

ap = argparse.ArgumentParser()
ap.add_argument("--small", action="store_true", help="400 abstracts, few iterations")
args = ap.parse_args()
n_docs, min_docs, max_iter = (400, 15, 8) if args.small else (None, 30, 60)

t0 = time.time()
spark = (SparkSession.builder.master("local[*]").appName("spark-vi dag-gated pubmed")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# --8<-- [start:data]
docs, dag = load(n_docs)              # pandas: doc_id, tokens, labels; {node: [parents]}
df = spark.createDataFrame(docs)

feat = (DagGatedFeaturizer(minDF=5, maxDF=0.5, vocabSize=5000)
        .addArrayDomain("words", inputCol="tokens")
        .setLabelsInputCol("labels"))
prep = feat.fit(df)
data = prep.transform(df).cache()     # adds the count vector and the labels column
# --8<-- [end:data]
print(f"vocabulary: {len(prep.vocabularies()[0])} words")

# --8<-- [start:fit]
est = DagGatedLDAEstimator.recommended(
    dag=dag,                          # {descriptor: [parent descriptors]}
    minDocsPerNode=min_docs,          # a descriptor needs this many abstracts
    maxIter=max_iter,
    featuresCols=prep.featuresCols(),
    vocabularies=prep.vocabularies(),
    labelsCol=prep.labelsCol(),
    engine="local",                   # a few thousand abstracts fit the driver
    seed=0,
)
t_fit = time.time()
model = est.fit(data)
# --8<-- [end:fit]
t_fit = time.time() - t_fit

# --8<-- [start:nodes]
kept = model.dag()                    # the kept DAG: {node: [kept parents]}
print(f"\nnode set: {len(kept)} descriptors kept (of {len(dag)}), "
      f"{len(model.prunedNodes())} pruned below minDocsPerNode={min_docs}, "
      f"{len(model.splicedNodes())} spliced; K = {len(model.backgroundTopics())} "
      f"background + {len(kept)} node topics")

stats = model.nodeStatistics()        # one row per kept node: depth, support, flat, ...
(stats.select("node", "depth", "support", "supportFraction", "flat")
      .orderBy("support", ascending=False).show(8, truncate=False))
n_flat = stats.filter("flat").count()
print(f"{n_flat} of {len(kept)} node blocks are flat (the data did not sustain them)")

words = {r.topic: r.terms for r in model.describeNodes(maxTermsPerTopic=8).collect()}
for node in ["Heart Diseases", "Heart Failure", "Atrial Fibrillation",
             "Myocardial Infarction", "Stroke", "Hypertension"]:
    if node in kept:
        (k,) = model.nodeTopics(node)
        print(f"{node} (under {', '.join(kept[node]) or 'the root'}): "
              f"{' '.join(words[k])}")
# --8<-- [end:nodes]

# --8<-- [start:npmi]
# Gated NPMI: a node's top words scored on the abstracts its gate admits (those
# labelled in its subtree), the documents its block was trained on.
def closure(labels):
    out, todo = set(), list(labels)
    while todo:
        n = todo.pop()
        if n not in out:
            out.add(n)
            todo.extend(dag.get(n, []))
    return out

vocab_index = {w: i for i, w in enumerate(prep.vocabularies()[0])}
doc_words = [set(vocab_index[t] for t in toks if t in vocab_index) for toks in docs.tokens]
doc_closure = [closure(labs) for labs in docs.labels]
scores = []
for node in kept:
    (k,) = model.nodeTopics(node)
    top = [vocab_index[w] for w in words[k][:8]]
    admitted = [w for w, c in zip(doc_words, doc_closure) if node in c]
    hits = np.array([[t in w for t in top] for w in admitted], dtype=np.int64)
    npmi, _ = npmi_from_counts(len(admitted), hits.sum(0), hits.T @ hits)
    scores.append(npmi)
print(f"median gated NPMI over the kept nodes' blocks: {np.nanmedian(scores):+.3f}")
# --8<-- [end:npmi]

scored = model.transform(data)        # ungated: labels are unknown at scoring time
scored.select("doc_id", "topicDistribution").show(2, truncate=60)
print(f"fit {t_fit:.0f} s; total {time.time() - t0:.0f} s")
spark.stop()
