# Getting started

## Install

```bash
pip install "git+https://github.com/oneilsh/spark-vi"        # the framework and models
pip install "spark-vi[formula] @ git+https://github.com/oneilsh/spark-vi"   # + STM formulas
```

spark-vi is not yet on PyPI; install it from GitHub. Add `@v0.2.0` to the URL to pin this release.

spark-vi needs Python 3.10 or later and pyspark 3.5 or later; pyspark needs a Java
runtime (Java 17 works for every supported pyspark). On Python 3.13, pyspark 4 is
required. The in-memory engine imports pyspark but never starts it.

For development, from a clone:

```bash
pip install -e ".[dev]"
pytest tests            # the unit tier, seconds
```

## A first fit, in memory

The script below draws a small corpus from a planted LDA (5 topics over 50 words, each
topic owning a block of 10 words) and fits it with `LocalRunner`. No Spark session is
started.

```python
--8<-- "examples/quickstart_local.py"
```

Each fitted topic's top words are one planted block:

```text
topic 0: top words [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
topic 1: top words [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
...
```

`OnlineLDA` is the model: a `VIModel`, which either engine can fit. `VIConfig` holds the
training loop's settings: here 60 iterations on minibatches of 20% of the documents,
with step sizes \(\rho_t = (16 + t)^{-0.7}\); see [the training loop](concepts/training.md).
The result's `global_params["lambda"]` is the \(K \times V\) variational parameter of
the topic-word distributions.

## The same fit on Spark

On Spark the usual entry point is the MLlib stage. It takes a DataFrame with a vector
column of word counts (what `pyspark.ml.feature.CountVectorizer` produces) and behaves
like `pyspark.ml.clustering.LDA`.

```python
--8<-- "examples/quickstart_spark.py"
```

`describeTopics` and `topicsMatrix` read the fitted topics, and `transform` adds each
document's topic proportions. `save` and `load` use MLlib's persistence, so the model
also works inside a saved `PipelineModel`.

To run the `VIModel` on Spark without the MLlib layer, give `VIRunner` a cached RDD of
rows:

```python
from pyspark import StorageLevel
from spark_vi.core import VIRunner

rdd = spark.sparkContext.parallelize(docs, 8).persist(StorageLevel.MEMORY_AND_DISK)
rdd.count()                      # VIRunner requires the input cached and materialized
result = VIRunner(OnlineLDA(K=5, vocab_size=50, random_seed=0), config).fit(rdd)
```

## Next

- [The model contract](concepts/model-contract.md), to understand or write a model.
- The model guides: [LDA](models/lda.md), [HDP](models/hdp.md), [STM](models/stm.md),
  [DAG-gated LDA](models/dag-gated.md).
