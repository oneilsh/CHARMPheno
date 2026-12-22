# spark-vi

[![tests](https://github.com/oneilsh/spark-vi/actions/workflows/tests.yml/badge.svg)](https://github.com/oneilsh/spark-vi/actions/workflows/tests.yml)
[![docs](https://github.com/oneilsh/spark-vi/actions/workflows/docs.yml/badge.svg)](https://oneilsh.github.io/spark-vi/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24720788.svg)](https://doi.org/10.5281/zenodo.24720788)

**Stochastic variational inference on Spark, with an in-memory engine under the same
model contract.**

> **Version 0.2.0.** While the version is 0.x, a minor release may change the API (each
> change is listed in the [changelog](CHANGELOG.md)). The model pages say how each model
> compares with its reference implementation. It is not yet on PyPI; install from this
> repository.

A model is written once, as a `VIModel` with an E-step (`local_update`) and an M-step
(`update_global`). It then runs on a Spark cluster (`VIRunner`: the E-step on the
executors, statistics tree-reduced to the driver) or in memory (`LocalRunner`: the same
E-step, serially or in forked worker processes). Both engines drive the same loop:
step-size schedule, minibatch sampling, checkpoints and resume, the ELBO trace.

It ships four topic models, each also as an MLlib `Estimator` / `Model` stage
(DataFrames, Params, `save` / `load`, `Pipeline`):

- **LDA**, online variational Bayes (`OnlineLDAEstimator`);
- the **HDP** topic model, online (`OnlineHDPEstimator`);
- the **structural topic model**, with document covariates driving topic prevalence
  (`OnlineSTMEstimator`);
- **DAG-gated LDA**, with topics tied to the nodes of a label DAG such as an ontology
  (`DagGatedLDAEstimator`).

**Documentation:** <https://oneilsh.github.io/spark-vi/>: getting started, concepts,
model pages, API reference and [design notes](docs/design/README.md).

## Install

```bash
pip install "git+https://github.com/oneilsh/spark-vi"
pip install "spark-vi[formula] @ git+https://github.com/oneilsh/spark-vi"   # + STM formulas
```

Python 3.10 or later, pyspark 3.5 or later (pyspark 4 on Python 3.13), and a Java
runtime for Spark (Java 17 works with every supported pyspark).

## Quick look

```python
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import OnlineLDA

model = OnlineLDA(K=20, vocab_size=V)
result = LocalRunner(model, VIConfig(max_iterations=100, mini_batch_fraction=0.1)).fit(docs)
topics = result.global_params["lambda"]          # (K, V)
```

or, on a DataFrame with a vector column of word counts:

```python
from spark_vi.mllib import OnlineLDAEstimator

model = OnlineLDAEstimator(k=20, maxIter=100).fit(df)
model.describeTopics(10).show()
```

Complete, runnable versions are in [examples/](examples/).

## Development

```bash
pip install -e ".[dev]"
pytest tests                       # unit tier, seconds
pytest tests -m "not cluster"      # + the Spark integration tier, about an hour
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License, versions, citation

MIT ([LICENSE](LICENSE)). Versions follow semantic versioning: while at 0.x a minor
release may change the API, and [CHANGELOG.md](CHANGELOG.md) lists every change. To
cite spark-vi, see [CITATION.cff](CITATION.cff).
