# spark-vi

Distributed variational inference for PySpark.

`spark-vi` is a domain-agnostic PySpark framework. Model authors subclass
`VIModel` and implement three methods; the framework handles Spark
orchestration, the training loop, convergence monitoring, and model export.

The design notes in [docs/design/](docs/design/) record why the engines, models and
persistence take the shape they do. The framework was extracted from a clinical
phenotyping project.

It ships the engines (`spark_vi.core`: `VIRunner` on Spark, `LocalRunner` in memory),
topic models with MLlib shims (LDA, online HDP, STM, DAG-gated LDA), label-DAG node-set
learning (`spark_vi.dag`) and topic evaluation (`spark_vi.eval.topic`). Supervised
readouts over a fitted model belong to the consuming application
([docs/design/two-engines.md](docs/design/two-engines.md)).

## License and versions

MIT ([LICENSE](LICENSE)). Versions follow semantic versioning; while at 0.x a minor
release may change the API, and [CHANGELOG.md](CHANGELOG.md) lists every change.
`probes/` holds development diagnostics referenced by the project's records; it is not
part of the package (the wheel and sdist carry `spark_vi/` only).

## Install

```bash
poetry install
```

## Test

```bash
make test          # unit tests only (fast)
make test-all      # unit + slow integration tests
```

## Build artifacts

```bash
make build         # dist/*.whl + dist/*.tar.gz
make zip           # dist/spark_vi.zip (flat, pure-Python; for --py-files)
```

Requires Java 17 for local Spark. The Makefile autodetects Homebrew
(`/opt/homebrew/opt/openjdk@17`) and common Linux paths; override with
`JAVA_HOME=... make test` if needed.

--------
