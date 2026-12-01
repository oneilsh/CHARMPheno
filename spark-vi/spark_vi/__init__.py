"""spark-vi: a PySpark-native framework for distributed variational inference.

Public API:

    from spark_vi.core import VIModel, VIRunner, LocalRunner, VIConfig, VIResult

Two engines run one model contract: VIRunner on Spark, LocalRunner in memory
(docs/design/two-engines.md). Pre-built models live in spark_vi.models.topic (LDA, HDP, STM, the
DAG-gated LDA) with MLlib shims in spark_vi.mllib. Supervised readouts over a fitted
model's output (heads, classification metrics) are left to the consuming application.
"""
__version__ = "0.2.0.dev0"

__all__ = ["__version__"]
