"""`SparkVocab`: the `aou_mondo.vocab.VocabSource` interface over Spark DataFrames.

aou-on-mondo builds its ladder against a `VocabSource` (concepts, 'Maps to' rows,
`concept_ancestor` pairs, the nearest mapped ancestors, the vocabulary version). On the
AoU Jupyter VM that is `aou_mondo.vocab.BigQueryVocab` (the BigQuery Python client). On
Dataproc CHARMPheno reads the CDR through the spark-bigquery connector, so this class
implements the same calls over `read(table) -> Spark DataFrame` (in the drivers:
`lambda t: charmpheno.mondo.ontology.read_bq(spark, cdr, billing, t)`). Plan
docs/superpowers/plans/2026-12-15-aou-mondo-labels-plan.md, WP2.

Results come back as pandas frames with the columns `BigQueryVocab` returns, and are
tested against `aou_mondo.vocab.FrameVocab` on the same frames
(`charmpheno/tests/test_aou_vocab.py`). Only what `aou_mondo.build.build_mapping` needs is
implemented; `climb_structure` (the dashboard's chains) is not.

Driver-side only: every id list becomes a small broadcast DataFrame joined against the
vocabulary table (a planner hint, not an `sc.broadcast`; nothing rides a task closure,
ADR 0047).
"""
from __future__ import annotations

from typing import Callable, Iterable

import pandas as pd

CONCEPT_COLUMNS = ["concept_id", "concept_name", "vocabulary_id", "domain_id",
                   "concept_code", "standard_concept"]
_UNIVERSE_TABLES = {"condition_occurrence": "condition_concept_id",
                    "condition_era": "condition_concept_id"}


class SparkVocab:
    """A VocabSource over `read(table)`, which returns a CDR table as a Spark DataFrame."""

    def __init__(self, spark, read: Callable[[str], object]):
        self.spark = spark
        self.read = read

    def _ids(self, values: Iterable[int], col: str):
        from pyspark.sql.functions import broadcast
        ids = sorted({int(x) for x in values})
        df = self.spark.createDataFrame(pd.DataFrame({col: pd.Series(ids, dtype="int64")}))
        return broadcast(df)

    def concepts(self, vocabularies) -> pd.DataFrame:
        from pyspark.sql import functions as F
        return (self.read("concept").select(*CONCEPT_COLUMNS)
                .where(F.col("vocabulary_id").isin(list(vocabularies))).toPandas())

    def maps_to(self, source_ids) -> pd.DataFrame:
        from pyspark.sql import functions as F
        src = self._ids(source_ids, "concept_id_1")
        return (self.read("concept_relationship")
                .select("concept_id_1", "concept_id_2", "relationship_id")
                .where(F.col("relationship_id") == "Maps to")
                .join(src, "concept_id_1", "inner")
                .select("concept_id_1", "concept_id_2", "relationship_id").toPandas())

    def ancestor_pairs(self, ancestor_ids, descendant_ids) -> pd.DataFrame:
        from pyspark.sql import functions as F
        anc = self._ids(ancestor_ids, "ancestor_concept_id")
        desc = self._ids(descendant_ids, "descendant_concept_id")
        return (self.read("concept_ancestor")
                .where(F.col("min_levels_of_separation") >= 1)
                .join(anc, "ancestor_concept_id", "inner")
                .join(desc, "descendant_concept_id", "inner")
                .select("ancestor_concept_id", "descendant_concept_id")
                .distinct().toPandas())

    def _universe(self, universe):
        """A one-column (`descendant_concept_id`) DataFrame of the climb's universe."""
        from pyspark.sql import functions as F
        if universe is None:
            return (self.read("concept")
                    .where((F.col("standard_concept") == "S")
                           & (F.col("domain_id") == "Condition"))
                    .select(F.col("concept_id").cast("long").alias("descendant_concept_id"))
                    .distinct())
        if isinstance(universe, str):
            col = _UNIVERSE_TABLES[universe]
            return (self.read(universe)
                    .select(F.col(col).cast("long").alias("descendant_concept_id"))
                    .where(F.col("descendant_concept_id").isNotNull())
                    .distinct())
        return self._ids(universe, "descendant_concept_id")

    def nearest_mapped_ancestors(self, mapped_ids, exclude_ids, universe=None):
        from pyspark.sql import Window
        from pyspark.sql import functions as F
        mapped = self._ids(mapped_ids, "ancestor_concept_id")
        excl = self._ids(exclude_ids, "descendant_concept_id")
        ca = (self.read("concept_ancestor")
              .where(F.col("min_levels_of_separation") >= 1)
              .join(mapped, "ancestor_concept_id", "inner")
              .join(self._universe(universe), "descendant_concept_id", "inner")
              .join(excl, "descendant_concept_id", "left_anti"))
        w = Window.partitionBy("descendant_concept_id")
        return (ca.withColumn("m", F.min("min_levels_of_separation").over(w))
                .where(F.col("min_levels_of_separation") == F.col("m"))
                .select("descendant_concept_id", "ancestor_concept_id",
                        F.col("min_levels_of_separation").alias("levels"))
                .distinct().toPandas())

    def version(self) -> str:
        from pyspark.sql import functions as F
        rows = (self.read("vocabulary").where(F.col("vocabulary_id") == "None")
                .select("vocabulary_version").collect())
        return str(rows[0][0]) if rows else "unknown"

    def identities(self, concept_ids) -> pd.DataFrame:
        ids = self._ids(concept_ids, "concept_id")
        return (self.read("concept").join(ids, "concept_id", "inner")
                .select("concept_id", "vocabulary_id", "concept_code").toPandas())

    def names(self, concept_ids) -> pd.DataFrame:
        ids = self._ids(concept_ids, "concept_id")
        return (self.read("concept").join(ids, "concept_id", "inner")
                .select("concept_id", "concept_name").toPandas())

    def climb_structure(self, pairs):
        raise NotImplementedError("SparkVocab serves the ladder build only; the "
                                  "dashboard's climb chains run on the Jupyter VM")
