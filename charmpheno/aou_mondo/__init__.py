"""aou_mondo: a regenerable, versioned, Mondo-anchored mapping of OMOP condition codes.

What lives here (pure Python, flat layout, shippable on Spark `--py-files`):

  * `graph`        plain DAG walks (copied from spark-vi; no dependency on it);
  * `ontology`     Mondo release download and load;
  * `omop_mapping` the mondo2omop port (`same_as` -> concept -> Maps to -> standard);
  * `guards`       the three guards: curated xref exclusions, hierarchy consistency,
                   multi-map;
  * `ladder`       the switchable rungs (source-exact, standard-exact, HPO-exact, climb)
                   as lookup tables;
  * `hpo`          HPO OBO parsing and SSSOM mapping sets for the HPO rung;
  * `vocab`        OMOP vocabulary access: BigQuery SQL or in-memory frames;
  * `build`        the guarded build, its guard log and report;
  * `identity`     the mapping identity tuple and version pins;
  * `disclosure`   the AoU egress floor, cell publishing and the tripwire;
  * `counting`     counting diagnoses on the ladder: link rows, SQL, pandas reference;
  * `usage`        dashboard payload assembly (ported from CHARMPheno's usage driver);
  * `usage_run`    one usage run: counts in, payloads and summary out.
  * `review`       the link-review queue: term flags, link impact, its tripwire.
  * `labels`       label sizing for a DAG-gated model: per-person labels and node
                   support under several rung settings, in one query.

Depends on pandas only; `google-cloud-bigquery` is needed only to construct
`vocab.BigQueryVocab` / `vocab.BigQueryUsage` / `vocab.BigQueryLabels`. Imports nothing from CHARMPheno or spark-vi.
"""
from aou_mondo.identity import (GUARD_VERSION, MONDO_VERSION, HPO_VERSION,  # noqa: F401
                                PACKAGE_VERSION, MappingIdentity)

__version__ = PACKAGE_VERSION
