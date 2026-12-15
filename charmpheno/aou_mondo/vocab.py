"""OMOP vocabulary access for the mapping build: BigQuery SQL, or in-memory frames.

The build (`aou_mondo.build`) asks for four narrow vocabulary slices and never touches a
patient table except, optionally, to list the concept ids in use (ADR 2026-12-14-bigquery-and-pandas-not-spark). Two sources
implement the same methods:

- `BigQueryVocab`: SQL against a CDR dataset through `google-cloud-bigquery` (imported
  when the class is constructed, never at package import, so the package stays importable
  on Spark executors and in tests without it). Large joins and the nearest-ancestor
  window run inside BigQuery; pandas sees only the results.
- `FrameVocab`: pandas frames, for synthetic tests and for vocabulary files exported from
  Athena.

All results are vocabulary rows or concept ids: never person-level data.
"""
from __future__ import annotations

from typing import Iterable, Protocol

import pandas as pd

from aou_mondo.ladder import nearest_mapped_standard_ancestors

CONCEPT_COLUMNS = ["concept_id", "concept_name", "vocabulary_id", "domain_id",
                   "concept_code", "standard_concept"]

# Patient tables whose standard condition column can define the climb's universe.
_UNIVERSE_TABLES = {"condition_occurrence": "condition_concept_id",
                    "condition_era": "condition_concept_id"}


class VocabSource(Protocol):
    def concepts(self, vocabularies: Iterable[str]) -> pd.DataFrame:
        """`concept` rows (CONCEPT_COLUMNS) in the given vocabularies."""

    def maps_to(self, source_ids: Iterable[int]) -> pd.DataFrame:
        """'Maps to' rows (concept_id_1, concept_id_2, relationship_id) from the sources."""

    def ancestor_pairs(self, ancestor_ids: Iterable[int],
                       descendant_ids: Iterable[int]) -> pd.DataFrame:
        """Strict (separation >= 1) `concept_ancestor` pairs (ancestor_concept_id,
        descendant_concept_id) with both ends in the given sets."""

    def nearest_mapped_ancestors(self, mapped_ids: Iterable[int],
                                 exclude_ids: Iterable[int],
                                 universe=None) -> pd.DataFrame:
        """For each descendant in `universe` and not in `exclude_ids`, its ancestors in
        `mapped_ids` at the smallest separation >= 1: columns descendant_concept_id,
        ancestor_concept_id, levels. `universe` None = every standard Condition
        concept; a table name in `_UNIVERSE_TABLES` = the standard concepts used there;
        an iterable = those concept ids."""

    def version(self) -> str:
        """The OMOP vocabulary release (`vocabulary` row 'None')."""

    def identities(self, concept_ids: Iterable[int]) -> pd.DataFrame:
        """(concept_id, vocabulary_id, concept_code) for the given ids, any vocabulary
        (the dashboard payload's concept identities; never names)."""

    def names(self, concept_ids: Iterable[int]) -> pd.DataFrame:
        """(concept_id, concept_name) for the given ids. Licensed text (SNOMED CT):
        only for the workbench-only review.html, never for a published file."""

    def climb_structure(self, pairs) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The vocabulary structure for the climb chains of `pairs` (`(std, term, anc,
        levels)`, `counting.climb_path_pairs`), as the dashboard driver's
        `collect_climb_paths` gathers it: `concept_ancestor` rows
        (descendant_concept_id, ancestor_concept_id, min_levels_of_separation) from every
        node of the climb closure to every target ancestor, and the SNOMED `Is a` edges
        (concept_id_1 = child, concept_id_2 = parent) inside the closure. The closure of
        a standard concept is its ancestors closer than its farthest target."""


def closure_maxlev(pairs) -> dict:
    """{std: the largest `levels` among its climb pairs}."""
    out: dict = {}
    for std, _t, _a, lev in pairs:
        out[int(std)] = max(out.get(int(std), 0), int(lev))
    return out


# --------------------------------------------------------------------------- #
# In-memory frames                                                             #
# --------------------------------------------------------------------------- #
class FrameVocab:
    """A VocabSource over pandas frames (`concept`, `concept_relationship`,
    `concept_ancestor` with the OMOP column names)."""

    def __init__(self, concept, concept_relationship, concept_ancestor,
                 vocabulary_version="test", used_concepts=None):
        self._c = concept
        self._cr = concept_relationship
        self._ca = concept_ancestor
        self._v = vocabulary_version
        self._used = {k: {int(x) for x in v} for k, v in (used_concepts or {}).items()}

    def concepts(self, vocabularies):
        return self._c[self._c["vocabulary_id"].isin(list(vocabularies))][CONCEPT_COLUMNS]

    def maps_to(self, source_ids):
        ids = {int(x) for x in source_ids}
        cr = self._cr
        return cr[(cr["relationship_id"] == "Maps to") & cr["concept_id_1"].isin(ids)][
            ["concept_id_1", "concept_id_2", "relationship_id"]]

    def ancestor_pairs(self, ancestor_ids, descendant_ids):
        ca = self._ca
        m = (ca["min_levels_of_separation"] >= 1) \
            & ca["ancestor_concept_id"].isin({int(x) for x in ancestor_ids}) \
            & ca["descendant_concept_id"].isin({int(x) for x in descendant_ids})
        return ca[m][["ancestor_concept_id", "descendant_concept_id"]].drop_duplicates()

    def _universe(self, universe):
        if universe is None:
            c = self._c
            return set(c.loc[(c["standard_concept"] == "S")
                             & (c["domain_id"] == "Condition"), "concept_id"].astype(int))
        if isinstance(universe, str):
            return self._used[universe]
        return {int(x) for x in universe}

    def nearest_mapped_ancestors(self, mapped_ids, exclude_ids, universe=None):
        ca = self._ca
        keep = self._universe(universe) - {int(x) for x in exclude_ids}
        m = (ca["min_levels_of_separation"] >= 1) \
            & ca["ancestor_concept_id"].isin({int(x) for x in mapped_ids}) \
            & ca["descendant_concept_id"].isin(keep)
        sub = ca[m]
        near = nearest_mapped_standard_ancestors(zip(
            sub["descendant_concept_id"], sub["ancestor_concept_id"],
            sub["min_levels_of_separation"]))
        lev = {(int(d), int(a)): int(lv) for d, a, lv in zip(
            sub["descendant_concept_id"], sub["ancestor_concept_id"],
            sub["min_levels_of_separation"])}
        rows = [(d, a, lev[(d, a)]) for d, ancs in near.items() for a in ancs]
        return pd.DataFrame(rows, columns=["descendant_concept_id", "ancestor_concept_id",
                                           "levels"])

    def version(self):
        return self._v

    def identities(self, concept_ids):
        ids = {int(x) for x in concept_ids}
        c = self._c
        return c[c["concept_id"].isin(ids)][["concept_id", "vocabulary_id", "concept_code"]]

    def names(self, concept_ids):
        ids = {int(x) for x in concept_ids}
        c = self._c
        return c[c["concept_id"].isin(ids)][["concept_id", "concept_name"]]

    def climb_structure(self, pairs):
        pairs = list(pairs)
        ca = self._ca
        maxlev = closure_maxlev(pairs)
        anc_ids = {int(a) for _s, _t, a, _l in pairs}
        sub = ca[ca["descendant_concept_id"].isin(set(maxlev))]
        clos = {int(a) for d, a, lv in zip(sub["descendant_concept_id"],
                                            sub["ancestor_concept_id"],
                                            sub["min_levels_of_separation"])
                if 1 <= int(lv) < maxlev[int(d)]}
        nodes = clos | set(maxlev) | anc_ids
        rows = ca[ca["descendant_concept_id"].isin(nodes)
                  & ca["ancestor_concept_id"].isin(anc_ids)][
            ["descendant_concept_id", "ancestor_concept_id", "min_levels_of_separation"]]
        cr = self._cr
        isa = cr[(cr["relationship_id"] == "Is a") & cr["concept_id_1"].isin(nodes)
                 & cr["concept_id_2"].isin(nodes)][["concept_id_1", "concept_id_2"]]
        return rows, isa


# --------------------------------------------------------------------------- #
# BigQuery                                                                     #
# --------------------------------------------------------------------------- #
class BigQueryVocab:
    """A VocabSource over a CDR dataset in BigQuery.

    `cdr_dataset` is `project.dataset` (on the AoU workbench, `os.environ["WORKSPACE_CDR"]`);
    `billing_project` defaults to `GOOGLE_PROJECT`. Id lists go in as array query
    parameters, which keeps every query a single statement with no temp tables."""

    def __init__(self, cdr_dataset: str | None = None, billing_project: str | None = None,
                 client=None):
        import os
        from google.cloud import bigquery
        self._bq = bigquery
        self.cdr = cdr_dataset or os.environ["WORKSPACE_CDR"]
        self.client = client or bigquery.Client(
            project=billing_project or os.environ.get("GOOGLE_PROJECT"))

    def _param(self, name, values):
        values = list(values)
        if values and isinstance(values[0], str):
            return self._bq.ArrayQueryParameter(name, "STRING", sorted(set(values)))
        return self._bq.ArrayQueryParameter(name, "INT64", sorted({int(x) for x in values}))

    def _query(self, sql: str, **arrays) -> pd.DataFrame:
        cfg = self._bq.QueryJobConfig(
            query_parameters=[self._param(k, v) for k, v in arrays.items()])
        return self.client.query(sql, job_config=cfg).to_dataframe()

    def concepts(self, vocabularies):
        return self._query(f"""
            SELECT {", ".join(CONCEPT_COLUMNS)}
            FROM `{self.cdr}.concept`
            WHERE vocabulary_id IN UNNEST(@vocabs)""", vocabs=list(vocabularies))

    def maps_to(self, source_ids):
        return self._query(f"""
            SELECT concept_id_1, concept_id_2, relationship_id
            FROM `{self.cdr}.concept_relationship`
            WHERE relationship_id = 'Maps to' AND concept_id_1 IN UNNEST(@src)""",
                           src=set(source_ids))

    def ancestor_pairs(self, ancestor_ids, descendant_ids):
        return self._query(f"""
            SELECT DISTINCT ancestor_concept_id, descendant_concept_id
            FROM `{self.cdr}.concept_ancestor`
            WHERE min_levels_of_separation >= 1
              AND ancestor_concept_id IN UNNEST(@anc)
              AND descendant_concept_id IN UNNEST(@desc)""",
                           anc=set(ancestor_ids), desc=set(descendant_ids))

    def _universe_sql(self, universe):
        if universe is None:
            return (f"descendant_concept_id IN (SELECT concept_id FROM `{self.cdr}.concept` "
                    f"WHERE standard_concept = 'S' AND domain_id = 'Condition')"), {}
        if isinstance(universe, str):
            col = _UNIVERSE_TABLES[universe]
            return (f"descendant_concept_id IN (SELECT DISTINCT {col} "
                    f"FROM `{self.cdr}.{universe}`)"), {}
        return "descendant_concept_id IN UNNEST(@universe)", {"universe": set(universe)}

    def nearest_mapped_ancestors(self, mapped_ids, exclude_ids, universe=None):
        where, extra = self._universe_sql(universe)
        return self._query(f"""
            SELECT descendant_concept_id, ancestor_concept_id,
                   min_levels_of_separation AS levels
            FROM `{self.cdr}.concept_ancestor`
            WHERE min_levels_of_separation >= 1
              AND ancestor_concept_id IN UNNEST(@mapped)
              AND descendant_concept_id NOT IN UNNEST(@excl)
              AND {where}
            QUALIFY min_levels_of_separation
                    = MIN(min_levels_of_separation) OVER (PARTITION BY descendant_concept_id)
            """, mapped=set(mapped_ids), excl=set(exclude_ids), **extra)

    def version(self):
        df = self._query(f"""
            SELECT vocabulary_version FROM `{self.cdr}.vocabulary`
            WHERE vocabulary_id = 'None'""")
        return str(df["vocabulary_version"].iloc[0]) if len(df) else "unknown"

    def identities(self, concept_ids):
        return self._query(f"""
            SELECT concept_id, vocabulary_id, concept_code FROM `{self.cdr}.concept`
            WHERE concept_id IN UNNEST(@ids)""", ids=set(concept_ids))

    def names(self, concept_ids):
        return self._query(f"""
            SELECT concept_id, concept_name FROM `{self.cdr}.concept`
            WHERE concept_id IN UNNEST(@ids)""", ids={int(x) for x in concept_ids})

    def climb_structure(self, pairs):
        pairs = list(pairs)
        maxlev = closure_maxlev(pairs)
        anc_ids = {int(a) for _s, _t, a, _l in pairs}
        if not pairs:
            return (pd.DataFrame(columns=["descendant_concept_id", "ancestor_concept_id",
                                          "min_levels_of_separation"]),
                    pd.DataFrame(columns=["concept_id_1", "concept_id_2"]))
        stds = sorted(maxlev)
        cfg = self._bq.QueryJobConfig(query_parameters=[
            self._bq.ArrayQueryParameter("std", "INT64", stds),
            self._bq.ArrayQueryParameter("maxlev", "INT64", [maxlev[s] for s in stds])])
        clos = self.client.query(f"""
            WITH m AS (SELECT s AS std, @maxlev[OFFSET(i)] AS maxlev
                       FROM UNNEST(@std) s WITH OFFSET i)
            SELECT DISTINCT ca.ancestor_concept_id AS x
            FROM `{self.cdr}.concept_ancestor` ca JOIN m ON ca.descendant_concept_id = m.std
            WHERE ca.min_levels_of_separation >= 1
              AND ca.min_levels_of_separation < m.maxlev""", job_config=cfg).to_dataframe()
        nodes = {int(x) for x in clos["x"]} | set(maxlev) | anc_ids
        rows = self._query(f"""
            SELECT descendant_concept_id, ancestor_concept_id, min_levels_of_separation
            FROM `{self.cdr}.concept_ancestor`
            WHERE descendant_concept_id IN UNNEST(@nodes)
              AND ancestor_concept_id IN UNNEST(@anc)""", nodes=nodes, anc=anc_ids)
        isa = self._query(f"""
            SELECT concept_id_1, concept_id_2 FROM `{self.cdr}.concept_relationship`
            WHERE relationship_id = 'Is a'
              AND concept_id_1 IN UNNEST(@nodes) AND concept_id_2 IN UNNEST(@nodes)""",
                          nodes=nodes)
        return rows, isa


# --------------------------------------------------------------------------- #
# Counting on BigQuery                                                         #
# --------------------------------------------------------------------------- #
def pack_links(encoded: pd.DataFrame) -> list[int]:
    """`counting.encode_links` rows as one INT64 each, unpacked by `BigQueryUsage.LINKS_SQL`:
    `(concept_id * 2^24 + target) * 4 + step - 1`."""
    out = []
    for c, t, st in zip(encoded["concept_id"], encoded["target"], encoded["step"]):
        c, t, st = int(c), int(t), int(st)
        if not (0 <= c < 2 ** 34 and 0 <= t < 2 ** 24 and 1 <= st <= 4):
            raise ValueError(f"link out of packing range: {(c, t, st)}")
        out.append(((c << 24) + t) * 4 + st - 1)
    return out


class BigQueryUsage:
    """Runs `aou_mondo.counting.COUNT_SQL` on BigQuery: one plain query, with guard rails.

    The AoU workbench refuses CDR reads from BigQuery sessions and copies of CDR rows into
    tables (experiment 2026-12-14-usage-port-guards-off, runs 1 and 2), so nothing is
    stored server-side: the link set travels with the query as one INT64 array
    (`pack_links`) and `{t:links}` unpacks it.

    Guard rails (run 3 burned 634 slot-hours on one query before it was cancelled):
    every query is dry-run first and its bytes printed; `max_gb` caps the bytes billed
    (BigQuery refuses the job above it); `timeout_min` makes BigQuery cancel a job that
    runs longer. A run can also count a person sample first (`counting.sample_clause`).
    """

    # One INT64 per link (`pack_links`). Run 4 joined two arrays on their offsets instead
    # and spent 9 slot-hours on a 1% trial: a join of two 54k-element arrays, a cost the
    # sample does not shrink, paid again at each reference to `links`. One array needs no
    # join.
    LINKS_SQL = ("(SELECT DIV(k, 67108864) AS concept_id, "
                 "MOD(DIV(k, 4), 16777216) AS target, MOD(k, 4) + 1 AS step "
                 "FROM UNNEST(@lk) AS k)")

    def __init__(self, cdr_dataset: str | None = None, billing_project: str | None = None,
                 client=None, max_gb: float = 200.0, timeout_min: float = 30.0):
        import os
        from google.cloud import bigquery
        self._bq = bigquery
        self.cdr = cdr_dataset or os.environ["WORKSPACE_CDR"]
        self.client = client or bigquery.Client(
            project=billing_project or os.environ.get("GOOGLE_PROJECT"))
        self.max_gb = float(max_gb)
        self.timeout_ms = int(float(timeout_min) * 60_000)
        self._params: list = []
        self.gb_billed = 0.0
        self.slot_hours = 0.0

    def table(self, name: str) -> str:
        return self.LINKS_SQL if name == "links" else f"`{self.cdr}.{name}`"

    def load_links(self, encoded: pd.DataFrame) -> None:
        """`encoded`: `counting.encode_links` output (concept_id, target, step)."""
        self._params = [self._bq.ArrayQueryParameter("lk", "INT64", pack_links(encoded))]

    def run(self, sql: str, label: str = "query") -> pd.DataFrame:
        import sys
        import time
        from aou_mondo.counting import fill_tables
        text = fill_tables(sql, self.table)
        params = self._params if "@lk" in text else []
        dry = self.client.query(text, job_config=self._bq.QueryJobConfig(
            query_parameters=params, dry_run=True, use_query_cache=False))
        est = (dry.total_bytes_processed or 0) / 1e9
        sys.stderr.write(f"[bq] {label}: dry run {est:.1f} GB to read "
                         f"(cap {self.max_gb:.0f} GB, timeout {self.timeout_ms // 60000} min)\n")
        sys.stderr.flush()
        if est > self.max_gb:
            raise RuntimeError(f"{label}: would read {est:.1f} GB, over the cap of "
                               f"{self.max_gb:.0f} GB (raise --max-gb to allow)")
        t0 = time.time()
        job = self.client.query(text, job_config=self._bq.QueryJobConfig(
            query_parameters=params, maximum_bytes_billed=int(self.max_gb * 1e9),
            job_timeout_ms=self.timeout_ms))
        df = job.to_dataframe()
        gb = (job.total_bytes_billed or 0) / 1e9
        sh = (job.slot_millis or 0) / 3.6e6
        self.gb_billed += gb
        self.slot_hours += sh
        sys.stderr.write(f"[bq] {label}: {gb:.1f} GB billed, {sh:.2f} slot-hours, "
                         f"{time.time() - t0:.0f} s\n")
        sys.stderr.flush()
        return df

    def close(self) -> None:
        pass


class BigQueryLabels(BigQueryUsage):
    """Runs `aou_mondo.labels.LABEL_SQL` with `BigQueryUsage`'s guard rails. Nothing is
    stored server-side: the config links (`labels.pack_config_links`), the Mondo closure
    (`labels.pack_closure`) and the config ids travel with the query as INT64 arrays."""

    LABEL_TABLES = {
        "cfg_links": ("(SELECT DIV(k, 1073741824) AS concept_id, "
                      "MOD(DIV(k, 64), 16777216) AS target, MOD(DIV(k, 16), 4) + 1 AS step, "
                      "MOD(k, 16) AS mask FROM UNNEST(@lk) AS k)"),
        "closure": ("(SELECT DIV(x, 16777216) AS term, MOD(x, 16777216) AS anc "
                    "FROM UNNEST(@clo) AS x)"),
        "cfgs": "(SELECT cfg FROM UNNEST(@cfgs) AS cfg)",
    }

    def table(self, name: str) -> str:
        return self.LABEL_TABLES.get(name) or f"`{self.cdr}.{name}`"

    def load_labels(self, links, closure, ncfg: int) -> None:
        from aou_mondo.labels import pack_closure, pack_config_links
        A = self._bq.ArrayQueryParameter
        self._params = [A("lk", "INT64", pack_config_links(links)),
                        A("clo", "INT64", pack_closure(closure)),
                        A("cfgs", "INT64", list(range(int(ncfg))))]
