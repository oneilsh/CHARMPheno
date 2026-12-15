"""DAG-gated labels from aou-on-mondo's ladder (the clinical paper's label space).

Plan docs/superpowers/plans/2026-12-15-aou-mondo-labels-plan.md, WP3/WP4. The rule, as
sized in aou-on-mondo's experiments 2026-12-15-1936-label-sizing, -2021-label-rules and
-2055-hpo-claims, one methods sentence per step:

  1. labels come from `condition_occurrence`, which carries the source concept; the
     tokens stay `condition_era` counts;
  2. a term's own ICD code labels that term first (source-exact);
  3. otherwise the standard concept's exact Mondo terms, under the release guards
     (guards-v5: subtype capture, and the most-specific guard at the exact steps);
  4. codes with an exact HPO term (HPO 2026-06-23 xrefs) are phenotypes: they do not
     climb;
  5. everything else climbs to its nearest mapped SNOMED ancestor.

What lives here:

  * `build_aou_label_inputs`: the ladder (`aou_mondo.build.build_mapping`, rungs
    `source_climb_hpo`, release guards) over `SparkVocab`, as two code maps (source
    concept -> term, standard concept -> term) and the label subgraph over the codes
    patients carry. It takes the place of `native_dag.build_mondo_native_fit_inputs`
    on the `mondo_ladder: aou` path.
  * `load_condition_label_events`: `condition_occurrence` rows with their source
    concept, for the label frame and the all-ever gate.
  * `make_ladder_attested_provider`: the attestation (joins only, ADR 0047). A row whose
    source concept is a source key labels by source alone. Any other row labels by its
    standard concept. A frame without a source column (`condition_era`) labels by
    standard alone. That is `aou_mondo.ladder.CodeLadder.resolve`'s precedence, tested
    against it.

The ladder's identity tuple (`aou_mondo` version, Mondo, HPO, vocabulary, guard
version) and the vendored commit are what the caches key on (WP5), not this module's
source.
"""
from __future__ import annotations

from typing import NamedTuple

LABEL_DATE_COL = "condition_start_date"
SRC_COL = "src_concept_id"


class AouLabelInputs(NamedTuple):
    """`native_dag.MondoLabelInputs` plus the source-keyed code map.

    dag             `{curie: [parent curies]}`: the label subgraph.
    code_map_sdf    `(std_cid long, node_id string, node_cid long)`: standard concept ->
                    term (rungs 2 and 4). The bundle carries it as `native_code_map`.
    source_map_sdf  `(src_cid long, node_id string, node_cid long)`: source concept ->
                    term (rung 1).
    node_ids        the subgraph's curies (sorted).
    names           `{curie: Mondo label}`.
    stats           the build receipt (counts of codes and terms, the identity).
    """
    dag: dict
    code_map_sdf: object
    source_map_sdf: object
    node_ids: list
    names: dict
    stats: dict


def ladder_code_maps(ladder) -> tuple[list, list]:
    """`(source_rows, standard_rows)` of `(concept_id, mondo_id)` from a `CodeLadder`:
    rung 1 keyed by source concept; rungs 2 and 4 keyed by standard concept. HPO-claimed
    codes (rung 3) label no Mondo term, so they are in neither (the ladder already keeps
    them out of the climb)."""
    r = ladder.rungs
    src = sorted({(int(c), str(t)) for c, ts in ladder.source_exact.items() for t in ts}
                 if r.source_exact else set())
    std = set()
    if r.standard_exact:
        std |= {(int(c), str(t)) for c, ts in ladder.standard_exact.items() for t in ts}
    if r.climb:
        std |= {(int(c), str(t)) for c, ts in ladder.climbed.items()
                if int(c) not in ladder.standard_exact for t in ts}
    return src, sorted(std)


def build_aou_label_inputs(spark, *, cdr, billing, mondo_version="2026-06-02",
                           mondo_cache_dir="data/mondo", hpo_version="2026-06-23",
                           hpo_cache_dir="data/hpo", branch_root=None,
                           label_table="condition_occurrence",
                           _vocab=None, _mondo=None, _hpo_obo=None) -> AouLabelInputs:
    """Build the ladder and the label subgraph (BigQuery reads through Spark).

    The climb's universe and the subgraph are the codes in `label_table` over the WHOLE
    population (no person_mod), as the native build does: a corpus-independent
    property, so every corpus of the CDR gets the same ladder. `_vocab` / `_mondo` /
    `_hpo_obo` are test seams (a `VocabSource`, a `MondoRelease`, the hp.obo text)."""
    import pandas as pd
    from pyspark.sql import functions as F
    from pyspark.sql.functions import broadcast

    from aou_mondo.build import Guards, build_mapping
    from aou_mondo.graph import descendants
    from aou_mondo.hpo import load_hpo_obo, xrefs_to_sssom
    from aou_mondo.ladder import COUNT_SPACES
    from aou_mondo.ontology import load_mondo
    from charmpheno.mondo.aou_vocab import SparkVocab
    from charmpheno.mondo.native_dag import mondo_cid, subgraph_parents
    from charmpheno.mondo.ontology import read_bq

    def read(t):
        return read_bq(spark, cdr, billing, t)
    vocab = _vocab or SparkVocab(spark, read)
    mondo = _mondo or load_mondo(mondo_version, mondo_cache_dir)
    obo = _hpo_obo if _hpo_obo is not None else load_hpo_obo(hpo_version, hpo_cache_dir)
    b = build_mapping(mondo, vocab, rungs=COUNT_SPACES[LABEL_RUNGS],
                      guards=Guards(), hpo_sssom=xrefs_to_sssom(obo),
                      climb_universe=label_table)
    src_rows, std_rows = ladder_code_maps(b.ladder)

    # The codes patients carry (whole population): the subgraph is built from them.
    co = read(label_table)
    src_col = ("condition_source_concept_id" if label_table == "condition_occurrence"
               else None)

    def carried(rows, col):
        if not rows or col is None:
            return set()
        keys = broadcast(spark.createDataFrame(pd.DataFrame(
            {"k": sorted({c for c, _ in rows})}, dtype="int64")))
        used = co.select(F.col(col).cast("long").alias("k")).where(
            F.col("k").isNotNull()).distinct()
        return {int(r[0]) for r in used.join(keys, "k", "inner").collect()}
    src_carried = carried(src_rows, src_col)
    std_carried = carried(std_rows, "condition_concept_id")
    src_rows = [(c, t) for c, t in src_rows if c in src_carried]
    std_rows = [(c, t) for c, t in std_rows if c in std_carried]

    within = None
    n_outside = 0
    if branch_root:
        within = {str(branch_root)} | {str(x) for x in
                                       descendants(mondo.child_adj, str(branch_root))}
        n_outside = sum(1 for _c, t in src_rows + std_rows if t not in within)
        src_rows = [(c, t) for c, t in src_rows if t in within]
        std_rows = [(c, t) for c, t in std_rows if t in within]

    coded = sorted({t for _c, t in src_rows + std_rows})
    dag = subgraph_parents(coded, mondo.parent_adj, within=within)
    names = {n: mondo.label_of.get(n, n) for n in dag}

    def sdf(rows, key):
        return spark.createDataFrame(pd.DataFrame(
            {key: [c for c, _ in rows], "node_id": [t for _, t in rows],
             "node_cid": [mondo_cid(t) for _, t in rows]},
            columns=[key, "node_id", "node_cid"]).astype(
            {key: "int64", "node_id": str, "node_cid": "int64"}))
    rep = b.report
    stats = {
        "ladder": "aou",
        "identity": b.identity.as_dict(),
        "identity_key": b.identity.key(),
        "n_source_codes": len({c for c, _ in src_rows}),
        "n_standard_codes": len({c for c, _ in std_rows}),
        "n_hpo_claimed_codes": len(b.ladder.hpo_exact),
        "n_climbed_codes": len(b.ladder.climbed),
        "n_coded_terms": len(coded),
        "n_nodes": len(dag),
        "n_multi_parent": sum(1 for ps in dag.values() if len(ps) > 1),
        "n_top": sum(1 for ps in dag.values() if not ps),
        "branch": str(branch_root or ""),
        "n_code_rows_outside_branch": int(n_outside),
        **{k: rep[k] for k in ("n_xref_excluded", "n_maps_to_excluded",
                               "n_subtype_capture_links", "n_multimap_dropped",
                               "n_most_specific_standard_codes",
                               "n_most_specific_source_codes",
                               "n_flagged_links_in_release")
           if k in rep},
    }
    return AouLabelInputs(dag=dag, code_map_sdf=sdf(std_rows, "std_cid"),
                          source_map_sdf=sdf(src_rows, "src_cid"),
                          node_ids=sorted(dag), names=names, stats=stats)


LABEL_RUNGS = "source_climb_hpo"


def vendored_commit() -> str:
    """The aou-on-mondo commit `charmpheno/aou_mondo/` was pulled from
    (`VENDORED_FROM`), or "unknown"."""
    from pathlib import Path
    import aou_mondo
    f = Path(aou_mondo.__file__).parent / "VENDORED_FROM"
    try:
        return f.read_text().split()[2]
    except (OSError, IndexError):
        return "unknown"


def aou_key_identity(*, hpo_version, label_table="condition_occurrence") -> str:
    """What the bundle key folds for this path, known before any build: the mapping's
    package and guard version, the vendored commit, the HPO release, the rungs and the
    label table. (The Mondo release, CDR and branch are folded by the key already; the
    vocabulary version is the CDR's.)"""
    from aou_mondo.identity import GUARD_VERSION, PACKAGE_VERSION
    return (f"aou_mondo={PACKAGE_VERSION}|guards={GUARD_VERSION}|vendored="
            f"{vendored_commit()}|hpo={hpo_version}|rungs={LABEL_RUNGS}|"
            f"labels={label_table}")


def format_aou_build_report(stats) -> str:
    """One line for the driver log (counts of codes and terms only)."""
    return ("[aou-ladder] " + stats.get("identity_key", "?") + " | source codes "
            f"{stats['n_source_codes']:,}, standard codes {stats['n_standard_codes']:,} "
            f"(climbed {stats['n_climbed_codes']:,}; HPO-claimed, no climb "
            f"{stats['n_hpo_claimed_codes']:,}) | coded terms {stats['n_coded_terms']:,}"
            f" -> subgraph {stats['n_nodes']:,} nodes ({stats['n_top']:,} top, "
            f"{stats['n_multi_parent']:,} multi-parent) | subtype-capture links "
            f"{stats.get('n_subtype_capture_links', 0)} | most-specific standard codes "
            f"{stats.get('n_most_specific_standard_codes', 0)}")


def load_condition_label_events(spark, *, cdr, billing, person_mod=None):
    """`condition_occurrence` as label events: `(person_id, concept_id, src_concept_id,
    condition_start_date)`, with the corpus's person sample (`MOD(person_id, M) == 0`,
    as `charmpheno.omop.load_omop_bigquery`'s `person_sample_mod`)."""
    from pyspark.sql import functions as F
    from charmpheno.mondo.ontology import read_bq
    co = read_bq(spark, cdr, billing, "condition_occurrence")
    if person_mod is not None and int(person_mod) > 1:
        co = co.where((F.col("person_id") % int(person_mod)) == 0)
    return (co.select("person_id",
                      F.col("condition_concept_id").cast("long").alias("concept_id"),
                      F.col("condition_source_concept_id").cast("long").alias(SRC_COL),
                      F.col(LABEL_DATE_COL))
            .where(F.col("concept_id").isNotNull() | F.col(SRC_COL).isNotNull()))


def make_ladder_attested_provider(code_map_sdf, source_map_sdf, *, doc_spec):
    """A `provider(events_df) -> attested_df` for the assembler's `attested_provider`
    seam, with `native_dag.make_mondo_native_attested_provider`'s contract.

    Per document, the labels are the Mondo terms its rows resolve to. With a
    `src_concept_id` column, a row whose source concept is a source key labels by
    source alone (rung 1), and every other row by its standard concept (rungs 2 and 4).
    Without that column, every row labels by its standard concept. A full roster is
    LEFT-joined so documents with no resolvable code keep an empty `labels` array.
    Joins, not UDFs."""
    from pyspark.sql import functions as F
    from pyspark.sql.functions import broadcast

    def provider(events_df):
        cm = code_map_sdf.select("std_cid",
                                 F.col("node_id").cast("string").alias("node_id"))
        ev = doc_spec.derive_docs(events_df)
        roster = ev.groupBy("doc_id").agg(
            F.first("person_id").alias("person_id"),
            F.first("source_cohort").alias("source_cohort"))
        if SRC_COL in ev.columns and source_map_sdf is not None:
            sm = source_map_sdf.select(
                "src_cid", F.col("node_id").cast("string").alias("node_id"))
            src_hits = (ev.join(broadcast(sm), ev[SRC_COL] == sm["src_cid"], "inner")
                        .select("doc_id", "node_id"))
            keys = sm.select("src_cid").distinct()
            rest = ev.join(broadcast(keys), ev[SRC_COL] == keys["src_cid"], "left_anti")
            std_hits = (rest.join(broadcast(cm), rest["concept_id"] == cm["std_cid"],
                                  "inner").select("doc_id", "node_id"))
            pair_df = src_hits.unionByName(std_hits).distinct()
        else:
            pair_df = (ev.join(broadcast(cm), ev["concept_id"] == cm["std_cid"], "inner")
                       .select("doc_id", "node_id").distinct())
        attested = (pair_df.groupBy("doc_id")
                    .agg(F.array_sort(F.collect_set("node_id")).alias("labels")))
        return (roster.join(attested, on="doc_id", how="left")
                .withColumn("labels",
                            F.coalesce(F.col("labels"), F.array().cast("array<string>"))))

    return provider
