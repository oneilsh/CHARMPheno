"""Mondo -> OMOP standard Condition concept: a port of Monarch's mondo2omop.

A faithful port of `mondo_to_omop.py` (https://github.com/monarch-initiative/mondo2omop)
into pure functions over frames, so it runs against BigQuery vocabulary slices instead
of local CSVs. The mapping semantics are the original's: the same disease filters, the
same `same_as` -> (SNOMED | MeSH | ICD10CM) parse, the same `concept`
(concept_code, vocabulary_id) join, the same 'Maps to' -> standard `Condition` concept
resolution, and the same rare-subset flags. Changes from the original:

- file reads and `input()` become function arguments;
- `networkx.descendants` becomes an identical closure (`aou_mondo.graph.descendants`);
- an optional `restrict_mondo_ids` prefilters the node set.

Ported from `charmpheno:claude/dismech-ribbon:charmpheno/charmpheno/mondo/omop_mapping.py`
(commit f1eaa28), which is semantically identical to
`charmpheno:main:analysis/cloud/mondo_to_omop_mapping.py` (commit 7f7883c).
Original authorship credit: monarch-initiative/mondo2omop.

The guards (`aou_mondo.guards`) act on this function's output; this module stays the
unguarded port, so it can be compared with the original.
"""
from __future__ import annotations

import pandas as pd

from aou_mondo.graph import descendants as _descendants

# Mondo roots used by the original's include / exclude filters.
HUMAN_DISEASE = "MONDO:0700096"
DISEASE_SUSCEPTIBILITY = "MONDO:0042489"
DISEASE_CHARACTERISTIC = "MONDO:0021125"
INJURY = "MONDO:0021178"

# same_as URI prefixes -> OMOP vocabulary_id (the original's mapping).
XREF_PREFIXES = {
    "http://identifiers.org/snomedct/": "SNOMED",
    "http://identifiers.org/mesh/": "MeSH",
    "http://purl.bioontology.org/ontology/ICD10CM/": "ICD10CM",
}
XREF_VOCABULARIES = tuple(XREF_PREFIXES.values())
RARE_SUBSETS = (
    "rare", "gard_rare", "nord_rare", "orphanet_rare", "inferred_rare", "mondo_rare",
)


def disease_child_adjacency(edges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> dict:
    """parent (object) -> [children (subject)] over Disease --subclass_of--> Disease
    edges with obsolete endpoints dropped (the original's graph build)."""
    cat = dict(zip(nodes_df["id"], nodes_df["category"]))
    name = {k: str(v) for k, v in zip(nodes_df["id"], nodes_df["name"])}
    adj: dict[str, list[str]] = {}
    for subj, obj, pred in zip(edges_df["subject"], edges_df["object"],
                               edges_df["predicate"]):
        if pred != "biolink:subclass_of":
            continue
        if cat.get(subj) != "biolink:Disease" or cat.get(obj) != "biolink:Disease":
            continue
        if "obsolete" in name.get(subj, "") or "obsolete" in name.get(obj, ""):
            continue
        adj.setdefault(obj, []).append(subj)   # object is the parent of subject
    return adj


def disease_nodes(nodes_df: pd.DataFrame, child_adj: dict) -> pd.DataFrame:
    """Disease nodes under human disease, minus susceptibility / characteristic /
    injury / obsolete: the original's node filter."""
    nodes = nodes_df[nodes_df["category"] == "biolink:Disease"].copy()
    nodes["name"] = nodes["name"].astype(str)
    nodes = nodes[~nodes["name"].str.contains(r"obsolete(?!$)", regex=True)]
    keep = _descendants(child_adj, HUMAN_DISEASE)
    drop = (_descendants(child_adj, DISEASE_SUSCEPTIBILITY)
            | _descendants(child_adj, DISEASE_CHARACTERISTIC)
            | _descendants(child_adj, INJURY))
    return nodes[nodes["id"].isin(keep) & ~nodes["id"].isin(drop)]


def same_as_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Explode `same_as` to (id, concept_code, vocabulary_id) rows for the three
    external vocabularies."""
    df = nodes[["id", "same_as"]].copy()
    df["xref"] = df["same_as"].str.split("|")
    df = df.explode("xref").dropna(subset=["xref"])
    frames = []
    for prefix, vocab in XREF_PREFIXES.items():
        hit = df[df["xref"].str.startswith(prefix)].copy()
        hit["concept_code"] = hit["xref"].str.replace(prefix, "", regex=False)
        hit["vocabulary_id"] = vocab
        frames.append(hit[["id", "concept_code", "vocabulary_id"]])
    return pd.concat(frames, ignore_index=True)


def subsets_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Binary rare-designation columns per Mondo id, from the `subsets` field."""
    df = nodes[["id", "subsets"]].copy()
    df["subset"] = df["subsets"].str.split("|")
    df = df.explode("subset")
    out = pd.DataFrame({"id": nodes["id"].unique()})
    for flag in RARE_SUBSETS:
        ids = set(df.loc[df["subset"] == flag, "id"])
        out[flag] = out["id"].isin(ids).astype(int)
    return out


def source_xrefs(*, mondo_edges_df, mondo_nodes_df, restrict_mondo_ids=None):
    """(mondo_id, concept_code, vocabulary_id) `same_as` xrefs of the disease nodes.

    Lets a caller bound the large `concept` / `concept_relationship` reads to the codes
    the mapping can hit. (CHARMPheno name: `seed_source_xrefs`.)"""
    child_adj = disease_child_adjacency(mondo_edges_df, mondo_nodes_df)
    nodes = disease_nodes(mondo_nodes_df, child_adj)
    if restrict_mondo_ids is not None:
        nodes = nodes[nodes["id"].isin(restrict_mondo_ids)]
    return same_as_table(nodes).rename(columns={"id": "mondo_id"})


def build_mondo_to_omop(
    *,
    mondo_edges_df: pd.DataFrame,
    mondo_nodes_df: pd.DataFrame,
    concept_df: pd.DataFrame,
    concept_relationship_df: pd.DataFrame,
    restrict_mondo_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Mondo -> OMOP standard Condition concept, one row per (xref, mapping).

    `concept_df` needs concept_id, concept_name, vocabulary_id, domain_id,
    concept_code, standard_concept; `concept_relationship_df` needs concept_id_1,
    concept_id_2, relationship_id. Output columns: mondo_id, concept_code,
    vocabulary_id, concept_id (the source concept), concept_name, domain_id,
    standard_concept, concept_id_1, concept_id_2, standard_concept_id,
    standard_concept_name, standard_vocabulary_id, standard_domain_id,
    standard_concept_code, and the rare flags."""
    child_adj = disease_child_adjacency(mondo_edges_df, mondo_nodes_df)
    nodes = disease_nodes(mondo_nodes_df, child_adj)
    if restrict_mondo_ids is not None:
        nodes = nodes[nodes["id"].isin(restrict_mondo_ids)]

    same_as = same_as_table(nodes)
    subsets = subsets_table(nodes)

    # same_as -> OMOP concept by (concept_code, vocabulary_id).
    m = same_as.merge(concept_df, on=["concept_code", "vocabulary_id"], how="inner")
    # concept -> standard via 'Maps to'.
    maps_to = concept_relationship_df[
        concept_relationship_df["relationship_id"] == "Maps to"
    ][["concept_id_1", "concept_id_2"]]
    m = m.merge(maps_to, left_on="concept_id", right_on="concept_id_1", how="inner")

    std = concept_df[concept_df["standard_concept"] == "S"].rename(columns={
        "concept_id": "standard_concept_id",
        "concept_name": "standard_concept_name",
        "vocabulary_id": "standard_vocabulary_id",
        "domain_id": "standard_domain_id",
        "concept_code": "standard_concept_code",
    })
    std = std[std["standard_domain_id"] == "Condition"][
        ["standard_concept_id", "standard_concept_name", "standard_vocabulary_id",
         "standard_domain_id", "standard_concept_code"]]
    m = m.merge(std, left_on="concept_id_2", right_on="standard_concept_id", how="inner")
    m = m.merge(subsets, on="id", how="left")
    return m.rename(columns={"id": "mondo_id"})
