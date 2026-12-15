"""Fetch a Mondo release (version-keyed local cache) and load its KG-TSV graph.

Ported from `charmpheno:claude/dismech-ribbon:charmpheno/charmpheno/mondo/ontology.py`
(CHARMPheno commit f1eaa28). The Spark `read_bq` helper is not ported: BigQuery access
lives in `aou_mondo.vocab` (ADR 2026-12-14-bigquery-and-pandas-not-spark).
"""
from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from aou_mondo.graph import parent_adjacency
from aou_mondo.identity import MONDO_VERSION

MONDO_RELEASE = "https://github.com/monarch-initiative/mondo/releases/download/v{v}/{f}"


def download_cached(version: str, filename: str, cache_dir: Path) -> Path:
    """`<cache_dir>/<version>_<filename>`, downloaded from the Mondo release once.

    Keyed by the release version, so a cached file never stands in for another release;
    a zero-byte file (an interrupted download) is fetched again."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{version}_{filename}"
    if dest.exists() and dest.stat().st_size > 0:
        sys.stderr.write(f"[mondo] cache hit {dest}\n")
        return dest
    url = MONDO_RELEASE.format(v=version, f=filename)
    sys.stderr.write(f"[mondo] downloading {url}\n")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 (pinned Monarch release URL)
    return dest


@dataclass
class MondoRelease:
    """One Mondo release as frames plus the disease is-a graph the mapping uses.

    `child_adj` / `parent_adj` are over Disease --subclass_of--> Disease edges with
    obsolete endpoints dropped (`omop_mapping.disease_child_adjacency`)."""
    version: str
    nodes_df: object
    edges_df: object
    child_adj: dict
    parent_adj: dict
    label_of: dict


def mondo_from_frames(nodes_df, edges_df, version: str = "test") -> MondoRelease:
    from aou_mondo.omop_mapping import disease_child_adjacency
    child_adj = disease_child_adjacency(edges_df, nodes_df)
    return MondoRelease(
        version=version, nodes_df=nodes_df, edges_df=edges_df, child_adj=child_adj,
        parent_adj=parent_adjacency(child_adj),
        label_of={str(i): str(n) for i, n in zip(nodes_df["id"], nodes_df["name"])})


def load_mondo(version: str = MONDO_VERSION, cache_dir="data/mondo") -> MondoRelease:
    """Download (once) and parse `mondo_nodes.tsv` / `mondo_edges.tsv` of a release."""
    import pandas as pd
    cache = Path(cache_dir)
    nodes = pd.read_csv(download_cached(version, "mondo_nodes.tsv", cache),
                        sep="\t", low_memory=False)
    edges = pd.read_csv(download_cached(version, "mondo_edges.tsv", cache),
                        sep="\t", low_memory=False)
    return mondo_from_frames(nodes, edges, version=version)
