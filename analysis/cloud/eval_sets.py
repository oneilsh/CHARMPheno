"""Candidate evaluation node sets for the per-node new-diagnosis readout, defined from
Mondo alone (no DisMech), counted on a fitted run. Pooled: counts of nodes only.

Why: the DisMech ribbon (`label_sets/dismech_ribbon.tsv`) is growing toward Mondo in
general, has no citable reference, and moves faster than a paper's review cycle. The
candidates here are rules over things the run already pins (the Mondo release, the
fitted node set after the drop):

- **kept leaves**: kept nodes with no kept child in the fitted DAG (the most specific
  Mondo diseases with enough training documents to get a topic; often a Mondo
  interior term whose children were all pruned);
- **rare**: a Mondo term a trusted rare-disease registry lists in its `subsets`
  (GARD, Orphanet, NORD; `aou_mondo.usage.rare_from_nodes`, the rule the public usage
  dashboard uses);
- **germline gene**: a Mondo term with a "has material basis in germline mutation in"
  relation (RO:0004003) in the release's edges.

Counts per set: nodes; nodes the run's readout DAG holds (`readout_dag.json`); nodes
with per-node incident results (>= EGRESS_FLOOR incident positives and negatives;
`prevalence_check.node_aucs_from_metrics`) in the given prevalence file, by band of
incident positives. A node outside the readout that produced the file has no incident
count yet: the remaining counts need a readout over the set (`--write-tsv` writes it
as a label-set TSV for `--readout-nodes`, inside the run directory).

    python3 analysis/cloud/eval_sets.py <run> [--ribbon TSV] [--prevalence FILE]
        [--mondo-version V] [--mondo-cache DIR] [--write-tsv NAME]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

GERMLINE_GENE = "RO:0004003"   # has material basis in germline mutation in
BANDS = ((20, 50), (50, 100), (100, 300), (300, 1000), (1000, None))
ARM = "history_stacked"


def kept_nodes_and_leaves(node_set: dict) -> tuple[set, set]:
    """(kept, kept leaves) from `label_dag.json`'s `node_set` (`NodeSet.to_dict`): a
    leaf is a kept node no kept node names as a parent."""
    kept = {str(n) for n in node_set["nodes"]}
    parents = {str(p) for _, ps in node_set["parents"] for p in ps}
    return kept, kept - parents


def mondo_tags(nodes_df, edges_df) -> tuple[set, set]:
    """(rare, germline gene) Mondo curies of a release."""
    from aou_mondo.usage import rare_from_nodes
    rare, _ = rare_from_nodes(nodes_df)
    gene = set(edges_df.loc[edges_df["relation"] == GERMLINE_GENE, "subject"].astype(str))
    return set(rare), gene


def curie(cid: int) -> str:
    return f"MONDO:{int(cid):07d}"


def incident_by_curie(run: Path, prevalence: str, arm: str = ARM) -> tuple[set, dict]:
    """(curies in the readout DAG, {curie: incident positives}) for the nodes the
    prevalence file has results for (it holds only nodes at or over the floor)."""
    rd = json.loads((run / "readout_dag.json").read_text())
    i2c = {int(k): int(v) for k, v in rd["int2cid"].items()}
    in_readout = {curie(c) for c in i2c.values() if c >= 0}
    inc = {}
    path = run / prevalence
    if path.exists():
        per = json.loads(path.read_text())[arm]["per_node"]
        for k, v in per.items():
            c = i2c.get(int(k))
            if c is not None and c >= 0:
                inc[curie(c)] = int(v["n_pos_incident"])
    return in_readout, inc


def band_counts(values) -> str:
    out = []
    for lo, hi in BANDS:
        n = sum(1 for x in values if x >= lo and (hi is None or x < hi))
        out.append(f"{lo}-{hi if hi else 'inf'}: {n}")
    return " · ".join(out)


def count_lines(sets: dict, in_readout: set, inc: dict) -> list[str]:
    """One pooled line per set: nodes, in the readout DAG, with incident results."""
    lines = []
    for name, s in sets.items():
        evaluated = [inc[n] for n in s if n in inc]
        lines.append(f"{name:<34} {len(s):>6} nodes · in readout {len(s & in_readout):>5}"
                     f" · >= 20 incident {len(evaluated):>5}"
                     + (f" ({band_counts(evaluated)})" if evaluated else ""))
    return lines


def read_label_set(tsv) -> set:
    with open(tsv) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    head = lines[0].rstrip("\n").split("\t")
    i = head.index("mondo_id")
    return {ln.rstrip("\n").split("\t")[i] for ln in lines[1:] if ln.strip()}


def write_label_set(path: Path, nodes, label_of: dict, rare: set, gene: set) -> None:
    """A label-set TSV for `--readout-nodes` (mondo_id, disorder_name, category)."""
    with open(path, "w") as fh:
        fh.write("# Mondo-only evaluation set (analysis/cloud/eval_sets.py)\n")
        fh.write("mondo_id\tdisorder_name\tcategory\n")
        for n in sorted(nodes):
            cat = "Genetic" if n in gene else ("Rare" if n in rare else "")
            fh.write(f"{n}\t{label_of.get(n, '')}\t{cat}\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--ribbon", default="analysis/cloud/label_sets/dismech_ribbon.tsv")
    p.add_argument("--prevalence", default="prevalence_check_stacked_nodes.json")
    p.add_argument("--mondo-version", default="2026-06-02")
    p.add_argument("--mondo-cache", default="data/mondo")
    p.add_argument("--write-tsv", default="", metavar="NAME",
                   help="write the rare kept leaves as a label-set TSV into the run dir")
    a = p.parse_args(argv)
    from aou_mondo.ontology import load_mondo
    m = load_mondo(a.mondo_version, a.mondo_cache)
    rare, gene = mondo_tags(m.nodes_df, m.edges_df)
    node_set = json.loads((a.run / "label_dag.json").read_text())["node_set"]
    kept, leaves = kept_nodes_and_leaves(node_set)
    ribbon = read_label_set(a.ribbon) if a.ribbon else set()
    in_readout, inc = incident_by_curie(a.run, a.prevalence)
    sets = {
        "kept": kept, "kept ∩ ribbon": kept & ribbon,
        "kept leaves": leaves, "kept leaves ∩ ribbon": leaves & ribbon,
        "rare kept": kept & rare, "rare kept leaves": leaves & rare,
        "rare kept leaves ∩ ribbon": leaves & rare & ribbon,
        "rare kept leaves, germline gene": leaves & rare & gene,
        "kept leaves, germline gene": leaves & gene,
        "ribbon nodes, germline gene (kept)": kept & ribbon & gene,
    }
    print(f"# Evaluation-set counts: {a.run.name} (Mondo {a.mondo_version}; "
          f"incident: {a.prevalence}, {ARM}). Counts of nodes only.")
    print(f"Mondo release: {len(rare)} rare-tagged terms (GARD/Orphanet/NORD), "
          f"{len(gene)} with a germline gene; ribbon {len(ribbon)} terms, "
          f"{len(ribbon & rare)} rare-tagged, {len(ribbon & gene)} with a germline gene")
    for line in count_lines(sets, in_readout, inc):
        print(line)
    if a.write_tsv:
        out = a.run / a.write_tsv
        write_label_set(out, leaves & rare, m.label_of, rare, gene)
        print(f"wrote {len(leaves & rare)} rare kept leaves -> {out} (workspace-internal)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
