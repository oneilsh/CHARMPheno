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
count yet: the remaining counts need a readout over the set.

The evaluation set chosen (2026-12-28, exp 0198): rare-tagged kept nodes at any depth.
Not leaves: a fitted leaf is defined by coverage (its children were pruned), so a leaf
set selects the nodes with the least training data. `--write-rare OUT --kept-in RUN
[--kept-in RUN]` writes the rare-tagged terms kept in those runs (their union) as a
label set for `--readout-nodes` and for `compare_incident_runs.py --only`.

    python3 analysis/cloud/eval_sets.py <run> [--ribbon TSV] [--prevalence FILE]
        [--mondo-version V] [--mondo-cache DIR]
    python3 analysis/cloud/eval_sets.py --write-rare OUT --kept-in RUN [--kept-in RUN]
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


def rare_subset_header(version: str) -> str:
    """The pin of the Mondo rare label set: release and rule (`dismech_ribbon`
    reads it as the set's identity)."""
    return (f"# mondo_subset: rare (GARD|Orphanet|NORD subsets) + germline gene "
            f"({GERMLINE_GENE}) as category; Mondo {version}")


def write_label_set(path: Path, nodes, label_of: dict, gene: set, header: str) -> None:
    """A label-set TSV for `--readout-nodes` (mondo_id, disorder_name, category:
    'Genetic' for a germline-gene term, else 'Rare')."""
    with open(path, "w") as fh:
        fh.write(header.rstrip("\n") + "\n")
        fh.write("mondo_id\tdisorder_name\tcategory\n")
        for n in sorted(nodes):
            name = str(label_of.get(n, "")).replace("\t", " ")
            fh.write(f"{n}\t{name}\t{'Genetic' if n in gene else 'Rare'}\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path, nargs="?")
    p.add_argument("--ribbon", default="analysis/cloud/label_sets/dismech_ribbon.tsv")
    p.add_argument("--prevalence", default="prevalence_check_stacked_nodes.json")
    p.add_argument("--mondo-version", default="2026-06-02")
    p.add_argument("--mondo-cache", default="data/mondo")
    p.add_argument("--write-rare", default="", metavar="OUT",
                   help="write the rare-tagged Mondo terms of the release as a "
                        "label-set TSV; with --kept-in, only those kept in a run")
    p.add_argument("--kept-in", type=Path, action="append", default=[],
                   metavar="RUN", help="(--write-rare) keep the terms in this run's "
                                       "node set; repeat for the union of runs")
    a = p.parse_args(argv)
    from aou_mondo.ontology import load_mondo
    m = load_mondo(a.mondo_version, a.mondo_cache)
    rare, gene = mondo_tags(m.nodes_df, m.edges_df)
    if a.write_rare:
        members, header = rare, rare_subset_header(a.mondo_version)
        if a.kept_in:
            kept_any = set()
            for run in a.kept_in:
                ns = json.loads((run / "label_dag.json").read_text())["node_set"]
                kept_any |= kept_nodes_and_leaves(ns)[0]
            members = rare & kept_any
            header += "; kept in " + ", ".join(r.name for r in a.kept_in)
        write_label_set(Path(a.write_rare), members, m.label_of, gene, header)
        print(f"wrote {len(members)} rare-tagged Mondo terms ({len(members & gene)} "
              f"with a germline gene) -> {a.write_rare}")
        if a.run is None:
            return 0
    if a.run is None:
        p.error("a run directory is needed to count (or give --write-rare)")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
