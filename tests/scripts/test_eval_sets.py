"""analysis/cloud/eval_sets.py: Mondo-only evaluation sets counted on a run."""
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "analysis" / "cloud"), str(REPO_ROOT / "charmpheno")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_sets as es  # noqa: E402

NS = {"nodes": ["MONDO:0000001", "MONDO:0000002", "MONDO:0000003", "MONDO:0000004"],
      "parents": [["MONDO:0000001", []], ["MONDO:0000002", ["MONDO:0000001"]],
                  ["MONDO:0000003", ["MONDO:0000001"]], ["MONDO:0000004", ["MONDO:0000003"]]]}


def test_kept_leaves_are_kept_nodes_no_kept_node_names_as_parent():
    kept, leaves = es.kept_nodes_and_leaves(NS)
    assert len(kept) == 4 and leaves == {"MONDO:0000002", "MONDO:0000004"}


def test_mondo_tags_use_trusted_rare_registries_and_the_germline_relation():
    nodes = pd.DataFrame({"id": ["MONDO:0000002", "MONDO:0000004", "MONDO:0000003"],
                          "subsets": ["gard_rare|rare", "rare", "orphanet_rare"]})
    edges = pd.DataFrame({"subject": ["MONDO:0000004", "MONDO:0000002"],
                          "relation": [es.GERMLINE_GENE, "RO:0002162"]})
    rare, gene = es.mondo_tags(nodes, edges)
    assert rare == {"MONDO:0000002", "MONDO:0000003"}   # the umbrella 'rare' alone is not
    assert gene == {"MONDO:0000004"}


def test_incident_counts_join_through_the_readout_dag(tmp_path):
    (tmp_path / "readout_dag.json").write_text(json.dumps(
        {"int2cid": {"0": -1, "1": 2, "2": 4, "3": 3}}))
    (tmp_path / "p.json").write_text(json.dumps(
        {"history_stacked": {"per_node": {"1": {"n_pos_incident": 25},
                                          "2": {"n_pos_incident": 400}}}}))
    in_readout, inc = es.incident_by_curie(tmp_path, "p.json")
    assert in_readout == {"MONDO:0000002", "MONDO:0000004", "MONDO:0000003"}
    assert inc == {"MONDO:0000002": 25, "MONDO:0000004": 400}
    lines = es.count_lines({"leaves": {"MONDO:0000002", "MONDO:0000004", "MONDO:0000009"}},
                           in_readout, inc)
    assert "3 nodes" in lines[0] and "in readout     2" in lines[0]
    assert ">= 20 incident     2" in lines[0] and "20-50: 1" in lines[0]
    assert "300-1000: 1" in lines[0]
    _, none = es.incident_by_curie(tmp_path, "missing.json")
    assert none == {}


def test_label_set_round_trip(tmp_path):
    out = tmp_path / "set.tsv"
    es.write_label_set(out, {"MONDO:0000002", "MONDO:0000004"},
                       {"MONDO:0000002": "a"}, {"MONDO:0000002"}, {"MONDO:0000004"})
    assert es.read_label_set(out) == {"MONDO:0000002", "MONDO:0000004"}
    rows = [ln.split("\t") for ln in out.read_text().splitlines()[2:]]
    assert rows[0][2] == "Rare" and rows[1][2] == "Genetic"
