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


def test_rare_label_set_loads_as_a_mondo_label_set(tmp_path):
    import dismech_ribbon as dr
    out = tmp_path / "rare.tsv"
    es.write_label_set(out, {"MONDO:0000002", "MONDO:0000004"},
                       {"MONDO:0000002": "a\tb"}, {"MONDO:0000004"},
                       es.rare_subset_header("2026-06-02"))
    assert es.read_label_set(out) == {"MONDO:0000002", "MONDO:0000004"}
    rb = dr.load_ribbon(out)
    assert rb.source == "mondo" and rb.mondo_ids == {"MONDO:0000002", "MONDO:0000004"}
    assert [r.category for r in rb.rows] == ["Rare", "Genetic"]
    ident = dr.label_set_identity(rb)
    assert ident.startswith("mondo:") and ":2:" in ident
    other = tmp_path / "rare2.tsv"
    es.write_label_set(other, {"MONDO:0000002", "MONDO:0000004"}, {}, set(),
                       es.rare_subset_header("2026-07-01"))
    assert dr.label_set_identity(dr.load_ribbon(other)) != ident   # release pins it


def test_compare_only_keeps_the_sets_own_nodes(tmp_path, capsys):
    """--only: the readout's ancestors (scored for the stacked product) drop out."""
    import compare_incident_runs as cir
    for run in ("a", "b"):
        d = tmp_path / run
        d.mkdir()
        (d / "readout_dag.json").write_text(json.dumps(
            {"int2cid": {"1": 2, "2": 3, "3": 4}, "name_by_id": {}}))
        per = {str(i): {"auc_incident": 0.6 + 0.01 * i, "n_pos_incident": 30}
               for i in (1, 2, 3)}
        (d / "p.json").write_text(json.dumps(
            {"history_stacked": {"per_node": per}, "history_flat": {"per_node": per}}))
    tsv = tmp_path / "set.tsv"
    tsv.write_text("# mondo_subset: x\nmondo_id\tcategory\nMONDO:0000002\tRare\n"
                   "MONDO:0000004\tGenetic\n")
    cir.main(["x", str(tmp_path / "a"), "p.json", str(tmp_path / "b"), "p.json",
              "--only", str(tsv)])
    out = capsys.readouterr().out
    assert "## history_stacked — 2 nodes shared" in out


def test_write_rare_kept_in_runs_is_the_union_of_their_kept_rare_nodes(tmp_path, monkeypatch):
    import types
    for name, nodes in (("r1", ["MONDO:0000002"]), ("r2", ["MONDO:0000003", "MONDO:0000005"])):
        d = tmp_path / name
        d.mkdir()
        (d / "label_dag.json").write_text(json.dumps(
            {"node_set": {"nodes": nodes, "parents": [[n, []] for n in nodes]}}))
    nodes = pd.DataFrame({"id": ["MONDO:0000002", "MONDO:0000003", "MONDO:0000004"],
                          "subsets": ["gard_rare", "nord_rare", "orphanet_rare"],
                          "name": ["a", "b", "c"]})
    edges = pd.DataFrame({"subject": ["MONDO:0000003"], "relation": [es.GERMLINE_GENE]})
    fake = types.SimpleNamespace(nodes_df=nodes, edges_df=edges,
                                 label_of=dict(zip(nodes.id, nodes.name)))
    import aou_mondo.ontology as onto
    monkeypatch.setattr(onto, "load_mondo", lambda *a, **k: fake)
    out = tmp_path / "rare.tsv"
    assert es.main(["--write-rare", str(out), "--kept-in", str(tmp_path / "r1"),
                    "--kept-in", str(tmp_path / "r2")]) == 0
    assert es.read_label_set(out) == {"MONDO:0000002", "MONDO:0000003"}
    assert "kept in r1, r2" in out.read_text().splitlines()[0]
