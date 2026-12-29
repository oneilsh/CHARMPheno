"""analysis/cloud/gene_umbrellas.py on a synthetic run and Mondo."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "analysis" / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "analysis" / "cloud"))

import gene_umbrellas as gu  # noqa: E402

H = gu.HGNC_PREFIX
EDGES = pd.DataFrame({
    "subject": ["MONDO:2", "MONDO:3", "MONDO:4", "MONDO:9", "MONDO:2", "MONDO:3", "MONDO:9"],
    "predicate": ["biolink:subclass_of"] * 4 + ["biolink:related_to"] * 3,
    "object": ["MONDO:1", "MONDO:1", "MONDO:1", "MONDO:3", H + "100", "http://x/ncbigene/5",
               H + "200"],
    "relation": ["rdfs:subClassOf"] * 4 + [gu.GERMLINE_GENE] * 3})
NODES = pd.DataFrame({"id": ["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4", "MONDO:9"],
                      "name": ["U", "A", "B", "C", "B-sub"]})


def test_links_propagate_from_descendants_and_ncbi_ids_are_counted():
    links, names, n_ncbi = gu.mondo_gene_links(NODES, EDGES)
    assert links["MONDO:3"] == {200} and links["MONDO:1"] == {100, 200}
    assert links["MONDO:2"] == {100} and n_ncbi == 1 and names["MONDO:9"] == "B-sub"


def _run(tmp, tokens_a, tokens_b):
    d = tmp / "run"
    d.mkdir()
    ns = {"nodes": ["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4"],
          "parents": [["MONDO:1", []], ["MONDO:2", ["MONDO:1"]], ["MONDO:3", ["MONDO:1"]],
                      ["MONDO:4", ["MONDO:1"]]],
          "support": [["MONDO:1", 1000], ["MONDO:2", 800], ["MONDO:3", 150], ["MONDO:4", 50]]}
    (d / "label_dag.json").write_text(json.dumps({"node_set": ns}))
    (d / "manifest.json").write_text(json.dumps(
        {"domain_names": ["condition", "gene"], "n_bg": 2, "tpn": 1}))
    lam = np.full((6, 3), 0.001)
    lam[2 + 1, 0] += tokens_a      # MONDO:2's topic on gene 100 (vocab index 0)
    lam[2 + 2, 1] += tokens_b      # MONDO:3's topic on gene 200 (vocab index 1)
    np.savez(d / "gated_pc_result.npz", lambda_0=np.ones((6, 2)), lambda_1=lam)
    (d / "bundle_meta.json").write_text(json.dumps(
        {"vocab_maps": [{"7": 0}, {"100": 0, "200": 1, "300": 2}]}))
    return d, ns


def test_an_umbrella_qualifies_with_two_evidenced_members_and_reports_majority(tmp_path):
    d, ns = _run(tmp_path, 30.0, 25.0)
    links, _, _ = gu.mondo_gene_links(NODES, EDGES)
    tok, vmap = gu.topic_gene_tokens(d, ns)
    support = {n: s for n, s in ns["support"]}
    recs = gu.qualify(gu.umbrellas(ns), links, support, tok, vmap, 20.0)
    assert len(recs) == 1
    r = recs[0]
    assert (r["n_members"], r["n_linked"], r["n_evidenced"], r["n_genes"]) == (3, 2, 2, 2)
    assert abs(r["majority_share"] - 800 / 1000) < 1e-9
    lines = gu.summary_lines(recs, {"MONDO:1"}, 1, 20.0)
    assert "with >= 2 members whose topic holds >= 20 expected tokens on their linked genes: 1" in lines[2]
    assert "rare-tagged: 1" in lines[3] and "> 0.5 in 1" in lines[5]


def test_too_few_tokens_does_not_qualify(tmp_path):
    d, ns = _run(tmp_path, 30.0, 5.0)
    links, _, _ = gu.mondo_gene_links(NODES, EDGES)
    tok, vmap = gu.topic_gene_tokens(d, ns)
    recs = gu.qualify(gu.umbrellas(ns), links, {}, tok, vmap, 20.0)
    assert recs[0]["n_evidenced"] == 1


def test_single_nodes_count_evidence_on_linked_genes(tmp_path):
    d, ns = _run(tmp_path, 30.0, 5.0)
    links, _, _ = gu.mondo_gene_links(NODES, EDGES)
    direct, _ = gu.direct_gene_links(EDGES)
    tok, vmap = gu.topic_gene_tokens(d, ns)
    recs = gu.single_nodes([n for n in ns["nodes"]], links, direct, tok, vmap,
                           {"MONDO:2"}, 20.0)
    by = {r["node"]: r for r in recs}
    assert set(by) == {"MONDO:1", "MONDO:2", "MONDO:3"}      # MONDO:4 has no gene
    assert by["MONDO:2"]["evidenced"] and by["MONDO:2"]["top_linked"] and by["MONDO:2"]["rare"]
    assert not by["MONDO:3"]["evidenced"] and by["MONDO:3"]["direct"] is False
    lines = gu.single_lines(recs, 4, 20.0)
    assert "3 with a linked gene" in lines[0] and "linked genes: 1 (rare-tagged 1" in lines[1]


def test_recovery_selects_blind_to_links_and_scores_against_both_nulls():
    vmap = {100: 0, 200: 1, 300: 2, 400: 3}
    freq = np.array([0.1, 0.2, 0.3, 0.4])
    tok = {"A": np.array([30.0, 5.0, 5.0, 0.0]),     # 40 tokens, linked {100}: share .75
           "B": np.array([2.0, 6.0, 10.0, 12.0]),    # 30 tokens, linked {200, 300}
           "C": np.array([15.0, 0.0, 0.0, 0.0])}     # 15 tokens: not selected, though all linked
    links = {"A": {100}, "B": {200, 300}, "C": {100}, "D": {100}}
    recs = gu.recovery(["A", "B", "C", "D"], links, tok, vmap, freq, {"B"}, 20.0)
    by = {r["node"]: r for r in recs}
    assert set(by) == {"A", "B"}
    a, b = by["A"], by["B"]
    assert abs(a["share"] - 0.75) < 1e-12 and a["top_linked"] and a["best_rank"] == 1
    assert abs(a["null_share"] - 0.1) < 1e-12
    assert abs(b["share"] - 16 / 30) < 1e-12 and not b["top_linked"]
    assert b["best_rank"] == 2 and abs(b["null_share"] - 0.5) < 1e-12 and b["rare"]
    gu.add_swap_null(recs, tok)
    assert abs(a["swap_share"] - 10 / 40) < 1e-12      # A's topic on B's genes
    assert a["swap_top"] == 0.0                          # A's top gene (100) not in B's set
    assert abs(b["swap_share"] - 2 / 30) < 1e-12 and b["swap_top"] == 0.0
    lines = gu.recovery_lines(recs)
    assert "selected: 2 nodes (rare-tagged 1;" in lines[0]
    assert any("beats the corpus null in 2/2" in ln for ln in lines)
    assert any("rare-tagged: 1 nodes" in ln for ln in lines)


def test_swap_null_with_one_node_is_nan(tmp_path):
    recs = gu.recovery(["A"], {"A": {100}}, {"A": np.array([25.0, 0.0])}, {100: 0, 200: 1},
                       np.array([0.5, 0.5]), set(), 20.0)
    gu.add_swap_null(recs, {"A": np.array([25.0, 0.0])})
    assert np.isnan(recs[0]["swap_share"]) and np.isnan(recs[0]["swap_top"])
    assert gu.recovery_lines(recs)      # no crash


def test_gene_frequencies_are_shares_of_all_topics(tmp_path):
    d, ns = _run(tmp_path, 30.0, 25.0)
    f = gu.gene_frequencies(d)
    assert abs(f.sum() - 1.0) < 1e-9 and f[0] > f[2]
