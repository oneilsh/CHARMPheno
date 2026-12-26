"""The realistic simulator's world and corpus (`analysis.sim.world`), on tiny inputs."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from analysis.sim import world as W
from .conftest import TINY_KW, tiny_sources


def test_token_sources_sum_to_document_counts(tiny_world):
    """Truth bookkeeping survives aggregation: per document, the per-source counts add
    up to the bag-of-words counts, word by word."""
    V = tiny_world.V
    for i, doc in enumerate(tiny_world.docs):
        bow = np.zeros(V)
        bow[doc.indices] = doc.counts
        total = np.zeros(V)
        for idx, cnt in tiny_world.truth.source_counts[i].values():
            np.add.at(total, idx, cnt)
        np.testing.assert_array_equal(total, bow)
        assert doc.length == int(doc.counts.sum())
        assert np.all(np.diff(doc.indices) > 0) and doc.indices.dtype == np.int32


def test_source_keys_are_well_formed(tiny_world):
    t = tiny_world.truth
    for i, srcs in t.source_counts.items():
        labels = t.labels[i]
        for key in srcs:
            assert key[0] in ("bg", "spec", "shared", "partial")
            if key[0] in ("spec", "shared"):
                assert key[1] in t.nodes
            if key[0] == "partial":
                assert key[1] in t.partial_sets
        if not labels:                                   # unlabelled: background only
            assert set(srcs) <= {("bg",)}


def test_unlabelled_share_and_multilabel_rate(tiny_world):
    labels = tiny_world.truth.labels
    n = len(labels)
    unl = sum(1 for lab in labels if not lab) / n
    lab = [x for x in labels if x]
    multi = sum(1 for x in lab if len(x) >= 2) / len(lab)
    assert abs(unl - 0.5) <= 0.03
    assert abs(multi - 0.15) <= 0.03
    # a document's labels are never ancestor and descendant of each other
    anc = tiny_world.truth.ancestors
    for x in lab:
        for u in x:
            for v in x:
                assert u == v or v not in anc[u]


def test_node_topic_mass_split(tiny_world):
    """60 / 30 / 10 (specific / shared layer / partly shared) for an interior node in
    a partly shared set; the absent parts go to specific: a leaf is 90 / 0 / 10 or
    100 / 0 / 0, and has no shared layer."""
    t = tiny_world.truth
    seen = set()
    for u, nt in t.nodes.items():
        leaf = not t.planted_children[u]
        in_partial = any(u in members for _, members in t.partial_sets.values())
        spec = nt.mix[("spec", u)]
        shared = nt.mix.get(("shared", u), 0.0)
        partial = sum(w for k, w in nt.mix.items() if k[0] == "partial")
        if leaf:
            assert ("shared", u) not in t.sources
            want = (0.9, 0.0, 0.1) if in_partial else (1.0, 0.0, 0.0)
        else:
            assert ("shared", u) in t.sources
            want = (0.6, 0.3, 0.1) if in_partial else (0.7, 0.3, 0.0)
        np.testing.assert_allclose((spec, shared, partial), want, atol=1e-12)
        seen.add((leaf, in_partial))
        # the planted distribution is the mix of its parts' distributions
        planted = np.zeros(tiny_world.V)
        for key, w in nt.mix.items():
            idx, p = t.sources[key]
            np.testing.assert_allclose(p.sum(), 1.0)
            np.add.at(planted, idx, w * p)
        np.testing.assert_allclose(nt.planted, planted, atol=1e-12)
    assert (True, True) in seen and (False, False) in seen   # both cases exercised
    assert len(t.sources[("spec", "A2")][0]) >= 3            # padded from one code


def test_every_planted_node_concept_in_vocab(tiny_world):
    vocab = list(tiny_world.vocab)
    assert len(vocab) == len(set(vocab)) == tiny_world.V
    src = tiny_sources()
    for u in tiny_world.truth.nodes:
        for c in src.nodes[u].codes:                   # the real mapped codes, always
            assert c in vocab
    for key, (idx, p) in tiny_world.truth.sources.items():
        assert np.all((idx >= 0) & (idx < tiny_world.V))
        assert len(idx) == len(set(idx.tolist())) and np.all(p > 0)


def test_no_concept_shared_inside_one_draw(tiny_world):
    """A document labelled at v draws the shared layers of v's closure, v's specific
    concepts and v's partly shared sets: no concept may sit in two of them, or a
    token's source would be ambiguous within one label's draw."""
    t = tiny_world.truth
    for v, nt in t.nodes.items():
        keys = [("shared", a) for a in t.ancestors[v]] + list(nt.mix)
        seen = {}
        for key in keys:
            for i in t.sources[key][0].tolist():
                assert i not in seen, (v, key, seen.get(i))
                seen[i] = key


def test_padding_only_for_kept_nodes(tiny_world):
    t, ns = tiny_world.truth, tiny_world.ns
    src = tiny_sources()
    assert "A1c" in t.nodes and "A1c" not in ns.engine_id
    assert len(t.sources[("spec", "A1c")][0]) == len(src.nodes["A1c"].codes) == 1
    for u in ns.engine_id:
        assert len(t.sources[("spec", u)][0]) >= 3


def test_codeless_dropped_node_is_padded():
    """A node with no mapped code still needs a specific part to draw from, kept or
    not."""
    src = tiny_sources()
    nodes = dict(src.nodes)
    a1c = nodes["A1c"]
    nodes["A1c"] = W.UsageNode(id="A1c", parents=a1c.parents, count=a1c.count,
                               depth=a1c.depth, std_concepts=(), label="A1c")
    src = W.Sources(nodes=nodes, root=src.root, hf_beta=src.hf_beta,
                    hf_concepts=src.hf_concepts, hf_usage=src.hf_usage)
    w = W.build_world(src, seed=0, n_docs=2000, **TINY_KW)
    assert "A1c" in w.truth.nodes and "A1c" not in w.ns.engine_id
    assert len(w.truth.sources[("spec", "A1c")][0]) == 3


def test_attributed_codes_order_and_climb():
    """`std_concepts` first, then the standard concepts of the source codes by
    persons; an ICD code via its `std` mapping or the head of its climb path."""
    codes = W._attributed_codes((10,), [
        {"vocab": "ICD10CM", "std": 10, "n": 500},
        {"vocab": "ICD10CM", "path": [30, 10], "n": 40},
        {"vocab": "SNOMED", "id": 20, "n": 60},
        {"vocab": "ICD9CM", "path": [30, 10], "n": 30},
        {"vocab": "ICD10CM", "n": 999},               # source-exact, no standard
    ])
    assert codes == (10, 30, 20)                       # 30: 70 persons, 20: 60


def test_kept_nodes_and_landed_labels(tiny_world):
    """Frontiers come from the node set's landing of the true labels, and every
    planted-DAG node the node set does not keep is listed in `meta` as dropped."""
    ns, t, meta = tiny_world.ns, tiny_world.truth, tiny_world.meta
    for doc, lab in zip(tiny_world.docs, t.labels):
        assert doc.frontier == ns.frontier(lab)
    # independently of ns.frontier: a kept leaf is its own frontier, the pruned A1c
    # lands on its parent A1, and M's closure holds both of its lines
    eid = ns.engine_id
    by_label = {}
    for doc, lab in zip(tiny_world.docs, t.labels):
        by_label.setdefault(lab, doc.frontier)
    assert by_label[("A1a",)] == frozenset({eid["A1a"]})
    assert by_label[("A1c",)] == frozenset({eid["A1"]})
    assert by_label[("M",)] == frozenset({eid["M"]})
    assert set(tiny_world.lay.closure(eid["M"])) >= {eid[u] for u in
                                                     ("M", "A2", "B1", "A", "B")}
    dag_nodes = set(t.dag)
    dropped = dag_nodes - set(ns.engine_id)
    assert dropped, "the fixture is built so that A1c falls below the threshold"
    assert "A1c" in dropped
    assert set(meta["dropped"]) == dropped
    assert set(meta["pruned"]) == set(ns.pruned)
    assert set(meta["spliced"]) == set(ns.spliced)
    assert meta["n_kept"] == len(ns.engine_id)
    lo, hi = TINY_KW["target_nodes"]
    assert lo <= meta["n_kept"] <= hi
    assert ns.min_docs_per_node == meta["threshold"]
    assert tiny_world.lay.n_bg == 3 and tiny_world.lay.tpn == 1
    assert sum(meta["height_hist"].values()) == meta["n_kept"]
    # M keeps both parents (one in each branch)
    m = ns.engine_id["M"]
    assert len(ns.engine_parents[m]) == 2


def test_same_seed_same_world():
    a = W.build_world(tiny_sources(), seed=7, n_docs=600, **TINY_KW)
    b = W.build_world(tiny_sources(), seed=7, n_docs=600, **TINY_KW)
    c = W.build_world(tiny_sources(), seed=8, n_docs=600, **TINY_KW)
    assert list(a.vocab) == list(b.vocab)
    assert a.truth.labels == b.truth.labels
    for x, y in zip(a.docs, b.docs):
        np.testing.assert_array_equal(x.indices, y.indices)
        np.testing.assert_array_equal(x.counts, y.counts)
        assert x.frontier == y.frontier
    assert a.truth.source_counts.keys() == b.truth.source_counts.keys()
    for i, sa in a.truth.source_counts.items():
        sb = b.truth.source_counts[i]
        assert list(sa) == list(sb)
        for k in sa:
            np.testing.assert_array_equal(sa[k][0], sb[k][0])
            np.testing.assert_array_equal(sa[k][1], sb[k][1])
    assert list(a.truth.sources) == list(b.truth.sources)
    for k, (idx, p) in a.truth.sources.items():
        np.testing.assert_array_equal(idx, b.truth.sources[k][0])
        np.testing.assert_array_equal(p, b.truth.sources[k][1])
    assert a.truth.labels != c.truth.labels


def test_fixed_threshold_is_used():
    w = W.build_world(tiny_sources(), seed=1, n_docs=600, threshold=5,
                      **{**TINY_KW, "target_nodes": (1, 100)})
    assert w.meta["threshold"] == 5 and w.ns.min_docs_per_node == 5


def test_fetch_inputs_is_idempotent(tmp_path, monkeypatch):
    (tmp_path / "mondo_usage.json").write_text("{}")

    def boom(*a, **k):
        raise AssertionError("git must not run when the file exists")
    monkeypatch.setattr(W.subprocess, "run", boom)
    W.fetch_inputs(tmp_path)


def test_load_sources_renormalises_and_floors(tmp_path):
    usage = {"meta": {}, "stats": {}, "nodes": [
        {"id": "root", "parents": [], "count": None, "depth": 0, "std_concepts": [],
         "label": "root", "state": "root", "rare": False},
        {"id": "X", "parents": ["root"], "count": 30, "depth": 1,
         "std_concepts": [5], "label": "x", "state": "reported", "rare": False},
    ]}
    (tmp_path / "mondo_usage.json").write_text(json.dumps(usage))
    pd.DataFrame({"topic_id": [1, 1, 2, 2], "concept_id": [5, 6, 5, 7],
                  "concept_name": list("abcd"), "weight": [0.2, 0.2, 0.5, 0.25]}
                 ).to_parquet(tmp_path / "lda_beta_topk.parquet")
    pd.DataFrame({"topic_id": [1, 2], "usage_pct": [3.0, 0.0]}
                 ).to_parquet(tmp_path / "lda_topic_metadata.parquet")
    s = W.load_sources(tmp_path)
    assert s.root == "root" and s.nodes["root"].count == 0
    assert s.nodes["X"].std_concepts == (5,)
    np.testing.assert_allclose(s.hf_beta.sum(axis=1), 1.0)
    assert list(s.hf_concepts) == [5, 6, 7]
    assert s.hf_usage.min() > 0 and abs(s.hf_usage.sum() - 1) < 1e-12
    # the inputs' sha256 travel with the sources, for World.meta
    import hashlib
    for name in ("mondo_usage.json", "lda_beta_topk.parquet"):
        assert s.files[name] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()


def test_closure_weights():
    """Half to the label, half to its ancestors' layers by 2^-distance (shortest
    upward path); a top-level label keeps everything."""
    dag = {"A": None, "B": None, "A1": ("A",), "A1a": ("A1",), "A2": ("A",),
           "B1": ("B",), "M": ("A2", "B1")}
    yes = lambda a: True                                # noqa: E731
    got = dict(W._closure_weights("A1a", dag, yes))
    assert got == pytest.approx({"A1a": 0.5, "A1": 1 / 3, "A": 1 / 6})
    got = dict(W._closure_weights("M", dag, yes))
    assert got == pytest.approx({"M": 0.5, "A2": 1 / 6, "B1": 1 / 6,
                                 "A": 1 / 12, "B": 1 / 12})
    assert W._closure_weights("B", dag, yes) == [("B", 1.0)]
    got = dict(W._closure_weights("A1a", dag, lambda a: a != "A1"))
    assert got == pytest.approx({"A1a": 0.5, "A": 0.5})


def test_closure_mixing_in_the_corpus(tiny_world):
    """Documents labelled only at A1a: about 1/2 of their disease tokens from A1a's
    own topic, 1/3 from A1's layer, 1/6 from A's."""
    tot = Counter()
    for i, lab in enumerate(tiny_world.truth.labels):
        if lab != ("A1a",):
            continue
        for k, (_, c) in tiny_world.truth.source_counts[i].items():
            if k[0] != "bg":
                who = k[1] if k[0] == "shared" and k[1] != "A1a" else "own"
                tot[who] += c.sum()
    n = sum(tot.values())
    assert n > 2000
    assert tot["own"] / n == pytest.approx(0.5, abs=0.04)
    assert tot["A1"] / n == pytest.approx(1 / 3, abs=0.04)
    assert tot["A"] / n == pytest.approx(1 / 6, abs=0.04)


def _chain_sources():
    """tiny_sources plus a third branch C -> C1 -> C1a, where C and C1 have no
    persons of their own: both are single-child links with C1a's support, so the
    node set splices them."""
    src = tiny_sources()
    nodes = dict(src.nodes)
    nodes["C"] = W.UsageNode("C", ("root",), 0, 1, (31,), "C")
    nodes["C1"] = W.UsageNode("C1", ("C",), 0, 2, (32,), "C1")
    nodes["C1a"] = W.UsageNode("C1a", ("C1",), 200, 3, (33, 34, 35), "C1a")
    return W.Sources(nodes=nodes, root=src.root, hf_beta=src.hf_beta,
                     hf_concepts=src.hf_concepts, hf_usage=src.hf_usage)


def test_landing_and_block_keys():
    w = W.build_world(_chain_sources(), seed=0, n_docs=2000, threshold=10,
                      branches=("A", "B", "C"), n_bg=3, vocab_size=60)
    ns, t = w.ns, w.truth
    assert set(ns.spliced) == {"C", "C1"} and "A1c" in ns.pruned
    assert t.landing["C"] == ("C1a",) and t.landing["C1"] == ("C1a",)
    assert t.landing["A1c"] == ("A1",)
    assert t.landing["A1a"] == ("A1a",) and t.landing["M"] == ("M",)
    assert set(t.landing) == set(t.nodes)
    assert set(t.block_keys) == set(ns.engine_id)
    assert set(t.block_keys["C1a"]) == {("spec", "C1a"), ("spec", "C1"), ("spec", "C"),
                                        ("shared", "C1"), ("shared", "C")}
    a1c_sets = {("partial", sid) for sid, (_, m) in t.partial_sets.items()
                if "A1c" in m}
    assert set(t.block_keys["A1"]) == ({("spec", "A1"), ("shared", "A1"),
                                        ("spec", "A1c")} | a1c_sets)
    # every planted source lands somewhere, and only in kept blocks
    placed = [k for keys in t.block_keys.values() for k in keys]
    assert set(placed) == set(t.sources)


def test_token_meta(tiny_world):
    m = tiny_world.meta
    assert sum(m["token_share_by_kind"].values()) == pytest.approx(1.0, abs=2e-3)
    assert 0 < m["specific_share_of_disease_tokens"]["median"] < 1
    r = m["bg_retention_per_topic"]
    assert 0 < r["min"] <= r["p10"] <= r["median"] <= 1
    assert 0 <= m["bg_mass_on_planted_specific"] <= 1
    assert 0 <= m["common_mass_share_kept"] <= 1


def test_usage_ref_is_pinned_to_a_commit():
    import re
    assert re.fullmatch(r"[0-9a-f]{40}:mondo-usage-dashboard/mondo_usage\.json",
                        W.USAGE_REF)


def test_input_hashes_in_world_meta():
    import dataclasses
    files = {"mondo_usage.json": "a" * 64, "lda_beta_topk.parquet": "b" * 64}
    src = dataclasses.replace(tiny_sources(), files=files)
    w = W.build_world(src, seed=1, n_docs=600, **TINY_KW)
    assert w.meta["input_sha256"] == files
