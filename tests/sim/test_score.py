"""Tests for `analysis.sim.score`: token attribution and the scores.

Most tests use a hand-built world whose right answers are computable by hand:

    engine 1 = P (top level), children 2 = C1, 3 = C2       (a two-child parent)
    engine 4 = Q (top level), child 5 = Q1                  (a single-child parent)
    G: a pruned child of C1, landing on C1 (its tokens count toward C1)

    n_bg = 1, tpn = 1, so topic k = engine id k (0 is the background).

Vocabulary (V = 16): background 0-3; P's shared layer 4, 5; P's specific 6; C1's
specific 7, 8; C2's specific 9, 10; the partly shared set (P; C1, C2) 11; Q's shared
layer 12; Q's specific 13; Q1's specific 14; G's specific 15.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from spark_vi.dag.layout import DagLayout
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.types import GatedBOWDocument

from analysis.sim.fit import FitResult
from analysis.sim.score import attribute, block_js, node_table, score
from analysis.sim.world import Truth, World

V = 16
ETA = 1.0 / V
BIG = 1000.0
ENG = {"P": 1, "C1": 2, "C2": 3, "Q": 4, "Q1": 5}

SOURCES = {
    ("shared", "P"): [4, 5], ("spec", "P"): [6],
    ("spec", "C1"): [7, 8], ("spec", "C2"): [9, 10],
    ("partial", 0): [11],
    ("shared", "Q"): [12], ("spec", "Q"): [13], ("spec", "Q1"): [14],
    ("spec", "G"): [15],
}

# per document: (frontier user ids, {source key: {word: count}})
DOCS = [
    (("C1",), {("bg",): {0: 3, 1: 2}, ("shared", "P"): {4: 2, 5: 1},
               ("spec", "C1"): {7: 3, 8: 2}, ("partial", 0): {11: 2}}),
    (("C2",), {("bg",): {2: 2, 3: 3}, ("shared", "P"): {4: 1, 5: 2},
               ("spec", "C2"): {9: 3, 10: 2}, ("partial", 0): {11: 1}}),
    (("P",), {("bg",): {0: 2, 3: 1}, ("spec", "P"): {6: 3}, ("shared", "P"): {4: 2}}),
    ((), {("bg",): {0: 4, 1: 2}}),
    (("Q1",), {("bg",): {1: 2}, ("shared", "Q"): {12: 3}, ("spec", "Q1"): {14: 3}}),
    (("Q",), {("bg",): {2: 2}, ("spec", "Q"): {13: 3}, ("shared", "Q"): {12: 2}}),
    (("C1",), {("bg",): {0: 1}, ("spec", "G"): {15: 3}, ("spec", "C1"): {7: 1}}),
]

# the words each block's row should hold under a perfect fit
PERFECT = {0: [0, 1, 2, 3], 1: [4, 5, 6], 2: [7, 8, 11, 15], 3: [9, 10, 11],
           4: [12, 13], 5: [14]}


def _world(sources=SOURCES, docs=DOCS, n_words=V, partial_sets=None, landing=None,
           block_keys=None):
    lay = DagLayout({1: 0, 2: 1, 3: 1, 4: 0, 5: 4}, n_bg=1, tpn=1)
    user_ids = ("ROOT", "P", "C1", "C2", "Q", "Q1")
    ns = SimpleNamespace(engine_id=dict(ENG), user_ids=user_ids,
                         engine_parents={1: [0], 2: [1], 3: [1], 4: [0], 5: [4]})
    src = {k: (np.array(w, np.int64), np.full(len(w), 1.0 / len(w)))
           for k, w in sources.items()}
    gdocs, counts = [], {}
    for i, (front, per) in enumerate(docs):
        bow = {}
        counts[i] = {}
        for key, wc in per.items():
            idx = np.array(sorted(wc), np.int32)
            cnt = np.array([wc[w] for w in sorted(wc)], np.float64)
            counts[i][key] = (idx, cnt)
            for w, c in wc.items():
                bow[w] = bow.get(w, 0.0) + c
        idx = np.array(sorted(bow), np.int32)
        cnt = np.array([bow[w] for w in sorted(bow)], np.float64)
        gdocs.append(GatedBOWDocument(idx, cnt, int(cnt.sum()),
                                      frontier=[ENG[u] for u in front]))
    land = {u: (u,) for u in ENG}
    land["G"] = ("C1",)
    land.update(landing or {})
    keys = {"P": [("spec", "P"), ("shared", "P")],
            "C1": [("spec", "C1"), ("partial", 0), ("spec", "G")],
            "C2": [("spec", "C2"), ("partial", 0)],
            "Q": [("spec", "Q"), ("shared", "Q")], "Q1": [("spec", "Q1")]}
    for u, ks in (block_keys or {}).items():
        keys[u] = keys[u] + ks
    psets = {0: ("P", ("C1", "C2"))}
    psets.update(partial_sets or {})
    landing, block_keys = land, keys
    truth = Truth(nodes={}, sources=src, partial_sets=psets,
                  bg_topics=None, bg_dist=None, labels=[d[0] for d in docs],
                  source_counts=counts, dag={}, ancestors={}, planted_children={},
                  landing=landing, block_keys=block_keys)
    return World(docs=gdocs, lay=lay, V=n_words, vocab=np.arange(n_words), truth=truth,
                 ns=ns,
                 meta={})


def _fit(world, rows):
    """A FitResult whose lambda is eta + BIG on each row's listed words (or an explicit
    (V,) data row)."""
    n, eta = world.V, 1.0 / world.V
    lam = np.full((world.lay.K, n), eta)
    for k, r in rows.items():
        if isinstance(r, np.ndarray):
            lam[k] += r
        else:
            lam[k, r] += BIG
    model = DagGatedOnlineLDA(world.lay, n, alpha=0.5, eta=eta, random_seed=0)
    gp = {"lambda": lam, "alpha": np.full(world.lay.K, 0.5), "eta": np.array(eta)}
    return FitResult(global_params=gp, model=model, wall_s=0.0, iters=0)


def test_perfect_separation_gives_no_leak_and_full_capture():
    w = _world()
    s = score(w, _fit(w, PERFECT))
    assert s["leak"] < 1e-3 and s["leak_all"] < 1e-3
    for k in ("shared_capture", "spec_capture_leaf", "spec_capture_interior",
              "shared_capture_single_child", "shared_capture_multi_child"):
        assert s[k] > 0.999, k
    assert s["soft_split"]["mean"] < 1e-3        # the partly shared word stays with C1/C2
    assert s["starved"] == 0 and s["flat"] == 0
    assert s["n_spec_words_excluded"] == 0


def test_node_blocks_copying_background_leak():
    w = _world()
    s = score(w, _fit(w, {k: PERFECT[0] for k in range(w.lay.K)}))
    assert s["leak"] > 0.3
    assert s["leak_all"] < s["leak"]              # unlabelled documents cannot leak


def test_attribution_respects_the_gate():
    """C1's row holds C2's specific words, but C2's documents may not reach C1's
    block; an unlabelled document reaches only the background."""
    w = _world()
    rows = dict(PERFECT)
    rows[2] = [7, 8, 11, 15, 9, 10]
    rows[3] = [11]                                 # C2's own row lacks its words
    a = attribute(w, _fit(w, rows))
    assert a.get(("spec", "C2"), "C1") == 0.0
    assert a.get(("spec", "C1"), "C2") == 0.0
    a3 = attribute(w, _fit(w, {k: PERFECT[0] for k in range(w.lay.K)}), doc_ids=[3])
    assert a3.get(("bg",), "bg") == pytest.approx(6.0)
    assert a3.mass.sum() == pytest.approx(6.0)


def test_attribution_conserves_each_source_count():
    """Each source's attributed mass sums to its token count, including where two
    sources share a word in one document (split in proportion to their counts)."""
    docs = [list(d) for d in DOCS]
    docs[0] = (("C1",), {("bg",): {0: 3, 7: 2}, ("spec", "C1"): {7: 3, 8: 2}})
    w = _world(docs=[tuple(d) for d in docs])
    rng = np.random.default_rng(0)
    a = attribute(w, _fit(w, {k: rng.gamma(1.0, size=V) * 50 for k in range(w.lay.K)}))
    for key in a.keys:
        want = sum(c[key][1].sum() for c in w.truth.source_counts.values() if key in c)
        assert a.mass[a.key_row[key]].sum() == pytest.approx(want, rel=1e-9)
    # word 7 in document 0: the bg (2) and C1 (3) counts get the same responsibilities
    a0 = attribute(w, _fit(w, {k: rng.gamma(1.0, size=V) * 50 for k in range(w.lay.K)}),
                   doc_ids=[0], keep_word_mass=True)
    r_bg, r_c1 = a0.word_mass[(("bg",), 7)], a0.word_mass[(("spec", "C1"), 7)]
    np.testing.assert_allclose(r_bg / 2.0, r_c1 / 3.0, rtol=1e-12)


def test_dropped_node_counts_toward_its_landing():
    w = _world()
    rows = {r: list(v) for r, v in PERFECT.items()}
    t = {r["node"]: r for r in node_table(w, _fit(w, rows))}
    assert t["C1"]["spec_tokens"] == pytest.approx(5 + 1 + 3)   # C1's 6 + G's 3
    assert t["C1"]["spec_captured"] / t["C1"]["spec_tokens"] > 0.999
    rows[2] = [7, 8, 11]                           # C1 loses G's word to P
    rows[1] = [4, 5, 6, 15]
    t = {r["node"]: r for r in node_table(w, _fit(w, rows))}
    assert t["C1"]["spec_captured"] / t["C1"]["spec_tokens"] < 0.75


def test_shared_capture_split_by_child_count():
    """Q (one child) loses its shared word to Q1; P (two children) keeps its own."""
    w = _world()
    rows = dict(PERFECT)
    rows[4] = [13]
    rows[5] = [14, 12]
    s = score(w, _fit(w, rows))
    assert s["shared_capture_multi_child"] > 0.999
    assert s["shared_capture_single_child"] < 0.6
    assert s["n_interior_single_child"] == 1 and s["n_interior_multi_child"] == 1


def test_specific_words_of_two_nodes_are_excluded():
    src = dict(SOURCES)
    src[("spec", "C2")] = [8, 9, 10]               # 8 is also C1's
    docs = [list(d) for d in DOCS]
    docs[1] = (("C2",), {("bg",): {2: 2, 3: 3}, ("shared", "P"): {4: 1, 5: 2},
                         ("spec", "C2"): {8: 1, 9: 3, 10: 2}, ("partial", 0): {11: 1}})
    w = _world(sources=src, docs=[tuple(d) for d in docs])
    s = score(w, _fit(w, PERFECT))
    assert s["n_spec_words_excluded"] == 1
    assert s["n_spec_tokens_excluded"] == pytest.approx(2 + 1)
    assert s["spec_capture_leaf"] > 0.999        # word 8 (in C1's row only) not scored


def test_js_is_zero_for_a_block_equal_to_its_expected_distribution():
    """P's documents (0, 1, 2) hold 3 of P's specific tokens and 8 of its shared
    layer's, so its expected row is {6: 3/11, 4: 4/11, 5: 4/11}."""
    w = _world()
    rows = dict(PERFECT)
    exp_p = np.zeros(V)
    exp_p[[6, 4, 5]] = [3 / 11, 4 / 11, 4 / 11]
    rows[1] = 500.0 * exp_p
    js = block_js(w, _fit(w, rows))
    assert js["P"] == pytest.approx(0.0, abs=1e-12)
    assert js["Q"] > 0.005                         # uniform over {12, 13}, expected 5:3 (0.0115)
    assert all(0.0 <= v <= 1.0 for v in js.values())


def test_starved_and_flat_blocks():
    w = _world()
    rows = dict(PERFECT)
    del rows[5]                                    # Q1's row: the prior only
    s = score(w, _fit(w, rows))
    assert s["starved"] == 1 and s["starved_nodes"] == ["Q1"]
    assert s["flat"] == 1


def test_score_keys_and_ranges():
    w = _world()
    s = score(w, _fit(w, PERFECT))
    for k in ("leak", "shared_capture", "spec_capture_leaf", "spec_capture_interior",
              "js_mean", "shared_capture_own", "shared_capture_no_own"):
        assert k in s
    assert set(s["shared_capture_by_height"]) == {1}
    assert set(s["js_by_height"]) == {0, 1}
    assert set(s["soft_split"]) >= {"mean", "q25", "q50", "q75", "n"}
    assert math.isnan(s["shared_capture_no_own"])  # P and Q both have own documents


@pytest.mark.slow
@pytest.mark.gate_options
def test_score_a_tiny_fit(tiny_world):
    from analysis.sim.fit import run_variant
    f = run_variant(tiny_world, timing="start", seed_rule="balanced", seed=0, iters=30)
    s = score(tiny_world, f)
    for k in ("leak", "shared_capture", "spec_capture_leaf"):
        assert 0.0 <= s[k] <= 1.0 or math.isnan(s[k])
    assert s["n_blocks"] == len(tiny_world.lay.nodes)


def test_partial_set_with_a_member_pruned_onto_the_parent():
    """Set 1 = (P; C1, H), H pruned onto P (word 16; H's specific word 17). An
    H-labelled document (frontier P) is not contested: its set tokens can only go to
    P, so the soft split ignores it; in a C1 document P is C1's ancestor, so the
    realised count credits C1 only."""
    src = dict(SOURCES)
    src[("partial", 1)] = [16]
    src[("spec", "H")] = [17]
    docs = list(DOCS) + [
        (("P",), {("bg",): {0: 1}, ("partial", 1): {16: 4}, ("spec", "H"): {17: 2}}),
        (("C1",), {("bg",): {0: 1}, ("partial", 1): {16: 2}, ("spec", "C1"): {7: 2}}),
    ]
    w = _world(sources=src, docs=docs, n_words=18, partial_sets={1: ("P", ("C1", "H"))},
               landing={"H": ("P",)},
               block_keys={"P": [("partial", 1), ("spec", "H")],
                           "C1": [("partial", 1)]})
    rows = dict(PERFECT)
    rows[1] = [4, 5, 6, 17]
    rows[2] = [7, 8, 11, 15, 16]                   # set 1's word belongs to C1
    f = _fit(w, rows)
    a = attribute(w, f)
    r = a.key_row[("partial", 1)]
    assert a.realised[r, a.block_col["P"]] == pytest.approx(4.0)
    assert a.realised[r, a.block_col["C1"]] == pytest.approx(2.0)
    assert a.realised[a.key_row[("spec", "H")], a.block_col["P"]] == pytest.approx(2.0)
    assert a.mass_contested[r].sum() == pytest.approx(2.0, rel=1e-6)
    s = score(w, f)
    assert s["soft_split"]["n"] == 2
    assert s["soft_split"]["mean"] < 1e-3          # counting all documents gave ~1/3


@pytest.mark.slow
def test_scorer_matches_local_update(tiny_world):
    """Pinned to the engine: per (block, word), the scorer's attributed mass equals
    `local_update`'s lambda_stats * expElogbeta under the production gate (no
    `gate_iter`), with a random lambda."""
    from spark_vi.models.topic.dag_gated_lda import expElogbeta_from_lambda
    w = tiny_world
    rng = np.random.default_rng(1)
    lam = 1.0 / w.V + rng.gamma(0.5, size=(w.lay.K, w.V)) * 20.0
    model = DagGatedOnlineLDA(w.lay, w.V, alpha=0.5, eta=1.0 / w.V, random_seed=3)
    gp = {"lambda": lam, "alpha": np.full(w.lay.K, 0.5), "eta": np.array(1.0 / w.V)}
    stats = model.local_update(w.docs, gp)["lambda_stats"].toarray()
    eng_topic = stats * expElogbeta_from_lambda(lam)
    a = attribute(w, FitResult(global_params=gp, model=model, wall_s=0.0, iters=0),
                  keep_word_mass=True, spec_exclusion=False)
    eng = np.zeros((len(a.blocks), w.V))
    eng[0] = eng_topic[:w.lay.n_bg].sum(axis=0)
    for e in w.lay.nodes:
        eng[a.block_col[w.ns.user_ids[e]]] = eng_topic[w.lay.block[e]].sum(axis=0)
    ours = np.zeros_like(eng)
    for (_, word), v in a.word_mass.items():
        ours[:, word] += v
    np.testing.assert_allclose(ours, eng, rtol=0, atol=1e-10)
