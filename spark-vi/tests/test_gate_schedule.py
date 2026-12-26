"""Leaves-first gate schedule (DagGatedOnlineLDA.set_gate_schedule; report
2026-10-19-leaves-first-gate-sim): heights, the capped gate, frozen/opened/seeded
blocks, multi-domain lambda, the driver-only seed, and the seed-count pass."""
import json
import pathlib
import pickle
import platform

import numpy as np
import pytest

from spark_vi.dag.layout import DagLayout
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.types import GatedBOWDocument

# diamond: 1 and 2 under root; 3 under both 1 and 2; 4 under 1
PARENT = {1: 0, 2: 0, 3: [1, 2], 4: 1}


def _docs(V=12, n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        f = [frozenset(), frozenset({3}), frozenset({4}), frozenset({2})][i % 4]
        idx = np.unique(rng.integers(0, V, size=8)).astype(np.int32)
        out.append(GatedBOWDocument(idx, np.ones(len(idx)), len(idx), frontier=f))
    return out


def test_height_is_longest_path_down_on_a_multi_parent_dag():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    assert {u: lay.height(u) for u in lay.nodes} == {1: 1, 2: 1, 3: 0, 4: 0}


def test_allowed_set_height_cap():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    full = lay.allowed_set(frozenset({3}))
    assert list(full) == sorted([0] + lay.block[1] + lay.block[2] + lay.block[3])
    assert list(lay.allowed_set(frozenset({3}), max_height=0)) == sorted([0] + lay.block[3])
    assert list(lay.allowed_set(frozenset({3}), max_height=None)) == list(full)


def _fit(m, docs, iters, lr=0.5):
    gp = m.initialize_global(None)
    hist = [gp]
    for _ in range(iters):
        gp = m.update_global(gp, m.local_update(docs, gp), learning_rate=lr)
        hist.append(gp)
    return hist


def test_warm_zero_is_the_production_gate():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, alpha=0.1, eta=0.02, random_seed=0)
    gp = m.initialize_global(None)
    assert "gate_iter" not in gp
    m.set_gate_schedule(0)
    assert "gate_iter" not in m.initialize_global(None)


def test_schedule_freezes_then_opens_and_seeds():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, alpha=0.1, eta=0.02, random_seed=0)
    seed = np.zeros((lay.K, 12))
    seed[lay.block[1][0], :3] = 1.0                    # node 1's seed: words 0..2
    m.set_gate_schedule(2, open_seed=seed)
    hist = _fit(m, _docs(), 5)
    k1, k3 = lay.block[1][0], lay.block[3][0]
    lam0 = hist[0]["lambda"]
    # iters 0,1: node 1 (height 1) closed -> frozen; leaf 3 learns
    assert np.array_equal(hist[1]["lambda"][k1], lam0[k1])
    assert not np.array_equal(hist[1]["lambda"][k3], lam0[k3])
    # opened at iteration 2 with the seed: its mass sits on words 0..2
    assert int(hist[2]["gate_open_at"][k1]) == 2
    row = hist[2]["lambda"][k1]
    assert row[:3].sum() > 0.9 * row.sum()
    assert [int(h["gate_iter"]) for h in hist] == [0, 1, 2, 3, 4, 5]


def test_schedule_multidomain_seeds_each_domain():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, domains=[8, 4], alpha=0.1, eta=0.02, random_seed=0)
    seed = np.zeros((lay.K, 12))
    seed[lay.block[2][0], 1] = 5.0                     # domain 0, local word 1
    seed[lay.block[2][0], 9] = 5.0                     # domain 1, local word 1
    m.set_gate_schedule(1, open_seed=seed)
    hist = _fit(m, _docs(), 2)
    k2 = lay.block[2][0]
    for d in (0, 1):
        row = hist[1]["lambda"][d][k2]
        assert np.argmax(row) == 1 and row[1] > 0.8 * row.sum()


def test_seed_is_driver_only():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, alpha=0.1, eta=0.02, random_seed=0)
    m.set_gate_schedule(2, open_seed=np.ones((lay.K, 12)))
    clone = pickle.loads(pickle.dumps(m))
    assert clone._open_seed is None and m._open_seed is not None
    assert clone.gate_warm == 2


@pytest.mark.slow
def test_gate_open_seed_counts_sums_admitted_documents(spark):
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    docs = [GatedBOWDocument(np.array([0, 5], np.int32), np.array([2.0, 1.0]), 3,
                             frontier=frozenset({3})),
            GatedBOWDocument(np.array([1], np.int32), np.array([4.0]), 4,
                             frontier=frozenset({4})),
            GatedBOWDocument(np.array([2], np.int32), np.array([7.0]), 7,
                             frontier=frozenset())]
    out = gate_open_seed_counts(spark.sparkContext.parallelize(docs, 2), lay, 8)
    k1, k2, k3 = lay.block[1][0], lay.block[2][0], lay.block[3][0]
    # node 1 admits docs at 3 and 4; node 2 admits the doc at 3 (multi-parent child)
    assert out[k1].tolist() == [2.0, 4.0, 0, 0, 0, 1.0, 0, 0]
    assert out[k2].tolist() == [2.0, 0, 0, 0, 0, 1.0, 0, 0]
    assert not out[k3].any() and not out[0].any()     # leaves, background: no seed


def test_init_seed_replaces_only_the_domain_it_covers():
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    m = DagGatedOnlineLDA(lay, 12, domains=[8, 4], alpha=0.1, eta=0.02, random_seed=0)
    init = np.zeros((lay.K, 12))
    k3 = lay.block[3][0]                               # leaf, open at iteration 0
    init[k3, 2] = 1.0                                  # condition domain only
    m.set_gate_schedule(2, init_seed=init)
    base = DagGatedOnlineLDA(lay, 12, domains=[8, 4], alpha=0.1, eta=0.02, random_seed=0)
    base.set_gate_schedule(2)
    np.random.seed(0); gp = m.initialize_global(None)
    np.random.seed(0); gb = base.initialize_global(None)
    row = gp["lambda"][0][k3]
    assert np.argmax(row) == 2 and row[2] > 0.9 * row.sum()
    assert np.array_equal(gp["lambda"][1][k3], gb["lambda"][1][k3])   # other domain kept
    k1 = lay.block[1][0]                               # closed parent: untouched
    assert np.array_equal(gp["lambda"][0][k1], gb["lambda"][0][k1])


@pytest.mark.slow
def test_balanced_seed_weights_children_equally_and_drops_their_codes(spark):
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    lay = DagLayout({1: 0, 2: 1, 3: 1}, n_bg=1, tpn=1)     # 1 -> {2, 3}
    docs = []
    for _ in range(9):     # dominant child 2: own code 0 + shared word 5
        docs.append(GatedBOWDocument(np.array([0, 5], np.int32), np.ones(2), 2,
                                     frontier=frozenset({2})))
    docs.append(GatedBOWDocument(np.array([1, 5], np.int32), np.ones(2), 2,
                                 frontier=frozenset({3})))   # minor child 3: code 1
    rdd = spark.sparkContext.parallelize(docs, 2)
    sub = gate_open_seed_counts(rdd, lay, 8)
    bal = gate_open_seed_counts(rdd, lay, 8, mode="balanced", own_idx={2: [0], 3: [1]})
    k1 = lay.block[1][0]
    assert sub[k1, 0] == 9 and sub[k1, 1] == 1               # size-weighted
    row = bal[k1] / bal[k1].sum()
    assert row[0] == 0 and row[1] == 0                       # children's codes removed
    assert abs(row[5] - 1.0) < 1e-12                         # the shared word remains


@pytest.mark.slow
def test_leaf_rows_seeded_from_their_own_documents(spark):
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    lay = DagLayout({1: 0, 2: 1, 3: 1, 4: 0}, n_bg=1, tpn=1)   # 4: top-level leaf
    docs = [GatedBOWDocument(np.array([0, 5], np.int32), np.ones(2), 2,
                             frontier=frozenset({2})),
            GatedBOWDocument(np.array([1], np.int32), np.ones(1), 1,
                             frontier=frozenset({3})),
            GatedBOWDocument(np.array([6], np.int32), np.ones(1), 1,
                             frontier=frozenset({4}))]
    rdd = spark.sparkContext.parallelize(docs, 2)
    for mode in ("subtree", "balanced"):
        off = gate_open_seed_counts(rdd, lay, 8, mode=mode, own_idx={2: [0], 3: [1]})
        on = gate_open_seed_counts(rdd, lay, 8, mode=mode, own_idx={2: [0], 3: [1]},
                                   leaves=True)
        k1, k2, k4 = lay.block[1][0], lay.block[2][0], lay.block[4][0]
        assert not off[k2].any() and not off[k4].any()
        assert on[k2].tolist() == [1, 0, 0, 0, 0, 1, 0, 0]       # own code kept for a leaf
        assert on[k4].tolist() == [0, 0, 0, 0, 0, 0, 1, 0]       # top-level leaf too
        assert np.allclose(on[k1], off[k1])                      # parents unchanged


def test_optimized_alpha_leaves_closed_blocks_alone_during_warm_rounds():
    """The gated alpha step must use the sub-simplices the documents were fit on: in
    a warm round a closed block received no E[log theta], so its alpha stays at its
    start; once the gate is full every covered block moves."""
    from collections import Counter
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    docs = _docs()
    m = DagGatedOnlineLDA(lay, vocab_size=12, alpha=0.5, random_seed=0)
    m.set_alpha_policy(Counter(d.frontier for d in docs), optimize=True)
    m.set_gate_schedule(warm=2)
    hist = _fit(m, docs, iters=6)
    inner = [k for u in lay.nodes if lay.height(u) > 0 for k in lay.block[u]]
    leaf = [k for u in lay.nodes if lay.height(u) == 0 for k in lay.block[u]]
    for gp in hist[:3]:                        # iterations 0..1: leaves only
        np.testing.assert_allclose(gp["alpha"][inner], 0.5)
    assert not np.allclose(hist[2]["alpha"][leaf], 0.5)
    assert not np.allclose(hist[-1]["alpha"][inner], 0.5)


def test_infer_local_is_a_pure_function_of_the_row_and_params():
    """VIModel.infer_local's contract: no global-RNG draw, so the same row scores the
    same every time, single- and multi-domain."""
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    doc = _docs()[1]
    for domains in (None, [6, 6]):
        m = DagGatedOnlineLDA(lay, vocab_size=12, random_seed=3, domains=domains)
        gp = m.initialize_global(None)
        np.random.seed(0)
        a = m.infer_local(doc, gp)["theta"]
        np.random.seed(1)
        b = m.infer_local(doc, gp)["theta"]
        np.testing.assert_array_equal(a, b)


def test_gate_open_seed_counts_in_memory_without_spark():
    """The seed pass over a plain list of documents (a fit without Spark)."""
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    docs = [GatedBOWDocument(np.array([0, 5], np.int32), np.array([2.0, 1.0]), 3,
                             frontier=frozenset({3})),
            GatedBOWDocument(np.array([1], np.int32), np.array([4.0]), 4,
                             frontier=frozenset({4})),
            GatedBOWDocument(np.array([2], np.int32), np.array([7.0]), 7,
                             frontier=frozenset())]
    out = gate_open_seed_counts(docs, lay, 8)
    k1, k2 = lay.block[1][0], lay.block[2][0]
    assert out[k1].tolist() == [2.0, 4.0, 0, 0, 0, 1.0, 0, 0]
    assert out[k2].tolist() == [2.0, 0, 0, 0, 0, 1.0, 0, 0]
    empty = gate_open_seed_counts([], lay, 8, mode="balanced", leaves=True)
    assert not empty.any()


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["subtree", "balanced"])
@pytest.mark.parametrize("leaves", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_in_memory_seed_equals_the_rdd_seed(spark, mode, leaves, background):
    """Same accumulation code, integer counts: the list and RDD paths agree exactly."""
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    docs = _docs(V=12, n=80, seed=3)
    own = {3: [0, 1], 4: [2]}
    a = gate_open_seed_counts(docs, lay, 12, mode=mode, own_idx=own, leaves=leaves,
                              background=background)
    b = gate_open_seed_counts(spark.sparkContext.parallelize(docs, 3), lay, 12,
                              mode=mode, own_idx=own, leaves=leaves,
                              background=background)
    assert a[:lay.n_bg].any() == background
    assert a.any()
    np.testing.assert_array_equal(a, b)


# --- Per-block step clock and background timing (opt-in; issue #29) -----------------

TAU0, KAPPA = 64.0, 0.51


def _rho(t):
    """The runner's mini-batch step size at iteration t (core/loop.py)."""
    return (TAU0 + t + 1) ** -KAPPA


def _fit_rm(m, docs, iters, gp=None, t0=0):
    """`_fit` with the runner's decaying step size, optionally resumed from `gp` at
    iteration `t0`."""
    gp = m.initialize_global(None) if gp is None else gp
    hist = [gp]
    for t in range(t0, t0 + iters):
        gp = m.update_global(gp, m.local_update(docs, gp), learning_rate=_rho(t))
        hist.append(gp)
    return hist


def _lam_rows(lam, rows):
    """lambda rows from a (K, V) array or a per-domain dict, concatenated."""
    if isinstance(lam, dict):
        return np.concatenate([lam[m][rows] for m in sorted(lam)], axis=1)
    return lam[rows]


def _assert_same_fit(ha, hb):
    for a, b in zip(ha, hb):
        la, lb = a["lambda"], b["lambda"]
        if isinstance(la, dict):
            assert la.keys() == lb.keys()
            for m in la:
                assert np.array_equal(la[m], lb[m])
        else:
            assert np.array_equal(la, lb)
        assert np.array_equal(a["alpha"], b["alpha"])
        assert np.array_equal(a["gate_open_at"], b["gate_open_at"])
        assert int(a["gate_iter"]) == int(b["gate_iter"])


def _model(domains=None, optimize=False, docs=None, tpn=1):
    from collections import Counter
    lay = DagLayout(PARENT, n_bg=2, tpn=tpn)
    m = DagGatedOnlineLDA(lay, 12, alpha=0.3, eta=0.02, random_seed=0, domains=domains)
    if optimize:
        m.set_alpha_policy(Counter(d.frontier for d in docs), optimize=True)
    return lay, m


GOLDEN = pathlib.Path(__file__).parent / "data" / "gate_schedule_defaults_bf0e43a.json"


@pytest.mark.parametrize("domains", [None, [8, 4]])
@pytest.mark.parametrize("explicit", [False, True])
def test_defaults_are_byte_identical(domains, explicit):
    """The default options reproduce the schedule as it was before they existed:
    a golden fit recorded at commit bf0e43a (float.hex, so exact), single- and
    multi-domain, with an open seed and the optimized alpha. Bit-for-bit on the
    platform the golden was recorded on; elsewhere libm's exp/log/pow may differ
    in the last bit, so other platforms compare to 1e-12 relative (a change in
    behaviour moves the values by far more)."""
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    golden = json.loads(GOLDEN.read_text())
    want = golden["fits"]["single" if domains is None else "domains_8_4"]
    exact = golden["platform"] == f"{platform.system()}-{platform.machine()}"
    docs = _docs()
    lay, m = _model(domains, optimize=True, docs=docs)
    kw = ({"clock": "global", "background_open": "start", "background_init": "random"}
          if explicit else {})
    m.set_gate_schedule(2, open_seed=gate_open_seed_counts(docs, lay, 12), **kw)
    np.random.seed(0)
    gp = _fit_rm(m, docs, 6)[-1]
    lam = gp["lambda"] if isinstance(gp["lambda"], dict) else {0: gp["lambda"]}
    got = {str(k): lam[k] for k in lam} | {"alpha": gp["alpha"]}
    ref = {k: np.array([float.fromhex(x) for x in v]).reshape(want["lambda_shape"][k])
           for k, v in want["lambda"].items()}
    ref["alpha"] = np.array([float.fromhex(x) for x in want["alpha"]])
    assert got.keys() == ref.keys()
    for k in ref:
        if exact:
            assert np.array_equal(got[k], ref[k]), k
        else:
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-12, atol=0, err_msg=k)
    assert gp["gate_open_at"].tolist() == want["gate_open_at"]
    assert int(gp["gate_iter"]) == want["gate_iter"]


@pytest.mark.parametrize("domains", [None, [8, 4]])
def test_block_clock_matches_global_while_only_start_blocks_exist(domains):
    docs = _docs()
    hists = []
    for kw in ({}, {"clock": "block", "tau0": TAU0, "kappa": KAPPA}):
        lay, m = _model(domains, optimize=True, docs=docs)
        m.set_gate_schedule(50, **kw)          # height-1 nodes stay closed throughout
        hists.append(_fit_rm(m, docs, 5))
    assert (hists[0][-1]["gate_open_at"] > 0).sum() == 0
    _assert_same_fit(*hists)


@pytest.mark.parametrize("domains", [None, [8, 4]])
def test_block_clock_gives_a_new_block_a_fresh_step(domains):
    from spark_vi.models.topic.dag_gated_lda import expElogbeta_from_lambda
    lay, m = _model(domains)
    m.set_gate_schedule(2, clock="block", tau0=TAU0, kappa=KAPPA)
    gp = m.initialize_global(None)
    t = 2                                       # height-1 nodes open at t = warm = 2
    k1, k3 = lay.block[1][0], lay.block[3][0]   # k1: height 1; k3: leaf
    open_at = np.zeros(lay.K, dtype=np.int64)
    open_at[lay.block[1] + lay.block[2]] = t
    gp = dict(gp, gate_iter=np.array(t, dtype=np.int64), gate_open_at=open_at)
    stats = np.random.default_rng(1).gamma(2.0, 1.0, size=(lay.K, 12))
    lam_cat = _lam_rows(gp["lambda"], slice(None))
    target = 0.02 + expElogbeta_from_lambda(gp["lambda"]) * stats
    out = m.update_global(gp, {"lambda_stats": stats}, learning_rate=_rho(t))
    got = _lam_rows(out["lambda"], slice(None))
    rho_new, rho_leaf = (TAU0 + 1) ** -KAPPA, _rho(t)
    np.testing.assert_allclose(got[k1], (1 - rho_new) * lam_cat[k1] + rho_new * target[k1],
                               rtol=1e-13)
    np.testing.assert_allclose(got[k3], (1 - rho_leaf) * lam_cat[k3] + rho_leaf * target[k3],
                               rtol=1e-13)
    # Full batch (rho = 1) is unchanged: every open row jumps to its target.
    full = _lam_rows(m.update_global(gp, {"lambda_stats": stats}, learning_rate=1.0)
                     ["lambda"], slice(None))
    np.testing.assert_allclose(full, target, rtol=1e-13)


@pytest.mark.parametrize("when, opens_at, H", [("last", 4, 2), ("after_leaves", 2, 1)])
def test_background_closed_until_its_level(when, opens_at, H):
    lay, m = _model()
    m.set_gate_schedule(2, background_open=when)
    assert m._gate_H == H
    hist = _fit(m, _docs(), opens_at + 2)
    bg = list(range(lay.n_bg))
    for gp in hist[1:opens_at + 1]:            # iterations 0 .. opens_at - 1: frozen
        assert np.array_equal(gp["lambda"][bg], hist[0]["lambda"][bg])
    assert not np.array_equal(hist[opens_at + 1]["lambda"][bg], hist[0]["lambda"][bg])
    assert all(int(hist[opens_at]["gate_open_at"][k]) == opens_at for k in bg)
    assert all(int(hist[opens_at - 1]["gate_open_at"][k]) == -1 for k in bg)
    k1 = lay.block[1][0]                       # height-1 nodes still open at warm
    assert int(hist[-1]["gate_open_at"][k1]) == 2


def test_empty_open_set_document_contributes_nothing():
    docs = _docs()        # frontiers cycle: {} (labelled background), {3}, {4}, {2}
    # tpn=2: a leaf-only group then still has a sub-simplex (two topics) for alpha.
    lay, m = _model(optimize=True, docs=docs, tpn=2)
    m.set_gate_schedule(2, background_open="last")
    gp = m.initialize_global(None)
    # Round 0: the background and height-1 node 2 are closed, so the documents with
    # frontier {} and {2} have no open topic.
    leaves = (frozenset({3}), frozenset({4}))
    leaf_docs = [d for d in docs if d.frontier in leaves]
    closed_docs = [d for d in docs if d.frontier not in leaves]
    got = m.local_update(docs, gp)
    ref = m.local_update(leaf_docs, gp)
    np.testing.assert_array_equal(np.asarray(got["lambda_stats"]),
                                  np.asarray(ref["lambda_stats"]))
    for key in ("doc_loglik_sum", "doc_theta_kl_sum", "n_docs", "e_log_theta_node_sum"):
        np.testing.assert_array_equal(got[key], ref[key])
    none = m.local_update(closed_docs, gp)
    assert none["lambda_stats"].rows.size == 0
    assert float(none["n_docs"]) == 0.0 and float(none["doc_loglik_sum"]) == 0.0
    assert not none["e_log_theta_node_sum"].any()
    # alpha: the groups with no open block are left out of the Newton step.
    _, m_leaf = _model(optimize=True, docs=leaf_docs, tpn=2)
    m_leaf.set_gate_schedule(2, background_open="last")
    a_all = m.update_global(gp, got, learning_rate=0.5)["alpha"]
    a_leaf = m_leaf.update_global(gp, ref, learning_rate=0.5)["alpha"]
    assert np.isfinite(a_all).all()
    np.testing.assert_allclose(a_all, a_leaf, rtol=1e-12)
    assert not np.allclose(a_all, 0.3)          # leaf blocks did move


def test_gate_open_seed_counts_background_rows_hold_all_documents():
    from spark_vi.models.topic.gated_init import (all_documents_counts,
                                                  gate_open_seed_counts,
                                                  leaves_first_seeds)
    lay = DagLayout(PARENT, n_bg=2, tpn=1)
    docs = _docs()
    colsum = np.zeros(12)
    for d in docs:
        colsum[d.indices] += d.counts
    np.testing.assert_array_equal(all_documents_counts(docs, lay, 12), colsum)
    np.testing.assert_array_equal(all_documents_counts([], lay, 12), np.zeros(12))
    for mode in ("subtree", "balanced"):
        off = gate_open_seed_counts(docs, lay, 12, mode=mode)
        on = gate_open_seed_counts(docs, lay, 12, mode=mode, background=True)
        assert not off[:lay.n_bg].any()
        for k in range(lay.n_bg):
            np.testing.assert_array_equal(on[k], colsum)
        np.testing.assert_array_equal(on[lay.n_bg:], off[lay.n_bg:])
        open_seed, init = leaves_first_seeds(docs, lay, 12, mode=mode, leaves=True,
                                             background=True)
        np.testing.assert_array_equal(open_seed[:lay.n_bg], on[:lay.n_bg])
        assert not init[:lay.n_bg].any()


def test_background_seeded_with_all_documents_when_it_opens_late():
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    docs = _docs()
    lay, m = _model()
    seed = gate_open_seed_counts(docs, lay, 12, background=True)
    m.set_gate_schedule(2, open_seed=seed, background_open="last")
    hist = _fit(m, docs, 4)                     # seeded at t=3 for opening at 4
    rows = hist[4]["lambda"][:lay.n_bg]
    # The expected row, exactly: eta + mass * corpus rate * jitter, where
    # mass = the mean row mass of the open node rows (every node row is open by
    # t=3 and none is reseeded then, so hist[4] holds them as the seed saw them)
    # and the jitter is _seed_rows' deterministic Gamma(100, 1/100) draw for t=3.
    mass = hist[4]["lambda"][lay.n_bg:].sum(axis=1).mean()
    rate = seed[:lay.n_bg] / seed[:lay.n_bg].sum(axis=1, keepdims=True)
    jit = np.random.default_rng((0 * 1_000_003 + 3 + 7) % (2 ** 32)).gamma(
        100.0, 1.0 / 100.0, size=rate.shape)
    np.testing.assert_allclose(rows, 0.02 + mass * rate * jit, rtol=1e-12)
    assert np.array_equal(seed[0], seed[1]) and (seed[0] > 0).sum() > 1


def test_resume_keeps_clocks_and_closed_background():
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    docs = _docs()

    def make():
        lay, m = _model(optimize=True, docs=docs)
        m.set_gate_schedule(2, open_seed=gate_open_seed_counts(docs, lay, 12,
                                                               background=True),
                            clock="block", tau0=TAU0, kappa=KAPPA,
                            background_open="last")
        return m

    whole = _fit_rm(make(), docs, 7)
    first = _fit_rm(make(), docs, 3)
    rest = _fit_rm(make(), docs, 4, gp=first[-1], t0=3)   # crosses the opening at 4
    _assert_same_fit(whole[3:], rest)


def test_invalid_options_raise():
    lay, m = _model()
    with pytest.raises(ValueError, match="tau0"):
        m.set_gate_schedule(2, clock="block")
    with pytest.raises(ValueError, match="clock"):
        m.set_gate_schedule(2, clock="per-row")
    with pytest.raises(ValueError, match="background_open"):
        m.set_gate_schedule(2, background_open="never")
    with pytest.raises(ValueError, match="warm"):
        m.set_gate_schedule(0, background_open="last")
    with pytest.raises(ValueError, match="warm"):
        m.set_gate_schedule(0, clock="block", tau0=TAU0, kappa=KAPPA)
    with pytest.raises(ValueError, match="kappa"):
        m.set_gate_schedule(2, clock="block", tau0=TAU0, kappa=1.5)


@pytest.mark.parametrize("when", ["after_leaves", "last"])
def test_late_background_refuses_a_seed_without_background_rows(when):
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    docs = _docs()
    lay, m = _model()
    no_bg = gate_open_seed_counts(docs, lay, 12)              # background rows empty
    with pytest.raises(ValueError, match="background rows have no mass"):
        m.set_gate_schedule(2, open_seed=no_bg, background_open=when)
    m.set_gate_schedule(2, open_seed=no_bg)                   # "start": no need
    m.set_gate_schedule(2, open_seed=None, background_open=when)   # unseeded: allowed
    m.set_gate_schedule(2, open_seed=gate_open_seed_counts(docs, lay, 12, background=True),
                        background_open=when)


def test_late_background_is_a_no_op_without_background_topics():
    """n_bg = 0: there is no background to delay, so a late background_open adds
    no round and the fit is the "start" fit, bit for bit (alpha groups included)."""
    from collections import Counter
    docs = [d for d in _docs() if d.frontier]          # no background to train
    fits = []
    for when in ("start", "after_leaves", "last"):
        lay = DagLayout(PARENT, n_bg=0, tpn=2)
        m = DagGatedOnlineLDA(lay, 12, alpha=0.3, eta=0.02, random_seed=0)
        m.set_alpha_policy(Counter(d.frontier for d in docs), optimize=True)
        m.set_gate_schedule(2, background_open=when)
        assert m._gate_H == 1
        np.random.seed(0)
        fits.append(_fit_rm(m, docs, 5))
    _assert_same_fit(fits[0], fits[1])
    _assert_same_fit(fits[0], fits[2])


def test_rejected_set_gate_schedule_leaves_no_partial_state():
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    docs = _docs()
    lay, m = _model()
    m.set_gate_schedule(3, clock="block", tau0=TAU0, kappa=KAPPA)
    before = (m.gate_warm, m.gate_clock, m.background_open,
              m._gate_tau0, m._gate_kappa, m._gate_H, m._topic_height.copy())
    no_bg = gate_open_seed_counts(docs, lay, 12)               # background rows empty
    with pytest.raises(ValueError, match="background rows have no mass"):
        m.set_gate_schedule(2, open_seed=no_bg, background_open="last")
    with pytest.raises(ValueError, match="init_seed must be"):
        m.set_gate_schedule(2, init_seed=np.zeros((2, 2)), background_open="last")
    after = (m.gate_warm, m.gate_clock, m.background_open,
             m._gate_tau0, m._gate_kappa, m._gate_H, m._topic_height)
    assert after[:-1] == before[:-1]
    assert np.array_equal(after[-1], before[-1])


# --- Corpus-seeded background at iteration 0 (opt-in; issue #29) ---------------------

def _colsum(docs, V=12):
    out = np.zeros(V)
    for d in docs:
        out[d.indices] += d.counts
    return out


def _corpus_init(docs, lay, V=12):
    """A leaf init_seed (each leaf's own documents) with the background rows holding
    every document's counts: what `leaves_first_seeds(..., leaves=True,
    background_init=True)` returns, built here by hand."""
    from spark_vi.models.topic.gated_init import gate_open_seed_counts
    full = gate_open_seed_counts(docs, lay, V, leaves=True)
    init = np.zeros_like(full)
    for u in lay.nodes:
        if lay.height(u) == 0:
            init[lay.block[u]] = full[lay.block[u]]
    init[:lay.n_bg] = _colsum(docs, V)
    return init


@pytest.mark.parametrize("domains", [None, [8, 4]])
def test_corpus_background_rows_equal_the_formula(domains):
    """background_init="corpus": each background row is eta + mass * corpus rate *
    jitter, with mass the mean row mass of the seeded leaf rows and the jitter
    _seed_rows' Gamma(100, 1/100) draw for t=-2; per domain under multi-domain.
    Every other row is the "random" start, byte for byte."""
    docs = _docs()
    lay, ref_m = _model(domains)
    init = _corpus_init(docs, lay)
    ref_m.set_gate_schedule(2, init_seed=init)
    want = ref_m.initialize_global(None)
    _, m = _model(domains)
    m.set_gate_schedule(2, init_seed=init, background_init="corpus")
    assert m.background_init == "corpus"
    got = m.initialize_global(None)
    lam_w = want["lambda"] if domains else {0: want["lambda"]}
    lam_g = got["lambda"] if domains else {0: got["lambda"]}
    bounds = np.concatenate([[0], np.cumsum(domains or [12])]).astype(int)
    leaves = np.zeros(lay.K, bool)
    leaves[lay.block[3] + lay.block[4]] = True
    bg = list(range(lay.n_bg))
    for d in lam_w:
        jit = np.random.default_rng((0 * 1_000_003 - 2 + 7) % (2 ** 32)).gamma(
            100.0, 1.0 / 100.0, size=(lay.n_bg, bounds[d + 1] - bounds[d]))
        corpus = init[0, bounds[d]:bounds[d + 1]]
        mass = lam_w[d][leaves].sum(axis=1).mean()
        rows = 0.02 + mass * (corpus / corpus.sum()) * jit
        assert np.array_equal(lam_g[d][bg], rows)
        assert np.array_equal(lam_g[d][lay.n_bg:], lam_w[d][lay.n_bg:])
        # Mass: the jitter-free row mass is the mean seeded leaf mass.
        np.testing.assert_allclose(((lam_g[d][bg] - 0.02) / jit).sum(axis=1), mass,
                                   rtol=1e-12)
        # The jitter separates the background rows.
        assert not np.array_equal(lam_g[d][0], lam_g[d][1])
    assert np.array_equal(got["gate_open_at"], want["gate_open_at"])


def test_corpus_background_needs_start_warm_and_a_background_seed():
    docs = _docs()
    lay, m = _model()
    init = _corpus_init(docs, lay)
    with pytest.raises(ValueError, match="background_init"):
        m.set_gate_schedule(2, init_seed=init, background_init="flat")
    with pytest.raises(ValueError, match="warm"):
        m.set_gate_schedule(0, init_seed=init, background_init="corpus")
    for when in ("after_leaves", "last"):
        with pytest.raises(ValueError, match="background_open='start'"):
            m.set_gate_schedule(2, init_seed=init, background_init="corpus",
                                background_open=when)
    with pytest.raises(ValueError, match="init_seed"):
        m.set_gate_schedule(2, background_init="corpus")
    no_bg = init.copy()
    no_bg[:lay.n_bg] = 0.0
    with pytest.raises(ValueError, match="background rows have no mass"):
        m.set_gate_schedule(2, init_seed=no_bg, background_init="corpus")
    one_bg = init.copy()
    one_bg[1] = 0.0
    with pytest.raises(ValueError, match="background rows have no mass"):
        m.set_gate_schedule(2, init_seed=one_bg, background_init="corpus")
    # A rejected call leaves the previous schedule intact.
    m.set_gate_schedule(3, clock="block", tau0=TAU0, kappa=KAPPA)
    before = (m.gate_warm, m.gate_clock, m.background_open, m.background_init)
    with pytest.raises(ValueError):
        m.set_gate_schedule(2, init_seed=no_bg, background_init="corpus")
    assert (m.gate_warm, m.gate_clock, m.background_open, m.background_init) == before
    assert before[-1] == "random"


def test_corpus_background_is_a_no_op_without_background_topics():
    """n_bg = 0: there is no background to seed, so "corpus" needs no seed and the
    start is the "random" start."""
    lam = []
    for bi in ("random", "corpus"):
        lay = DagLayout(PARENT, n_bg=0, tpn=1)
        m = DagGatedOnlineLDA(lay, 12, alpha=0.3, eta=0.02, random_seed=0)
        m.set_gate_schedule(2, background_init=bi)
        lam.append(m.initialize_global(None)["lambda"])
    assert np.array_equal(*lam)


def test_corpus_background_applies_only_at_initialisation():
    """The background seed is read only by initialize_global: a resumed fit continues
    the checkpoint whatever background_init the resuming model carries."""
    docs = _docs()
    init = _corpus_init(docs, _model()[0])

    def make(bi):
        _, m = _model(optimize=True, docs=docs)
        m.set_gate_schedule(2, init_seed=init, background_init=bi)
        return m

    whole = _fit_rm(make("corpus"), docs, 6)
    first = _fit_rm(make("corpus"), docs, 3)
    for bi in ("corpus", "random"):
        rest = _fit_rm(make(bi), docs, 3, gp=first[-1], t0=3)
        _assert_same_fit(whole[3:], rest)
    # ... and the start did move: the corpus fit is not the random fit.
    other = _fit_rm(make("random"), docs, 1)
    assert not np.array_equal(other[0]["lambda"], whole[0]["lambda"])


def test_leaves_first_seeds_background_init_rows_hold_all_documents():
    from spark_vi.models.topic.gated_init import leaves_first_seeds
    lay = DagLayout(PARENT, n_bg=2, tpn=1)
    docs = _docs()
    colsum = _colsum(docs)
    for mode in ("subtree", "balanced"):
        own = {3: [0, 1], 4: [2]}
        kw = dict(mode=mode, own_idx=own)
        o0, i0 = leaves_first_seeds(docs, lay, 12, leaves=True, **kw)
        o1, i1 = leaves_first_seeds(docs, lay, 12, leaves=True, background_init=True,
                                    **kw)
        np.testing.assert_array_equal(o1, o0)
        for k in range(lay.n_bg):
            np.testing.assert_array_equal(i1[k], colsum)
        np.testing.assert_array_equal(i1[lay.n_bg:], i0[lay.n_bg:])
        # leaves=False: the init seed holds only the background rows.
        o2, i2 = leaves_first_seeds(docs, lay, 12, background_init=True, **kw)
        o3, i3 = leaves_first_seeds(docs, lay, 12, **kw)
        assert i3 is None
        np.testing.assert_array_equal(o2, o3)
        for k in range(lay.n_bg):
            np.testing.assert_array_equal(i2[k], colsum)
        assert not i2[lay.n_bg:].any()
        # With a late background's seed too, both seeds carry the corpus rows.
        o4, i4 = leaves_first_seeds(docs, lay, 12, background=True,
                                    background_init=True, **kw)
        np.testing.assert_array_equal(o4[:lay.n_bg], i4[:lay.n_bg])
        np.testing.assert_array_equal(o4[lay.n_bg:], o3[lay.n_bg:])


def test_leaves_first_seeds_background_init_feeds_the_engine():
    """The seed builder's output is accepted by the engine and seeds the background."""
    from spark_vi.models.topic.gated_init import leaves_first_seeds
    docs = _docs()
    lay, m = _model()
    open_seed, init = leaves_first_seeds(docs, lay, 12, leaves=True,
                                         background_init=True)
    m.set_gate_schedule(2, open_seed=open_seed, init_seed=init,
                        background_init="corpus")
    lam = m.initialize_global(None)["lambda"]
    np.testing.assert_array_equal(init[:lay.n_bg], _corpus_init(docs, lay)[:lay.n_bg])
    rate = lam[0] / lam[0].sum()
    assert np.corrcoef(rate, _colsum(docs))[0, 1] > 0.9


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["subtree", "balanced"])
@pytest.mark.parametrize("leaves", [False, True])
def test_in_memory_background_init_seed_equals_the_rdd_seed(spark, mode, leaves):
    from spark_vi.models.topic.gated_init import leaves_first_seeds
    lay = DagLayout(PARENT, n_bg=1, tpn=1)
    docs = _docs(V=12, n=80, seed=3)
    own = {3: [0, 1], 4: [2]}
    kw = dict(mode=mode, own_idx=own, leaves=leaves, background_init=True)
    oa, ia = leaves_first_seeds(docs, lay, 12, **kw)
    ob, ib = leaves_first_seeds(spark.sparkContext.parallelize(docs, 3), lay, 12, **kw)
    assert ia[:lay.n_bg].any()
    np.testing.assert_array_equal(oa, ob)
    np.testing.assert_array_equal(ia, ib)
