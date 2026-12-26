"""Tests for `analysis.sim.fit`: the intersection seed and one-variant fits.

The seed tests drive `_gate_step` directly on a hand-built layout and lambda, so the
expected seed row is computable by hand:

    node 1 (parent 0): children 2, 3        node 4 (parent 0): child 5 only
    node 6 (parents 1 and 4): a multi-parent child of a height-2 opener

Heights: 2, 3, 5 = 0 (leaves); 1, 4 = 1; with node 6 under 1 and 4 instead, see
`_lay_multi`. n_bg = 2, tpn = 1.
"""
import numpy as np
import pytest

from spark_vi.dag.layout import DagLayout
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA

from analysis.sim.fit import IntersectionSeedLDA, FitResult, run_variant

V = 6
ETA = 1.0 / V
WARM = 2


def _lay():
    return DagLayout({1: 0, 2: 1, 3: 1, 4: 0, 5: 4}, n_bg=2, tpn=1)


def _lam(lay, rng):
    """A post-update lambda: every row eta + a known data row."""
    data = rng.gamma(1.0, size=(lay.K, V)) * 50.0
    data[lay.block[2][0]] = [10, 1, 5, 0.5, 8, 2]
    data[lay.block[3][0]] = [2, 6, 5, 4, 0.5, 9]
    data[lay.block[5][0]] = [3, 3, 1, 7, 2, 4]
    return ETA + data


def _gp_before_level1(lay, model, lam_old):
    """global_params at the last M-step of round 0: leaves + background open."""
    open_at = np.where(model._topic_height <= 0, 0, -1).astype(np.int64)
    return {"lambda": lam_old, "alpha": np.full(lay.K, 0.5), "eta": np.array(ETA),
            "gate_iter": np.array(WARM - 1, dtype=np.int64), "gate_open_at": open_at}


def _model(cls, lay, open_seed=None):
    m = cls(lay, V, alpha=0.5, eta=ETA, random_seed=0)
    if open_seed is None:
        open_seed = np.ones((lay.K, V))
    m.set_gate_schedule(WARM, open_seed=open_seed, init_seed=None)
    return m


def _norm_data(row):
    d = np.clip(row - ETA, 0.0, None)
    return d / d.sum()


def _step(cls, lay, open_seed=None, seed=0):
    rng = np.random.default_rng(seed)
    model = _model(cls, lay, open_seed)
    lam_old = _lam(lay, rng)
    new_lam = _lam(lay, np.random.default_rng(seed + 1))
    gp = _gp_before_level1(lay, model, lam_old)
    out = model._gate_step(gp, new_lam)
    return model, gp, new_lam, out


def test_intersection_seed_row_is_min_of_children():
    lay = _lay()
    model, gp, new_lam, out = _step(IntersectionSeedLDA, lay)
    lam = out["lambda"]
    k1 = lay.block[1][0]
    c2, c3 = new_lam[lay.block[2][0]], new_lam[lay.block[3][0]]
    want = np.minimum(_norm_data(c2), _norm_data(c3))
    want /= want.sum()
    np.testing.assert_allclose(_norm_data(lam[k1]), want, rtol=1e-10)
    # it opened this step, and the children (open) rows are the post-update ones
    assert out["gate_open_at"][k1] == WARM
    np.testing.assert_array_equal(lam[lay.block[2][0]], new_lam[lay.block[2][0]])


def test_intersection_seed_mass_matches_open_seed_mass():
    lay = _lay()
    model, gp, new_lam, out = _step(IntersectionSeedLDA, lay)
    # The standard rule's mass: the mean row mass of the node rows open before this
    # step (the leaves), read from the post-update lambda.
    ref = (gp["gate_open_at"] >= 0)
    ref[:lay.n_bg] = False
    mass = new_lam[ref].sum(axis=1).mean()
    for u in (1, 4):
        k = lay.block[u][0]
        assert out["lambda"][k].sum() == pytest.approx(V * ETA + mass, rel=1e-12)
    # and the base rule seeds the same rows at that mass (up to its jitter)
    _, _, _, base = _step(DagGatedOnlineLDA, lay)
    for u in (1, 4):
        k = lay.block[u][0]
        assert base["lambda"][k].sum() == pytest.approx(V * ETA + mass, rel=0.15)


def test_single_child_parent_copies_child():
    lay = _lay()
    model, gp, new_lam, out = _step(IntersectionSeedLDA, lay)
    k4, k5 = lay.block[4][0], lay.block[5][0]
    np.testing.assert_allclose(_norm_data(out["lambda"][k4]), _norm_data(new_lam[k5]),
                               rtol=1e-10)
    rec = {r["node"]: r for r in model.intersection_log}
    assert rec[4]["n_children"] == 1 and rec[4]["single_child"]
    assert rec[1]["n_children"] == 2 and not rec[1]["single_child"]


def test_multi_parent_child_contributes_to_each_parent():
    # 6 sits under both 1 and 4; 2 under 1, 5 under 4.
    lay = DagLayout({1: 0, 2: 1, 4: 0, 5: 4, 6: [1, 4]}, n_bg=2, tpn=1)
    rng = np.random.default_rng(3)
    model = _model(IntersectionSeedLDA, lay)
    new_lam = ETA + rng.gamma(1.0, size=(lay.K, V)) * 20
    gp = _gp_before_level1(lay, model, ETA + rng.gamma(1.0, size=(lay.K, V)))
    out = model._gate_step(gp, new_lam)
    n = {u: _norm_data(new_lam[lay.block[u][0]]) for u in (2, 5, 6)}
    for parent, kids in ((1, (2, 6)), (4, (5, 6))):
        want = np.minimum(*(n[c] for c in kids))
        want /= want.sum()
        np.testing.assert_allclose(_norm_data(out["lambda"][lay.block[parent][0]]),
                                   want, rtol=1e-10)


@pytest.mark.gate_options
def test_background_and_other_rows_match_base_rule():
    # Under a late background the background rows are the base rule's seed, and
    # every row other than the newly opened node rows is identical to the base step.
    lay = _lay()
    rng = np.random.default_rng(5)
    seed = rng.gamma(1.0, size=(lay.K, V))
    outs = {}
    for cls in (DagGatedOnlineLDA, IntersectionSeedLDA):
        m = cls(lay, V, alpha=0.5, eta=ETA, random_seed=0)
        m.set_gate_schedule(WARM, open_seed=seed, background_open="after_leaves")
        lam_old = _lam(lay, np.random.default_rng(0))
        new_lam = _lam(lay, np.random.default_rng(1))
        open_at = np.where(m._topic_height <= 0, 0, -1).astype(np.int64)
        gp = {"lambda": lam_old, "alpha": np.full(lay.K, 0.5), "eta": np.array(ETA),
              "gate_iter": np.array(WARM - 1, dtype=np.int64), "gate_open_at": open_at}
        outs[cls] = m._gate_step(gp, new_lam)
    a, b = outs[DagGatedOnlineLDA], outs[IntersectionSeedLDA]
    assert (a["gate_open_at"][:lay.n_bg] == WARM).all()
    np.testing.assert_array_equal(a["gate_open_at"], b["gate_open_at"])
    keep = np.ones(lay.K, bool)
    keep[[lay.block[1][0], lay.block[4][0]]] = False
    np.testing.assert_array_equal(a["lambda"][keep], b["lambda"][keep])


def test_no_open_step_is_base_step():
    # A step that opens nothing (mid-round) leaves the subclass identical to the base.
    lay = _lay()
    outs = []
    for cls in (DagGatedOnlineLDA, IntersectionSeedLDA):
        m = _model(cls, lay)
        new_lam = _lam(lay, np.random.default_rng(1))
        gp = _gp_before_level1(lay, m, _lam(lay, np.random.default_rng(0)))
        gp["gate_iter"] = np.array(0, dtype=np.int64)
        outs.append(m._gate_step(gp, new_lam))
    np.testing.assert_array_equal(outs[0]["lambda"], outs[1]["lambda"])
    assert outs[1]["gate_open_at"].tolist() == outs[0]["gate_open_at"].tolist()


@pytest.mark.slow
@pytest.mark.gate_options
@pytest.mark.parametrize("timing", ["start", "after_leaves", "last"])
@pytest.mark.parametrize("seed_rule", ["balanced", "subtree", "intersection"])
def test_run_variant_small_world_runs(tiny_world, timing, seed_rule):
    res = run_variant(tiny_world, timing=timing, seed_rule=seed_rule, seed=0,
                      warm=2, iters=12)
    assert isinstance(res, FitResult)
    lam = np.asarray(res.global_params["lambda"])
    assert lam.shape == (tiny_world.lay.K, tiny_world.V)
    assert np.isfinite(lam).all() and (lam > 0).all()
    assert res.wall_s > 0 and res.iters == 12
    assert isinstance(res.model, IntersectionSeedLDA) == (seed_rule == "intersection")
    assert res.model.background_open == timing
    # every block open by the end
    assert (np.asarray(res.global_params["gate_open_at"]) >= 0).all()


def test_default_iters_counts_levels(tiny_world):
    from analysis.sim.fit import default_iters
    H = max(tiny_world.lay.height(u) for u in tiny_world.lay.nodes)
    assert default_iters(tiny_world.lay, "start", warm=4) == 4 * (H + 1) + 60
    assert default_iters(tiny_world.lay, "after_leaves", warm=4) == 4 * (H + 1) + 60
    assert default_iters(tiny_world.lay, "last", warm=4) == 4 * (H + 2) + 60


def test_run_variant_rejects_bad_names(tiny_world):
    with pytest.raises(ValueError):
        run_variant(tiny_world, timing="soon", seed_rule="balanced", seed=0, iters=2)
    with pytest.raises(ValueError):
        run_variant(tiny_world, timing="start", seed_rule="mean", seed=0, iters=2)


def test_run_variant_names_pr30_when_the_options_are_missing(tiny_world, monkeypatch):
    # a spark-vi without the gate-schedule options (the vendored copy before PR #30):
    # `leaves_first_seeds` has no `background` argument
    import analysis.sim.fit as F

    def old_seeds(docs, lay, V, *, mode="subtree", own_idx=None, leaves=False):
        raise AssertionError("must not be called")
    monkeypatch.setattr(F, "leaves_first_seeds", old_seeds)
    assert not F.gate_options_available()
    with pytest.raises(RuntimeError, match="PR #30"):
        run_variant(tiny_world, timing="start", seed_rule="balanced", seed=0, iters=2)
