"""Tests for OnlineSTM's VIModel contract conformance."""
from __future__ import annotations

import numpy as np
import pytest

from spark_vi.models.topic.stm import OnlineSTM
from spark_vi.models.topic.partition import TopicBlockPartition
from spark_vi.models.topic.types import STMDocument


def _docs(rng, n, V, P, groups_fn):
    out = []
    for i in range(n):
        nz = rng.choice(V, size=2, replace=False)
        out.append(STMDocument(
            indices=np.sort(nz).astype(np.int32),
            counts=np.array([2.0, 1.0]),
            length=3, x=rng.random(P), groups=groups_fn(i)))
    return out


def test_canonical_collapse_update_global_matches_original_formulas():
    # With partition=None, update_global must use EXACTLY the pre-gating closed
    # forms: a single XtX solve for Gamma and a scalar n_docs divisor for Sigma.
    # (Together with Task 3's masked==unmasked inference test, this pins the full
    # None path as byte-identical to the original engine.)
    rng = np.random.default_rng(3)
    V, P, K = 6, 2, 4
    docs = _docs(rng, 8, V, P, lambda i: frozenset())
    # reference_topic=False: pins the non-reference closed forms (reference path covered in test_stm_reference.py)
    model = OnlineSTM(K=K, vocab_size=V, P=P, random_seed=1, topic_blocks=None, reference_topic=False,
                      gamma_prior="ridge")
    gp0 = model.initialize_global(None)
    stats = model.local_update(list(docs), gp0)
    out = model.update_global(gp0, stats, 0.5)
    # Original closed forms recomputed independently from the stats.
    ridge = model.sigma_ridge * np.eye(P)
    Gamma_target = np.linalg.solve(stats["XtX"] + ridge, stats["XtMu"])
    exp_Gamma = 0.5 * gp0["Gamma"] + 0.5 * Gamma_target
    # Σ M-step, the default free covariance (R's opt.sigma): scatter / n_docs,
    # ρ-blended. No-gating path: every pair is supported, so there is nothing to
    # lazy-keep and the target is the sample covariance itself.
    mle = stats["residual_outer_stat"] / stats["n_pairs_stat"]
    exp_Sigma = 0.5 * gp0["Sigma"] + 0.5 * mle
    target_lam = float(gp0["eta"]) + stats["lambda_stats"]
    exp_lam = 0.5 * gp0["lambda"] + 0.5 * target_lam
    # The None-path support must be uniformly n_docs (every topic pair allowed).
    np.testing.assert_array_equal(stats["n_docs_per_topic"],
                                  np.full(K, float(stats["n_docs"])))
    np.testing.assert_array_equal(stats["n_pairs_stat"],
                                  np.full((K, K), float(stats["n_docs"])))
    np.testing.assert_allclose(out["Gamma"], exp_Gamma, atol=1e-12)
    np.testing.assert_allclose(out["Sigma"], exp_Sigma, atol=1e-12)
    np.testing.assert_allclose(out["lambda"], exp_lam, atol=1e-12)


def test_zero_foreground_contribution_from_majority():
    # Majority docs (no groups) must contribute ZERO to foreground lambda rows.
    rng = np.random.default_rng(5)
    V, P = 6, 2
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 2),))
    K = part.K  # 4; foreground topics = [2, 3]
    # All docs are majority (no groups) -> foreground never allowed.
    docs = _docs(rng, 10, V, P, lambda i: frozenset())
    # reference_topic=False: pins the non-reference closed forms (reference path covered in test_stm_reference.py)
    model = OnlineSTM(K=K, vocab_size=V, P=P, random_seed=1, topic_blocks=part, reference_topic=False)
    gp = model.initialize_global(None)
    stats = model.local_update(docs, gp)
    assert np.all(stats["lambda_stats"][2:, :] == 0.0)
    assert np.all(stats["n_docs_per_topic"][2:] == 0.0)
    assert stats["n_docs_per_topic"][0] == 10.0  # background trained on all


def test_block_aware_sigma_divisor_uses_per_topic_counts():
    rng = np.random.default_rng(7)
    V, P = 6, 2
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 1),))
    K = part.K  # 3; foreground topic = [2]
    # 6 majority + 4 'rare' docs.
    docs = (_docs(rng, 6, V, P, lambda i: frozenset())
            + _docs(rng, 4, V, P, lambda i: frozenset({"rare"})))
    # reference_topic=False: pins the non-reference closed forms (reference path covered in test_stm_reference.py)
    model = OnlineSTM(K=K, vocab_size=V, P=P, random_seed=1, topic_blocks=part, reference_topic=False)
    gp = model.initialize_global(None)
    stats = model.local_update(docs, gp)
    np.testing.assert_array_equal(stats["n_docs_per_topic"], [10.0, 10.0, 4.0])


def _absent_rare_setup(**kw):
    rng = np.random.default_rng(11)
    V, P = 6, 2
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 1),))
    K = part.K  # 3; foreground topic index 2
    docs = _docs(rng, 8, V, P, lambda i: frozenset())  # all majority; 'rare' absent
    model = OnlineSTM(K=K, vocab_size=V, P=P, random_seed=1, topic_blocks=part, **kw)
    gp = model.initialize_global(None)
    # Seed distinctive, non-default values on the rare block so any decay shows.
    gp["Gamma"][:, 2] = np.array([0.7, -0.4])
    gp["Sigma"][2, 0] = gp["Sigma"][0, 2] = 0.4  # cross-entry
    stats = model.local_update(docs, gp)
    assert stats["n_docs_per_topic"][2] == 0.0  # precondition: 'rare' absent
    return model, gp, model.update_global(gp, stats, 0.5)


def test_absent_group_block_left_unchanged_lazy_update():
    # Lazy block update: a minibatch with NO documents for group 'rare' carries no
    # information about that block, so its Gamma columns must be left exactly as-is
    # rather than decaying toward Gamma=0 via a rho-blend toward a target built from
    # zero documents. Its Sigma block (the factored M-step, the gated default) keeps
    # its conditional on the background, the regression W and the residual
    # variance Psi, recomposed with the updated background block: the rho-blend of
    # two matrices that share W and Psi shares them too.
    model, gp, out = _absent_rare_setup()
    np.testing.assert_array_equal(out["Gamma"][:, 2], np.array([0.7, -0.4]))
    b = model._free_background()                       # [0]; topic 1 is the reference

    def cond(S):
        W = np.linalg.solve(S[np.ix_(b, b)], S[np.ix_(b, [2])]).T
        return W, S[2, 2] - (W @ S[np.ix_(b, [2])]).item()
    (W0, psi0), (W1, psi1) = cond(gp["Sigma"]), cond(out["Sigma"])
    np.testing.assert_allclose(W1, W0, rtol=1e-12)
    np.testing.assert_allclose(psi1, psi0, rtol=1e-12)
    assert not np.isclose(out["Sigma"][0, 0], gp["Sigma"][0, 0])   # background moved
    # Background block DID update (sanity: lazy logic didn't freeze all).
    assert not np.allclose(out["Gamma"][:, :2], gp["Gamma"][:, :2])


def test_absent_group_block_left_unchanged_lazy_update_pairwise():
    # The per-pair gated M-step (gated_sigma="pairwise") lazy-keeps an absent
    # group's Sigma entries bit-identical; under the unit diagonal its own variance
    # is pinned to 1.0 on every M-step, supported or not.
    _, gp, out = _absent_rare_setup(gated_sigma="pairwise",
                                    estimate_sigma_diagonal=False)
    np.testing.assert_array_equal(out["Gamma"][:, 2], np.array([0.7, -0.4]))
    assert out["Sigma"][2, 2] == 1.0
    assert out["Sigma"][2, 0] == 0.4
    assert out["Sigma"][0, 2] == 0.4
    assert not np.allclose(out["Gamma"][:, :2], gp["Gamma"][:, :2])


def test_present_group_block_updates_via_block_formula():
    # Regression guard: when the group IS present, its block must still update
    # via the per-block ridge solve + rho-blend (lazy logic must not skip it).
    rng = np.random.default_rng(13)
    V, P = 6, 2
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 1),))
    K = part.K  # 3; foreground topic index 2
    docs = (_docs(rng, 6, V, P, lambda i: frozenset())
            + _docs(rng, 4, V, P, lambda i: frozenset({"rare"})))
    # The unit-diagonal correlation (the gated stabilizer) is the Σ model pinned here.
    model = OnlineSTM(K=K, vocab_size=V, P=P, random_seed=1, topic_blocks=part,
                      estimate_sigma_diagonal=False, gamma_prior="ridge",
                      gated_sigma="pairwise")
    gp = model.initialize_global(None)
    stats = model.local_update(docs, gp)
    assert stats["n_docs_per_topic"][2] == 4.0  # precondition: 'rare' present
    out = model.update_global(gp, stats, 0.5)
    ridge = model.sigma_ridge * np.eye(P)
    cols = part.block_indices("rare")  # [2]
    Gt = np.linalg.solve(stats["XtX_groups"][0] + ridge, stats["XtMu"][:, cols])
    exp_Gamma_col = 0.5 * gp["Gamma"][:, cols] + 0.5 * Gt
    np.testing.assert_allclose(out["Gamma"][:, cols], exp_Gamma_col, atol=1e-12)
    # Block-wise unit-diagonal Σ M-step (Task 1, no completion): per-pair sample
    # cov on SUPPORTED pairs (N >= min_pair_support), standardized to a
    # correlation, ρ-blended, unsupported pairs lazy-kept, diagonal pinned to 1.
    S, N = stats["residual_outer_stat"], stats["n_pairs_stat"]
    supported = N >= model.min_pair_support
    mle = np.where(supported, S / np.where(N > 0, N, 1.0), 0.0)
    diag_var = np.diag(mle).copy()
    std = np.sqrt(np.where(diag_var > 0.0, diag_var, 1.0))
    R = mle / np.outer(std, std)
    R_target = np.where(supported, R, gp["Sigma"])
    exp_Sigma = 0.5 * gp["Sigma"] + 0.5 * R_target
    np.fill_diagonal(exp_Sigma, 1.0)
    np.testing.assert_allclose(out["Sigma"], exp_Sigma, atol=1e-12)
    assert stats["n_pairs_stat"][2, 2] == 4.0  # 'rare' pair support is the group docs


def test_present_group_sigma_is_the_factored_mle():
    # The gated default Σ M-step, worked by hand for one background topic (b = 0;
    # topic 1 is the reference) and one foreground topic (f = 2) seen by the 4 'rare'
    # documents of 10: Σ_bb = S_bb / 10, the regression of f on b within the group
    # W = S_fb / S^rare_bb, its residual Ψ = (S_ff - W S_fb) / 4, and then
    # Σ_fb = W Σ_bb, Σ_ff = Ψ + W² Σ_bb; ρ-blended with the current Σ.
    rng = np.random.default_rng(13)
    V, P = 6, 2
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 1),))
    docs = (_docs(rng, 6, V, P, lambda i: frozenset())
            + _docs(rng, 4, V, P, lambda i: frozenset({"rare"})))
    model = OnlineSTM(K=part.K, vocab_size=V, P=P, random_seed=1, topic_blocks=part)
    gp = model.initialize_global(None)
    stats = model.local_update(docs, gp)
    out = model.update_global(gp, stats, 0.5)
    S = stats["residual_outer_stat"]
    rare_bb = model.local_update(docs[6:], gp)["residual_outer_stat"][0, 0]
    np.testing.assert_allclose(stats["bg_scatter_groups_stat"][0, 0, 0], rare_bb)
    s_bb = S[0, 0] / 10.0
    W = S[2, 0] / rare_bb
    psi = (S[2, 2] - W * S[2, 0]) / 4.0
    target = np.array([[s_bb, W * s_bb], [W * s_bb, psi + W * W * s_bb]])
    idx = np.ix_([0, 2], [0, 2])
    # rtol: the M-step's guard ridge on S^rare_bb is 1e-8 of its variance.
    np.testing.assert_allclose(out["Sigma"][idx], 0.5 * gp["Sigma"][idx] + 0.5 * target,
                               rtol=1e-6)


def test_topic_blocks_k_mismatch_raises():
    part = TopicBlockPartition("g", background_k=2, foreground=(("rare", 2),))
    import pytest
    with pytest.raises(ValueError):
        OnlineSTM(K=3, vocab_size=6, P=2, topic_blocks=part)  # part.K == 4


class TestConstructor:
    def test_constructs_with_minimal_args(self):
        m = OnlineSTM(K=5, vocab_size=100, P=3)
        assert m.K == 5
        assert m.V == 100
        assert m.P == 3

    def test_rejects_invalid_K(self):
        with pytest.raises(ValueError, match="K must be >= 1"):
            OnlineSTM(K=0, vocab_size=100, P=3)

    def test_rejects_invalid_vocab_size(self):
        with pytest.raises(ValueError, match="vocab_size must be >= 1"):
            OnlineSTM(K=5, vocab_size=0, P=3)

    def test_rejects_invalid_P(self):
        with pytest.raises(ValueError, match="P must be >= 1"):
            OnlineSTM(K=5, vocab_size=100, P=0)

    def test_rejects_invalid_sigma_ridge(self):
        with pytest.raises(ValueError, match="sigma_ridge must be >= 0"):
            OnlineSTM(K=5, vocab_size=100, P=3, sigma_ridge=-1.0)


class TestInitializeGlobal:
    def test_returns_lambda_eta_gamma_sigma_shapes(self):
        m = OnlineSTM(K=4, vocab_size=20, P=2, random_seed=42)
        gp = m.initialize_global(data_summary=None)
        assert gp["lambda"].shape == (4, 20)
        assert gp["eta"].shape == ()
        assert gp["Gamma"].shape == (2, 4)
        assert gp["Sigma"].shape == (4, 4)
        # Sigma starts at sigma_init * I (full (K,K) covariance): R's 20 I under
        # the default free covariance.
        np.testing.assert_allclose(gp["Sigma"], np.eye(4) * 20.0)
        # Gamma starts at zeros (covariates have no effect at init).
        np.testing.assert_allclose(gp["Gamma"], np.zeros((2, 4)))

    def test_seeded_init_is_deterministic(self):
        gp1 = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=7).initialize_global(None)
        gp2 = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=7).initialize_global(None)
        np.testing.assert_array_equal(gp1["lambda"], gp2["lambda"])


class TestGetMetadata:
    def test_returns_K_V_P(self):
        m = OnlineSTM(K=5, vocab_size=100, P=3)
        md = m.get_metadata()
        assert md == {"K": 5, "V": 100, "P": 3, "min_pair_support": 1,
                      "reference_index": 4}

    def test_returns_configured_min_pair_support(self):
        m = OnlineSTM(K=5, vocab_size=100, P=3, min_pair_support=10)
        md = m.get_metadata()
        assert md["min_pair_support"] == 10


class TestLocalUpdate:
    def test_returns_expected_keys_and_shapes(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        # Inject a non-degenerate Σ so Laplace doesn't collapse.
        gp["Sigma"] = np.eye(3)
        from spark_vi.models.topic.types import STMDocument
        docs = [
            STMDocument(
                indices=np.array([0, 3, 7], dtype=np.int32),
                counts=np.array([2.0, 1.0, 1.0]),
                length=4,
                x=np.array([1.0, 0.5]),
            ),
            STMDocument(
                indices=np.array([1, 4, 8], dtype=np.int32),
                counts=np.array([1.0, 3.0, 1.0]),
                length=5,
                x=np.array([-0.5, 1.0]),
            ),
        ]
        ss = m.local_update(docs, gp)
        assert ss["lambda_stats"].shape == (3, 10)
        assert ss["XtX"].shape == (2, 2)
        assert ss["XtMu"].shape == (2, 3)
        assert ss["residual_outer_stat"].shape == (3, 3)
        assert ss["n_pairs_stat"].shape == (3, 3)
        assert ss["n_docs"].shape == ()
        assert float(ss["n_docs"]) == 2.0
        # ELBO suff stats.
        assert ss["doc_loglik_sum"].shape == ()
        assert ss["doc_eta_kl_sum"].shape == ()

    def test_lambda_stats_only_touches_seen_columns(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        from spark_vi.models.topic.types import STMDocument
        doc = STMDocument(
            indices=np.array([2, 5], dtype=np.int32),
            counts=np.array([1.0, 1.0]),
            length=2,
            x=np.array([0.0, 0.0]),
        )
        ss = m.local_update([doc], gp)
        touched = set(np.flatnonzero(ss["lambda_stats"].sum(axis=0)).tolist())
        assert touched == {2, 5}

    def test_empty_partition_returns_zero_stats(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        ss = m.local_update([], gp)
        assert float(ss["n_docs"]) == 0.0
        np.testing.assert_array_equal(ss["lambda_stats"], np.zeros((3, 10)))
        np.testing.assert_array_equal(ss["XtX"], np.zeros((2, 2)))
        np.testing.assert_array_equal(ss["XtMu"], np.zeros((2, 3)))


class TestUpdateGlobal:
    def _make_state_with_stats(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        target_stats = {
            "lambda_stats": np.ones((3, 10)) * 0.5,
            "XtX": np.eye(2) * 100.0,
            "XtX_groups": np.zeros((0, 2, 2)),          # no foreground groups
            "XtMu": np.array([[1.0, -1.0, 0.5], [0.5, 0.0, -0.5]]),
            "MuSq": np.array([4.0, 3.0, 2.0]),
            # Full-cov residual scatter (K,K, SPD-ish) + per-pair support.
            "residual_outer_stat": np.array([[5.0, 1.0, 0.5],
                                             [1.0, 3.0, 0.2],
                                             [0.5, 0.2, 2.0]]),
            "n_pairs_stat": np.full((3, 3), 50.0),
            "n_docs_per_topic": np.full(3, 50.0),        # all docs see all topics
            "doc_loglik_sum": np.array(-100.0),
            "doc_eta_kl_sum": np.array(5.0),
            "n_docs": np.array(50.0),
        }
        return m, gp, target_stats

    def test_lambda_natural_gradient_step(self):
        m, gp, target = self._make_state_with_stats()
        lam_before = gp["lambda"].copy()
        gp_new = m.update_global(gp, target, learning_rate=1.0)
        # At ρ=1.0 the update fully replaces λ with η + lambda_stats.
        expected = float(gp["eta"]) + target["lambda_stats"]
        np.testing.assert_allclose(gp_new["lambda"], expected)

    def test_lambda_partial_step(self):
        m, gp, target = self._make_state_with_stats()
        lam_before = gp["lambda"].copy()
        gp_new = m.update_global(gp, target, learning_rate=0.3)
        # (1-ρ)·old + ρ·target.
        expected = 0.7 * lam_before + 0.3 * (float(gp["eta"]) + target["lambda_stats"])
        np.testing.assert_allclose(gp_new["lambda"], expected)

    def test_gamma_solves_ridge_regression(self):
        m, gp, target = self._make_state_with_stats()
        m.gamma_prior = "ridge"
        gp_new = m.update_global(gp, target, learning_rate=1.0)
        # Γ̂ = (XᵀX + ridge·I)⁻¹ Xᵀμ.
        ridge = m.sigma_ridge
        expected_Gamma = np.linalg.solve(
            target["XtX"] + ridge * np.eye(2), target["XtMu"]
        )
        np.testing.assert_allclose(gp_new["Gamma"], expected_Gamma)

    def test_gamma_default_is_r_pooled_regression(self):
        from spark_vi.models.topic.stm import _pooled_gamma
        m, gp, target = self._make_state_with_stats()
        assert m.gamma_prior == "pooled"
        gp_new = m.update_global(gp, target, learning_rate=1.0)
        free = [k for k in range(3) if k != m._reference_index()]
        expected = _pooled_gamma(target["XtX"], target["XtMu"][:, free],
                                 target["MuSq"][free],
                                 target["n_docs_per_topic"][free])
        np.testing.assert_allclose(gp_new["Gamma"][:, free], expected)

    def test_sigma_sample_covariance(self):
        # The default Σ model, a free covariance as R's opt.sigma: the per-pair
        # MLE scatter / support itself (every pair supported here).
        m, gp, target = self._make_state_with_stats()
        gp_new = m.update_global(gp, target, learning_rate=1.0)
        mle = target["residual_outer_stat"] / target["n_pairs_stat"]
        np.testing.assert_allclose(gp_new["Sigma"], mle)

    def test_sigma_unit_diagonal_correlation(self):
        m, gp, target = self._make_state_with_stats()
        m.estimate_sigma_diagonal = False
        gp_new = m.update_global(gp, target, learning_rate=1.0)
        # Block-wise unit-diagonal M-step (no completion): per-pair MLE =
        # scatter / support, standardized to a correlation (every pair supported
        # here, N=50 >= min_pair_support=1, so nothing is lazy-kept), diagonal
        # pinned to 1 exactly.
        mle = target["residual_outer_stat"] / target["n_pairs_stat"]
        std = np.sqrt(np.diag(mle))
        expected_Sigma = mle / np.outer(std, std)
        np.fill_diagonal(expected_Sigma, 1.0)
        np.testing.assert_allclose(gp_new["Sigma"], expected_Sigma)

    def test_sigma_stays_spd(self):
        """Σ must stay SPD to keep Laplace well-defined. Under the block-wise
        unit-diagonal M-step (Task 1, no completion), zero observed scatter
        standardizes to a zero correlation (guarded divide-by-zero) and the
        diagonal is pinned to 1 exactly, so this degenerate case reduces to the
        identity matrix -- trivially SPD without any completion/floor machinery.
        Under the default free covariance a topic whose scatter carries no variance
        is lazy-kept at its current Σ, so the degenerate case keeps Σ = I."""
        for free in (True, False):
            m, gp, target = self._make_state_with_stats()
            m.estimate_sigma_diagonal = free
            target["residual_outer_stat"] = np.zeros((3, 3))
            gp_new = m.update_global(gp, target, learning_rate=1.0)
            assert np.all(np.linalg.eigvalsh(gp_new["Sigma"]) > 0)


class TestComputeELBO:
    def test_returns_finite_float(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        aggregated = {
            "doc_loglik_sum": np.array(-50.0),
            "doc_eta_kl_sum": np.array(3.0),
            "n_docs": np.array(10.0),
        }
        elbo = m.compute_elbo(gp, aggregated)
        assert np.isfinite(elbo)

    def test_includes_negative_global_beta_kl(self):
        """ELBO = doc_loglik - doc_eta_kl - global_beta_kl. Increasing the
        beta KL should decrease the ELBO."""
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp_low_kl = m.initialize_global(None)
        # Concentrate λ on one column → high KL vs uniform prior.
        gp_high_kl = {**gp_low_kl, "lambda": gp_low_kl["lambda"].copy()}
        gp_high_kl["lambda"][:, 0] *= 100.0
        agg = {
            "doc_loglik_sum": np.array(-50.0),
            "doc_eta_kl_sum": np.array(3.0),
            "n_docs": np.array(10.0),
        }
        elbo_low_kl = m.compute_elbo(gp_low_kl, agg)
        elbo_high_kl = m.compute_elbo(gp_high_kl, agg)
        assert elbo_high_kl < elbo_low_kl


class TestInferLocal:
    def test_returns_eta_theta_for_single_doc(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        from spark_vi.models.topic.types import STMDocument
        doc = STMDocument(
            indices=np.array([0, 3], dtype=np.int32),
            counts=np.array([2.0, 1.0]),
            length=3,
            x=np.array([0.5, -0.3]),
        )
        out = m.infer_local(doc, gp)
        assert out["eta"].shape == (3,)
        assert out["theta"].shape == (3,)
        np.testing.assert_allclose(out["theta"].sum(), 1.0, atol=1e-10)
        assert np.all(out["theta"] > 0)


class TestIterationSummary:
    def test_returns_compact_string(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        s = m.iteration_summary(gp)
        assert isinstance(s, str)
        assert "Γ" in s or "Gamma" in s
        assert "Σ" in s or "Sigma" in s

    def test_reports_max_variance_topic_identity_and_coherence(self):
        """The per-iter line names the highest-variance topic (the runaway suspect)
        plus its beta peak / effective support, so a variance blowup is attributable
        to a specific topic and its identification quality."""
        m = OnlineSTM(K=4, vocab_size=12, P=1, random_seed=0)
        gp = m.initialize_global(None)
        Sig = np.eye(4)
        Sig[2, 2] = 50.0                              # topic 2 is the runaway
        gp["Sigma"] = Sig
        lam = gp["lambda"].copy()
        lam[2, :] = 1.0                               # topic 2 beta diffuse (uniform)
        lam[0, :] = 1e-3; lam[0, 0] = 100.0           # topic 0 sharply peaked
        gp["lambda"] = lam
        s = m.iteration_summary(gp)
        assert "maxvar[topic=2" in s                  # identifies the runaway topic
        assert "peak=" in s and "ess=" in s           # reports beta coherence
        # topic 2 is diffuse: peak ~1/12, effective support ~12 (all V terms)
        assert "peak=0.08" in s                       # 1/12 ≈ 0.0833
        assert "ess=12" in s


class TestIterationDiagnostics:
    def test_returns_traceable_arrays(self):
        m = OnlineSTM(K=3, vocab_size=10, P=2, random_seed=0)
        gp = m.initialize_global(None)
        d = m.iteration_diagnostics(gp)
        assert "Gamma" in d
        assert "Sigma" in d
        assert d["Gamma"].shape == (2, 3)
        assert d["Sigma"].shape == (3, 3)

    def test_full_sigma_diagnostic_keys_present_and_finite(self):
        """The genuine within-fit eigenvalue keys must be present and finite."""
        m = OnlineSTM(K=4, vocab_size=20, P=2, random_seed=1)
        gp = m.initialize_global(None)
        d = m.iteration_diagnostics(gp)
        for key in ("sigma_eig_min", "sigma_eig_max"):
            assert key in d, f"missing diagnostic key: {key!r}"
            assert np.isfinite(d[key]), f"diagnostic key {key!r} is not finite: {d[key]}"

    def test_iteration_diagnostics_drops_full_matrix_conditioning(self):
        """sigma_cond and max_abs_offdiag_corr measure the FULL assembled Σ,
        whose cross-block entries never enter the fit (only within-allowed-set
        marginal sub-blocks do) -- a reporting artifact, not fit health."""
        m = OnlineSTM(K=3, vocab_size=6, P=1, reference_topic=False)
        gp = m.initialize_global(None)
        d = m.iteration_diagnostics(gp)
        assert "sigma_cond" not in d and "max_abs_offdiag_corr" not in d
        assert "sigma_eig_min" in d and "sigma_eig_max" in d  # kept


def test_pooled_gamma_matches_r_vb_variational_reg():
    """_pooled_gamma reproduces R stm 1.3.10's vb.variational.reg (STMmu.R) from
    the sufficient statistics alone. Reference values: stm:::vb.variational.reg(Y,
    X) on this design, run in R 4.3.3."""
    from spark_vi.models.topic.stm import _pooled_gamma
    rng = np.random.default_rng(7)
    N = 60
    X = np.column_stack([np.ones(N), rng.normal(size=(N, 3))])
    Y = X @ np.array([0.5, 1.0, 0.0, -0.3]) + rng.normal(size=N)
    w = _pooled_gamma(X.T @ X, (X.T @ Y)[:, None], np.array([Y @ Y]), np.array([N]))
    np.testing.assert_allclose(
        w[:, 0], [0.5734522568, 1.3782219746, 0.0233340165, -0.2827025517], atol=1e-9)
