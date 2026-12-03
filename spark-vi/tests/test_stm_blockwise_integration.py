import numpy as np
import pytest
from spark_vi.models.topic.stm import OnlineSTM
from _stm_synth import (gated_ln_corpus, planted_recovery,
                        foreground_recovers_group)


def _fit(cls, docs, part, V, beta, n_iter=150, batch=120, seed=42,
         estimate_sigma_diagonal=False):
    # The unit-diagonal correlation unless asked otherwise: these tests are about it.
    m = cls(K=part.K, vocab_size=V, P=1, random_seed=seed,
            topic_blocks=part, min_pair_support=5, reference_topic=True,
            estimate_sigma_diagonal=estimate_sigma_diagonal)
    gp = m.initialize_global({"spectral_beta": beta})     # aligned init
    D = len(docs); rng = np.random.default_rng(seed); scale = D / batch
    max_var = 0.0
    for t in range(n_iter):
        idx = rng.choice(D, size=batch, replace=False)
        stats = m.local_update([docs[i] for i in idx], gp)
        scaled = {k: (v * scale if isinstance(v, np.ndarray) and k.endswith("stat")
                      else v) for k, v in stats.items()}
        gp = m.update_global(gp, scaled, learning_rate=(t + 64) ** -0.7)
        max_var = max(max_var, float(np.diag(gp["Sigma"]).max()))
    return gp, max_var


@pytest.mark.slow
def test_blockwise_no_runaway_and_recovers_subphenotypes():
    docs, part, Sigma_true, beta = gated_ln_corpus(
        group_weights={"A": 0.92, "B": 0.08}, fg_per_group=4, bg_k=6,
        V=200, D=2000, doc_len=80, seed=0)
    gp, max_var = _fit(OnlineSTM, docs, part, 200, beta)
    # (1) no variance runaway: diagonal pinned at 1 throughout
    assert max_var <= 1.0 + 1e-9, f"variance ran away to {max_var}"
    # (2) sub-phenotype recovery holds, including the thin minority arm
    bhat = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
    assert planted_recovery(bhat, beta) >= part.K - 1
    assert foreground_recovers_group(bhat, part, "B", beta)
    # (3) within-group correlations are recovered (unit-diagonal => Σ IS R)
    Sig = gp["Sigma"]
    a, b = part.block_indices("A")[0], part.block_indices("A")[1]
    assert Sig[a, b] > 0.05, "within-group A correlation not recovered"


@pytest.mark.slow
def test_blockwise_free_covariance_bounded_and_recovers_subphenotypes():
    # The gated default: a free covariance. On this corpus (true variances 1) it
    # recovers every planted topic, the thin minority arm included, as the unit
    # diagonal does; its largest variance settles near 1.6 (measured 1.52-1.62 over
    # corpus seeds 0-2), well short of a runaway.
    docs, part, Sigma_true, beta = gated_ln_corpus(
        group_weights={"A": 0.92, "B": 0.08}, fg_per_group=4, bg_k=6,
        V=200, D=2000, doc_len=80, seed=0)
    gp, max_var = _fit(OnlineSTM, docs, part, 200, beta, estimate_sigma_diagonal=True)
    assert max_var <= 3.0, f"variance ran away to {max_var}"
    bhat = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
    assert planted_recovery(bhat, beta) >= part.K - 1
    assert foreground_recovers_group(bhat, part, "B", beta)


@pytest.mark.slow
def test_blockwise_marginals_are_pd():
    docs, part, Sigma_true, beta = gated_ln_corpus(
        group_weights={"A": 0.92, "B": 0.08}, fg_per_group=4, bg_k=6,
        V=200, D=2000, doc_len=80, seed=1)
    gp, _ = _fit(OnlineSTM, docs, part, 200, beta)
    Sig = gp["Sigma"]; bg = list(part.background_indices())
    for g in part.groups:
        allowed = sorted(set(bg) | set(part.block_indices(g)))
        assert np.linalg.eigvalsh(Sig[np.ix_(allowed, allowed)]).min() > 0


@pytest.mark.slow
def test_nongated_sigma_is_unit_diagonal_correlation():
    """Non-gated (no groups), under the unit-diagonal option (a non-gated fit's
    default is the free covariance): every pair is observed, so Sigma is the directly
    standardized full correlation matrix — unit diagonal, all |offdiag|<=1, PD."""
    from _stm_synth import synthetic_ehr_corpus
    docs, planted = synthetic_ehr_corpus(K_rare=4, V=80, D=400, doc_len=60,
                                         bg_frac=0.4, seed=0)
    m = OnlineSTM(K=4, vocab_size=80, P=1, random_seed=42, reference_topic=True,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    for _ in range(30):
        gp = m.update_global(gp, m.local_update(docs, gp), learning_rate=1.0)
    Sig = gp["Sigma"]
    np.testing.assert_allclose(np.diag(Sig), 1.0, atol=1e-12)
    assert np.all(np.abs(Sig) <= 1.0 + 1e-9)
    assert np.linalg.eigvalsh(Sig).min() > -1e-9    # PD (no free pairs to break it)


@pytest.mark.slow
@pytest.mark.parametrize("free", [True, False])
def test_factored_sigma_stays_pd_where_the_pairwise_one_does_not(free):
    # Six groups of 4-40% of the documents. On this corpus (seed 1) the per-pair
    # gated M-step left an allowed set's Σ indefinite during the fit under either
    # Σ model (smallest eigenvalue -0.08 free, -0.06 unit diagonal); the factored one
    # (the default) keeps every allowed set positive definite at every iteration and
    # recovers every planted topic.
    docs, part, _, beta = gated_ln_corpus(
        group_weights={"A": .40, "B": .25, "C": .15, "D": .10, "E": .06, "F": .04},
        fg_per_group=4, bg_k=10, V=400, D=3000, doc_len=80, seed=1)
    m = OnlineSTM(K=part.K, vocab_size=400, P=1, random_seed=42, topic_blocks=part,
                  min_pair_support=5, reference_topic=True, estimate_sigma_diagonal=free)
    ref = m._reference_index()
    bg = [i for i in part.background_indices() if i != ref]
    allowed = [np.array(bg + list(part.block_indices(g))) for g in part.groups]
    gp = m.initialize_global({"spectral_beta": beta})
    rng = np.random.default_rng(42); scale = len(docs) / 120
    worst = np.inf
    for t in range(200):
        idx = rng.choice(len(docs), size=120, replace=False)
        stats = m.local_update([docs[i] for i in idx], gp)
        scaled = {k: (v * scale if isinstance(v, np.ndarray) and k.endswith("stat")
                      else v) for k, v in stats.items()}
        gp = m.update_global(gp, scaled, learning_rate=(t + 64) ** -0.7)
        worst = min(worst, min(np.linalg.eigvalsh(gp["Sigma"][np.ix_(a, a)]).min()
                               for a in allowed))
    assert worst > 0.1, f"an allowed set's Σ reached eigenvalue {worst}"
    bhat = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
    assert planted_recovery(bhat, beta) == part.K
    assert foreground_recovers_group(bhat, part, "F", beta)
