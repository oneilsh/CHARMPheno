"""The factored-likelihood gated Σ M-step (_factored_gated_sigma; docs/design/stm.md)."""
import numpy as np
import pytest

from spark_vi.models.topic.partition import TopicBlockPartition
from spark_vi.models.topic.stm import _factored_gated_sigma

PART = TopicBlockPartition("g", background_k=6, foreground=(("A", 4), ("B", 3), ("C", 5)))
K = PART.K
REF = 5
BFREE = np.arange(5)


def _allowed(g):
    return np.concatenate([BFREE, PART.block_indices(g)])


def _stats(per_group, rng):
    """Per-group draws -> the statistics local_update would aggregate (single label)."""
    S = np.zeros((K, K)); N = np.zeros((K, K))
    bbg = np.zeros((len(PART.groups), len(BFREE), len(BFREE)))
    for gi, g in enumerate(PART.groups):
        n, cov = per_group[g]
        a = _allowed(g)
        X = rng.multivariate_normal(np.zeros(len(a)), cov, size=n)
        sc = X.T @ X
        S[np.ix_(a, a)] += sc; N[np.ix_(a, a)] += n
        bbg[gi] = sc[:len(BFREE), :len(BFREE)]
    return S, N, bbg


def test_one_group_reduces_to_the_sample_covariance():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(K, K)); C = M @ M.T + K * np.eye(K)
    a = _allowed("A")
    part = TopicBlockPartition("g", background_k=6, foreground=(("A", 4),))
    S = np.zeros((10, 10)); N = np.zeros((10, 10))
    X = rng.multivariate_normal(np.zeros(9), C[np.ix_(a, a)], size=50)
    S[np.ix_(a, a)] = X.T @ X; N[np.ix_(a, a)] = 50
    T, sup = _factored_gated_sigma(S, N, (X.T @ X)[None, :5, :5], np.eye(10), part,
                                   BFREE, 1, ridge=0.0)
    np.testing.assert_allclose(T[np.ix_(a, a)], S[np.ix_(a, a)] / 50, rtol=1e-10)
    assert sup[np.ix_(a, a)].all() and not sup[REF].any()


def test_pd_on_every_allowed_set_from_inconsistent_groups():
    # Each group's documents drawn from an unrelated covariance, some groups with
    # fewer documents than background topics: the per-pair moments of such data are
    # routinely indefinite; the factored target never is (beyond rounding on a
    # rank-deficient scatter, which documents' Laplace covariances rule out).
    rng = np.random.default_rng(1)
    worst = np.inf
    for _ in range(100):
        per = {}
        for g in PART.groups:
            d = len(_allowed(g)); Mg = rng.normal(size=(d, d))
            per[g] = (int(rng.integers(3, 40)), Mg @ Mg.T + 0.01 * np.eye(d))
        S, N, bbg = _stats(per, rng)
        T, _ = _factored_gated_sigma(S, N, bbg, np.eye(K), PART, BFREE, 1)
        for g in PART.groups:
            a = _allowed(g)
            worst = min(worst, np.linalg.eigvalsh(T[np.ix_(a, a)]).min()
                        / np.linalg.eigvalsh(T[np.ix_(a, a)]).max())
        free = np.setdiff1d(np.arange(K), [REF])
        assert np.linalg.eigvalsh(T[np.ix_(free, free)]).min() > -1e-9   # whole Σ too
    assert worst > -1e-12


def test_a_group_below_support_keeps_its_regression_on_the_background():
    rng = np.random.default_rng(2)
    M = rng.normal(size=(K, K)); C = M @ M.T + K * np.eye(K)
    per = {g: (30, C[np.ix_(_allowed(g), _allowed(g))]) for g in PART.groups}
    S, N, bbg = _stats(per, rng)
    F = PART.block_indices("C")
    S[F, :] = 0; S[:, F] = 0; N[F, :] = 0; N[:, F] = 0; bbg[2] = 0     # C absent
    T, sup = _factored_gated_sigma(S, N, bbg, C, PART, BFREE, 5)

    def cond(X):
        W = np.linalg.solve(X[np.ix_(BFREE, BFREE)], X[np.ix_(BFREE, F)]).T
        return W, X[np.ix_(F, F)] - W @ X[np.ix_(BFREE, F)]
    for x, y in zip(cond(C), cond(T)):
        np.testing.assert_allclose(y, x, rtol=1e-8, atol=1e-10)
    assert not np.allclose(T[np.ix_(BFREE, BFREE)], C[np.ix_(BFREE, BFREE)])


def test_no_background_documents_keeps_sigma():
    S = np.zeros((K, K)); N = np.zeros((K, K))
    bbg = np.zeros((3, 5, 5))
    Sigma = np.eye(K) * 2.0
    T, sup = _factored_gated_sigma(S, N, bbg, Sigma, PART, BFREE, 1)
    np.testing.assert_array_equal(T, Sigma)
    assert not sup.any()


def test_update_global_without_the_statistic_says_what_is_missing():
    from spark_vi.models.topic.stm import OnlineSTM
    part = TopicBlockPartition("g", background_k=2, foreground=(("A", 1),))
    m = OnlineSTM(K=3, vocab_size=4, P=1, topic_blocks=part, gamma_prior="ridge")
    gp = m.initialize_global(None)
    stats = {"lambda_stats": np.zeros((3, 4)), "XtX": np.eye(1),
             "XtX_groups": np.ones((1, 1, 1)), "XtMu": np.zeros((1, 3)),
             "residual_outer_stat": np.eye(3), "n_pairs_stat": np.full((3, 3), 5.0),
             "n_docs_per_topic": np.full(3, 5.0)}
    with pytest.raises(ValueError, match="bg_scatter_groups_stat"):
        m.update_global(gp, stats, 0.5)
