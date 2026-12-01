"""OnlineHDP against the reference code's behaviour: the topic prior η and the
document CAVI's exit during its warm-up.

Background in docs/design/hdp.md and benchmarks/hdp_reference_comparison/.
"""
import numpy as np
import pytest
from scipy.special import digamma


def _doc():
    from spark_vi.models.topic import BOWDocument
    return BOWDocument(indices=np.array([0, 2, 3], dtype=np.int32),
                       counts=np.array([3.0, 1.0, 2.0]), length=6)


def test_e_step_uses_lambda_itself_as_the_topic_dirichlet():
    """λ already holds η (update_global adds it; compute_elbo's topic KL is
    KL[Dir(λ) ‖ Dir(η)]), so the E-step's E[log φ] must be ψ(λ) − ψ(Σλ).

    Regression: the E-step used ψ(η + λ) − ψ(Vη + Σλ), counting η twice. With a
    large η and λ of a few units the two give different responsibilities."""
    from spark_vi.models.topic.online_hdp import OnlineHDP, _doc_e_step, _expect_log_sticks

    T, K, V = 3, 4, 5
    m = OnlineHDP(T=T, K=K, vocab_size=V, eta=2.0)
    rng = np.random.default_rng(0)
    gp = m.initialize_global(None)
    gp["lambda"] = rng.gamma(2.0, 1.0, size=(T, V)) + 2.0       # η + stats
    doc = _doc()

    got = m.infer_local(doc, gp)["var_phi"]
    Elogbeta = digamma(gp["lambda"]) - digamma(gp["lambda"].sum(1, keepdims=True))
    want = _doc_e_step(indices=doc.indices, counts=doc.counts,
                       Elogbeta_doc=Elogbeta[:, doc.indices],
                       Elog_sticks_corpus=_expect_log_sticks(gp["u"], gp["v"]),
                       alpha=1.0, K=K)["var_phi"]
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)

    # Same convention in the training E-step: its λ statistic must match.
    stats = m.local_update([doc], gp)
    phi_w = _doc_e_step(indices=doc.indices, counts=doc.counts,
                        Elogbeta_doc=Elogbeta[:, doc.indices],
                        Elog_sticks_corpus=_expect_log_sticks(gp["u"], gp["v"]),
                        alpha=1.0, K=K)
    want_stats = phi_w["var_phi"].T @ (phi_w["phi"] * doc.counts[:, None]).T
    np.testing.assert_allclose(stats["lambda_stats"][:, doc.indices], want_stats,
                               rtol=1e-10, atol=1e-12)


def test_full_batch_lambda_fixed_point_is_eta_plus_stats():
    """At ρ = 1 the λ update returns η + statistics: the maximizer of the ELBO's
    λ terms, Σ stats · E[log φ] − KL[Dir(λ) ‖ Dir(η)], when E[log φ] is read from
    λ itself. (With the old E-step, the same point was a Dirichlet of η + λ.)"""
    from spark_vi.models.topic.online_hdp import OnlineHDP

    T, K, V = 3, 4, 5
    m = OnlineHDP(T=T, K=K, vocab_size=V, eta=0.5, optimize_gamma=False,
                  optimize_alpha=False)
    np.random.seed(0)
    gp = m.initialize_global(None)
    stats = m.local_update([_doc()], gp)
    new = m.update_global(gp, stats, learning_rate=1.0)
    np.testing.assert_allclose(new["lambda"], 0.5 + stats["lambda_stats"])


def test_doc_e_step_default_does_not_exit_inside_warmup():
    """Default: the stick terms always enter, so atoms are no longer identical."""
    from spark_vi.models.topic.online_hdp import _doc_e_step, _expect_log_sticks

    rng = np.random.default_rng(1)
    T, K = 6, 5
    Elogbeta_doc = np.log(rng.dirichlet(np.ones(4), size=T))
    r = _doc_e_step(indices=np.arange(4), counts=np.array([3.0, 1.0, 2.0, 5.0]),
                    Elogbeta_doc=Elogbeta_doc,
                    Elog_sticks_corpus=_expect_log_sticks(np.ones(T - 1), np.ones(T - 1)),
                    alpha=1.0, K=K)
    assert not np.allclose(r["var_phi"], r["var_phi"][0])


def test_doc_e_step_exit_in_warmup_stops_at_the_symmetric_fixed_point():
    """exit_in_warmup: from φ = 1/K the prior-free sweeps keep every atom the
    same, the ELBO stops moving, and the test exits there, as the reference
    code does. Every atom then holds softmax_t((1/K) Σ_w n_w E[log φ_tw]), with
    no stick term, and φ stays uniform."""
    from spark_vi.models.topic.online_hdp import _doc_e_step, _expect_log_sticks

    rng = np.random.default_rng(1)
    T, K = 6, 5
    counts = np.array([3.0, 1.0, 2.0, 5.0])
    Elogbeta_doc = np.log(rng.dirichlet(np.ones(4), size=T))
    # steep corpus sticks, so a stick term would visibly move var_phi
    r = _doc_e_step(indices=np.arange(4), counts=counts, Elogbeta_doc=Elogbeta_doc,
                    Elog_sticks_corpus=_expect_log_sticks(np.ones(T - 1), np.ones(T - 1)),
                    alpha=1.0, K=K, exit_in_warmup=True)
    s = (Elogbeta_doc * counts).sum(1) / K
    want = np.exp(s - s.max())
    want /= want.sum()
    np.testing.assert_allclose(r["var_phi"], np.tile(want, (K, 1)), rtol=1e-10)
    np.testing.assert_allclose(r["phi"], 1.0 / K)


@pytest.mark.slow
def test_cavi_warmup_exit_recovers_planted_topics():
    """With the reference's exit rule, a short fit finds the planted topics.

    Six planted topics over 100 words, 500 documents of ~40 tokens mixing them.
    Asserts that at least five of the six planted topics have a fitted topic
    with cosine > 0.8 among the eight most used. The default CAVI, on this
    corpus, settles on two or three blended topics (see
    benchmarks/hdp_reference_comparison/results.md); that is the paper's
    objective at work, not asserted here."""
    from spark_vi.core import LocalRunner, VIConfig
    from spark_vi.models.topic import BOWDocument, OnlineHDP

    rng = np.random.default_rng(1)
    KT, V = 6, 100
    beta = rng.dirichlet(np.full(V, 0.05), size=KT)
    docs = []
    for _ in range(500):
        n = max(2, rng.poisson(40))
        z = rng.choice(KT, size=n, p=rng.dirichlet(np.full(KT, 0.3)))
        w = np.array([rng.choice(V, p=beta[t]) for t in z])
        u, c = np.unique(w, return_counts=True)
        docs.append(BOWDocument(u.astype(np.int32), c.astype(float), int(c.sum())))

    m = OnlineHDP(T=20, K=8, vocab_size=V, optimize_gamma=False, optimize_alpha=False,
                  cavi_warmup_exit=True)
    np.random.seed(0)
    gp = LocalRunner(m, VIConfig(max_iterations=60, mini_batch_fraction=0.2,
                                 learning_rate_tau0=64.0, learning_rate_kappa=0.6,
                                 random_seed=0)).fit(docs).global_params
    use = np.mean([m.infer_local(d, gp)["theta"] for d in docs[:150]], axis=0)
    b = gp["lambda"] / gp["lambda"].sum(1, keepdims=True)
    top = np.argsort(use)[::-1][:8]
    cos = (b[top] @ beta.T) / np.outer(np.linalg.norm(b[top], axis=1),
                                       np.linalg.norm(beta, axis=1))
    assert int((cos.max(0) > 0.8).sum()) >= 5, np.round(cos.max(0), 2)
