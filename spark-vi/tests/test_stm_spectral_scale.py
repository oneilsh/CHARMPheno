"""The scale of OnlineSTM's spectral initialization (initialize_global).

The first E-step reads the starting topics through E[log β] = ψ(λ) − ψ(Σλ). At
the legacy λ = β₀ · gamma_shape (100 pseudo-counts per topic) the entries under
one pseudo-count are read as all but impossible, so the first E-step sees a much
sparser set of topics than β₀; at the corpus scale (n_tokens / K per topic) it
reads β₀ nearly as it is. See OnlineSTM.initialize_global and
benchmarks/stm_r_comparison/results.md.
"""
import numpy as np
import pytest
from scipy.special import digamma

from spark_vi.models.topic.stm import OnlineSTM


def _beta0(K=4, V=2000, seed=0):
    # long-tailed topics, as real ones are: Dirichlet(0.1) over a large vocabulary,
    # with exact zeros (anchor recovery's NNLS returns some)
    rng = np.random.default_rng(seed)
    b = rng.dirichlet(np.full(V, 0.1), size=K)
    b[b < 1e-7] = 0.0
    return b / b.sum(axis=1, keepdims=True)


def _read_topics(lam):
    """What the E-step sees: exp(E[log β]), renormalized per topic."""
    e = np.exp(digamma(lam) - digamma(lam.sum(axis=1, keepdims=True)))
    return e / e.sum(axis=1, keepdims=True)


def test_corpus_scale_from_n_tokens():
    b0 = _beta0()
    m = OnlineSTM(K=4, vocab_size=2000, P=2)
    gp = m.initialize_global({"spectral_beta": b0, "n_tokens": 4e5})
    np.testing.assert_allclose(gp["lambda"], m.eta + b0 * 1e5)
    assert gp["lambda"].min() > 0                       # η fills the exact zeros


def test_explicit_spectral_scale_wins_over_n_tokens():
    b0 = _beta0()
    m = OnlineSTM(K=4, vocab_size=2000, P=2, spectral_scale=7.0)
    gp = m.initialize_global({"spectral_beta": b0, "n_tokens": 4e5})
    np.testing.assert_allclose(gp["lambda"], m.eta + b0 * 7.0)


def test_legacy_scale_without_corpus_size():
    b0 = _beta0()
    m = OnlineSTM(K=4, vocab_size=2000, P=2, gamma_shape=100.0)
    gp = m.initialize_global({"spectral_beta": b0})
    np.testing.assert_array_equal(gp["lambda"], b0 * 100.0)   # byte-identical


def test_invalid_scales_raise():
    with pytest.raises(ValueError, match="spectral_scale"):
        OnlineSTM(K=4, vocab_size=10, P=1, spectral_scale=0.0)
    m = OnlineSTM(K=4, vocab_size=10, P=1)
    with pytest.raises(ValueError, match="n_tokens"):
        m.initialize_global({"spectral_beta": np.full((4, 10), 0.1), "n_tokens": 0})


def test_first_estep_reads_the_init_faithfully_at_corpus_scale():
    """The regression this fix is for: at 100 pseudo-counts per topic the topics the
    first E-step sees are far from β₀ (most of a long-tailed topic's mass sits on
    entries under one pseudo-count); at n_tokens / K they are close."""
    b0 = _beta0()
    K = b0.shape[0]
    n_tokens = 50_000.0 * K                 # poliblog5k's ~50k tokens per topic
    legacy = OnlineSTM(K=K, vocab_size=b0.shape[1], P=1).initialize_global(
        {"spectral_beta": b0})["lambda"]
    corpus = OnlineSTM(K=K, vocab_size=b0.shape[1], P=1).initialize_global(
        {"spectral_beta": b0, "n_tokens": n_tokens})["lambda"]
    tv_legacy = 0.5 * np.abs(_read_topics(legacy) - b0).sum(axis=1)
    tv_corpus = 0.5 * np.abs(_read_topics(corpus) - b0).sum(axis=1)
    assert tv_legacy.min() > 0.25, tv_legacy
    assert tv_corpus.max() < 0.05, tv_corpus
