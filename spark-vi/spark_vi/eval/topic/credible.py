"""Which words of a fitted topic-word row the data actually backs.

A variational topic-word row is a Dirichlet(λ_km) over the vocabulary of domain m
(Hoffman et al. 2013, "Stochastic variational inference"; Blei & Lafferty 2009,
"Topic models"). Marginally, word w's weight in that row is
Beta(λ_kmw, Λ_km − λ_kmw), with Λ_km the row's λ sum. A word is *shown* when

  1. it carries at least `min_data` expected tokens (λ − η, the data part of λ), and
  2. the topic over-represents it against its corpus rate: the lower `q` quantile of
     its Beta weight exceeds the word's rate over all topics (its share of the
     domain's total data). I.e. the posterior probability that the topic gives it more
     weight than the corpus does is at least 1 − q.

Rule 2 alone is not enough: a mean-field posterior is narrower than the true
posterior (overconfident), so the credible bound is lenient. `min_data` is the
absolute backstop: a word or row with only a handful of tokens behind it is never
shown, however sharp its λ looks. A row with no word shown is *thin*.

Domain-neutral: it needs only λ (one (K, V) array, or a dict of per-domain arrays) and
the Dirichlet prior η (a scalar, or one value per domain).
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta as _beta

from spark_vi.eval.topic.sharpness import lambda_domains


@dataclass(frozen=True)
class RowBacking:
    """Per-domain result of `credible_words`.

    shown: (K, V_m) bool, the words the data backs in each topic row.
    word_data: (K, V_m) λ − η floored at 0 (expected tokens behind each word).
    row_data: (K,) sum of word_data over the row.
    thin: (K,) bool, True when no word of the row is shown.
    corpus_rate: (V_m,) each word's share of the domain's total data over all topics.
    """
    shown: np.ndarray
    word_data: np.ndarray
    row_data: np.ndarray
    thin: np.ndarray
    corpus_rate: np.ndarray


def credible_words(lam, eta, *, q=0.05, min_data=20.0):
    """One `RowBacking` per vocabulary domain of `lam` (see the module docstring).

    `lam`: a (K, V) array or a per-domain dict of (K, V_m) arrays. `eta`: the prior
    as a scalar or one value per domain (required: λ − η is the data). `q` is the
    credible tail (default 0.05); `min_data` the expected-token floor per word."""
    if eta is None:
        raise ValueError("credible_words needs eta (the topic-word prior): "
                         "lambda minus eta is the data")
    doms = lambda_domains(lam)
    etas = np.atleast_1d(np.asarray(eta, dtype=np.float64))
    if etas.size == 1:
        etas = np.repeat(etas, len(doms))
    if etas.size != len(doms):
        raise ValueError(f"eta has {etas.size} values for {len(doms)} domain(s)")
    out = []
    for d, e in zip(doms, etas):
        data = np.maximum(d - e, 0.0)
        total = data.sum()
        rate = data.sum(axis=0) / total if total > 0 else np.zeros(d.shape[1])
        row_mass = d.sum(axis=1, keepdims=True)
        shown = np.zeros(d.shape, dtype=bool)
        cand = data >= min_data
        if cand.any():
            rows, cols = np.nonzero(cand)
            a = d[rows, cols]
            b = np.broadcast_to(row_mass, d.shape)[rows, cols] - a
            lower = _beta.ppf(q, a, np.maximum(b, 1e-12))
            shown[rows, cols] = lower > rate[cols]
        out.append(RowBacking(shown=shown, word_data=data, row_data=data.sum(axis=1),
                              thin=~shown.any(axis=1), corpus_rate=rate))
    return out
