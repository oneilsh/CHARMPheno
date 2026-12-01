"""Shared corpus loading and fit measurement for the HDP reference comparison.

Every fit, spark-vi's or gensim's, is measured the same way: its globals (λ in the
reference convention, the corpus sticks u, v) go through spark-vi's own full-HDP
document CAVI (`OnlineHDP.infer_local`) on the first `n_eval` training documents,
and the documents' mean topic proportions are summarised. gensim's λ excludes η and
its E[log φ] is ψ(η + λ) − ψ(Vη + Σλ); spark-vi (since the η fix) keeps η inside λ and
uses ψ(λ) − ψ(Σλ), so gensim's λ goes in as λ + η. (Logs taken before the η fix
passed gensim's λ unchanged, which matched the E-step of that time.)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPARK_VI = HERE.parent.parent
sys.path.insert(0, str(SPARK_VI))
sys.path.insert(0, str(SPARK_VI / "examples"))

from spark_vi.models.topic import BOWDocument, OnlineHDP  # noqa: E402
from spark_vi.models.topic.online_hdp import (  # noqa: E402
    expected_corpus_betas, topic_count_at_mass,
)


def load_corpus(max_docs=2000):
    """20 Newsgroups training posts (vocabulary 5,000) as BOWDocuments."""
    from data_newsgroups import load_newsgroups
    X, vocab, labels, _ = load_newsgroups("train", max_docs=max_docs)
    docs = [BOWDocument(X[d].indices.astype(np.int32), X[d].data.astype(np.float64),
                        int(X[d].data.sum())) for d in range(X.shape[0])]
    return X, vocab, labels, docs


def measure(gp, vocab, docs, *, T, K, n_eval=600, n_show=8, label="", words=8):
    """Summarise a fit. `gp` holds lambda (T, V), u, v, alpha, eta, in the
    shipped E-step's convention (λ is the topic Dirichlet: E[log φ] = ψ(λ) − ψ(Σλ))."""
    m = OnlineHDP(T=T, K=K, vocab_size=gp["lambda"].shape[1],
                  optimize_gamma=False, optimize_alpha=False)
    gp = {k: np.asarray(v) for k, v in gp.items()}
    theta = np.array([m.infer_local(d, gp)["theta"] for d in docs[:n_eval]])
    usage = theta.mean(axis=0)
    order = np.argsort(usage)[::-1]
    w = expected_corpus_betas(gp["u"], gp["v"], T=T)
    lam = gp["lambda"]
    beta = lam / lam.sum(1, keepdims=True)
    tops = {t: [vocab[i] for i in np.argsort(beta[t])[::-1][:10]] for t in order[:10]}
    # distinctness: mean pairwise Jaccard overlap of the top-10 words of the topics
    # that carry 95% of usage (lower = more distinct). 0 when only one topic.
    n95 = topic_count_at_mass(usage, 0.95)
    used = [t for t in order[:max(n95, 2)]]
    tw = {t: set(np.argsort(beta[t])[::-1][:10]) for t in used}
    jac = [len(tw[a] & tw[b]) / len(tw[a] | tw[b]) for i, a in enumerate(used)
           for b in used[i + 1:]]
    # mean doc-level effective topic count exp(H(θ_d))
    th = np.clip(theta, 1e-300, None)
    eff_doc = float(np.mean(np.exp(-(theta * np.log(th)).sum(1))))
    res = {
        "label": label,
        "n95_usage": n95,
        "n95_stick": topic_count_at_mass(w, 0.95),
        "top_usage": np.round(usage[order][:5], 3).tolist(),
        "top_stick": np.round(np.sort(w)[::-1][:5], 3).tolist(),
        "doc_eff_topics": round(eff_doc, 2),
        "jaccard_top": round(float(np.mean(jac)) if jac else 0.0, 3),
    }
    lines = [f"== {label}",
             f"topics for 95% of usage: {res['n95_usage']}   (stick: {res['n95_stick']})",
             f"top usage: {res['top_usage']}   top stick: {res['top_stick']}",
             f"mean per-doc effective topics exp(H(theta_d)): {res['doc_eff_topics']}",
             f"mean pairwise top-10 Jaccard among used topics: {res['jaccard_top']}"]
    for t in order[:n_show]:
        lines.append(f"  t{t:2d} use {usage[t]:.3f} stick {w[t]:.3f}: {' '.join(tops[t][:words])}")
    print("\n".join(lines), flush=True)
    return res, "\n".join(lines)


def full_cavi_elbo(Lam, u, v, docs, *, K, eta, gamma=1.0, alpha=1.0):
    """The paper's ELBO per token on `docs`, with every document's local factors from
    the full document CAVI (no early exit). One convention for every fit: Λ is the
    topic Dirichlet the E-step uses, E[log φ] = ψ(Λ) − ψ(ΣΛ), KL[Dir(Λ) ‖ Dir(η)]."""
    from scipy.special import digamma, gammaln
    from spark_vi.models.topic.online_hdp import _beta_kl, _doc_e_step, _expect_log_sticks
    Lam = np.asarray(Lam, dtype=float)
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    V = Lam.shape[1]
    Elogbeta = digamma(Lam) - digamma(Lam.sum(1, keepdims=True))
    Elsc = _expect_log_sticks(u, v)
    per_doc = 0.0
    for d in docs:
        r = _doc_e_step(indices=d.indices, counts=np.asarray(d.counts, dtype=float),
                        Elogbeta_doc=Elogbeta[:, d.indices], Elog_sticks_corpus=Elsc,
                        alpha=alpha, K=K)
        per_doc += r["doc_loglik"] + r["doc_z_term"] + r["doc_c_term"] - r["doc_stick_kl"]
    stick_kl = float(_beta_kl(u, v, prior_a=1.0, prior_b=gamma).sum())
    Ls = Lam.sum(1)
    topic_kl = float(np.sum(gammaln(Ls) - gammaln(Lam).sum(1) - gammaln(V * eta)
                            + V * gammaln(eta)
                            + ((Lam - eta) * (digamma(Lam) - digamma(Ls)[:, None])).sum(1)))
    return (per_doc - stick_kl - topic_kl) / sum(d.length for d in docs)
