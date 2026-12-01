"""gensim's HdpModel (the reference algorithm) with spark-vi's departures switched in.

    python gensim_toggles.py <variant>[,<variant>...] [max_docs] [chunks] [seeds] [batch_frac]

The mirror image of variants.py: start from the reference and add spark-vi's choices
one at a time. A variant is a '+'-joined set of toggles:

  ref          gensim as shipped
  sv_sticks    first E-step's corpus sticks at the prior u = 1, v = γ (spark-vi)
               instead of v = (T-1, ..., 1)
  sv_lam       λ ~ Gamma(100, 1/100) (spark-vi) instead of Gamma(1,1)·D·100/(T·V) − η
  sv_eta2      η counted twice in E[log φ] (spark-vi's steady state: its λ update
               adds η and its E-step adds η again). Applied as η' = 2η in E[log φ].
  sv_noorder   no topic reordering after each M-step
  sv_estep     spark-vi's document CAVI (which never stops inside the warm-up)
  sv_random    minibatches drawn at random each step (spark-vi's sampler) instead of
               a fixed sweep through the corpus

Settings as run_gensim.py. `seeds` is a comma list, e.g. 0,1,2.
"""
import sys

import numpy as np
from scipy.special import psi

from common import load_corpus, measure
from gensim.models import HdpModel
from spark_vi.models.topic.online_hdp import _doc_e_step


def _sv_doc_e_step(self, ss, Elogsticks_1st, unique_words, doc_word_ids,
                   doc_word_counts, var_converge):
    """gensim's doc_e_step replaced by spark-vi's _doc_e_step (same arithmetic; it
    differs only in when it stops: never inside the warm-up)."""
    ids = np.asarray(doc_word_ids)
    cts = np.asarray(doc_word_counts, dtype=float)
    r = _doc_e_step(indices=ids, counts=cts, Elogbeta_doc=self.m_Elogbeta[:, ids],
                    Elog_sticks_corpus=Elogsticks_1st, alpha=self.m_alpha, K=self.m_K,
                    max_iter=100, tol=1e-4, warmup=3)
    chunkids = [unique_words[i] for i in doc_word_ids]
    ss.m_var_sticks_ss += r["var_phi"].sum(0)
    ss.m_var_beta_ss[:, chunkids] += r["var_phi"].T @ (r["phi"] * cts[:, None]).T
    return 0.0


def fit(variant, corpus, id2word, chunks, chunksize, seed, T=50, K=15, eta=0.01):
    tg = set(variant.split("+")) - {"ref"}
    h = HdpModel(None, id2word, chunksize=chunksize, kappa=0.6, tau=64.0, K=K, T=T,
                 alpha=1.0, gamma=1.0, eta=eta, random_state=seed)
    D, W = len(corpus), len(id2word)
    rs = np.random.RandomState(seed)
    h.m_D = D
    if "sv_lam" in tg:
        h.m_lambda = rs.gamma(100.0, 1.0 / 100.0, (T, W))
    else:
        h.m_lambda = rs.gamma(1.0, 1.0, (T, W)) * D * 100 / (T * W) - eta
    if "sv_eta2" in tg:
        h.m_eta = 2 * eta
    h.m_lambda_sum = h.m_lambda.sum(1)
    h.m_Elogbeta = psi(h.m_eta + h.m_lambda) - psi(W * h.m_eta + h.m_lambda_sum[:, None])
    if "sv_sticks" in tg:
        h.m_var_sticks[1] = 1.0                       # γ
    if "sv_estep" in tg:
        h.doc_e_step = _sv_doc_e_step.__get__(h)
    order = not ("sv_noorder" in tg)
    pos = 0
    for c in range(chunks):
        if "sv_random" in tg:
            idx = rs.choice(D, size=chunksize, replace=False)
        else:
            idx = [(pos + i) % D for i in range(chunksize)]
            pos = (pos + chunksize) % D
        h.update_chunk([corpus[i] for i in idx], opt_o=order)
    h.update_expectations()
    return h


if __name__ == "__main__":
    variants = sys.argv[1].split(",")
    max_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0]
    T, K = 50, 15
    X, vocab, labels, docs = load_corpus(max_docs)
    corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
              for d in range(X.shape[0])]
    id2word = {i: w for i, w in enumerate(vocab)}
    frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
    chunksize = max(1, round(len(corpus) * frac))
    for v in variants:
        for s in seeds:
            h = fit(v, corpus, id2word, chunks, chunksize, s, T=T, K=K)
            gp = {"lambda": h.m_lambda + h.m_eta, "u": h.m_var_sticks[0], "v": h.m_var_sticks[1],
                  "alpha": np.array(1.0), "eta": np.array(h.m_eta)}
            measure(gp, vocab, docs, T=T, K=K, n_show=4, label=f"gensim {v} seed={s}")
