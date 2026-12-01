"""Single-document CAVI, reference vs spark-vi, from identical globals.

    python doc_check.py

Runs gensim's doc_e_step and spark-vi's _doc_e_step on the same documents with the
same E[log φ] and corpus sticks, once with each side's default convergence
tolerance and once run to a tight tolerance, and prints how far apart the
per-topic responsibilities sum(var_phi, axis=0) land.
"""
import numpy as np
from scipy.special import psi

from common import load_corpus
from gensim.models import HdpModel
from gensim.models.hdpmodel import SuffStats
from spark_vi.models.topic.online_hdp import _doc_e_step

T, K, eta = 50, 15, 0.01
X, vocab, labels, docs = load_corpus(2000)
id2word = {i: w for i, w in enumerate(vocab)}
D, W = len(docs), len(vocab)
h = HdpModel(None, id2word, K=K, T=T, alpha=1.0, gamma=1.0, eta=eta, random_state=0)
rs = np.random.RandomState(0)
lam = rs.gamma(1.0, 1.0, (T, W)) * D * 100 / (T * W) - eta
Elogbeta = psi(eta + lam) - psi(W * eta + lam.sum(1, keepdims=True))
h.m_Elogbeta = Elogbeta
from spark_vi.models.topic.online_hdp import _expect_log_sticks  # noqa: E402
for name, (u, v) in {"uniform sticks": (np.ones(T - 1), np.arange(T - 1, 0, -1.0)),
                     "prior sticks": (np.ones(T - 1), np.ones(T - 1))}.items():
    Elsc = _expect_log_sticks(u, v)
    print(f"-- {name}")
    for d in range(6):
        doc = docs[d]
        row = []
        for tol in (1e-4, 1e-12, -1.0):
            r = _doc_e_step(indices=doc.indices, counts=doc.counts,
                            Elogbeta_doc=Elogbeta[:, doc.indices], Elog_sticks_corpus=Elsc,
                            alpha=1.0, K=K, max_iter=100, tol=max(tol, 1e-300), warmup=3)
            # tol = -1 forces gensim through all 100 sweeps (its loop runs while the
            # relative change is < 0 or > tol); spark-vi needs tol > 0, so 1e-300.
            ss = SuffStats(T, len(doc.indices), 1)
            uw = {w: i for i, w in enumerate(doc.indices.tolist())}
            h.doc_e_step(ss, Elsc, uw, doc.indices.tolist(), doc.counts.tolist(), tol)
            sv = r["var_phi"].sum(0)
            row.append(f"tol={tol:g}: max|Δ|={np.abs(sv - ss.m_var_sticks_ss).max():.3f} "
                       f"#topics>0.5 ref={int((ss.m_var_sticks_ss > .5).sum())} "
                       f"sv={int((sv > .5).sum())}")
        print(f"doc {d} (N={int(doc.counts.sum())}):", " | ".join(row))
