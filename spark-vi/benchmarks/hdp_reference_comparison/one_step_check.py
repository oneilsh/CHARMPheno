"""One SVI step, reference vs spark-vi, from identical globals on an identical minibatch.

    python one_step_check.py

Start gensim at its own initial state, copy that state into spark-vi's convention
(λ excludes η; sticks u = 1 + ss, v = γ + tail), run one minibatch through each, and
compare the documents' responsibilities and the updated globals. With the reference's
choices switched on in spark-vi (variants.py: stick_unif + eta_once + reorder), any
residual difference is in the document CAVI or the update arithmetic, not the choices.
"""
import numpy as np
from scipy.special import psi

from common import load_corpus
from gensim.models import HdpModel
from spark_vi.models.topic.online_hdp import _doc_e_step, _expect_log_sticks

T, K, eta = 50, 15, 0.01
X, vocab, labels, docs = load_corpus(2000)
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
id2word = {i: w for i, w in enumerate(vocab)}
D, W = len(corpus), len(vocab)

h = HdpModel(None, id2word, chunksize=200, kappa=0.6, tau=64.0, K=K, T=T,
             alpha=1.0, gamma=1.0, eta=eta, random_state=0)
h.m_D = D
rs = np.random.RandomState(0)
h.m_lambda = rs.gamma(1.0, 1.0, (T, W)) * D * 100 / (T * W) - eta
h.m_lambda_sum = h.m_lambda.sum(1)
h.m_Elogbeta = psi(eta + h.m_lambda) - psi(W * eta + h.m_lambda_sum[:, None])
lam0 = h.m_lambda.copy()
sticks0 = h.m_var_sticks.copy()

batch = list(range(200))
# --- spark-vi document CAVI on the same globals --------------------------------
Elogbeta = psi(eta + lam0) - psi(W * eta + lam0.sum(1, keepdims=True))
Elsc = _expect_log_sticks(sticks0[0], sticks0[1])
sv_ss = np.zeros(T)
sv_beta = np.zeros((T, W))
for d in batch:
    doc = docs[d]
    r = _doc_e_step(indices=doc.indices, counts=doc.counts,
                    Elogbeta_doc=Elogbeta[:, doc.indices], Elog_sticks_corpus=Elsc,
                    alpha=1.0, K=K, max_iter=100, tol=1e-4, warmup=3)
    sv_ss += r["var_phi"].sum(0)
    sv_beta[:, doc.indices] += r["var_phi"].T @ (r["phi"] * doc.counts[:, None]).T

# --- reference: one update_chunk without reordering, then read its suff stats -----
captured = {}
orig = h.update_lambda


def spy(ss, word_list, opt_o):
    captured["ss"] = ss.m_var_sticks_ss.copy()
    full = np.zeros((T, W))
    full[:, word_list] = ss.m_var_beta_ss
    captured["beta"] = full
    return orig(ss, word_list, opt_o)


h.update_lambda = spy
h.update_chunk([corpus[d] for d in batch], opt_o=False)

ref_ss, ref_beta = captured["ss"], captured["beta"]
print("stick stats  max |sv - ref| / max ref:",
      float(np.abs(sv_ss - ref_ss).max() / ref_ss.max()))
print("topic stats  max |sv - ref| / max ref:",
      float(np.abs(sv_beta - ref_beta).max() / ref_beta.max()))
print("stick stats, top 6 topics  ref:", np.round(np.sort(ref_ss)[::-1][:6], 2).tolist())
print("                           sv: ", np.round(np.sort(sv_ss)[::-1][:6], 2).tolist())
