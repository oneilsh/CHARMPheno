"""Is the collapsed fit a worse optimum of the paper's objective, or a better one?

    python elbo_compare.py [seed]

1. Fit the reference (gensim, as shipped) and spark-vi (as shipped) on the same posts.
2. Score both under ONE objective: the full-batch ELBO of the paper's model with
   spark-vi's full document CAVI (no early exit), on all documents. Both fits are put in
   one convention: Λ = η + λ is the topic Dirichlet the E-step uses, and the topic KL
   is KL[Dir(Λ) ‖ Dir(η)].
3. Warm-start spark-vi (full CAVI) from the reference's globals and run the same 150
   steps: does the spread solution survive the paper's E-step, or collapse?

Written for the shipped code BEFORE the η fix, whose E-step used η + λ (so Λ = η + λ
for spark-vi's fits below). After the fix the E-step uses λ itself; run
objective_check.py for post-fix numbers.
"""
import sys

import numpy as np

from common import full_cavi_elbo, load_corpus, measure
from gensim_toggles import fit as gensim_fit
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import OnlineHDP

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
T, K, eta = 50, 15, 0.01
X, vocab, labels, docs = load_corpus(2000)
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
id2word = {i: w for i, w in enumerate(vocab)}
V = len(vocab)
model = OnlineHDP(T=T, K=K, vocab_size=V, optimize_gamma=False, optimize_alpha=False)
cfg = VIConfig(max_iterations=150, mini_batch_fraction=0.1, learning_rate_tau0=64.0,
               learning_rate_kappa=0.6, random_seed=seed)


def elbo(Lam, u, v):
    return full_cavi_elbo(Lam, u, v, docs, K=K, eta=eta)


h = gensim_fit("ref", corpus, id2word, 150, 194, seed)
ref = {"Lam": h.m_lambda + eta, "u": h.m_var_sticks[0].copy(), "v": h.m_var_sticks[1].copy()}

np.random.seed(seed)
r = LocalRunner(model, cfg, processes=4).fit(docs)
sv = r.global_params
svd = {"Lam": sv["lambda"] + eta, "u": sv["u"], "v": sv["v"]}   # E-step used η + λ

print(f"full-CAVI ELBO per token, reference fit:       {elbo(**ref):.4f}")
print(f"full-CAVI ELBO per token, spark-vi fit:        {elbo(**svd):.4f}")


class WarmHDP(OnlineHDP):
    def initialize_global(self, data_summary):
        gp = super().initialize_global(data_summary)
        gp["lambda"] = h.m_lambda.copy()        # E-step: η + λ_ref, as in the reference
        gp["u"], gp["v"] = ref["u"].copy(), ref["v"].copy()
        return gp


wm = WarmHDP(T=T, K=K, vocab_size=V, optimize_gamma=False, optimize_alpha=False)
np.random.seed(seed)
rw = LocalRunner(wm, cfg, processes=4).fit(docs)
w = rw.global_params
print(f"full-CAVI ELBO per token, warm-started run:    "
      f"{elbo(w['lambda'] + eta, w['u'], w['v']):.4f}")
measure({"lambda": h.m_lambda, "u": ref["u"], "v": ref["v"], "alpha": np.array(1.0),
         "eta": np.array(eta)}, vocab, docs, T=T, K=K, n_show=0,
        label=f"reference fit seed={seed}")
measure(w, vocab, docs, T=T, K=K, n_show=6,
        label=f"spark-vi full CAVI warm-started from the reference fit, +150 steps")
