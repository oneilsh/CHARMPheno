"""Full-batch variational EM (ρ = 1) from the reference's fitted globals.

    python batch_warmstart.py [iters] [variant]

No minibatch noise: every step runs the document CAVI on all posts and sets the
globals to their coordinate optimum. Prints the ELBO each step and the usage summary.
`variant` picks the E-step (see variants.py): base (spark-vi's full CAVI) or
warmup_only (the reference's de facto E-step).
"""
import sys

import numpy as np

from common import load_corpus, measure
import spark_vi.models.topic.online_hdp as ohdp
import variants
from gensim_toggles import fit as gensim_fit
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import OnlineHDP

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 12
variant = sys.argv[2] if len(sys.argv) > 2 else "base"
T, K, eta = 50, 15, 0.01
X, vocab, labels, docs = load_corpus(2000)
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
h = gensim_fit("ref", corpus, {i: w for i, w in enumerate(vocab)}, 150, 194, 0)


class Warm(OnlineHDP):
    def initialize_global(self, s):
        gp = super().initialize_global(s)
        gp["lambda"] = h.m_lambda.copy()
        gp["u"], gp["v"] = h.m_var_sticks[0].copy(), h.m_var_sticks[1].copy()
        return gp


ohdp._doc_e_step = variants._patched_e_step(set(variant.split("+")) - {"base"})
m = Warm(T=T, K=K, vocab_size=len(vocab), optimize_gamma=False, optimize_alpha=False)
r = LocalRunner(m, VIConfig(max_iterations=iters, convergence_tol=1e-12),
                processes=4).fit(docs)
print("ELBO trace (spark-vi's compute_elbo):", np.round(r.elbo_trace, 1).tolist())
ohdp._doc_e_step = variants._ORIG_E_STEP
measure(r.global_params, vocab, docs, T=T, K=K, n_show=5,
        label=f"full-batch VEM from the reference fit, {iters} steps, E-step {variant}")
