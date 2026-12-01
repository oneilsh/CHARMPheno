"""spark-vi after the η fix, with and without `cavi_warmup_exit`, against the reference.

    python objective_check.py [max_docs] [seeds] [iters]

For each seed: fit OnlineHDP (default, then cavi_warmup_exit=True) and gensim's
HdpModel; report the usage summary (common.measure, full document CAVI) and the
paper's full-CAVI ELBO per token on the training posts (common.full_cavi_elbo), one
objective for all three. max_docs "all" uses the full training split (vocabulary
5,000); the ELBO is then scored on the first 3,000 posts to keep it affordable.
"""
import sys
import time

import numpy as np

from common import full_cavi_elbo, load_corpus, measure
from gensim_toggles import fit as gensim_fit
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import OnlineHDP

max_docs = None if len(sys.argv) > 1 and sys.argv[1] == "all" else (
    int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1]
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 150
T, K, eta = 50, 15, 0.01
X, vocab, labels, docs = load_corpus(max_docs)
score_docs = docs[:3000]
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
print(f"{len(docs)} documents, {sum(d.length for d in docs)} tokens", flush=True)

for seed in seeds:
    for warm_exit in (False, True):
        m = OnlineHDP(T=T, K=K, vocab_size=len(vocab), optimize_gamma=False,
                      optimize_alpha=False, cavi_warmup_exit=warm_exit)
        np.random.seed(seed)
        t0 = time.time()
        r = LocalRunner(m, VIConfig(max_iterations=iters, mini_batch_fraction=0.1,
                                    learning_rate_tau0=64.0, learning_rate_kappa=0.6,
                                    random_seed=seed), processes=4).fit(docs)
        gp = r.global_params
        label = f"spark-vi cavi_warmup_exit={warm_exit} seed={seed} ({time.time() - t0:.0f}s)"
        measure(gp, vocab, docs, T=T, K=K, n_show=6, label=label)
        e = full_cavi_elbo(gp["lambda"], gp["u"], gp["v"], score_docs, K=K, eta=eta)
        print(f"   full-CAVI ELBO per token: {e:.4f}", flush=True)
    h = gensim_fit("ref", corpus, {i: w for i, w in enumerate(vocab)}, iters,
                   max(1, round(len(corpus) * 0.1)), seed)
    gq = {"lambda": h.m_lambda + eta, "u": h.m_var_sticks[0], "v": h.m_var_sticks[1],
          "alpha": np.array(1.0), "eta": np.array(eta)}   # post-fix convention: Λ
    measure(gq, vocab, docs, T=T, K=K, n_show=6, label=f"gensim reference seed={seed}")
    e = full_cavi_elbo(gq["lambda"], gq["u"], gq["v"], score_docs, K=K, eta=eta)
    print(f"   full-CAVI ELBO per token: {e:.4f}", flush=True)
