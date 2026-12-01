"""Fit gensim's HdpModel (a port of Wang's onlinehdp.py) on the same posts.

    python run_gensim.py [max_docs] [chunks] [seed]

T=50, K=15, α=1, γ=1, η=0.01, chunks of 200 documents, κ=0.6, τ=64 (gensim adds 1, as
the reference does). The fit is measured through spark-vi's document CAVI
(common.measure); gensim's own hdp_to_lda inference is reported alongside.
"""
import sys
import time

import numpy as np

from common import load_corpus, measure
from gensim.corpora import Dictionary  # noqa: F401  (id2word only needs a mapping)
from gensim.models import HdpModel

max_docs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
chunks = int(sys.argv[2]) if len(sys.argv) > 2 else 150
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
T, K = 50, 15

X, vocab, labels, docs = load_corpus(max_docs)
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
id2word = {i: w for i, w in enumerate(vocab)}
chunksize = max(1, round(len(corpus) * 0.1)) if max_docs else 1000
t0 = time.time()
hdp = HdpModel(corpus, id2word, max_chunks=chunks, chunksize=chunksize, kappa=0.6,
               tau=64.0, K=K, T=T, alpha=1.0, gamma=1.0, eta=0.01, random_state=seed)
hdp.update_expectations()
print(f"gensim fit: {len(corpus)} docs, {chunks} chunks of {chunksize}, "
      f"{time.time() - t0:.0f}s", flush=True)
gp = {"lambda": hdp.m_lambda + 0.01, "u": hdp.m_var_sticks[0], "v": hdp.m_var_sticks[1],
      "alpha": np.array(1.0), "eta": np.array(0.01)}
measure(gp, vocab, docs, T=T, K=K, label=f"gensim HdpModel D={len(corpus)} seed={seed}")

# gensim's own inference (the hdp_to_lda collapse), for completeness.
g = hdp.inference(corpus[:600])
g = g / g.sum(1, keepdims=True)
u = np.sort(g.mean(0))[::-1]
print("gensim hdp_to_lda usage top 5:", np.round(u[:5], 3).tolist(),
      " topics for 95%:", int(np.searchsorted(np.cumsum(u), 0.95) + 1))
