"""Quickstart: fit LDA in memory with LocalRunner (no Spark).

A small corpus is drawn from a planted LDA (5 topics over 50 words, each topic owning
a block of 10 words), fitted with stochastic variational inference, and each fitted
topic's top words are printed: each topic should recover one planted block.
"""
import numpy as np

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import BOWDocument, OnlineLDA

K, V, D = 5, 50, 2000
rng = np.random.default_rng(0)

# Planted topics: topic k puts 90% of its mass on words [10k, 10k + 10).
beta = np.full((K, V), 0.1 / (V - 10))
for k in range(K):
    beta[k, 10 * k:10 * k + 10] = 0.9 / 10
docs = []
for _ in range(D):
    theta = rng.dirichlet(np.full(K, 0.2))
    words = rng.choice(V, size=60, p=theta @ beta)
    idx, cnt = np.unique(words, return_counts=True)
    docs.append(BOWDocument(idx.astype(np.int32), cnt.astype(np.float64), int(cnt.sum())))

model = OnlineLDA(K=K, vocab_size=V, random_seed=0)
config = VIConfig(max_iterations=60, mini_batch_fraction=0.2,
                  learning_rate_tau0=16.0, learning_rate_kappa=0.7, random_seed=0)
result = LocalRunner(model, config).fit(docs)

lam = result.global_params["lambda"]                  # (K, V) topic-word posterior
for k, row in enumerate(lam):
    print(f"topic {k}: top words {sorted(np.argsort(row)[-10:].tolist())}")
print(f"{result.n_iterations} iterations; final ELBO {result.elbo_trace[-1]:.1f}")
