"""Planted topics: what does each E-step recover, and what does the paper's objective prefer?

    python synthetic_check.py [seeds]

LDA-generated corpus: 6 planted topics over 100 words (Dirichlet(0.05) rows), 500
documents of ~40 tokens, document mixtures Dirichlet(0.3). Fits OnlineHDP with T=20,
K=8, γ=α=1 fixed, 60 steps of 20% minibatches, with the default document CAVI and with
cavi_warmup_exit=True. Then a third fit starts at the planted topics (λ_t = η + the
planted topic's share of the corpus counts) and runs full-batch VEM with the default
CAVI: the local optimum next to the truth. Each is scored with the full-CAVI ELBO
(common.full_cavi_elbo) and by how many planted topics it recovers (cosine > 0.8 with
one of the six most used fitted topics).
"""
import sys

import numpy as np

from common import full_cavi_elbo
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import BOWDocument, OnlineHDP
from spark_vi.models.topic.online_hdp import topic_count_at_mass

seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1]
D, V, KT, L, T, K, eta = 500, 100, 6, 40, 20, 8, 0.01
rng = np.random.default_rng(1)
beta = rng.dirichlet(np.full(V, 0.05), size=KT)
docs, z_counts = [], np.zeros((KT, V))
for d in range(D):
    n = max(2, rng.poisson(L))
    z = rng.choice(KT, size=n, p=rng.dirichlet(np.full(KT, 0.3)))
    w = np.array([rng.choice(V, p=beta[t]) for t in z])
    np.add.at(z_counts, (z, w), 1)
    u, c = np.unique(w, return_counts=True)
    docs.append(BOWDocument(u.astype(np.int32), c.astype(float), int(c.sum())))


def report(label, m, gp):
    th = np.array([m.infer_local(d, gp)["theta"] for d in docs[:300]])
    use = th.mean(0)
    b = gp["lambda"] / gp["lambda"].sum(1, keepdims=True)
    top = np.argsort(use)[::-1][:KT]
    cos = (b[top] @ beta.T) / np.outer(np.linalg.norm(b[top], axis=1), np.linalg.norm(beta, axis=1))
    e = full_cavi_elbo(gp["lambda"], gp["u"], gp["v"], docs, K=K, eta=eta)
    print(f"{label}: topics for 90% of usage {topic_count_at_mass(use, 0.9)}, "
          f"planted recovered {int((cos.max(0) > 0.8).sum())}/{KT}, "
          f"full-CAVI ELBO/token {e:.4f}", flush=True)


for seed in seeds:
    for warm_exit in (False, True):
        m = OnlineHDP(T=T, K=K, vocab_size=V, optimize_gamma=False, optimize_alpha=False,
                      cavi_warmup_exit=warm_exit)
        np.random.seed(seed)
        r = LocalRunner(m, VIConfig(max_iterations=60, mini_batch_fraction=0.2,
                                    learning_rate_tau0=64.0, learning_rate_kappa=0.6,
                                    random_seed=seed)).fit(docs)
        report(f"seed {seed} cavi_warmup_exit={warm_exit}", m, r.global_params)


class FromTruth(OnlineHDP):
    def initialize_global(self, s):
        gp = super().initialize_global(s)
        lam = np.full((T, V), eta)
        lam[:KT] += z_counts
        gp["lambda"] = lam
        ss = np.zeros(T)
        ss[:KT] = z_counts.sum(1) / z_counts.sum() * D * 2     # ~2 used atoms per doc
        gp["u"], gp["v"] = 1.0 + ss[:-1], 1.0 + np.cumsum(ss[1:][::-1])[::-1]
        return gp


m = FromTruth(T=T, K=K, vocab_size=V, optimize_gamma=False, optimize_alpha=False)
np.random.seed(0)
r = LocalRunner(m, VIConfig(max_iterations=20, convergence_tol=1e-9)).fit(docs)
report("full-batch VEM (default CAVI) started at the planted topics", m, r.global_params)
