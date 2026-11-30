"""A model written from scratch on the VIModel contract: a mixture of unigrams.

Each document belongs to one of K clusters; cluster k is a distribution beta_k over
the vocabulary, and every word of a document in cluster k is drawn from beta_k:

    pi ~ Dir(alpha0),  beta_k ~ Dir(eta),  z_d ~ Cat(pi),  w_dn | z_d ~ Cat(beta_{z_d})

Mean-field variational inference with q(pi) = Dir(a), q(beta_k) = Dir(lambda_k) and
q(z_d) = Cat(r_d). The model is conditionally conjugate, so each global update is a
prior plus a sum of per-document statistics: the shape spark-vi's engines need.

Run it:  python examples/mixture_of_unigrams.py
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln, logsumexp

from spark_vi.core import VIModel


# --8<-- [start:model]
class MixtureOfUnigrams(VIModel):
    """Mixture of unigrams over BOWDocument rows (indices, counts)."""

    def __init__(self, K: int, vocab_size: int, alpha0: float = 1.0,
                 eta: float = 0.1, random_seed: int | None = None):
        self.K, self.V = K, vocab_size
        self.alpha0, self.eta = alpha0, eta
        self.random_seed = random_seed

    # --- driver: starting values -------------------------------------------------
    def initialize_global(self, data_summary=None):
        # Random lambda breaks the symmetry between clusters.
        rng = np.random.default_rng(self.random_seed)
        return {"a": np.full(self.K, self.alpha0 + 1.0),
                "lambda": rng.gamma(100.0, 0.01, size=(self.K, self.V))}

    # --- driver: what the E-step needs, once per iteration -----------------------
    def broadcast_params(self, global_params):
        a, lam = global_params["a"], global_params["lambda"]
        return {"Elog_pi": digamma(a) - digamma(a.sum()),
                "Elog_beta": digamma(lam) - digamma(lam.sum(axis=1, keepdims=True))}

    # --- executors / workers: the E-step over one partition ----------------------
    def local_update(self, rows, global_params):
        Elog_pi, Elog_beta = global_params["Elog_pi"], global_params["Elog_beta"]
        n_k = np.zeros(self.K)                    # expected documents per cluster
        m_kw = np.zeros((self.K, self.V))         # expected word counts per cluster
        doc_elbo = 0.0
        for doc in rows:
            # log r_dk = E[log pi_k] + sum_w n_dw E[log beta_kw]  (up to a constant)
            ell = Elog_pi + Elog_beta[:, doc.indices] @ doc.counts
            norm = logsumexp(ell)
            r = np.exp(ell - norm)
            n_k += r
            m_kw[:, doc.indices] += np.outer(r, doc.counts)
            # sum_k r_k (ell_k - log r_k) = logsumexp(ell): the document's ELBO terms
            doc_elbo += norm
        return {"n_k": n_k, "m_kw": m_kw, "doc_elbo": np.array(doc_elbo)}

    # --- driver: one step toward prior + (rescaled) statistics -------------------
    def update_global(self, global_params, target_stats, learning_rate):
        rho = learning_rate
        a_hat = self.alpha0 + target_stats["n_k"]
        lam_hat = self.eta + target_stats["m_kw"]
        return {"a": (1 - rho) * global_params["a"] + rho * a_hat,
                "lambda": (1 - rho) * global_params["lambda"] + rho * lam_hat}

    # --- driver: the ELBO (exact in full batch) ----------------------------------
    def compute_elbo(self, global_params, aggregated_stats):
        a, lam = global_params["a"], global_params["lambda"]
        kl = _dirichlet_kl(a, np.full(self.K, self.alpha0))
        kl += sum(_dirichlet_kl(lam[k], np.full(self.V, self.eta)) for k in range(self.K))
        return float(aggregated_stats["doc_elbo"]) - kl

    # --- per-row inference under fixed globals (used by transform) ---------------
    def infer_local(self, row, global_params):
        p = self.broadcast_params(global_params)
        ell = p["Elog_pi"] + p["Elog_beta"][:, row.indices] @ row.counts
        return np.exp(ell - logsumexp(ell))


def _dirichlet_kl(q, p):
    """KL(Dir(q) || Dir(p))."""
    return float(gammaln(q.sum()) - gammaln(q).sum() - gammaln(p.sum()) + gammaln(p).sum()
                 + ((q - p) * (digamma(q) - digamma(q.sum()))).sum())
# --8<-- [end:model]


def planted_corpus(K=4, V=40, D=1000, length=30, seed=0):
    """Documents from a planted mixture: cluster k puts 90% of its mass on words
    [10k, 10k + 10). Returns (documents, true cluster of each)."""
    from spark_vi.models.topic import BOWDocument
    rng = np.random.default_rng(seed)
    block = V // K
    beta = np.full((K, V), 0.1 / (V - block))
    for k in range(K):
        beta[k, block * k:block * (k + 1)] = 0.9 / block
    z = rng.integers(0, K, size=D)
    docs = []
    for d in range(D):
        idx, cnt = np.unique(rng.choice(V, size=length, p=beta[z[d]]), return_counts=True)
        docs.append(BOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                int(cnt.sum())))
    return docs, z


if __name__ == "__main__":
    from itertools import permutations

    # --8<-- [start:fit]
    from spark_vi.core import LocalRunner, VIConfig

    docs, z_true = planted_corpus()
    model = MixtureOfUnigrams(K=4, vocab_size=40, random_seed=0)
    result = LocalRunner(model, VIConfig(max_iterations=30)).fit(docs)   # full batch

    z_hat = np.array([model.infer_local(d, result.global_params).argmax() for d in docs])
    # --8<-- [end:fit]
    acc = max(np.mean(np.array(perm)[z_hat] == z_true) for perm in permutations(range(4)))
    print(f"{result.n_iterations} iterations, ELBO {result.elbo_trace[0]:.1f} -> "
          f"{result.elbo_trace[-1]:.1f}; cluster accuracy {acc:.3f}")
