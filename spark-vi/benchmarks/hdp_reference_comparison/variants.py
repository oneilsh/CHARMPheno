"""spark-vi OnlineHDP with each departure from the reference as a toggle.

    python variants.py <variant>[,<variant>...] [max_docs] [iters] [seed]

A variant is a '+'-joined set of toggles applied to spark-vi's OnlineHDP:

  base         spark-vi as shipped (λ ~ Gamma(100, 1/100), sticks at the prior,
               λ update adds η, no reordering)
  stick_unif   first E-step uses the reference's sticks u = 1, v = (T-1, ..., 1)
               (E[β] uniform); from the first M-step on, the sticks are computed from
               the smoothed statistics exactly as the reference does
  lam_ref      λ ~ Gamma(1, 1) · D · 100 / (T · V) − η  (the reference's init)
  eta_once     λ excludes η, as in the reference (spark-vi's update adds η to λ AND
               its E[log φ] adds η again, so η is counted twice)
  reorder      sort topics by λ row sum after every M-step, carrying the smoothed
               stick statistics with them (the reference's optimal_ordering)
  warmup_only  document CAVI stops when the warm-up ends, before the stick terms
               enter: what the reference does in effect for ~90% of documents
               (ref_sweeps.py)
  phi_rand     document CAVI starts from a random φ (Dirichlet(1) rows, seeded from
               the document's content) instead of the uniform 1/K
  phantom_off  DIAGNOSTIC, not a model: in the corpus-stick statistic, each document
               atom counts min(1, words it holds) instead of 1, so atoms that hold no
               words stop echoing the current sticks back into the stick update
  phi_data     document CAVI starts from a data-driven φ: each word's topic posterior
               q(t | w) ∝ exp(E[log β_t] + E[log φ_tw]); the doc's atoms start on its K
               heaviest topics, and φ[w, k] ∝ q(t_k | w)

All runs: LocalRunner, T=50, K=15, γ=α=1 fixed, η=0.01, τ0=64, κ=0.6, 10% minibatch.
Every fit is measured with the shipped document CAVI; a fit with an E-step toggle is
also measured with its own E-step.
"""
import inspect
import sys
import time

import numpy as np

from common import load_corpus, measure
import spark_vi.models.topic.online_hdp as ohdp
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic import OnlineHDP

_ORIG_E_STEP = ohdp._doc_e_step

# The shipped CAVI loop, recompiled with its uniform φ start replaced by `_phi0`.
_V_NS = dict(vars(ohdp))
exec(inspect.getsource(_ORIG_E_STEP)
     .replace("phi = np.full((Wt, K), 1.0 / K, dtype=np.float64)", "phi = _phi0.copy()")
     .replace("def _doc_e_step(", "def _doc_e_step_v("), _V_NS)
_V_FN = _V_NS["_doc_e_step_v"]


def _phi_data_init(Elogbeta_doc, Elsc, counts, K):
    """Atoms start on the document's K heaviest topics under the word-level posterior."""
    lq = Elogbeta_doc.T + Elsc[None, :]                       # (Wt, T)
    q = np.exp(lq - lq.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    top = np.argsort((counts[:, None] * q).sum(0))[::-1][:K]
    phi = q[:, top] + 1e-100
    return phi / phi.sum(1, keepdims=True)


def _patched_e_step(toggles):
    """spark-vi's _doc_e_step with the E-step toggles applied."""
    def e_step(*, indices, counts, Elogbeta_doc, Elog_sticks_corpus, alpha, K,
               max_iter=100, tol=1e-4, warmup=3, exit_in_warmup=False):
        if "warmup_only" in toggles:
            max_iter = warmup          # sweeps 0..warmup-1: no stick terms
        kw = dict(indices=indices, counts=counts, Elogbeta_doc=Elogbeta_doc,
                  Elog_sticks_corpus=Elog_sticks_corpus, alpha=alpha, K=K,
                  max_iter=max_iter, tol=tol, warmup=warmup, exit_in_warmup=exit_in_warmup)
        if "phantom_off" in toggles:
            r = _ORIG_E_STEP(**kw)
            occ = np.minimum(1.0, (r["phi"] * np.asarray(counts, dtype=float)[:, None]).sum(0))
            r = dict(r)
            r["var_phi"] = r["var_phi"] * occ[:, None]
            return r
        if "phi_data" in toggles:
            _V_NS["_phi0"] = _phi_data_init(np.asarray(Elogbeta_doc), np.asarray(Elog_sticks_corpus),
                                            np.asarray(counts, dtype=float), K)
            return _V_FN(**kw)
        if "phi_rand" not in toggles:
            return _ORIG_E_STEP(**kw)
        seed = abs(hash((tuple(np.asarray(indices).tolist()),
                         tuple(np.asarray(counts).tolist()))))
        _V_NS["_phi0"] = np.random.default_rng(seed).dirichlet(np.ones(K), size=len(indices))
        return _V_FN(**kw)
    return e_step


class VariantHDP(OnlineHDP):
    def __init__(self, *a, toggles=(), D=None, **kw):
        super().__init__(*a, **kw)
        self.toggles = set(toggles)
        self.D = D

    def initialize_global(self, data_summary):
        gp = super().initialize_global(data_summary)
        if "lam_ref" in self.toggles:
            lam = np.random.gamma(1.0, 1.0, (self.T, self.V)) * self.D * 100 / (self.T * self.V)
            # the reference subtracts η because it adds η back in E[log φ]; here λ
            # follows whichever convention eta_once selects.
            gp["lambda"] = lam - self.eta if "eta_once" in self.toggles else lam
        # Smoothed per-topic count statistic ("varphi_ss" in the reference); the sticks
        # are a fixed affine function of it: u = 1 + ss[:T-1], v = γ + tail sums.
        gp["ss"] = np.zeros(self.T)
        gp["first"] = np.array(1.0)
        return gp

    def _sticks(self, ss, gamma):
        return 1.0 + ss[: self.T - 1], gamma + np.cumsum(ss[1:][::-1])[::-1]

    def local_update(self, rows, gp):
        if "stick_unif" in self.toggles and float(gp["first"]) == 1.0:
            gp = dict(gp)
            gp["u"] = np.ones(self.T - 1)
            gp["v"] = np.arange(self.T - 1, 0, -1, dtype=float)
        return super().local_update(rows, gp)

    def update_global(self, gp, stats, learning_rate):
        rho = float(learning_rate)
        new = super().update_global(gp, stats, rho)
        if "eta_once" in self.toggles:
            new["lambda"] = new["lambda"] - rho * float(gp["eta"])
        ss = (1 - rho) * gp["ss"] + rho * stats["var_phi_sum_stats"]
        if "reorder" in self.toggles:
            order = np.argsort(new["lambda"].sum(1))[::-1]
            new["lambda"] = new["lambda"][order]
            ss = ss[order]
        new["u"], new["v"] = self._sticks(ss, float(gp["gamma"]))
        new["ss"] = ss
        new["first"] = np.array(0.0)
        return new


def run(variant, max_docs=2000, iters=150, seed=0, T=50, K=15):
    X, vocab, labels, docs = load_corpus(max_docs)
    toggles = [t for t in variant.split("+") if t != "base"]
    m = VariantHDP(T=T, K=K, vocab_size=len(vocab), optimize_gamma=False,
                   optimize_alpha=False, toggles=toggles, D=len(docs))
    ohdp._doc_e_step = _patched_e_step(set(toggles))
    np.random.seed(seed)
    t0 = time.time()
    r = LocalRunner(m, VIConfig(max_iterations=iters, mini_batch_fraction=0.1,
                                learning_rate_tau0=64.0, learning_rate_kappa=0.6,
                                random_seed=seed), processes=4).fit(docs)
    gp = r.global_params
    print(f"[{variant}] fit {time.time() - t0:.0f}s", flush=True)
    if {"warmup_only", "phi_rand", "phi_data", "phantom_off"} & set(toggles):
        measure(gp, vocab, docs, T=T, K=K, n_show=0,
                label=f"spark-vi {variant} seed={seed} [measured with its own E-step]")
    ohdp._doc_e_step = _ORIG_E_STEP
    return measure(gp, vocab, docs, T=T, K=K, label=f"spark-vi {variant} seed={seed}")


if __name__ == "__main__":
    variants = sys.argv[1].split(",")
    max_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    for v in variants:
        run(v, max_docs, iters, seed)
