"""One difference at a time: spark-vi's STM moved toward R's `stm`, full batch.

    python differences.py OUT/r_spectral <scale> <toggles> [<toggles> ...]

Behind the "Differences from R's stm" table in results.md. Each run fits `OnlineSTM`
on poliblog5k with `LocalRunner` (full batch, so the M-step is batch EM as in R; up to
40 iterations, relative ELBO tolerance 1e-4) and compares it with the R fit in
OUT/r_spectral as compare.py does. `<scale>` is the spectral start:

  legacy   lambda = 100 beta0 (gamma_shape; what the MLlib stage does by default)
  corpus   lambda = eta + (tokens / K) beta0 (OnlineSTM with n_tokens / spectralScale)
  topicmass  lambda = tokens p(z=k) beta0_k, p(z) from the anchor recovery
  huge     lambda = eta + 1e9 beta0 (digamma reads beta0 as it is)

`<toggles>` is `base` or a '+'-joined set of:

  cov          Sigma a free covariance (estimate_sigma_diagonal; = R's opt.sigma at
               its default sigma.prior = 0). OnlineSTM's default since 0.2.0, so
               `cov` only makes it explicit; the rows of results.md before then
               without `cov` ran the unit diagonal
  unit         Sigma the unit-diagonal correlation (estimate_sigma_diagonal=False)
  pin6.5       Sigma = 6.5 R (the diagonal pinned at the median of R's)
  siginit20    the first E-step under Sigma = 20 I (R's spectral init; OnlineSTM's
               default under a free covariance since 0.2.0)
  siginit1     the first E-step under Sigma = I (the default before 0.2.0)
  point        the E-step reads the topics as a point estimate, log(lambda / sum
               lambda), and eta = 1e-10 (R's beta is the normalized expected counts)
  tight        L-BFGS up to 500 iterations, gtol 1e-6 (R: BFGS, 500, reltol 1e-8)
  tol5         ELBO tolerance 1e-5 and up to 200 iterations (R's emtol)
  ref_last     the reference topic is the last anchor, topic K-1 (R pins topic K;
               OnlineSTM's default since 0.2.0)
  ref_first    the reference topic is the first anchor, topic 0 (the default before)
  ridge        Gamma's M-step is least squares with a 1e-6 ridge (the default before
               0.2.0), not R's pooled Bayesian regression (gamma_prior)
  legacyrepair the Hessian repair before 2026-12-01 (eigenvalues floored at
               lambda_max 1e-10, not at the prior precision)
  rrepair      R's Hessian repair (diagonal dominance, hpbcpp in STMCfuns.cpp)
  df5          the spectral init's anchor candidates are the terms in >= 5 documents
               (spectral_init_beta(min_doc_freq=5)), not those at or above the mean
               marginal
  rinit        start from R's own spectral initialization (OUT/r_spectral/init_beta.csv,
               written by fit_r_stm.R) instead of spark-vi's
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples"))
sys.path.insert(0, str(HERE))

from compare import entropy_bits, jsd_matrix, ols_coef      # noqa: E402
from data_poliblog import load_poliblog                    # noqa: E402
from stm_poliblog import prevalence_design                 # noqa: E402

import spark_vi.models.topic.stm as stm_mod                # noqa: E402
from spark_vi.core import LocalRunner, VIConfig            # noqa: E402
from spark_vi.models.topic.spectral_init import (          # noqa: E402
    _row_normalize, find_anchors, spectral_init_beta, word_cooccurrence)
from spark_vi.models.topic.stm import OnlineSTM            # noqa: E402
from spark_vi.models.topic.types import STMDocument        # noqa: E402

K = 20
_SPD = stm_mod._spd_inverse


class PointSTM(OnlineSTM):
    """Reads the topics as a point estimate: exp E[log beta] at a scale (1e12) where
    digamma(x) = log(x) to float precision."""

    @staticmethod
    def _point(gp):
        gp = dict(gp)
        lam = gp["lambda"]
        gp["lambda"] = lam / lam.sum(axis=1, keepdims=True) * 1e12
        return gp

    def local_update(self, rows, global_params):
        return super().local_update(rows, self._point(global_params))

    def infer_local(self, row, global_params):
        return super().infer_local(row, self._point(global_params))


def r_repair(H, prior_precision=None):
    try:
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        H = H.copy()
        d = np.diag(H).copy()
        mag = np.abs(H).sum(axis=1) - np.abs(d)
        np.fill_diagonal(H, np.where(d < mag, mag, d))
    return np.linalg.inv(H)


def topic_mass(docs, V):
    Q = word_cooccurrence(docs, V)
    anchors = find_anchors(Q, K)
    Qbar, pw = _row_normalize(Q), Q.sum(axis=1)
    A_T = Qbar[anchors].T
    tgw = np.zeros((V, K))
    for w in range(V):
        c, _ = nnls(A_T, Qbar[w])
        if c.sum() > 0:
            tgw[w] = c / c.sum()
    pz = (tgw * pw[:, None]).sum(axis=0)
    return pz / pz.sum()


_W = {}


def _sigma_median(model, gp):
    """Median of Sigma's diagonal over the free topics (the reference excluded)."""
    d = np.diag(gp["Sigma"])
    ref = model._reference_index()
    return float(np.median(np.delete(d, ref) if ref is not None else d))


def _theta_chunk(bounds):
    from threadpoolctl import threadpool_limits
    m, gp, docs = _W["m"], _W["gp"], _W["docs"]
    # One BLAS thread per worker, as LocalRunner's E-step: with the default (all
    # cores per worker) the small per-document solves run tens of times slower.
    with threadpool_limits(1):
        return np.array([m.infer_local(d, gp)["theta"]
                         for d in docs[bounds[0]:bounds[1]]])


def infer_theta(model, gp, docs, procs=4):
    _W.update(m=model, gp=gp, docs=docs)
    cuts = np.linspace(0, len(docs), 4 * procs + 1).astype(int)
    with mp.get_context("fork").Pool(procs) as pool:
        return np.vstack(pool.map(_theta_chunk, list(zip(cuts[:-1], cuts[1:]))))


def main(r_dir: Path, scale: str, runs: list[str]) -> None:
    corpus = load_poliblog()
    X, names = prevalence_design(corpus.meta)
    V, P = corpus.vocab_size, X.shape[1]
    docs = [STMDocument(indices=np.asarray(i, dtype=np.int64), counts=n,
                        length=int(n.sum()), x=X[d], groups=frozenset())
            for d, (i, n) in enumerate(corpus.docs)]
    tokens = float(sum(d.length for d in docs))
    beta_r = np.loadtxt(r_dir / "beta.csv", delimiter=",")
    jl = names.index("ratingLiberal")
    ols_r = ols_coef(np.loadtxt(r_dir / "theta.csv", delimiter=","), X, jl)
    part = OnlineSTM(K=K, vocab_size=V, P=P)._effective_partition()
    beta0 = spectral_init_beta(docs, part, V)
    inits = {"df5": lambda: spectral_init_beta(docs, part, V, min_doc_freq=5),
             "rinit": lambda: np.loadtxt(r_dir / "init_beta.csv", delimiter=",")}
    print("| run | JSD to R (median) | pairs < 0.2 | topic entropy (bits) | largest share "
          "| rating corr | slope | Sigma diag median | iterations | fit s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        t = set(run.split("+"))
        kw = dict(K=K, vocab_size=V, P=P)
        cls = OnlineSTM
        stm_mod._spd_inverse = _SPD
        if "legacyrepair" in t:
            stm_mod._spd_inverse = lambda H, prior_precision=None: _SPD(H)
        if "rrepair" in t:
            stm_mod._spd_inverse = r_repair
        if "cov" in t:
            kw["estimate_sigma_diagonal"] = True
        if "unit" in t:
            kw["estimate_sigma_diagonal"] = False
        if "pin6.5" in t:
            kw["sigma_diagonal_pin"] = 6.5
        if "siginit20" in t:
            kw["sigma_init"] = 20.0
        if "siginit1" in t:
            kw["sigma_init"] = 1.0
        if "ref_last" in t:
            kw["reference_index"] = K - 1
        if "ref_first" in t:
            kw["reference_index"] = 0
        if "ridge" in t:
            kw["gamma_prior"] = "ridge"
        if "tight" in t:
            kw.update(lbfgs_max_iter=500, lbfgs_tol=1e-6)
        if "point" in t:
            cls, kw["eta"] = PointSTM, 1e-10
        b0 = beta0
        for name, make in inits.items():
            if name in t:
                b0 = make()
        ds = {"spectral_beta": b0}
        if scale == "corpus":
            ds["n_tokens"] = tokens
        elif scale == "huge":
            kw["spectral_scale"] = 1e9
        elif scale == "topicmass":
            pz = topic_mass(docs, V)
            kw["spectral_scale"] = 1.0
            ds["spectral_beta"] = b0 * (tokens * pz)[:, None]
        model = cls(**kw)
        iters, tol = (200, 1e-5) if "tol5" in t else (40, 1e-4)
        cfg = VIConfig(max_iterations=iters, convergence_tol=tol, mini_batch_fraction=None)
        t0 = time.time()
        res = LocalRunner(model, config=cfg, processes=4).fit(docs, data_summary=ds)
        wall = time.time() - t0
        gp = res.global_params
        beta = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
        theta = infer_theta(model, gp, docs)
        J = jsd_matrix(beta_r, beta)
        r, c = linear_sum_assignment(J)
        ols = ols_coef(theta, X, jl)[c]
        print(f"| {scale}: {run} | {np.median(J[r, c]):.3f} | {(J[r, c] < 0.2).sum()} | "
              f"{np.median(entropy_bits(beta)):.2f} | {np.median(theta.max(axis=1)):.2f} | "
              f"{np.corrcoef(ols_r, ols)[0, 1]:.2f} | {np.polyfit(ols_r, ols, 1)[0]:.2f} | "
              f"{_sigma_median(model, gp):.3g} | {len(res.elbo_trace)} | "
              f"{wall:.0f} |", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
