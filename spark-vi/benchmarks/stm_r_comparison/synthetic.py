"""Plant-and-recover: corpora drawn from the STM itself, fitted by spark-vi and by R.

    python synthetic.py make OUT/s1 D=4000 V=1500 K=12 mean_len=120 sig2=4.0 seed=0
    Rscript fit_r_synthetic.R OUT/s1 12
    python synthetic.py fit OUT/s1 12 legacy corpus corpus+cov ...

`make` draws beta_k ~ Dir(0.05), x_d = [1, b_d ~ Bernoulli(0.5), u_d ~ U(0, 1)],
eta_d ~ N(Gamma^T x_d, Sigma) with topic 0 the reference (eta_0 = 0), Sigma a full
covariance with diagonal `sig2`, and Poisson(mean_len) tokens per document; it writes
the corpus and the truth to OUT. `fit` fits spark-vi full batch (`LocalRunner`, up to
60 iterations) and reports each fit against the truth and against R: matched-topic
JSD (base 2), and the OLS effect of the binary covariate b on each topic's document
proportions (correlation and slope against the reference's). Variants: `legacy`
(lambda = 100 beta0) or `corpus` (lambda = eta + tokens / K beta0), with `+cov` for a
free covariance Sigma (estimate_sigma_diagonal; OnlineSTM's default since 0.2.0, so
`+cov` only makes it explicit), `+unit` for the unit-diagonal correlation (the default
before), `+pin<c>` for Sigma's diagonal pinned at c, `+legacyrepair` for the Hessian
repair before 2026-12-01, `+siginit<c>` for Sigma starting at c I, `+ridge` for the
least-squares Gamma M-step, `+ref_first` for topic 0 as the reference.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compare import entropy_bits, jsd_matrix, ols_coef      # noqa: E402
from differences import _sigma_median, infer_theta         # noqa: E402

import spark_vi.models.topic.stm as stm_mod                # noqa: E402
from spark_vi.core import LocalRunner, VIConfig            # noqa: E402
from spark_vi.models.topic.spectral_init import spectral_init_beta  # noqa: E402
from spark_vi.models.topic.stm import OnlineSTM            # noqa: E402
from spark_vi.models.topic.types import STMDocument        # noqa: E402

_SPD = stm_mod._spd_inverse


def make(out: Path, D=4000, V=1500, K=12, mean_len=120, sig2=4.0, seed=0) -> None:
    rng = np.random.default_rng(seed)
    beta = rng.dirichlet(np.full(V, 0.05), size=K)
    X = np.column_stack([np.ones(D), rng.integers(0, 2, D), rng.random(D)])
    Gamma = np.zeros((3, K))
    for row, sd in enumerate((0.5, 1.0, 0.5)):
        Gamma[row, 1:] = rng.normal(0, sd, K - 1)
    A = rng.normal(size=(K - 1, K - 1))
    C = A @ A.T
    s = np.sqrt(np.diag(C))
    Sigma = sig2 * (0.6 * C / np.outer(s, s) + 0.4 * np.eye(K - 1))
    L = np.linalg.cholesky(Sigma)
    theta = np.zeros((D, K))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "docs.txt", "w") as f:
        for d in range(D):
            eta = np.concatenate([[0.0], X[d] @ Gamma[:, 1:] + L @ rng.normal(size=K - 1)])
            th = np.exp(eta - eta.max())
            theta[d] = th / th.sum()
            nk = rng.multinomial(max(int(rng.poisson(mean_len)), 2), theta[d])
            cnt = sum(rng.multinomial(nk[k], beta[k]) for k in range(K) if nk[k])
            f.write(" ".join(f"{i + 1}:{int(cnt[i])}" for i in np.nonzero(cnt)[0]) + "\n")
    np.savetxt(out / "X.csv", X, delimiter=",")
    (out / "V.txt").write_text(f"{V}\n")
    np.savez(out / "truth.npz", beta=beta, theta=theta, Gamma=Gamma, Sigma=Sigma)


def load(out: Path):
    X = np.loadtxt(out / "X.csv", delimiter=",")
    docs = []
    for d, line in enumerate((out / "docs.txt").read_text().splitlines()):
        pairs = np.array([p.split(":") for p in line.split()], dtype=np.int64)
        docs.append(STMDocument(indices=pairs[:, 0] - 1, counts=pairs[:, 1].astype(float),
                                length=int(pairs[:, 1].sum()), x=X[d],
                                groups=frozenset()))
    return docs, X


def fit(out: Path, K: int, variants: list[str]) -> None:
    docs, X = load(out)
    truth = np.load(out / "truth.npz")
    V, P = truth["beta"].shape[1], X.shape[1]
    tokens = float(sum(d.length for d in docs))
    ref = {"truth": (truth["beta"], truth["theta"])}
    if (out / "r" / "beta.csv").exists():
        ref["R"] = (np.loadtxt(out / "r" / "beta.csv", delimiter=","),
                    np.loadtxt(out / "r" / "theta.csv", delimiter=","))

    def cols(beta, theta):
        row = []
        for b_ref, t_ref in ref.values():
            J = jsd_matrix(b_ref, beta)
            r, c = linear_sum_assignment(J)
            a, b = ols_coef(t_ref, X, 1), ols_coef(theta, X, 1)[c]
            row += [f"{np.median(J[r, c]):.3f}", f"{np.corrcoef(a, b)[0, 1]:.2f}",
                    f"{np.polyfit(a, b, 1)[0]:.2f}"]
        return " | ".join(row + [f"{np.median(theta.max(axis=1)):.2f}",
                                 f"{np.median(entropy_bits(beta)):.2f}"])

    head = " | ".join(f"JSD to {k} | effect corr ({k}) | slope ({k})" for k in ref)
    print(f"| fit | {head} | largest share | topic entropy | Sigma diag median | fit s |")
    print("|---" * (3 * len(ref) + 5) + "|")
    print(f"| truth | {cols(*ref['truth'])} | {np.median(np.diag(truth['Sigma'])):.2f} | |")
    if "R" in ref:
        print(f"| R stm | {cols(*ref['R'])} | "
              f"{np.median(np.diag(np.loadtxt(out / 'r' / 'sigma.csv', delimiter=','))):.2f}"
              f" | {float((out / 'r' / 'wall.txt').read_text()):.0f} |")
    beta0 = spectral_init_beta(docs, OnlineSTM(K=K, vocab_size=V, P=P)
                               ._effective_partition(), V)
    for var in variants:
        parts = var.split("+")
        kw = dict(K=K, vocab_size=V, P=P)
        stm_mod._spd_inverse = _SPD
        if "legacyrepair" in parts:
            stm_mod._spd_inverse = lambda H, prior_precision=None: _SPD(H)
        if "cov" in parts:
            kw["estimate_sigma_diagonal"] = True
        if "unit" in parts:
            kw["estimate_sigma_diagonal"] = False
        for p in parts:
            if p.startswith("pin"):
                kw["sigma_diagonal_pin"] = float(p[3:])
            if p.startswith("siginit"):
                kw["sigma_init"] = float(p[7:])
        if "ridge" in parts:
            kw["gamma_prior"] = "ridge"
        if "ref_first" in parts:
            kw["reference_index"] = 0
        ds = {"spectral_beta": beta0}
        if parts[0] == "corpus":
            ds["n_tokens"] = tokens
        model = OnlineSTM(**kw)
        t0 = time.time()
        res = LocalRunner(model, VIConfig(max_iterations=60, mini_batch_fraction=None),
                          processes=4).fit(docs, data_summary=ds)
        wall = time.time() - t0
        gp = res.global_params
        beta = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
        theta = infer_theta(model, gp, docs)
        print(f"| {var} | {cols(beta, theta)} | "
              f"{_sigma_median(model, gp):.2f} | {wall:.0f} |", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]), **{a.split("=")[0]: eval(a.split("=")[1])
                                   for a in sys.argv[3:]})
    else:
        fit(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
