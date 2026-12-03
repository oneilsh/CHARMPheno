"""How often the per-document optimizer's limits bind, at a fitted model.

    python estep_check.py OUT/r_spectral/sparkvi-<label>.npz [n_docs]

Runs the Laplace E-step (spark_vi.models.topic.stm._stm_doc_inference) on poliblog5k
documents at a saved fit's globals (its beta read as a point estimate, its Gamma and
Sigma), cold-started as OnlineSTM does, with spark-vi's settings before 0.2.0
(L-BFGS-B, at most 50 iterations, gtol 1e-4) and with R-like ones (at most 500 iterations, gtol 1e-8), and
reports the iteration counts, how many documents hit the 50-iteration cap, and how far
the two solutions' topic proportions are apart. Set one BLAS thread
(OPENBLAS_NUM_THREADS=1) for meaningful wall times.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples"))
from data_poliblog import load_poliblog            # noqa: E402
from stm_poliblog import prevalence_design         # noqa: E402

from spark_vi.models.topic._linalg import safe_inverse   # noqa: E402
from spark_vi.models.topic.stm import _softmax, _stm_doc_inference  # noqa: E402


def main(path, n_docs=1000):
    z = np.load(path)
    beta, Gamma, Sigma = z["beta"], z["Gamma"], z["Sigma"]
    K = beta.shape[0]
    ref = int(np.argmax(np.all(np.abs(Gamma) < 1e-12, axis=0)))   # the zero column
    corpus = load_poliblog()
    X, _ = prevalence_design(corpus.meta)
    eb = np.maximum(beta, 1e-300)
    allowed = np.arange(K)
    prec = safe_inverse(Sigma)
    res = {}
    for name, it, tol in (("spark-vi (50, 1e-4)", 50, 1e-4), ("R-like (500, 1e-8)", 500, 1e-8)):
        nits, thetas, t0 = [], [], time.time()
        for d in range(n_docs):
            idx, cnt = corpus.docs[d]
            eta, _, nit = _stm_doc_inference(indices=np.asarray(idx), counts=cnt,
                                             expElogbeta=eb, Gamma=Gamma,
                                             Sigma_inv_allowed=prec, x=X[d], max_iter=it,
                                             tol=tol, allowed=allowed, reference=ref)
            nits.append(nit)
            thetas.append(_softmax(eta))
        res[name] = (np.array(nits), np.array(thetas), time.time() - t0)
        n = res[name][0]
        print(f"{name}: iterations median {np.median(n):.0f}, 90th pct "
              f"{np.percentile(n, 90):.0f}, max {n.max()}; at the 50 cap: "
              f"{int((n >= 50).sum())} of {n_docs}; {res[name][2]:.1f} s")
    a, b = res["spark-vi (50, 1e-4)"][1], res["R-like (500, 1e-8)"][1]
    print(f"theta difference: mean abs {np.abs(a - b).mean():.2e}, max abs "
          f"{np.abs(a - b).max():.2e}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
