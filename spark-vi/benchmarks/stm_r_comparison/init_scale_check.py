"""Diagnostic behind results.md's "initial topic scale" finding.

    python init_scale_check.py OUT/r_spectral

`OnlineSTM` turns the spectral initialization into its starting variational topics
as lambda = beta0 * gamma_shape, with gamma_shape = 100 by default: about 100
pseudo-counts per topic, spread over the vocabulary. The first E-step reads the topics
through E[log beta] = digamma(lambda) - digamma(sum lambda), which, for entries far
below 1, is far below log beta0, so the first pass sees a much sparser set of topics
than the initialization holds. This script fits spark-vi four times, full batch, 40
iterations each, using `OnlineSTM` and `VIRunner` directly (the MLlib stage does not
expose gamma_shape):

  a. spectral init, gamma_shape = 100 (what the MLlib stage does);
  b. spectral init, gamma_shape = tokens / K (a topic's share of the corpus);
  c. R's final topics as the init, gamma_shape = tokens / K;
  d. R's final topics as the init, gamma_shape = 100;

and compares each with the R fit, as compare.py does.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples"))
sys.path.insert(0, str(HERE))

from compare import entropy_bits, jsd_matrix, ols_coef      # noqa: E402
from data_poliblog import load_poliblog                    # noqa: E402
from stm_poliblog import prevalence_design                 # noqa: E402


def main(r_dir: Path, K: int = 20, iters: int = 40) -> None:
    from pyspark.sql import SparkSession

    from spark_vi.core import VIConfig, VIRunner
    from spark_vi.models.topic.spectral_init import spectral_init_beta
    from spark_vi.models.topic.stm import OnlineSTM
    from spark_vi.models.topic.types import STMDocument

    corpus = load_poliblog()
    X, names = prevalence_design(corpus.meta)
    V, P = corpus.vocab_size, X.shape[1]
    beta_r = np.loadtxt(r_dir / "beta.csv", delimiter=",")
    jl = names.index("ratingLiberal")
    ols_r = ols_coef(np.loadtxt(r_dir / "theta.csv", delimiter=","), X, jl)
    docs = [STMDocument(indices=i, counts=n, length=int(n.sum()), x=X[d],
                        groups=frozenset())
            for d, (i, n) in enumerate(corpus.docs)]
    tokens = sum(d.length for d in docs)

    spark = (SparkSession.builder.master("local[*]").appName("stm init scale")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    rdd = spark.sparkContext.parallelize(docs, 8).cache()
    rdd.count()
    spectral = spectral_init_beta(docs, OnlineSTM(K=K, vocab_size=V, P=P)
                                  ._effective_partition(), V)

    def run(label, gamma_shape, beta0):
        model = OnlineSTM(K=K, vocab_size=V, P=P, gamma_shape=gamma_shape,
                          random_seed=0)
        config = VIConfig(max_iterations=iters, learning_rate_tau0=16.0,
                          learning_rate_kappa=0.7, mini_batch_fraction=None)
        t0 = time.time()
        gp = VIRunner(model, config=config).fit(
            rdd, data_summary={"spectral_beta": beta0}).global_params
        wall = time.time() - t0
        beta = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
        theta = np.array([model.infer_local(d, gp)["theta"] for d in docs])
        J0, J = jsd_matrix(beta_r, beta0), jsd_matrix(beta_r, beta)
        r0, c0 = linear_sum_assignment(J0)
        r, c = linear_sum_assignment(J)
        ols = ols_coef(theta, X, jl)[c]
        print(f"| {label} | {np.median(J0[r0, c0]):.3f} | {np.median(J[r, c]):.3f} | "
              f"{np.median(entropy_bits(beta)):.2f} | {np.median(theta.max(axis=1)):.2f}"
              f" | {np.corrcoef(ols_r, ols)[0, 1]:.2f} | "
              f"{np.polyfit(ols_r, ols, 1)[0]:.2f} | {wall:.0f} |", flush=True)

    scale = tokens / K
    print(f"\nR stm: topic entropy {np.median(entropy_bits(beta_r)):.2f} bits; "
          f"full batch, {iters} iterations each\n")
    print("| start | init JSD to R | fit JSD to R (median) | topic entropy (bits) | "
          "largest topic share | rating OLS corr | slope | fit s |")
    print("|---|---|---|---|---|---|---|---|")
    run("a. spectral, gamma_shape 100", 100.0, spectral)
    run(f"b. spectral, gamma_shape {scale:.0f}", scale, spectral)
    run(f"c. R's topics, gamma_shape {scale:.0f}", scale, beta_r)
    run("d. R's topics, gamma_shape 100", 100.0, beta_r)
    spark.stop()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
