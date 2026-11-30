"""Structural topic model on poliblog5k: how a blog's political leaning and the
date of a post shift what it writes about.

The corpus is the one the R `stm` package uses for its own worked example (see
`data_poliblog.py`; downloaded from CRAN on first run, no R needed). The prevalence
model is the R vignette's `~ rating + s(day)`: an intercept, a Liberal indicator,
and a 10-column cubic B-spline of the day of the year, built here in numpy exactly as
R's `stm::s(day)` builds it (`splines::bs(day, df = 10)`), and handed to the
estimator as a covariate vector column. For a linear effect of the day no hand-built
basis is needed: `covariateFormula="~ C(rating) + day"` (the `formula` extra).

    python examples/stm_poliblog.py            # all 5,000 posts, K=20
    python examples/stm_poliblog.py --small    # 400 posts, a few iterations (tests)
"""
from __future__ import annotations

import argparse
import time

import numpy as np


# --8<-- [start:design]
def bspline_basis(x: np.ndarray, df: int = 10, degree: int = 3) -> np.ndarray:
    """R's `splines::bs(x, df)` (what `stm::s(x)` calls): a cubic B-spline basis
    without the intercept column, interior knots at the quantiles of `x`, boundary
    knots at its range. Returns (len(x), df)."""
    from scipy.interpolate import BSpline
    x = np.asarray(x, dtype=np.float64)
    n_inner = df - degree
    inner = np.quantile(x, np.linspace(0, 1, n_inner + 2)[1:-1])  # R's type-7 quantile
    lo, hi = x.min(), x.max()
    t = np.concatenate([[lo] * (degree + 1), inner, [hi] * (degree + 1)])
    B = BSpline.design_matrix(x, t, degree).toarray()
    return B[:, 1:]                                  # drop the first: intercept=FALSE


def prevalence_design(meta) -> tuple[np.ndarray, list[str]]:
    """The design matrix of `~ rating + s(day)` and its column names (R's names)."""
    liberal = (meta["rating"].to_numpy() == "Liberal").astype(np.float64)
    spline = bspline_basis(meta["day"].to_numpy())
    X = np.column_stack([np.ones(len(meta)), liberal, spline])
    names = ["(Intercept)", "ratingLiberal"] + [f"s(day){j}" for j in
                                                 range(1, spline.shape[1] + 1)]
    return X, names
# --8<-- [end:design]


def to_dataframe(spark, corpus, X):
    """One row per post: a SparseVector of word counts and a DenseVector of
    covariates (plus the raw metadata, for reading the results)."""
    from pyspark.ml.linalg import Vectors
    V = corpus.vocab_size
    rows = [(d, Vectors.sparse(V, idx.tolist(), cnt.tolist()),
             Vectors.dense(X[d].tolist()), str(corpus.meta["rating"][d]),
             int(corpus.meta["day"][d]))
            for d, (idx, cnt) in enumerate(corpus.docs)]
    return spark.createDataFrame(rows, ["doc_id", "features", "covariates",
                                        "rating", "day"])


def rating_effect(Gamma: np.ndarray, X: np.ndarray, names: list[str]) -> np.ndarray:
    """Per topic, the change in expected topic proportion when a post goes from
    Conservative to Liberal, other covariates held at each post's own values:
    mean_d [softmax(Gamma^T x_d with Liberal=1) - softmax(... Liberal=0)]."""
    j = names.index("ratingLiberal")
    lib, con = X.copy(), X.copy()
    lib[:, j], con[:, j] = 1.0, 0.0

    def mean_softmax(Z):
        E = Z @ Gamma
        E = np.exp(E - E.max(axis=1, keepdims=True))
        return (E / E.sum(axis=1, keepdims=True)).mean(axis=0)

    return mean_softmax(lib) - mean_softmax(con)


# --8<-- [start:fit]
def fit_stm(df, names, k=20, iters=60, seed=0):
    """Fit the STM: word counts in `features`, the design in `covariates`."""
    from spark_vi.mllib import OnlineSTMEstimator

    stm = OnlineSTMEstimator(
        k=k, maxIter=iters, seed=seed,
        featuresCol="features",
        covariatesCol="covariates", covariateNames=names,
        subsamplingRate=0.25,              # a quarter of the posts per iteration
        learningOffset=16.0, learningDecay=0.7,
        spectralInit=True,                 # anchor-word initialization of the topics
    )
    return stm.fit(df)
# --8<-- [end:fit]


# --8<-- [start:read]
def report(model, df, corpus, X, names):
    """Top words per topic, the topics rating shifts most, and one topic's mean
    proportion in each group of posts."""
    vocab = corpus.vocab
    top = {r.topic: [vocab[i] for i in r.termIndices]
           for r in model.describeTopics(maxTermsPerTopic=8).collect()}
    for k in sorted(top):
        print(f"topic {k:2d}: {' '.join(top[k])}")

    Gamma = model.result.global_params["Gamma"]          # (P, K); column 0 is the
    effect = rating_effect(Gamma, X, names)              # reference topic (eta = 0)
    print("\nrating effect (Liberal - Conservative) on expected topic proportion:")
    for k in np.argsort(effect)[::-1][:3].tolist() + np.argsort(effect)[:3].tolist():
        print(f"  topic {k:2d} {effect[k]:+.3f}  {' '.join(top[k][:5])}")

    scored = model.transform(df)                         # adds topicDistribution
    theta = np.array([r.topicDistribution.toArray() for r in
                      scored.orderBy("doc_id").select("topicDistribution").collect()])
    lib = corpus.meta["rating"].to_numpy() == "Liberal"
    k = int(np.argmax(np.abs(effect)))
    print(f"\ntopic {k}: mean proportion {theta[lib, k].mean():.3f} in Liberal posts, "
          f"{theta[~lib, k].mean():.3f} in Conservative posts")
# --8<-- [end:read]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--small", action="store_true",
                    help="400 documents and 5 iterations, for a quick check")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--iters", type=int, default=None,
                    help="SVI iterations (default 60, or 5 with --small)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from pyspark.sql import SparkSession
    from data_poliblog import load_poliblog

    n_docs = 400 if args.small else None
    iters = args.iters or (5 if args.small else 60)
    corpus = load_poliblog(n_docs)
    X, names = prevalence_design(corpus.meta)

    spark = (SparkSession.builder.master("local[*]").appName("spark-vi STM poliblog")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    df = to_dataframe(spark, corpus, X).cache()

    t0 = time.time()
    model = fit_stm(df, names, k=args.k, iters=iters, seed=args.seed)
    print(f"fit: {len(corpus.docs)} documents, K={args.k}, {iters} iterations, "
          f"{time.time() - t0:.0f} s")
    report(model, df, corpus, X, names)
    spark.stop()


if __name__ == "__main__":
    main()
