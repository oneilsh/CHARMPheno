"""Fit spark-vi's STM on poliblog5k and compare it with R's `stm` (see README.md).

    Rscript fit_r_stm.R r_out                          # the R side first
    python compare.py r_out                            # spark-vi SVI fit vs R
    python compare.py r_out --subsample 1.0 --iters 40 --label full-batch
    python compare.py r_out --candidate r_lda          # R vs R (another init)
    python compare.py r_out/sparkvi-svi.npz --candidate r_out/sparkvi-seed1.npz

The first argument is the reference fit, the optional `--candidate` the one compared
with it; each is an R output directory (from `fit_r_stm.R`) or a saved spark-vi fit
(`sparkvi-<label>.npz`, written by every spark-vi run here). Without `--candidate`,
spark-vi's OnlineSTMEstimator is fitted with the same K, prevalence design
(`~ rating + s(day)`: the same B-spline basis, checked against R's model matrix) and
spectral initialization, and saved next to the reference.

Reported, for the two fits:

- topic alignment: Jensen-Shannon divergence (base 2, so in [0, 1]) between the
  topic-word distributions, topics paired by a minimum-cost one-to-one matching;
  and the overlap of the matched topics' top-10 words;
- the rating effect on matched topics, estimated the same way for both: the OLS
  coefficient of ratingLiberal when each topic's document proportions are regressed
  on the design (R's `estimateEffect(..., uncertainty = "None")` point estimate);
- the prior-level rating effect implied by each fit's Gamma;
- wall time.

Prints a Markdown summary and writes the numbers to `compare-<label>.json` next to
the reference.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples"))

from data_poliblog import STM_VERSION, load_poliblog          # noqa: E402
from stm_poliblog import prevalence_design, rating_effect, to_dataframe  # noqa: E402


def jsd_matrix(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence (base 2) between the rows of P and Q."""
    out = np.empty((P.shape[0], Q.shape[0]))
    eps = 1e-300
    for i, p in enumerate(P):
        M = 0.5 * (p[None, :] + Q)
        kl_p = np.sum(p * (np.log2(p + eps) - np.log2(M + eps)), axis=1)
        kl_q = np.sum(Q * (np.log2(Q + eps) - np.log2(M + eps)), axis=1)
        out[i] = 0.5 * (kl_p + kl_q)
    return out


def ols_coef(theta: np.ndarray, X: np.ndarray, j: int) -> np.ndarray:
    """Per topic, the OLS coefficient of design column j in theta_k ~ X."""
    coef, *_ = np.linalg.lstsq(X, theta, rcond=None)
    return coef[j]


def entropy_bits(beta: np.ndarray) -> np.ndarray:
    return -np.sum(beta * np.log2(np.where(beta > 0, beta, 1.0)), axis=1)


def load_fit(path: Path, P: int) -> dict:
    """A fit as {name, beta (K,V), theta (D,K), Gamma (P,K), wall, info}."""
    if path.is_dir():                                   # R output directory
        info = json.loads((path / "r_fit.json").read_text())
        K = int(info["K"])
        gamma = np.loadtxt(path / "gamma.csv", delimiter=",", skiprows=1,
                           usecols=range(1, K))
        return {
            "name": f"R stm ({info['init']} init)",
            "beta": np.loadtxt(path / "beta.csv", delimiter=","),
            "theta": np.loadtxt(path / "theta.csv", delimiter=","),
            "Gamma": np.column_stack([gamma, np.zeros(P)]),  # topic K: R's reference
            "wall": float(info["wall_seconds"]),
            "info": {k: info[k] for k in ("r_version", "stm_version", "init",
                                          "em_iterations", "converged")},
        }
    z = np.load(path, allow_pickle=False)
    info = json.loads(str(z["info"]))
    return {"name": f"spark-vi ({info['label']})", "beta": z["beta"],
            "theta": z["theta"], "Gamma": z["Gamma"], "wall": info["wall_seconds"],
            "info": info}


def spectral_scale(arg: str | None, corpus, K: int) -> float | None:
    """The spectralScale Param: None (unset: the stage passes the corpus size, so
    tokens / K), 'corpus' (the same, set explicitly), 'legacy' (100, approximately
    the start before 0.2.0), or a number."""
    if arg is None:
        return None
    if arg == "corpus":
        return float(sum(n.sum() for _, n in corpus.docs)) / K
    if arg == "legacy":
        return 100.0
    return float(arg)


def fit_spark_vi(corpus, X, names, K, args, save_to: Path) -> dict:
    import pyspark
    from pyspark.sql import SparkSession

    import spark_vi
    from spark_vi.mllib import OnlineSTMEstimator

    spark = (SparkSession.builder.master("local[*]").appName("stm R comparison")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    df = to_dataframe(spark, corpus, X).cache()
    df.count()
    # Only the options given are set, so every other Param is the stage's default.
    opts = {}
    if args.estimate_global_scale:
        opts["estimateGlobalScale"] = True
    if args.sigma_pin is not None:
        opts["sigmaDiagonalPin"] = args.sigma_pin
    if args.estimate_sigma_diagonal:
        opts["estimateSigmaDiagonal"] = True
    if args.unit_diagonal:
        opts["estimateSigmaDiagonal"] = False
    if args.sigma_init is not None:
        opts["sigmaInit"] = args.sigma_init
    if args.gamma_prior is not None:
        opts["gammaPrior"] = args.gamma_prior
    if args.reference_index is not None:
        opts["referenceTopicIndex"] = args.reference_index
    scale = spectral_scale(args.spectral_scale, corpus, K)
    if scale is not None:
        opts["spectralScale"] = scale
    stm = OnlineSTMEstimator(
        k=K, maxIter=args.iters, seed=args.seed, covariatesCol="covariates",
        covariateNames=names, subsamplingRate=args.subsample,
        learningOffset=16.0, learningDecay=0.7, spectralInit=True, **opts)
    t0 = time.time()
    model = stm.fit(df)
    wall = time.time() - t0
    gp = model.result.global_params
    beta = gp["lambda"] / gp["lambda"].sum(axis=1, keepdims=True)
    theta = np.array([r.topicDistribution.toArray() for r in
                      model.transform(df).orderBy("doc_id")
                      .select("topicDistribution").collect()])
    info = {"label": args.label, "iterations": args.iters,
            "subsampling_rate": args.subsample, "learning_offset": 16.0,
            "learning_decay": 0.7, "seed": args.seed, "wall_seconds": wall,
            "stage_options": opts,
            "stm_hardening": model.result.metadata.get("stm_hardening"),
            "sigma_diag_median": float(np.median(np.diag(gp["Sigma"]))),
            "spark_vi": spark_vi.__version__, "pyspark": pyspark.__version__,
            "python": platform.python_version(), "local_cores":
            spark.sparkContext.defaultParallelism,
            "elbo_last5": [float(e) for e in model.result.elbo_trace[-5:]]}
    spark.stop()
    np.savez(save_to, beta=beta, theta=theta, Gamma=gp["Gamma"], Sigma=gp["Sigma"],
             info=json.dumps(info))
    return {"name": f"spark-vi ({args.label})", "beta": beta, "theta": theta,
            "Gamma": gp["Gamma"], "wall": wall, "info": info}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path,
                    help="R output directory, or a saved spark-vi fit (.npz)")
    ap.add_argument("--candidate", type=Path, default=None,
                    help="the fit to compare with it; default: fit spark-vi now")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--subsample", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="svi")
    ap.add_argument("--estimate-global-scale", action="store_true",
                    help="estimate one global scale c of Sigma = c R instead of "
                         "pinning the diagonal at 1 (R's stm estimates Sigma freely)")
    ap.add_argument("--sigma-pin", type=float, default=None,
                    help="the constant Sigma's diagonal is pinned to (sigmaDiagonalPin)")
    ap.add_argument("--estimate-sigma-diagonal", action="store_true",
                    help="set estimateSigmaDiagonal=True explicitly: Sigma a free "
                         "covariance, as R's stm (the stage's default since 0.2.0)")
    ap.add_argument("--unit-diagonal", action="store_true",
                    help="estimateSigmaDiagonal=False: Sigma a unit-diagonal "
                         "correlation (the default before 0.2.0)")
    ap.add_argument("--sigma-init", type=float, default=None,
                    help="sigmaInit: Sigma's start (unset: 20 I under the free "
                         "covariance, as R)")
    ap.add_argument("--gamma-prior", default=None, choices=["pooled", "ridge"],
                    help="gammaPrior (unset: 'pooled', R's)")
    ap.add_argument("--reference-index", type=int, default=None,
                    help="referenceTopicIndex (unset: the last topic, as R)")
    ap.add_argument("--spectral-scale", default=None,
                    help="spectralScale: 'corpus' (tokens / K), 'legacy' (100, the "
                         "scale before 0.2.0) or a number; default unset (the stage "
                         "uses the corpus's tokens / K)")
    args = ap.parse_args(argv)
    from scipy.optimize import linear_sum_assignment

    corpus = load_poliblog()
    X, names = prevalence_design(corpus.meta)
    out_dir = args.reference if args.reference.is_dir() else args.reference.parent
    design_diff = None
    if args.reference.is_dir():
        r_info = json.loads((args.reference / "r_fit.json").read_text())
        if r_info["stm_version"] != STM_VERSION:
            print(f"note: R stm {r_info['stm_version']}, loader pins {STM_VERSION}")
        X_r = np.loadtxt(args.reference / "design.csv", delimiter=",", skiprows=1)
        design_diff = float(np.abs(X - X_r).max())
        print(f"design matrix vs R's model.matrix: max |diff| = {design_diff:.2e}")

    ref = load_fit(args.reference, len(names))
    K = ref["beta"].shape[0]
    cand = (load_fit(args.candidate, len(names)) if args.candidate is not None else
            fit_spark_vi(corpus, X, names, K, args, out_dir / f"sparkvi-{args.label}.npz"))

    # --- topic alignment -----------------------------------------------------------
    J = jsd_matrix(ref["beta"], cand["beta"])
    rows, cols = linear_sum_assignment(J)         # rows = reference topics, in order
    matched = J[rows, cols]
    off = np.array([J[i, j] for i in range(K) for j in range(K) if cols[i] != j])

    def top(b, k, n=10):
        return set(np.argsort(b[k])[::-1][:n].tolist())
    overlap = np.array([len(top(ref["beta"], i) & top(cand["beta"], j)) / 10
                        for i, j in zip(rows, cols)])

    # --- rating effect ---------------------------------------------------------------
    jl = names.index("ratingLiberal")
    ols_a = ols_coef(ref["theta"], X, jl)
    ols_b = ols_coef(cand["theta"], X, jl)[cols]  # reordered to the reference topics
    prior_a = rating_effect(ref["Gamma"], X, names)
    prior_b = rating_effect(cand["Gamma"], X, names)[cols]
    big = np.abs(ols_a) >= 0.01
    res = {
        "label": args.label, "reference": ref["name"], "candidate": cand["name"],
        "reference_info": ref["info"], "candidate_info": cand["info"],
        "K": K, "documents": len(corpus.docs), "vocab": corpus.vocab_size,
        "design_max_abs_diff": design_diff,
        "wall_seconds": {"reference": ref["wall"], "candidate": cand["wall"]},
        "jsd_matched": {"min": float(matched.min()), "median": float(np.median(matched)),
                        "mean": float(matched.mean()), "max": float(matched.max())},
        "jsd_unmatched_median": float(np.median(off)),
        "matched_below": {str(t): int((matched < t).sum()) for t in (0.1, 0.2, 0.3)},
        "top10_overlap_median": float(np.median(overlap)),
        "topic_entropy_bits_median": {
            "reference": float(np.median(entropy_bits(ref["beta"]))),
            "candidate": float(np.median(entropy_bits(cand["beta"])))},
        "theta_max_median": {"reference": float(np.median(ref["theta"].max(axis=1))),
                             "candidate": float(np.median(cand["theta"].max(axis=1)))},
        "rating_ols_corr": float(np.corrcoef(ols_a, ols_b)[0, 1]),
        "rating_ols_slope": float(np.polyfit(ols_a, ols_b, 1)[0]),
        "rating_ols_sign_agree": [int((np.sign(ols_a) == np.sign(ols_b)).sum()), K],
        "rating_ols_sign_agree_big": [int((np.sign(ols_a[big]) == np.sign(ols_b[big]))
                                          .sum()), int(big.sum())],
        "rating_prior_corr": float(np.corrcoef(prior_a, prior_b)[0, 1]),
        "per_topic": [
            {"ref_topic": int(i), "cand_topic": int(j), "jsd": float(J[i, j]),
             "top10_overlap": float(o), "ols_ref": float(a), "ols_cand": float(b),
             "prior_ref": float(c), "prior_cand": float(d),
             "ref_words": [corpus.vocab[w] for w in np.argsort(ref["beta"][i])[::-1][:6]],
             "cand_words": [corpus.vocab[w] for w in
                            np.argsort(cand["beta"][j])[::-1][:6]]}
            for i, j, o, a, b, c, d in zip(rows, cols, overlap, ols_a, ols_b,
                                           prior_a, prior_b)],
    }
    if args.reference.is_dir():
        eff_r = np.loadtxt(args.reference / "effect.csv", delimiter=",", skiprows=1,
                           usecols=1)
        res["r_estimateEffect_vs_ols_max_abs_diff"] = float(np.abs(eff_r - ols_a).max())
    out = out_dir / f"compare-{args.label}.json"
    out.write_text(json.dumps(res, indent=1))

    print(f"\n## {args.label}: {ref['name']} vs {cand['name']}, K={K}\n")
    print(f"wall time: {ref['wall']:.0f} s vs {cand['wall']:.0f} s")
    m = res["jsd_matched"]
    mb = res["matched_below"]
    print(f"matched JSD: median {m['median']:.3f}, mean {m['mean']:.3f}, "
          f"min {m['min']:.3f}, max {m['max']:.3f}; unmatched pairs median "
          f"{res['jsd_unmatched_median']:.3f}; matched < 0.1 / 0.2 / 0.3: "
          f"{mb['0.1']} / {mb['0.2']} / {mb['0.3']} of {K}; top-10 word overlap median "
          f"{res['top10_overlap_median']:.1f}")
    e, t = res["topic_entropy_bits_median"], res["theta_max_median"]
    print(f"topic entropy (bits, median): {e['reference']:.2f} vs {e['candidate']:.2f}; "
          f"largest topic share per document (median): {t['reference']:.2f} vs "
          f"{t['candidate']:.2f}")
    sa, sb = res["rating_ols_sign_agree"], res["rating_ols_sign_agree_big"]
    print(f"rating effect (OLS on theta): corr {res['rating_ols_corr']:.2f}, slope "
          f"{res['rating_ols_slope']:.2f}, sign agrees on {sa[0]}/{sa[1]} topics, "
          f"{sb[0]}/{sb[1]} with |reference effect| >= 0.01; prior-level corr "
          f"{res['rating_prior_corr']:.2f}")
    print("\n| ref topic | cand topic | JSD | reference top words | candidate top words "
          "| rating OLS (ref) | rating OLS (cand) |")
    print("|---|---|---|---|---|---|---|")
    for t in sorted(res["per_topic"], key=lambda t: t["jsd"]):
        print(f"| {t['ref_topic']} | {t['cand_topic']} | {t['jsd']:.3f} | "
              f"{' '.join(t['ref_words'])} | {' '.join(t['cand_words'])} | "
              f"{t['ols_ref']:+.3f} | {t['ols_cand']:+.3f} |")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
