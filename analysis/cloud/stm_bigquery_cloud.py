"""STM (prevalence-only) fit driver — analogous to lda_bigquery_cloud.py.

Loads corpus + covariates from caches (or rebuilds from BQ), broadcast-joins
by person_id, fits spark-vi's OnlineSTMEstimator on the pre-built covariate
column, and saves the fitted VIResult (the run dir) with corpus_manifest +
covariate_manifest in its metadata.

Decision context: docs/superpowers/specs/2026-05-29-stm-prevalence-design.md
                  docs/decisions/0025-charmpheno-covariate-sidecar-parquet.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from pyspark.sql import functions as F

from _driver_common import _phase, configure_logging, make_spark_session
from _corpus_load import load_or_build_corpus
from _covariates_load import (
    load_or_build_covariates,
    covariate_key_cols,
    validate_label_not_covariate,
)


def _make_topic_evolution_logger(top_n, every_n, idx_to_cid, name_by_id,
                                 topic_labels=None):
    """Build an on_iteration callback that prints top-N tokens per topic.

    STM analogue of the LDA driver's `_make_topic_evolution_logger`. STM's
    global_params carries the same (K, V) "lambda" topic-word variational
    parameter, so the topic-word distribution, Σλ_k, E[β_k] and peak are
    derived identically — but STM has NO per-topic Dirichlet α (its
    document-topic prior is logistic-normal, Γ/Σ), so the α column is dropped.

    When the model is gated, `topic_labels` (the length-K block names from the
    TopicBlockPartition) prefixes each line with its block, so background vs.
    foreground topics are distinguishable as they evolve. The framework calls
    this after each iteration as `(iter_num, global_params, elbo_trace)`;
    domain context rides in via closure capture (same pattern as LDA), and the
    runner wraps the call in try/except so a logging slip can't kill the fit.
    """
    from spark_vi.models.topic.diagnostics import topic_word_summary

    def _on_iter(iter_num: int, global_params: dict, _: list[float]) -> None:
        if every_n <= 0 or iter_num % every_n != 0:
            return
        lam = global_params["lambda"]                          # (K, V)
        s = topic_word_summary(lam, top_n)
        # Heaviest topics first; printed k is the native (stable) index.
        order = np.argsort(s["row_sums"])[::-1]
        print(f"[driver]   --- topics @ iter {iter_num} ---", flush=True)
        for k in order:
            ki = int(k)
            terms = ", ".join(
                f"{name_by_id.get(idx_to_cid[int(j)], '?')[:24]}({p:.3f})"
                for j, p in zip(s["top_indices"][ki], s["top_probs"][ki])
            )
            blk = (f" [{topic_labels[ki]:>10.10}]"
                   if topic_labels is not None else "")
            print(
                f"[driver]    topic {ki:>2}{blk}  "
                f"E[β]={s['mass_fraction'][ki]:.4f}  Σλ={s['row_sums'][ki]:.3g}  "
                f"peak={s['peak'][ki]:.3f}  | {terms}",
                flush=True,
            )
    return _on_iter


def _extract_categorical_levels(
    model_spec,
    categorical_cols: list[str],
) -> dict[str, dict]:
    """Extract {var: {"levels": [...], "reference": "..."}} from a formulaic ModelSpec.

    Uses encoder_state (formulaic >= 0.5) to read the full category list and
    derive the reference (dropped) level for treatment-coded contrasts.  With
    TreatmentContrasts the reference is the first sorted category when the base
    is UNSET, or the explicit base value otherwise.

    Returns an empty dict for any variable whose info cannot be recovered, so
    the caller degrades gracefully rather than raising.

    Mirrors analysis/local/fit_stm_local._extract_categorical_levels exactly.
    """
    result: dict[str, dict] = {}
    if model_spec is None:
        return result

    encoder_state = getattr(model_spec, "encoder_state", None) or {}
    for factor_key, state_tuple in encoder_state.items():
        if not (isinstance(state_tuple, tuple) and len(state_tuple) == 2):
            continue
        kind, state_dict = state_tuple
        if not (hasattr(kind, "value") and kind.value == "categorical"):
            continue
        categories = state_dict.get("categories") if isinstance(state_dict, dict) else None
        if not categories:
            continue
        categories = list(categories)

        import re as _re
        m = _re.match(r"^C\(\s*([^,)\s]+)", factor_key)
        var = m.group(1) if m else factor_key

        reference = ""
        contrasts_state = state_dict.get("contrasts") if isinstance(state_dict, dict) else None
        if contrasts_state is not None:
            try:
                c = contrasts_state.contrasts
                base = getattr(c, "base", None)
                if base is None or "UNSET" in str(base):
                    reference = categories[0]
                else:
                    reference = str(base)
            except Exception:
                reference = categories[0] if categories else ""

        result[var] = {"levels": categories, "reference": reference}

    return result


def build_topic_block_partition(*, group_var, background_k, foreground_arg, K):
    """Build a TopicBlockPartition from CLI args, or None when gating is off.

    foreground_arg is 'label:size,label:size'. Asserts background_k + sum(sizes)
    == K so a misconfigured partition fails before the (expensive) fit.
    """
    if background_k is None and foreground_arg is None:
        return None
    if background_k is None or foreground_arg is None:
        raise ValueError("--background-k and --foreground must be set together.")
    from spark_vi.models.topic.partition import TopicBlockPartition
    fg = []
    for piece in foreground_arg.split(","):
        label, _, size = piece.partition(":")
        fg.append((label.strip(), int(size)))
    part = TopicBlockPartition(group_var=group_var, background_k=int(background_k),
                               foreground=tuple(fg))
    if part.K != K:
        raise ValueError(
            f"gating partition K ({part.K}) != --K ({K}); "
            f"background_k + sum(foreground sizes) must equal --K.")
    return part


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STM fit driver (prevalence-only)")
    # Mirror LDA driver flags for shared params.
    p.add_argument("--cdr", required=True,
                   help="Fully-qualified BQ dataset '<project>.<dataset>'.")
    p.add_argument("--billing", required=True,
                   help="GCP billing project for BQ jobs.")
    p.add_argument("--source-table", default="condition_era",
                   choices=("condition_occurrence", "condition_era"),
                   help="OMOP fact table to read (default: condition_era).")
    p.add_argument("--cohort", default=None,
                   help="Optional cohort filter name (e.g. first_cancer_year).")
    p.add_argument("--prior-obs-days", type=int, default=365,
                   help="Prior-observation lookback (days) for the cohort index "
                        "date. 365 (default) requires a year of pre-index "
                        "coverage; 0 drops the lookback, admitting prevalent "
                        "cases. Keys the corpus + covariate caches.")
    p.add_argument("--person-mod", type=int, default=10,
                   help="Deterministic person sample: keep MOD(person_id, N)==0.")
    p.add_argument("--vocab-size", type=int, default=10_000,
                   help="Maximum vocabulary size after top-K pruning.")
    p.add_argument("--min-df", type=int, default=20,
                   help="Minimum document frequency for vocabulary inclusion.")
    p.add_argument("--min-patient-count", type=int, default=20,
                   help="Minimum patient count for vocabulary inclusion.")
    p.add_argument("--doc-spec", default="patient_year",
                   help="Document granularity spec name (default: patient_year).")
    p.add_argument("--doc-min-length", type=int, default=20,
                   help="Minimum document token count (shorter docs dropped).")
    p.add_argument("--cache-uri", default=None,
                   help="GCS/HDFS URI prefix for the corpus + covariates caches.")
    # STM-specific flags.
    p.add_argument("--K", type=int, default=40,
                   help="Number of latent topics.")
    p.add_argument("--max-iter", type=int, default=20,
                   help="Maximum number of SVI iterations.")
    p.add_argument("--save-interval", type=int, default=5,
                   help="Checkpoint interval in iterations (requires --cache-uri).")
    p.add_argument("--print-topics-every", type=int, default=10,
                   help="Print top-N tokens per topic every N SVI iterations "
                        "(0 disables). Gated runs prefix each topic with its "
                        "background/foreground block label.")
    p.add_argument("--covariate-formula", required=True,
                   help="R-style prevalence formula, e.g. '~ C(sex) + age'. Required.")
    p.add_argument("--categorical-cols", required=True,
                   help="Comma-separated categorical column names in the formula.")
    p.add_argument("--continuous-cols", required=True,
                   help="Comma-separated continuous column names in the formula.")
    p.add_argument("--sigma-init", type=float, default=None,
                   help="Initial diagonal Sigma for the topic-covariate prior. Unset "
                        "(default): spark-vi's start, 20 for a non-gated free covariance "
                        "(R's stm) and 1 otherwise.")
    p.add_argument("--sigma-ridge", type=float, default=1e-6,
                   help="Ridge regularisation added to Sigma diagonal.")
    p.add_argument("--min-pair-support", type=int, default=1,
                   help="Minimum co-activating documents for a cross-topic correlation "
                        "entry to be estimated; thinner (unsupported) pairs are lazy-kept "
                        "at their current value, not completed (block-wise unit-diagonal "
                        "correlation M-step, ADR 0027/0034).")
    p.add_argument("--reference-topic", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="K-1 reference parameterization (default on, insight 0030; "
                        "--no-reference-topic to disable).")
    p.add_argument("--estimate-sigma-diagonal", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Sigma model. Unset (default): spark-vi decides, a free "
                        "covariance as R's stm unless --estimate-global-scale or a "
                        "--sigma-diagonal-pin other than 1 asks for a correlation-based "
                        "model. --no-estimate-sigma-diagonal: the unit-diagonal "
                        "correlation (ADR 0034; this driver's default before spark-vi "
                        "0.2.0).")
    p.add_argument("--estimate-global-scale", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Pooled global η-variance scale τ² (Σ=τ²·R); A1 softmax-temperature. "
                        "Mutually exclusive with --estimate-sigma-diagonal.")
    p.add_argument("--global-scale-step-cap", type=float, default=1.2,
                   help="Trust-region cap on the per-iteration multiplicative change of τ² "
                        "(heuristic damping guard against the τ-β sharpening ratchet).")
    p.add_argument("--gated-sigma", choices=["factored", "pairwise"], default="factored",
                   help="Sigma M-step of a gated fit (spark-vi gatedSigma): 'factored' "
                        "(default), the maximum-likelihood covariance of the documents' "
                        "allowed sets, positive definite on each; 'pairwise', each entry "
                        "from the documents sharing its pair (before spark-vi 0.2.0; can "
                        "leave an allowed set's Sigma indefinite).")
    p.add_argument("--sigma-diagonal-pin", type=float, default=1.0,
                   help="Pin Sigma_ii to this constant generative scale c (Sigma = c*R); "
                        "default 1.0 = the standard unit-diagonal pin. Set to a calibrated "
                        "c* (ADR 0036) to (re)fit at that scale. Mutually exclusive with "
                        "--estimate-sigma-diagonal / --estimate-global-scale (enforced by OnlineSTM).")
    p.add_argument("--spectral-init", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Anchor-word spectral beta seed (default on, insight 0030; "
                        "--no-spectral-init to disable).")
    p.add_argument("--spectral-method", choices=["auto", "dense", "scalable"],
                   default="auto",
                   help="Spectral-init co-occurrence method (ADR 0037): 'auto' (default; "
                        "dense below the ~10k-vocab threshold, scalable at/above it, with "
                        "a warning on switch), 'dense' (exact V×V on the driver), or "
                        "'scalable' (random-projection sketch for large vocabularies).")
    p.add_argument("--spectral-d", type=int, default=None,
                   help="Scalable projection dimension (default ~1000 per Mimno/Arora).")
    p.add_argument("--spectral-min-doc-freq", type=int, default=5,
                   help="Scalable absolute document-frequency floor for anchor candidates.")
    p.add_argument("--lbfgs-max-iter", type=int, default=50,
                   help="Max iterations for the per-doc L-BFGS optimiser.")
    p.add_argument("--lbfgs-tol", type=float, default=1e-4,
                   help="Convergence tolerance for the per-doc L-BFGS optimiser.")
    # Mini-batch SVI step-size flags (Robbins-Monro schedule).
    p.add_argument("--subsampling-rate", type=float, default=0.2,
                   help="Mini-batch fraction per SVI iteration (0, 1].")
    p.add_argument("--tau0", type=float, default=64.0,
                   help="Robbins-Monro delay parameter rho_t=(tau0+t)^-kappa.")
    p.add_argument("--kappa", type=float, default=0.7,
                   help="Robbins-Monro decay exponent (0.5, 1] for convergence.")
    p.add_argument("--random-seed", type=int, default=None,
                   help="Optional random seed for reproducibility (best-effort).")
    p.add_argument("--out-dir", required=True,
                   help="Output directory for the fitted STM (a VIResult checkpoint).")
    p.add_argument("--resume-from", default="",
                   help="Path to a previous STM run dir (its VIResult); empty "
                        "(default) = fresh fit. When set, the fit loads its "
                        "global_params + n_iterations and continues the SVI "
                        "schedule, so --max-iter is ADDITIONAL iterations on "
                        "top of the loaded count. Resume only with the same "
                        "corpus + covariate formula (shapes must match).")
    p.add_argument("--background-k", type=int, default=None,
                   help="Gating: size of the shared background topic block. "
                        "Set together with --foreground to enable background/"
                        "foreground gating; unset = canonical STM (no gating).")
    p.add_argument("--foreground", default=None,
                   help="Gating: per-group foreground block sizes as "
                        "'label:size,label:size' (e.g. 'cancer:10,dementia:10'). "
                        "The group labels are values of the gating column "
                        "(--group-var). background_k + sum(sizes) must equal --K.")
    p.add_argument("--group-var", default="source_cohort",
                   help="Gating: document column whose value selects a doc's "
                        "foreground block (default: source_cohort). Must NOT also "
                        "appear in --covariate-formula.")
    p.add_argument("--known-sex-only", action="store_true",
                   help="Restrict the covariate person set (and thus the fit "
                        "corpus, via the inner corpus⋈covariate join) to "
                        "persons with a decoded binary sex M/F, dropping "
                        "Unknown/other.")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    configure_logging()

    cat_cols = [c.strip() for c in args.categorical_cols.split(",") if c.strip()]
    cont_cols = [c.strip() for c in args.continuous_cols.split(",") if c.strip()]

    with make_spark_session(app_name="stm-fit") as spark:
        # --- Corpus load ---
        from charmpheno.omop import doc_spec_from_cli

        doc_spec = doc_spec_from_cli(args.doc_spec, min_doc_length=args.doc_min_length)

        with _phase("corpus load"):
            bow_df, vocab_map, name_by_id = load_or_build_corpus(
                spark,
                doc_spec=doc_spec, cdr=args.cdr, billing=args.billing,
                source_table=args.source_table, person_mod=args.person_mod,
                vocab_size=args.vocab_size, min_df=args.min_df,
                min_patient_count=args.min_patient_count,
                cache_uri=args.cache_uri, cohort=args.cohort,
                prior_obs_days=args.prior_obs_days,
                length_report_group_col=args.group_var,
            )

        # Build the gating partition first (None when --background-k/--foreground unset).
        partition = build_topic_block_partition(
            group_var=args.group_var, background_k=args.background_k,
            foreground_arg=args.foreground, K=args.K)
        gated = partition is not None
        if gated and args.group_var != "source_cohort":
            raise SystemExit(
                f"--group-var {args.group_var!r} is not a materializable group "
                f"column; only 'source_cohort' (from the combined-cohort "
                f"patient_cohort doc-spec) is supported today.")

        # The gating/label key is a pure per-document label, never a covariate
        # (moved out of the formula). Forbid the overlap so per-(person, label)
        # sidecar rows can't carry disagreeing covariate vectors.
        validate_label_not_covariate(cat_cols, cont_cols, label=args.group_var)

        # A gated fit materializes the label from the doc-spec and keys the
        # covariate sidecar on (person_id, group) so the gated dashboard
        # prevalence can group by it; an ungated fit needs neither.
        need_source_cohort = gated
        if need_source_cohort:
            if doc_spec.name != "patient_cohort":
                raise SystemExit(
                    f"gating on {args.group_var!r} requires the combined-cohort "
                    f"doc-spec (patient_cohort); got {doc_spec.name!r}. Use the "
                    "cancer_or_dementia cohort, or drop gating.")
            # doc_id == "{group}:{person_id}"; recover the label.
            bow_df = bow_df.withColumn(
                args.group_var, F.split(F.col("doc_id"), ":").getItem(0))
            labels = bow_df.select("person_id", args.group_var).distinct()
            cov_key_cols = covariate_key_cols(gated=True, label=args.group_var)
            join_on = ["person_id", args.group_var]
        else:
            labels = None
            cov_key_cols = covariate_key_cols(gated=False)
            join_on = "person_id"

        if partition is not None:
            # Zero-doc foreground block is a config error; a thin block is a warning.
            present = {r[args.group_var] for r in
                       bow_df.select(args.group_var).distinct().collect()}
            counts = {r[args.group_var]: r["count"] for r in
                      bow_df.groupBy(args.group_var).count().collect()}
            for g in partition.groups:
                if g not in present:
                    raise SystemExit(
                        f"gating group {g!r} has zero documents ({args.group_var} "
                        f"values present: {sorted(present)}). Fix --foreground "
                        f"labels to match the corpus.")
                if counts.get(g, 0) < 100:
                    print(f"[driver]   WARNING: foreground group {g!r} has only "
                          f"{counts.get(g, 0)} docs; its block may be unstable.",
                          flush=True)

        # --- Diagnostics: corpus doc counts + per-cohort breakdown ---
        # Answers "is the doc count right, or is the join dropping docs?" The
        # per-source_cohort split is the combined-cohort validation readout.
        with _phase("corpus doc-count diagnostics"):
            n_bow = bow_df.count()
            print(f"[driver]   corpus docs (pre-join) = {n_bow}", flush=True)
            if need_source_cohort:
                for r in (bow_df.groupBy(args.group_var).count()
                          .orderBy(args.group_var).collect()):
                    print(f"[driver]     {args.group_var}={r[args.group_var]}: "
                          f"{r['count']} docs", flush=True)
                pc = bow_df.select("person_id", args.group_var).distinct()
                n_persons = pc.select("person_id").distinct().count()
                n_comorbid = (pc.groupBy("person_id").count()
                              .where(F.col("count") > 1).count())
                print(f"[driver]   distinct persons = {n_persons}, "
                      f"comorbid (in both cohorts) = {n_comorbid}", flush=True)

        # --- Person table load (source of covariates) ---
        from charmpheno.omop import load_person_table

        with _phase("person table load"):
            person_df = load_person_table(
                spark=spark,
                cdr_dataset=args.cdr,
                billing_project=args.billing,
                person_sample_mod=args.person_mod,
                cohort=args.cohort,
                known_sex_only=args.known_sex_only,
            )
            if need_source_cohort:
                person_df = person_df.join(labels, on="person_id", how="inner")

        # --- Covariates load ---
        with _phase("covariates load"):
            cov_df, model_spec, covariate_names = load_or_build_covariates(
                spark,
                person_df=person_df,
                covariate_formula=args.covariate_formula,
                categorical_cols=cat_cols,
                continuous_cols=cont_cols,
                cdr=args.cdr,
                source_table=args.source_table,
                cohort=args.cohort,
                person_mod=args.person_mod,
                cache_uri=args.cache_uri,
                key_cols=cov_key_cols,
                prior_obs_days=args.prior_obs_days,
            )

        # --- Broadcast join: corpus + covariates by person_id ---
        with _phase("corpus + covariates join"):
            n_cov = cov_df.count()
            joined = bow_df.join(F.broadcast(cov_df), on=join_on, how="inner")
            n_joined = joined.count()
            dropped = n_bow - n_joined
            print(f"[driver]   covariate rows = {n_cov}", flush=True)
            if dropped > 0:
                print(f"[driver]   joined docs = {n_joined} (dropped {dropped} of "
                      f"{n_bow} corpus docs with no covariate match — usually a "
                      f"null sex/age that the formula NaN-drops)", flush=True)
            else:
                print(f"[driver]   joined docs = {n_joined} "
                      f"(all {n_bow} corpus docs matched)", flush=True)

        # --- Construct the STM Estimator (pre-built covariate column) and fit ---
        from spark_vi.mllib.topic.stm import OnlineSTMEstimator

        with _phase("STM fit"):
            # --save-interval is not wired to a checkpoint directory, as before the
            # MLlib-stage move (the old fit took save_interval but no directory, so
            # it never checkpointed); the run dir is written once, below.
            est = OnlineSTMEstimator(
                k=args.K,
                featuresCol="features",
                covariatesCol="covariates",
                covariateNames=covariate_names,
                maxIter=args.max_iter,
                subsamplingRate=args.subsampling_rate,
                learningOffset=args.tau0,
                learningDecay=args.kappa,
                sigmaInit=args.sigma_init,
                sigmaRidge=args.sigma_ridge,
                minPairSupport=args.min_pair_support,
                lbfgsMaxIter=args.lbfgs_max_iter,
                lbfgsTol=args.lbfgs_tol,
                seed=args.random_seed,
                referenceTopic=args.reference_topic,
                estimateSigmaDiagonal=args.estimate_sigma_diagonal,
                estimateGlobalScale=args.estimate_global_scale,
                globalScaleStepCap=args.global_scale_step_cap,
                sigmaDiagonalPin=args.sigma_diagonal_pin,
                gatedSigma=args.gated_sigma,
                spectralInit=args.spectral_init,
                spectralMethod=args.spectral_method,
                spectralD=args.spectral_d,
                spectralMinDocFreq=args.spectral_min_doc_freq,
                topicBlocks=partition,
                docGroupCol=(args.group_var if partition is not None else ""),
                resumeFrom=(args.resume_from or ""),
            )
            # Periodic top-terms logger (additive to the engine's per-iter
            # Γ/Σ diagnostics). Gated runs get per-topic block labels.
            on_iter = None
            if args.print_topics_every > 0:
                idx_to_cid = {idx: cid for cid, idx in vocab_map.items()}
                topic_labels = (partition.topic_labels()
                                if partition is not None else None)
                on_iter = _make_topic_evolution_logger(
                    top_n=8, every_n=args.print_topics_every,
                    idx_to_cid=idx_to_cid, name_by_id=name_by_id,
                    topic_labels=topic_labels,
                )
            est.setOnIteration(on_iter)
            stm_model = est.fit(joined)
        # The run dir's metadata lives in the fitted VIResult (written below as
        # <out>/manifest.json, the layout build_dashboard_cloud and --resume-from
        # read).
        result_md = stm_model.result.metadata

        # --- Augment the result metadata with corpus_manifest + covariate_manifest ---
        with _phase("augment metadata"):
            # Build an index-ordered vocab list (matching LDA's layout so that
            # build_dashboard_cloud.py can read result.metadata["vocab"] uniformly).
            vocab_list: list = [None] * len(vocab_map)
            for cid, idx in vocab_map.items():
                vocab_list[idx] = cid
            result_md.setdefault("corpus_manifest", {
                "cdr": args.cdr,
                "source_table": args.source_table,
                "cohort": args.cohort,
                "prior_obs_days": args.prior_obs_days,
                "person_mod": args.person_mod,
                "doc_spec": doc_spec.manifest(),
                "vocab_size": len(vocab_map),
                # Keep nested copies for manifest self-containment (same dual
                # storage as lda_bigquery_cloud.py).
                "vocab": vocab_list,
                "name_by_id": name_by_id,
                "topic_block_spec": (partition.to_dict() if partition is not None else None),
            })
            # Top-level vocab + name_by_id mirror LDA's VIResult metadata layout
            # so build_dashboard_cloud.py can read them uniformly via
            # result.metadata.get("vocab") without knowing the model class.
            result_md["vocab"] = vocab_list
            result_md["name_by_id"] = name_by_id
            result_md["covariate_manifest"] = {
                "covariate_formula": args.covariate_formula,
                "categorical_cols": cat_cols,
                "continuous_cols": cont_cols,
                "covariate_names": covariate_names,
                # Bundle consumers prefer covariate_names for display labels.
                # categorical_levels lets build_dashboard_cloud write accurate
                # reference levels in covariate_schema.json without the ModelSpec
                # (the run dir holds none: the covariate cache keeps its own).
                # Mirrors the local fitter.
                "categorical_levels": _extract_categorical_levels(
                    model_spec, cat_cols,
                ),
            }
            result_md["model_class"] = "stm"

        with _phase("concentration readout"):
            if partition is not None:
                try:
                    from spark_vi.mllib.topic.stm import corpus_concentration_stm_rdd
                    from spark_vi.mllib.topic._common import _vector_to_stm_document
                    doc_rdd = joined.rdd.map(lambda row: _vector_to_stm_document(
                        row, features_col="features", covariates_col="covariates",
                        group_col=args.group_var))
                    # The reference the fit pinned (the last background topic
                    # since spark-vi 0.2.0; topic 0 before), as its stm_hardening
                    # metadata records it.
                    reference_id = result_md.get("stm_hardening", {}).get("reference_index")
                    conc = corpus_concentration_stm_rdd(
                        doc_rdd, stm_model.result.global_params, partition, reference=reference_id)
                    result_md["concentration_readout"] = conc
                    print(f"[driver]   concentration readout: top_mass p50={conc['top_mass']['p50']:.3f} "
                          f"eff_topics p50={conc['eff_topics']['p50']:.1f} (n={conc['n_docs']})", flush=True)
                except Exception as exc:
                    print(f"[driver]   concentration readout failed ({exc}); omitted.", flush=True)
            else:
                print("[driver]   concentration readout skipped (non-gated STM: no partition).", flush=True)

        # --- Save ---
        with _phase("save"):
            # The run dir is the fitted VIResult (manifest.json and the params
            # directory it names: what build_dashboard_cloud, --resume-from and
            # run_experiment read, through load_result), plus correlation.npy (R from
            # Sigma, for consumers that want it without re-deriving) and
            # covariate_names.json beside the manifest. The MLlib stage layout
            # (OnlineSTMModel.save: metadata/ + result/) is the package's own format;
            # this driver keeps the checkpoint layout, as the LDA driver does.
            import json as _json

            from spark_vi.io import save_result
            from spark_vi.models.topic._linalg import topic_correlation
            out = Path(args.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            save_result(stm_model.result, out)
            np.save(out / "correlation.npy",
                    topic_correlation(stm_model.result.global_params["Sigma"]))
            (out / "covariate_names.json").write_text(_json.dumps(covariate_names))
            print(f"[driver]   saved the STM fit to {out}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
