"""End-to-end local: gated sim parquet -> OnlineSTM via the shim -> checkpoint.

Sibling of fit_lda_local.py for gated STM. Builds a local SparkSession, loads
the gated OMOP + person parquets, builds the patient_cohort BOW (doc_id =
"source_cohort:person_id") and the covariate DataFrame (~ C(sex) + age, keyed
per person), and fits OnlineSTMEstimator with a TopicBlockPartition + docGroupCol.
Saves the fitted VIResult checkpoint with full metadata + a covariates.parquet so
the local dashboard can compute masked prevalence offline.

source_cohort is the gating group label, NOT a covariate (it must not be in the
formula); it is materialized from doc_id, exactly as the cloud driver does.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from charmpheno.omop import doc_spec_from_cli, load_omop_parquet, to_bow_dataframe
from charmpheno.omop.covariates import build_patient_covariate_df
from spark_vi.models.topic.partition import TopicBlockPartition
from spark_vi.mllib.topic.stm import OnlineSTMEstimator

log = logging.getLogger(__name__)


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
    """
    result: dict[str, dict] = {}
    if model_spec is None:
        return result

    encoder_state = getattr(model_spec, "encoder_state", None) or {}
    for factor_key, state_tuple in encoder_state.items():
        if not (isinstance(state_tuple, tuple) and len(state_tuple) == 2):
            continue
        kind, state_dict = state_tuple
        # Only process categorical factors.
        if not (hasattr(kind, "value") and kind.value == "categorical"):
            continue
        categories = state_dict.get("categories") if isinstance(state_dict, dict) else None
        if not categories:
            continue
        categories = list(categories)

        # Derive the variable name: strip the C(...) wrapper if present.
        import re as _re
        m = _re.match(r"^C\(\s*([^,)\s]+)", factor_key)
        var = m.group(1) if m else factor_key

        # Derive the reference (dropped) level from the contrasts state.
        reference = ""
        contrasts_state = state_dict.get("contrasts") if isinstance(state_dict, dict) else None
        if contrasts_state is not None:
            try:
                c = contrasts_state.contrasts
                base = getattr(c, "base", None)
                # formulaic represents an unset base as a Sentinel with value
                # "UNSET". When unset, treatment coding drops the first sorted
                # category, which is categories[0].
                if base is None or "UNSET" in str(base):
                    reference = categories[0]
                else:
                    reference = str(base)
            except Exception:
                # Fall back to first category if introspection fails.
                reference = categories[0] if categories else ""

        result[var] = {"levels": categories, "reference": reference}

    return result


def _build_spark() -> SparkSession:
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    return (
        SparkSession.builder.master("local[2]")
        .appName("fit_stm_local")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.extraJavaOptions", "-Djava.security.manager=allow")
        .config("spark.executor.extraJavaOptions", "-Djava.security.manager=allow")
        .getOrCreate()
    )


def _parse_foreground(s):
    out = []
    for piece in s.split(","):
        g, _, k = piece.partition(":")
        out.append((g.strip(), int(k)))
    return tuple(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--omop", type=Path, required=True)
    p.add_argument("--person", type=Path, required=True)
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--background-k", type=int, required=True)
    p.add_argument("--foreground", required=True, help="'g:K,g:K'")
    p.add_argument("--group-var", default="source_cohort")
    p.add_argument("--covariate-formula", default="~ C(sex) + age")
    p.add_argument("--categorical-cols", default="sex")
    p.add_argument("--continuous-cols", default="age")
    p.add_argument("--max-iter", type=int, default=40)
    p.add_argument("--subsampling-rate", type=float, default=1.0)
    p.add_argument("--tau0", type=float, default=64.0)
    p.add_argument("--kappa", type=float, default=0.7)
    p.add_argument("--min-patient-count", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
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
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    foreground = _parse_foreground(args.foreground)
    partition = TopicBlockPartition(group_var=args.group_var,
                                    background_k=args.background_k,
                                    foreground=foreground)
    if partition.K != args.K:
        raise SystemExit(f"partition K {partition.K} != --K {args.K}")
    cat_cols = [c for c in args.categorical_cols.split(",") if c]
    cont_cols = [c for c in args.continuous_cols.split(",") if c]
    doc_spec = doc_spec_from_cli("patient_cohort", min_doc_length=None)

    # A session that already exists (a test's, a notebook's) belongs to its
    # creator: stop only the one this script starts.
    _owns_spark = SparkSession.getActiveSession() is None
    spark = _build_spark()
    try:
        omop = load_omop_parquet(str(args.omop), spark=spark)
        bow_df, vocab_map = to_bow_dataframe(omop, doc_spec=doc_spec)
        # source_cohort from doc_id (gating label; not a covariate).
        bow_df = bow_df.withColumn(
            "source_cohort", F.split(F.col("doc_id"), ":").getItem(0))

        person_df = spark.read.parquet(str(args.person))
        cov_df, model_spec, covariate_names = build_patient_covariate_df(
            person_df, covariate_formula=args.covariate_formula,
            categorical_cols=cat_cols, continuous_cols=cont_cols,
            key_cols=("person_id",))
        joined = bow_df.join(F.broadcast(cov_df), on="person_id", how="inner")

        est = OnlineSTMEstimator(
            k=args.K, featuresCol="features", covariatesCol="covariates",
            covariateNames=covariate_names, topicBlocks=partition,
            docGroupCol="source_cohort", seed=args.seed,
            maxIter=args.max_iter, subsamplingRate=args.subsampling_rate,
            learningOffset=args.tau0, learningDecay=args.kappa,
            minPairSupport=args.min_pair_support,
            referenceTopic=args.reference_topic,
            estimateSigmaDiagonal=args.estimate_sigma_diagonal,
            estimateGlobalScale=args.estimate_global_scale,
            globalScaleStepCap=args.global_scale_step_cap,
            sigmaDiagonalPin=args.sigma_diagonal_pin,
            spectralInit=args.spectral_init,
            spectralMethod=args.spectral_method,
            spectralD=args.spectral_d,
            spectralMinDocFreq=args.spectral_min_doc_freq)
        stm_model = est.fit(joined)
        # The checkpoint's metadata lives in the fitted VIResult (written below).
        model = stm_model.result

        # Concept names from the simulator's concept_name column.
        name_rows = (omop.select("concept_id", "concept_name")
                     .dropDuplicates(["concept_id"]).collect())
        name_by_id = {int(r["concept_id"]): r["concept_name"] for r in name_rows}
        vocab_list = [None] * len(vocab_map)
        for cid, idx in vocab_map.items():
            vocab_list[idx] = cid

        model.metadata["corpus_manifest"] = {
            "cdr": "local", "source_table": "condition_occurrence",
            "cohort": "gated_sim", "prior_obs_days": 0, "person_mod": 1,
            "doc_spec": doc_spec.manifest(), "vocab_size": len(vocab_map),
            "vocab": vocab_list, "name_by_id": name_by_id,
            "min_patient_count": args.min_patient_count,
            "topic_block_spec": partition.to_dict(),
        }
        model.metadata["vocab"] = vocab_list
        model.metadata["name_by_id"] = name_by_id
        model.metadata["covariate_manifest"] = {
            "covariate_formula": args.covariate_formula,
            "categorical_cols": cat_cols, "continuous_cols": cont_cols,
            "covariate_names": covariate_names,
            "categorical_levels": _extract_categorical_levels(
                model_spec, cat_cols,
            ),
        }
        model.metadata["model_class"] = "stm"
        model.metadata["concept_names"] = {str(k): v for k, v in name_by_id.items()}
        model.metadata["concept_domains"] = {str(k): "condition" for k in name_by_id}

        # Per-document concentration readout (ENHANCEMENT-ONLY, never fatal). Same doc
        # assembly the fit used (features + covariates + source_cohort gating group);
        # mirrors the eta_scale export pass in build_dashboard.py.
        try:
            from spark_vi.mllib.topic.stm import corpus_concentration_stm_rdd
            from spark_vi.mllib.topic._common import _vector_to_stm_document
            doc_rdd = joined.rdd.map(lambda row: _vector_to_stm_document(
                row, features_col="features", covariates_col="covariates",
                group_col="source_cohort"))
            # The reference the fit pinned (the last background topic since spark-vi
            # 0.2.0; topic 0 before), as its stm_hardening metadata records it.
            reference_id = model.metadata.get("stm_hardening", {}).get("reference_index")
            conc = corpus_concentration_stm_rdd(
                doc_rdd, model.global_params, partition, reference=reference_id)
            model.metadata["concentration_readout"] = conc
            log.info("concentration readout: top_mass p50=%.3f eff_topics p50=%.1f (n=%d)",
                     conc["top_mass"]["p50"], conc["eff_topics"]["p50"], conc["n_docs"])
        except Exception as exc:  # never fatal
            log.warning("concentration readout failed (%s); metadata omits it.", exc)

        # The checkpoint is the fitted VIResult (manifest.json and the params
        # directory it names: what build_dashboard.py reads, through load_result)
        # plus correlation.npy (R from Sigma) and covariate_names.json beside the
        # manifest, as the cloud driver writes.
        import numpy as np

        from spark_vi.io import save_result
        from spark_vi.models.topic._linalg import topic_correlation
        args.out_dir.mkdir(parents=True, exist_ok=True)
        save_result(model, args.out_dir)
        np.save(args.out_dir / "correlation.npy",
                topic_correlation(model.global_params["Sigma"]))
        (args.out_dir / "covariate_names.json").write_text(json.dumps(covariate_names))

        # Persist per-doc covariate vectors + group label for offline masked
        # prevalence (one row per joined doc).
        from pyspark.ml.functions import vector_to_array
        (joined.select("person_id", "source_cohort",
                       vector_to_array("covariates").alias("covariates"))
         .toPandas().to_parquet(args.out_dir / "covariates.parquet", index=False))

        log.info("wrote gated STM checkpoint to %s (K=%d, V=%d)",
                 args.out_dir, args.K, len(vocab_map))
        return 0
    finally:
        if _owns_spark:
            spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
