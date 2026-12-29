"""Standalone post-hoc case-finding readout on a FINISHED gated_pc run (no re-fit).

Loads a completed run's fitted model (`<run>/model`, the MLlib-saved
DagGatedLDAModel: its λ / α and the node set the fit learned) + manifest.json,
reloads the cached bundle the run was fit against, re-transforms train+test, builds
the heads' per-node targets from the bundle's label-year `labels` on the MODEL's
node set (spec 2026-10-30 R6, R8: `dag_gated_fit.attach_heads_targets`, the
`charmpheno.readout.labels` labeler DagHeads uses), and prints the FULL
case-finding readout for the gated_pc arm:

  - pc_topics_lr:   ranking AUC/AP + per-node precision@recall / recall@FDR +
                    case-vs-background detection (AUC/AP + precision@recall).

The other arms' summary AUC/AP are echoed from manifest["results"] for context
(only the gated_pc arm's globals are saved, so only it can be re-scored here; a
run fit with the current driver already computes+stores every arm's full readout
inline — this script is for re-reading, richer operating points, or a run whose
inline readout predates this eval).

The bundle is located by RECOMPUTING its assembly cache key from the manifest. On
a MISS the tool no longer gives up: if the manifest carries the full assembly
parameters (every run of the current driver does — `corpus_manifest` is the corpus
spec verbatim) it REBUILDS the corpus through the same seam the fit uses, Mondo
DAG build and SNOMED-climb included, writes it through to the cache and proceeds.
That is the difference between "re-score a saved fit on a cluster whose cache is
empty" and "re-run the fit". `--no-rebuild` restores the old fail-fast behaviour,
and `--bundle-path` still short-circuits the key recompute entirely.

Rebuilding re-runs the assembly, which is deterministic in practice but not
guaranteed to be (the CDR moves; assembly source changes), so a rebuilt corpus is
CHECKED against the saved fit before anything is scored: per-domain vocabulary
sizes against the saved λ's own V dimensions, and the rebuilt label DAG against the
one the model was fit with. A mismatch aborts with the drift named,
rather than reporting numbers for a model scored on a corpus it was not fit on.

The heads are fit by `charmpheno.readout` (ADR 0051) on either engine:
`--readout-engine spark` (default) runs every L-BFGS pass as a treeAggregate over
the scored frame; `--readout-engine local` collects each split once in compact
(top-m truncated) form and runs the passes in driver memory with the same kernels.
The kernels ship in the spark-vi zip, so a hand-rolled spark-submit needs only the
source zips on --py-files.

Cluster-covered (Spark + live cache); the pure helpers (build_parser,
bundle_key_from_manifest, bundle_drift_report) are unit-tested and the scoring body
(run_readout) is covered against the driver path on a local-Spark fixture in
tests/scripts/test_readout_integration.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np

from _driver_common import (_phase, configure_logging, hard_exit,
                            install_stdout_tee, make_spark_session)
from disk_telemetry import start_disk_telemetry
from charmpheno.readout import read_heads
from dag_gated_fit import (
    _MONDO_DAG_SOURCES, _dump_partial_results, attach_engine_frontier,
    attach_heads_targets, format_arm_readout, landed_code_map, load_fitted_model,
    node_bridge, readout_arm, format_stacked_readout, multidomain_cache_key,
    multidomain_load_or_build, stacked_readout, write_bundle_meta, write_code_map,
)
# The three clinician framings (differential, workup, new diagnoses) live in
# framings.py; this driver dispatches to them.
from framings import run_differential, run_prevalence_check
from run_dirs import resolve_run_dir

# What the batched solve got before fits recorded their own cap. Runs older than
# `readout_max_iter` in the manifest were, in practice, record runs at the driver's
# own default of 200 — a DEV smoke from that era has to be recovered with an
# explicit --readout-max-iter 60, which is exactly the retyping the manifest field
# removes for every fit written since.
_LEGACY_READOUT_MAX_ITER = 200
# Default top-m width of the readout's θ: each row keeps its 100 largest topic
# proportions (truncated, not renormalized). LDA's θ is spiky, so 100 is far more
# "phenotypes" per patient than the posterior carries, and a fixed width keeps the
# kernels rectangular. Overridden by --readout-theta-topm or a manifest's recorded
# readout_theta_topm; a width >= K means no truncation.
DEFAULT_READOUT_THETA_TOPM = 100


def _cprint(msg, **kw) -> None:
    """print() through term_colors.highlight_line (ERROR/WARN/HIT/MISS/
    rebuild/macro-AUC/eta-boost -- see term_colors.py). Identity when color
    is disabled or nothing matches, so this is safe on every "[readout]"
    status line in this module.

    LOCAL import, not module-level: this module rides in a self-referencing
    `--py-files` chain from other diagnostics (`hpoa_stage2_probe.py` imports
    it at module level and itself ships its own mapPartitions kernel on
    `--py-files`) -- term_colors must never become a top-level dependency an
    executor could be asked to resolve. See term_colors.py's module
    docstring."""
    from term_colors import highlight_line
    print(highlight_line(msg), **kw)


def resolve_readout_max_iter(cli_value, manifest):
    """Pick the batched-L-BFGS iteration cap for a re-readout, and say who won.

    Precedence: explicit CLI > the fit's own recorded ``readout_max_iter`` >
    the legacy default. Same doctrine as ``readout_theta_topm``: a recovery should
    REPRODUCE the run it is rescuing (the fit's cap is what its lost readout would
    have used, CHARM_DEV capping already folded in), while the CLI stays available
    for deliberately re-solving a run harder or cheaper than it was.

    Returns ``(max_iter, source)``; `source` is a human label for the log line, so
    a recovery's output states on its face which budget it ran under — the number
    alone cannot be read back as "the fit's" or "mine".
    """
    if cli_value is not None:
        return int(cli_value), "CLI"
    recorded = manifest.get("readout_max_iter")
    if recorded:
        return int(recorded), "manifest"
    return _LEGACY_READOUT_MAX_ITER, "legacy default"


# The ridge every readout of record has used since exp 0122 (insight 0089).
_DEFAULT_READOUT_L2 = 100.0


def resolve_readout_l2(cli_value, manifest):
    """Ridge strength for a re-readout: explicit CLI > the fit's recorded
    ``readout_l2`` > 100. Fits stopped recording it in the 2026-10 cleanup (the fit
    no longer reads out), so the default is the record setting, not the pre-0122
    1.0; re-reading a pre-0122 run that never recorded it needs ``--readout-l2 1``.
    Returns ``(l2, source)``."""
    if cli_value is not None:
        return float(cli_value), "CLI"
    recorded = manifest.get("readout_l2")
    if recorded is not None:
        return float(recorded), "manifest"
    return _DEFAULT_READOUT_L2, "default"


def observe_root_everywhere(df, C, mask_col="labelMask"):
    """Return `df` with `mask_col[0]` (the ROOT's observation flag) set to 1.0 on
    every row; every other element untouched.

    The stacked arm's whole mechanism (spec 2026-10-06 Part A): under
    `label_mask_mode=closure` the root is observed only on foreground rows, all
    positive, so its readout head is the degenerate constant 1.0 and the closure
    product `Π_{a ∈ closure(c)} σ(z_a)` carries no population prior. Observing the
    root on every row makes its head a case-vs-background logistic — the one
    HSLDA's root conditional is — while the batched solve stays per-node
    independent (`solve_batched_lr`), so the heads of nodes ≥ 1 are byte-identical
    to the prevalent arm's. Applied to the TRAIN split only; the test mask is the
    corpus's own, so the ranking axis scores the same cells it always did.

    Pure column arithmetic on the `array<double>` mask (no UDF): `[1.0] ++
    mask[1:]`."""
    from pyspark.sql import functions as F
    C = int(C)
    tail = (F.slice(F.col(mask_col), 2, C - 1) if C > 1
            else F.array().cast("array<double>"))
    return df.withColumn(mask_col, F.concat(F.array(F.lit(1.0)), tail))


def readout_node_keep(parent_int, int2cid, keep_cids, C):
    """(C,) bool: readout nodes whose Mondo cid is in `keep_cids`, every transitive
    ancestor of one (the stacked product needs the whole closure), and the root.
    Exp 0152: solve the ribbon's heads on a whole-Mondo fit at ribbon cost."""
    keep_cids = {int(c) for c in keep_cids}
    keep = [False] * int(C)
    keep[0] = True
    stack = [int(n) for n, c in int2cid.items() if int(c) in keep_cids and int(n) < C]
    while stack:
        n = stack.pop()
        if keep[n]:
            continue
        keep[n] = True
        stack.extend(int(p) for p in parent_int.get(n, parent_int.get(str(n), [])))
    return keep


def mask_to_nodes(df, keep, *, mask_col="labelMask"):
    """Zero `mask_col` outside `keep`: an unkept node observes no cell, so the batched
    solve treats it as degenerate (constant fallback, converged at iteration 1) and
    every pass carries only the kept heads. Column arithmetic over a JSON literal
    (the `widen_labels_to_readout` pattern), no UDF."""
    import json as _json
    from pyspark.sql import functions as F
    lit = F.from_json(F.lit(_json.dumps([1.0 if k else 0.0 for k in keep])),
                      "array<double>")
    return df.withColumn(mask_col, F.transform(F.col(mask_col),
                                               lambda x, i: x * lit[i]))


def _raw_tokens_name(select):
    return ("raw_baseline_tokens.json" if select == "freq"
            else f"raw_baseline_tokens_{select}.json")


def _load_lambda(run_dir):
    """The saved fit's λ: one array, or the multi-domain {m: (K, V_m)} dict."""
    npz = np.load(Path(run_dir) / "gated_pc_result.npz")
    if "lambda" in npz.files:
        return npz["lambda"]
    return {int(f.split("_", 1)[1]): npz[f] for f in npz.files
            if f.startswith("lambda_")}


def raw_feature_cols(df):
    """The per-domain BOW columns of a bundle frame, in domain order."""
    cols = sorted((c for c in df.columns if c.startswith("features_")),
                  key=lambda c: int(c.split("_", 1)[1]))
    return cols or (["features"] if "features" in df.columns else [])


def select_raw_codes(train_df, n_top, feat_cols):
    """The `n_top` (domain, vocab idx) tokens carried by the most TRAIN documents
    (document frequency, all domains pooled), sorted by (domain, idx). The raw-code
    baseline's feature set (exp 0147). One RDD pass; only (domain, idx) counts come
    back to the driver."""
    cols = list(feat_cols)

    def _toks(row):
        for d, c in enumerate(cols):
            v = row[c]
            idx = getattr(v, "indices", None)
            if idx is None:
                arr = v.toArray() if hasattr(v, "toArray") else (v or [])
                idx = [i for i, x in enumerate(arr) if x]
            for i in idx:
                yield ((d, int(i)), 1)
    counts = (train_df.select(*cols).rdd.flatMap(_toks)
              .reduceByKey(lambda a, b: a + b).collect())
    counts.sort(key=lambda kv: (-kv[1], kv[0]))
    return sorted(k for k, _ in counts[:int(n_top)])


def select_model_codes(lam, n_bg, n_top):
    """The `n_top` (domain, vocab idx) tokens the FIT puts at the head of its node
    topics: round-robin over the block topics (indices >= `n_bg`; the background is
    the frequent, shared vocabulary), each topic contributing its next-ranked unseen
    token per round, until `n_top` are chosen. Sorted by (domain, idx).

    Why: the frequency-selected raw baseline (`select_raw_codes`) never consults the
    model, so "codes beat θ" leaves open what the model is for. This set is the
    model's own per-node vocabulary — a model-informed feature selection with the
    same budget — so raw(frequency) vs raw(model) asks whether the fit picks better
    predictors than counting does. Within a topic, tokens rank by their per-domain
    normalized λ (each domain's β sums to 1, as the engine normalizes them); `lam` is
    the multi-domain dict {m: (K, V_m)} or a single (K, V) array."""
    doms = lam if isinstance(lam, dict) else {0: lam}
    keys = sorted(doms)
    K = int(np.asarray(doms[keys[0]]).shape[0])
    ranked = []
    for k in range(int(n_bg), K):
        cand = []
        for m in keys:
            row = np.asarray(doms[m][k], dtype=np.float64)
            tot = row.sum()
            if tot > 0:
                p = row / tot
                cand.extend((float(p[i]), int(m), int(i)) for i in np.flatnonzero(p))
        cand.sort(key=lambda t: (-t[0], t[1], t[2]))
        ranked.append([(m, i) for _, m, i in cand])
    chosen, seen, r = [], set(), 0
    while len(chosen) < int(n_top) and any(r < len(t) for t in ranked):
        for t in ranked:
            if r < len(t) and t[r] not in seen:
                seen.add(t[r]); chosen.append(t[r])
                if len(chosen) >= int(n_top):
                    break
        r += 1
    return sorted(chosen)


def select_relevance_codes(lam, n_bg, quota, *, rel_lambda=0.6, exclude=None):
    """Per-domain token sets chosen by the fit's node topics under LDAvis relevance
    (Sievert & Shirley 2014): r(w|k) = λ log p(w|k) + (1 - λ) log(p(w|k) / p(w)),
    with p(w) the fit's own word marginal in that domain. λ = 1 is plain top words;
    0.6 (the dashboard's setting) lifts codes distinctive of a topic over codes
    common everywhere.

    Why this shape: the plain top-words selector (`select_model_codes`) spent its
    budget on the nodes' own attesting codes, which by the new-diagnosis rule are
    absent before the index for every patient being scored, and drew almost no
    measurements (exp 0163). Here `exclude` ({topic: domain-0 vocab idx}, the node's
    and its descendants' own codes, `spark_vi.eval.topic.gated_npmi.own_code_exclusions`) drops those
    words from each topic's ranking, and `quota` ({domain: n}) fixes the per-domain
    count, matched to the frequency baseline's mix, so the comparison is about which
    codes within a domain, not how many of each domain. Within a domain the node
    topics take turns (round-robin by rank) until the quota is met. Sorted
    (domain, idx)."""
    doms = lam if isinstance(lam, dict) else {0: lam}
    exclude = exclude or {}
    chosen = []
    for m, q in sorted(quota.items()):
        L = np.asarray(doms[m], dtype=np.float64)
        pw = L.sum(axis=0) / max(L.sum(), 1e-300)
        ranked = []
        for k in range(int(n_bg), L.shape[0]):
            tot = L[k].sum()
            if tot <= 0:
                continue
            beta = L[k] / tot
            with np.errstate(divide="ignore", invalid="ignore"):
                lb = np.log(np.where(beta > 0, beta, np.nan))
                r = rel_lambda * lb + (1.0 - rel_lambda) * (lb - np.log(
                    np.where(pw > 0, pw, np.nan)))
            r = np.nan_to_num(r, nan=-np.inf)
            if m == 0 and k in exclude:
                r[list(exclude[k])] = -np.inf
            order = np.argsort(-r, kind="stable")
            ranked.append([int(i) for i in order if np.isfinite(r[i])])
        seen, r_i = set(), 0
        while len(seen) < int(q) and any(r_i < len(t) for t in ranked):
            for t in ranked:
                if r_i < len(t) and t[r_i] not in seen:
                    seen.add(t[r_i])
                    if len(seen) >= int(q):
                        break
            r_i += 1
        chosen.extend((int(m), i) for i in seen)
    return sorted(chosen)


def raw_presence_kernel(get_pos, n_cols):
    """`(*domain vectors) -> DenseVector(n)`: 1.0 where the document carries a selected
    token. `get_pos()` returns {(domain, idx): column}; a broadcast on the cluster
    (ADR 0047). Nested so cloudpickle ships it by value."""
    def kernel(*vecs):
        from pyspark.ml.linalg import Vectors
        pos = get_pos()
        out = [0.0] * int(n_cols)
        for d, v in enumerate(vecs):
            if v is None:
                continue
            idx = getattr(v, "indices", None)
            if idx is None:
                arr = v.toArray() if hasattr(v, "toArray") else v
                idx = [i for i, x in enumerate(arr) if x]
            for i in idx:
                j = pos.get((d, int(i)))
                if j is not None:
                    out[j] = 1.0
        return Vectors.dense(out)
    return kernel


def attach_raw_presence(df, selected, feat_cols, *, out_col="topicDistribution"):
    """Replace `out_col` with the binary presence of the `selected` tokens, so the
    unchanged readout machinery (solve, stacked product, prevalence check) runs on raw
    codes instead of θ (exp 0147)."""
    from pyspark.ml.linalg import VectorUDT
    from pyspark.sql import functions as F
    pos = {(int(d), int(i)): j for j, (d, i) in enumerate(selected)}
    bc = df.sparkSession.sparkContext.broadcast(pos)
    udf = F.udf(raw_presence_kernel(lambda: bc.value, len(selected)), VectorUDT())
    out = df.drop(out_col) if out_col in df.columns else df
    return out.withColumn(out_col, udf(*[F.col(c) for c in feat_cols]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Post-hoc case-finding readout on a finished gated_pc run "
                    "(no re-fit): pc_topics_lr + precision@recall / recall@FDR / "
                    "detection for the gated_pc arm.",
        epilog="Submit via `make dag-gated-readout ID=N` (analysis/cloud/Makefile). A "
               "hand-rolled spark-submit passes the spark-vi and charmpheno zips on "
               "--py-files (the readout kernels ship in spark-vi).")
    p.add_argument("--run-dir", required=True,
                   help="Run dir with gated_pc_result.npz + manifest.json.")
    p.add_argument("--cache-uri", default=None,
                   help="Bundle cache root the fit used (its --cache-uri). Defaults "
                        "to the one the manifest recorded; required only when "
                        "neither that nor --bundle-path is available.")
    p.add_argument("--bundle-path", default=None,
                   help="Exact cached bundle dir ({cache_uri}/{key}); bypasses the "
                        "key recompute if the manifest is incomplete.")
    p.add_argument("--doc-min-length", type=int, default=None,
                   help="Override doc_min_length for the cache key (older manifests "
                        "did not record it; the current driver does).")
    p.add_argument("--differential", default=None, metavar="REGEX",
                   help="Framing 1 (spec 2026-10-13): DIFFERENTIAL WITH REASONS for the "
                        "candidate sets matching REGEX — four engines (presence "
                        "subtypes, stacked heads, multiclass head, gated likelihood) "
                        "scored on held-out single-positive patients. --acq-adhoc, "
                        "--acq-heads and --acq-tag apply. Writes "
                        "differential[_<tag>].md/.json.")
    p.add_argument("--voi-eval", action="store_true",
                   help="VOI ranking validation (spec 2026-12-29), the counting pass: "
                        "per umbrella (kept node with >= 2 kept children), member x fact "
                        "patient counts over a training sample and the test split "
                        "(patients in exactly one member's subtree; test counts also "
                        "split incident vs prior attestation from the conversion "
                        "sidecar, --prev-sidecar-uri). Writes "
                        "voi_eval_counts_{train,test}.npz to the run dir and stops "
                        "before the transform.")
    p.add_argument("--voi-eval-train-fraction", type=float, default=0.25,
                   help="(--voi-eval) share of the train split counted (seed 0)")
    p.add_argument("--prevalence-check", action="store_true",
                   help="Insight 0100: per-node AUC of the saved heads (--acq-heads) "
                        "over all test patients vs with prior-diagnosis patients set "
                        "aside (mapped own code in the pre-index features). Transforms "
                        "the test split only.")
    p.add_argument("--raw-select", choices=["freq", "model", "relevance"],
                   default="freq",
                   help="How --raw-baseline picks its N tokens: 'freq' = train document "
                        "frequency (exp 0147); 'model' = round-robin over the fit's node "
                        "topics' top words (select_model_codes; tag 'rawm<N>'); "
                        "'relevance' = the node topics' LDAvis relevance at "
                        "--raw-rel-lambda with each topic's own and descendant codes "
                        "excluded and the frequency set's per-domain mix "
                        "(select_relevance_codes; tag 'rawr<N>').")
    p.add_argument("--raw-rel-lambda", type=float, default=0.6,
                   help="relevance weight λ for --raw-select relevance (1 = plain "
                        "top words; 0.6 = the dashboard's setting)")
    p.add_argument("--raw-baseline", type=int, default=0, metavar="N",
                   help="Exp 0147: RAW-CODE BASELINE. Skip the θ transform; the heads "
                        "are fit on the binary presence of the N most frequent train "
                        "tokens (all domains pooled) with the same solver, l2, readout "
                        "DAG and stacked arm; outputs tagged 'raw<N>'. With "
                        "--prev-history the whole-history prevalence check runs on "
                        "those heads. Do not pass --readout-theta-topm.")
    p.add_argument("--prev-history", action="store_true",
                   help="(--prevalence-check) exp 0145: add the WHOLE-HISTORY prior rule "
                        "from the E4 sidecar (first attestation before the index) beside "
                        "the 5-year lookback rule. Needs <run>/conversion_sidecar.json.")
    p.add_argument("--prev-sidecar-uri", default=None,
                   help="(--prev-history) sidecar root; default the witness's")
    p.add_argument("--readout-nodes", default="", metavar="TSV",
                   help="Exp 0152: solve only the heads of the Mondo terms in this "
                        "label-set TSV (e.g. the DisMech ribbon) and their readout "
                        "ancestors; every other head is masked to a constant. Outputs "
                        "tagged 'nodes_…'; with --readout-stacked --prev-history the "
                        "whole-history prevalence check follows on those heads.")
    p.add_argument("--readout-nodes-tag", default="", metavar="NAME",
                   help="With --readout-nodes: tag the outputs 'nodes_NAME_…' instead "
                        "of 'nodes_…', so a readout over a second node set (e.g. the "
                        "Mondo rare subset, exp 0198) does not overwrite the ribbon's "
                        "files in the same run directory.")
    p.add_argument("--diff-max-patients", type=int, default=600)
    p.add_argument("--diff-survey", type=int, default=0, metavar="MAX_MEMBERS",
                   help="(--differential) exp 0150 SURVEY: every Mondo group matching "
                        "the pattern with 2..MAX_MEMBERS label members, plus "
                        "<tag>_survey.md")
    p.add_argument("--diff-groups-like", default=None, metavar="JSON",
                   help="(--differential) exp 0152: score only the groups whose names are "
                        "keys of this JSON (e.g. a previous run's differential_<tag>.json)")
    p.add_argument("--npmi", action="store_true",
                   help="Exp 0159: GATED NPMI of every topic from the saved fit — each "
                        "node block scored on the documents its gate admits, and on all "
                        "documents for comparison. No transform, no heads. Writes "
                        "npmi[_<acq-tag>].md (pooled) and .json (workspace-internal).")
    p.add_argument("--npmi-cross", action="store_true",
                   help="Row meaning: CROSS-DOMAIN NPMI of every topic's shown top words "
                        "(credible words; the condition codes Mondo lists for the node and its descendants excluded) on the training split; "
                        "eta from the manifest. Writes npmi_cross[_<acq-tag>].md/.json. "
                        "Runs alone or with --npmi.")
    p.add_argument("--npmi-top", type=int, default=10, help="(--npmi) top-N words")
    p.add_argument("--npmi-split", choices=("train", "test"), default="train",
                   help="(--npmi) reference documents: the split the fit trained on "
                        "(default) or the held-out test split")
    p.add_argument("--npmi-domains", default="0",
                   help="(--npmi) comma-separated domain indices (0 = conditions)")
    p.add_argument("--npmi-min-pair-count", type=int, default=3,
                   help="(--npmi) a word pair enters a topic's NPMI only when its joint "
                        "document count is at least this (default 3, the analysis "
                        "default). >= 20 (the egress floor) is required for an "
                        "exportable NPMI: export_dag_gated.py drops a result scored "
                        "below it")
    p.add_argument("--diff-members", default="auto",
                   choices=("auto", "all", "top", "most-specific"),
                   help="(--differential) which label terms are a group's members: all "
                        "(flat label set), top (nested: top-level terms, each rolling up "
                        "its subtypes), most-specific (nested: leaves only — drops "
                        "patients coded at intermediate terms). auto = all with a label "
                        "set, else top")
    p.add_argument("--diff-incident", action="store_true",
                   help="(--differential) exp 0151: score only test patients with no "
                        "member or group diagnosis anywhere BEFORE the index (E4 sidecar, "
                        "Mondo is-a) — a pre-diagnosis record; training unchanged. Needs "
                        "<run>/conversion_sidecar.json")
    p.add_argument("--diff-crossfit", action="store_true",
                   help="(--differential) exp 0149: tempers fit on each half in turn, "
                        "every patient scored once (doubles the scored patients)")
    p.add_argument("--diff-max-train", type=int, default=2000)
    p.add_argument("--diff-workup", action="store_true",
                   help="(--differential) exp 0167: framing 2 as WORKUP — rank every "
                        "fact recorded between the index and the first diagnosis by "
                        "its EIG under each patient's belief (E6, E3) and score R1-R4 "
                        "on the true answers. Needs <run>/workup_sidecar.json "
                        "(make build-workup-sidecar ID=N)")
    p.add_argument("--diff-workup-window", choices=("strict", "inclusive"),
                   default="strict",
                   help="(--diff-workup) [index, t_dx) or [index, t_dx]")
    p.add_argument("--diff-workup-drop-done", action="store_true",
                   help="(--diff-workup) drop the order-only 'done, no result' answer")
    p.add_argument("--diff-workup-all-facts", action="store_true",
                   help="(--diff-workup) also ask about facts the patient's pre-index "
                        "record already carries (exp 0167 run 1; default: new facts "
                        "only)")
    p.add_argument("--diff-workup-length-bins", default="", metavar="DAYS,DAYS",
                   help="(--diff-workup) likelihoods per window-length bin with these "
                        "edges in days (e.g. 30,120), shrunk to the pooled one")
    p.add_argument("--diff-code-select", choices=("df", "relevance"), default="df",
                   help="(--differential) exp 0166: how the code engines E5/E6 pick "
                        "their codes: df = top by document frequency in the group; "
                        "relevance = per member, λ log P(v|m) + (1-λ) log lift over the "
                        "group, >= 5 of the member's patients, members in turn")
    p.add_argument("--diff-code-lambda", type=float, default=0.6,
                   help="(--diff-code-select relevance) the λ above; 1 = within-member "
                        "frequency, 0 = pure lift")
    p.add_argument("--acq-adhoc", action="store_true",
                   help="(--acquisition) REGEX picks label nodes as ONE set")
    p.add_argument("--acq-tag", default=None)
    p.add_argument("--acq-heads", default="stacked",
                   help="(--differential / --prevalence-check) the heads to read: "
                        "readout_heads_gated_pc_<TAG>.npz and "
                        "results_readout_<TAG>.json. Default 'stacked', what "
                        "--readout-stacked writes at the default top-m (runs read "
                        "before the node-set redesign used stacked_mass99).")
    p.add_argument("--bundle-only", action="store_true",
                   help="Load (or rebuild) the bundle, write <run>/bundle_meta.json "
                        "and <run>/code_map.tsv, and stop: no transform, no solve. "
                        "What a fresh cluster runs before `inspect-topics` on an old "
                        "run (~20 min on a MISS).")
    p.add_argument("--no-rebuild", action="store_true",
                   help="FAIL FAST on a cache miss instead of re-assembling the "
                        "corpus from the manifest's parameters. The old behaviour: "
                        "use it when a miss should be investigated (a wrong "
                        "--cache-uri, a drifted assembly source) rather than paid "
                        "for — a whole-Mondo rebuild is ~5 min of BigQuery plus the "
                        "assembly itself.")
    # Rebuild inputs a manifest may predate. Each defaults to the manifest value;
    # pass them when re-reading a run whose manifest was written before the corpus
    # spec was recorded in full (they are cache-KEY inputs, so a wrong value misses
    # the cache rather than mis-scoring).
    p.add_argument("--billing", default=None,
                   help="Billing project for a rebuild (default: the manifest's).")
    p.add_argument("--dag-source", choices=["snomed", "mondo", "mondo_native"],
                   default=None,
                   help="The fit's --dag-source. Default: the manifest's, which for "
                        "runs predating this field is absent — so a MONDO run from "
                        "before it was recorded must pass --dag-source mondo, or it "
                        "keys (and would rebuild) as the disease-anchored SNOMED "
                        "corpus instead. Every exp-0110 (mondo_native) run records "
                        "it, so an override there can only contradict the manifest "
                        "and is rejected (exit 2).")
    p.add_argument("--materialize-scored", choices=["on", "off"], default="on",
                   help="Write the scored frames to HDFS (next to the bundle cache, "
                        "readout_scratch/<run>) and read them back, so a lost executor "
                        "re-reads them instead of recomputing the transform (exp 0181).")
    p.add_argument("--cache-write", choices=["on", "off"], default="on",
                   help="write a rebuilt bundle through to --cache-uri (default on, "
                        "so the next readout of this run is a HIT). 'off' keeps the "
                        "rebuild in memory only.")
    p.add_argument("--mondo-version", default=None,
                   help="mondo runs: the fit's --mondo-version (default: manifest).")
    p.add_argument("--mondo-branch", default=None,
                   help="mondo runs: the fit's --mondo-branch, '' = whole Mondo "
                        "(default: manifest).")
    p.add_argument("--mondo-cache-dir", default=None,
                   help="mondo runs: local Mondo OBO cache dir for a rebuild "
                        "(default: the manifest's, else data/mondo).")
    p.add_argument("--recall-targets", default="0.5,0.8,0.9")
    p.add_argument("--fdr-targets", default="0.1,0.25,0.5")
    p.add_argument("--min-label-count", type=int, default=None,
                   help="Small-cell mask floor; default = the run's own value.")
    p.add_argument("--readout-engine", choices=["spark", "local"], default="spark",
                   help="Where the heads' L-BFGS passes run (ADR 0051): 'spark' = a "
                        "treeAggregate over the scored frame per pass; 'local' = "
                        "collect each split once (top-m truncated, compact) and run "
                        "every pass in driver memory. Same kernels, same answer up "
                        "to summation order; local needs the packed train split to "
                        "fit in the driver.")
    p.add_argument("--readout-curves", type=int, default=50, metavar="N",
                   help="ROC/PR curves (thinned to ~300 points) of N sampled nodes, "
                        "flat and stacked arms, to readout_curves[_<tag>].json in the "
                        "run dir (workspace-internal: per-node). 0 = none.")
    p.add_argument("--readout-theta-topm", type=int, default=None,
                   help="Top-m width of the readout's theta: each row keeps its m "
                        "largest topic proportions (0 = full K). Default: the "
                        "manifest's recorded readout_theta_topm, else "
                        f"{DEFAULT_READOUT_THETA_TOPM}. Any value given here tags the "
                        "outputs topm<m>, so the record stays put.")
    p.add_argument("--readout-max-iter", type=int, default=None,
                   help="OVERRIDE the batched L-BFGS iteration cap for the "
                        "distributed re-readout. Default: the manifest's recorded "
                        "readout_max_iter — the cap the fit itself used, CHARM_DEV "
                        "capping included, so a recovery reproduces the run it is "
                        "rescuing without being told. Manifests written before that "
                        f"field fall back to {_LEGACY_READOUT_MAX_ITER} (the "
                        "record-run budget); recovering a DEV smoke from one of "
                        "those still needs an explicit 60.")
    p.add_argument("--readout-warm-from", default=None, metavar="TAG",
                   help="Start the pc_topics_lr solve from this run's saved heads "
                        "readout_heads_gated_pc_<TAG>.npz (e.g. stacked_nodes_mass99) "
                        "to continue an iteration-capped solve. Outputs get a "
                        "'_warm' tag suffix, so the record is untouched.")
    p.add_argument("--readout-l2", type=float, default=None,
                   help="OVERRIDE the ridge strength of the per-node readout "
                        "heads (SUMMED log-loss; 1.0 == sklearn C=1.0). Default: "
                        "the manifest's recorded readout_l2, else 100 — so a "
                        "recovery reproduces the fit's own readout. At record "
                        "cell counts 1.0 is near-unregularized over K "
                        "standardized features: 0120 went 0.7555 -> 0.7927 at "
                        "100 (insight 0089). A sweep is a named re-readout.")
    p.add_argument("--readout-stacked", action="store_true",
                   help="Add the STACKED arm (spec 2026-10-06 Part A): the root "
                        "head is fit on every train row (case vs background) in "
                        "the same batched solve, and each node is scored by the "
                        "closure PRODUCT of its ancestors' heads, "
                        "P_stack(c)=prod_{a in closure(c)} sigma(z_a) — HSLDA's "
                        "label-side gating on post-hoc heads. Outputs go to "
                        "results_readout_stacked.json / "
                        "readout_heads_gated_pc_stacked.npz (the record files are "
                        "untouched); the block carries the flat, root-only and "
                        "stacked detection side by side. Distributed readout + "
                        "driver eval path only.")
    p.add_argument("--readout-hierarchy", choices=["auto", "mondo", "flat"],
                   default="auto",
                   help="WP-B (spec 2026-10-07 §D1/§D4, insight 0096): read a FLAT "
                        "label-set fit through the Mondo hierarchy. 'mondo' builds "
                        "the readout DAG over the fit's label nodes + every Mondo "
                        "ancestor grouping >= 2 of them (root aliases folded, rungs "
                        "dropped), widens label/labelMask on the scored frames so a "
                        "node is observed only where it or a sibling is positive "
                        "(negatives = siblings under the nearest grouping ancestor), "
                        "appends the ancestor heads, and feeds that DAG to the "
                        "stacked product. 'auto' (default) = 'mondo' for label-set "
                        "fits, 'flat' otherwise (every nested run is byte-identical). "
                        "'flat' on a label-set fit tags its outputs _flat. Writes "
                        "<run>/readout_dag.json. Incompatible with "
                        "--readout-feature-mask; the incident arm is skipped.")
    return p


# The single-domain assembler's kwargs that are also cache-key inputs (billing is
# an assembly input only). Kept next to the spec builder so "what the key needs"
# and "what a rebuild needs" cannot drift apart.
#
# `doc_spec` is NOT here for the same reason it is not in
# `dag_gated_fit._SPEC_ASSEMBLY_KEYS`: these names are forwarded to the
# assembler (`rebuild_bundle` below), which takes no doc-spec kwarg. It is
# key-only, and is passed explicitly at each of the two sites that need it.
_SNOMED_KEY_KEYS = (
    "source_table", "person_mod", "vocab_size", "min_df", "min_patient_count",
    "doc_min_length", "prior_obs_days", "window_days", "disease",
    "holdout_frac", "cdr", "strip_mode", "window_mode",
    "lookback_days", "label_window_days",
)


def corpus_spec_from_manifest(manifest: dict, *, doc_min_length=None, billing=None,
                              dag_source=None, mondo_version=None, mondo_branch=None,
                              mondo_cache_dir=None,
                              dag_collapse=None, preindex_closure=None,
                              label_set_path=None) -> dict:
    """The corpus SPEC a gated_pc manifest describes — key inputs + rebuild inputs.

    The current driver writes this dict into `corpus_manifest` verbatim, so for any
    recent run this is just a read-back. Older manifests kept some fields only at
    the top level (and the Mondo build inputs not at all), so every field falls back
    `corpus_manifest` -> top level -> a documented default, and the CLI overrides
    supply what neither has. Raises KeyError naming the field when a required one is
    missing everywhere."""
    from _case_finding_cache import DEFAULT_DOC_SPEC

    cm = manifest.get("corpus_manifest", {})

    _MISSING = object()

    def _pick(name, default=_MISSING):
        if name in cm and cm[name] is not None:
            return cm[name]
        if name in manifest and manifest[name] is not None:
            return manifest[name]
        if default is _MISSING:
            raise KeyError(
                f"{name} is not in the manifest (neither corpus_manifest nor the "
                f"top level); it is a cache-key input, so the bundle cannot be "
                f"located. Pass --bundle-path at the exact cached dir.")
        return default

    dml = doc_min_length if doc_min_length is not None else cm.get("doc_min_length")
    if dml is None:
        raise KeyError(
            "doc_min_length is not in the manifest and no --doc-min-length was "
            "given; it is a cache-key input, so the bundle cannot be located. "
            "Pass --doc-min-length (the fit's value) or --bundle-path.")
    dag_source = str(dag_source if dag_source is not None
                     else _pick("dag_source", "snomed"))
    # Both Mondo flavours (exp 0088/0104's anchor hierarchy and exp 0110's native
    # label space) share the population index and the Mondo build inputs.
    mondo = dag_source in _MONDO_DAG_SOURCES
    extra_domains = list(_pick("extra_domains", []) or [])
    spec = {
        "dag_source": dag_source,
        "extra_domains": extra_domains,
        # The Mondo fit indexes the whole POPULATION.
        "index_mode": _pick("index_mode", "population" if mondo else "disease"),
        "disease": _pick("disease"),
        "cdr": _pick("cdr", None),
        "billing": billing if billing is not None else _pick("billing", None),
        "source_table": _pick("source_table", "condition_era"),
        "person_mod": _pick("person_mod"), "vocab_size": _pick("vocab_size"),
        "min_df": _pick("min_df"), "min_patient_count": _pick("min_patient_count"),
        "doc_min_length": int(dml),
        "prior_obs_days": _pick("prior_obs_days", 0),
        "window_days": _pick("window_days", 0),
        "holdout_frac": _pick("holdout_frac"),
        "strip_mode": _pick("strip_mode"), "window_mode": _pick("window_mode"),
        "lookback_days": _pick("lookback_days"),
        "label_window_days": _pick("label_window_days"),
        "mondo_version": (mondo_version if mondo_version is not None
                          else _pick("mondo_version", "")),
        "mondo_branch": (mondo_branch if mondo_branch is not None
                         else _pick("mondo_branch", "")),
        "mondo_cache_dir": (mondo_cache_dir if mondo_cache_dir is not None
                            else _pick("mondo_cache_dir", "data/mondo")),
        # exp 0109. Defaults to False, which is what EVERY manifest written before
        # the flag existed means — so an old run still recomputes its own key.
        # On the exp-0110 native path the splice is intrinsic to the build, so the
        # flag is pinned False there and cannot double-apply (this mirrors
        # `dag_gated_fit.multidomain_corpus_spec`, which is what wrote the field).
        "dag_collapse": (False if dag_source == "mondo_native" else
                         bool(dag_collapse if dag_collapse is not None
                              else _pick("dag_collapse", False))),
        # Spec 2026-10-07 §D1: the ribbon. `label_set` is the KEY identity and is
        # always the manifest's (a readout cannot be told to key under a different
        # ribbon than the fit used); `label_set_path` is the rebuild input and may
        # be overridden when the TSV moved. Both default to '' — what every
        # manifest written before the field existed means.
        "label_set": str(_pick("label_set", "") or ""),
        "label_set_path": str(label_set_path if label_set_path is not None
                              else _pick("label_set_path", "") or ""),
        # The DOC UNIT (R5.3 / audit seam 4). A cache-key input as of this
        # change, and the default is what EVERY manifest written before the field
        # existed means — every corpus in the repo was assembled under it — so an
        # old run still recomputes its own byte-identical key. There is no CLI
        # override: unlike the Mondo build inputs, the doc unit is not something a
        # rebuild can be told to differ on, because the assembler hard-codes it.
        "doc_spec": str(_pick("doc_spec", DEFAULT_DOC_SPEC)),
        # exp 0111 WP-D2: the external episode/random index identity. Defaults to
        # None (absent) — what every manifest written before the arms existed means,
        # so an old run recomputes its byte-identical key — and is folded into the
        # bundle key ONLY on the `index_mode="external"` path (multidomain_cache_key),
        # so a re-readout of an episode bundle recomputes the fit's OWN key. The
        # sidecar URI rides too but is NOT a key input; it only tells a re-readout
        # MISS where to reload/rebuild the index's sidecar.
        "episode_sampling": _pick("episode_sampling", None),
        "episode_sidecar_uri": _pick("episode_sidecar_uri", ""),
        # exp 0111 WP-D3 (D13): the gate/label-separation identity. Defaults to None
        # (absent) — what every manifest written before D13 means, so an old run
        # recomputes its byte-identical key — and is folded into the bundle key ONLY
        # on the external path (multidomain_cache_key), so a re-readout of a gated
        # episode bundle recomputes the fit's OWN key. The readout reads the 365-day
        # `label`/`labelMask` regardless; this field only routes the cache key.
        "gate_frontier_mode": _pick("gate_frontier_mode", None),
        # Label redesign R2: the all-ever train gate (absent = label year), so a
        # re-readout of an `ever` fit recomputes the fit's own bundle key.
        "gate_attestation": _pick("gate_attestation", None),
        # E1 (exp E-census onward). Mondo-only, defaults to False — what every
        # manifest written before the flag existed means — and the CLI wins in
        # both directions for a fit whose manifest omits or contradicts it, the
        # same tri-state shape `dag_collapse` uses. It is a cache-key input, so a
        # wrong value MISSES the cache rather than mis-scoring.
        "preindex_closure": (bool(preindex_closure
                                  if preindex_closure is not None
                                  else _pick("preindex_closure", False))
                             if mondo else False),
        # Plan 2026-12-15-aou-mondo-labels (exp 0181): the label ladder and the
        # measurement presence tokens. Both are cache-key inputs; the defaults are
        # what every manifest written before the fields existed means (the native
        # ladder, presence tokens kept), so an old run recomputes its own key.
        "mondo_ladder": str(_pick("mondo_ladder", "native") or "native"),
        "measurement_presence": bool(_pick("measurement_presence", True)),
        "doc_floor_mode": str(_pick("doc_floor_mode", "per_domain") or "per_domain"),
        "gene_domain": str(_pick("gene_domain", "") or ""),
        "gene_carriers_uri": _pick("gene_carriers_uri", ""),
        "gene_carriers_identity": _pick("gene_carriers_identity", None),
        "gene_min_gq": int(_pick("gene_min_gq", 20)),
        "gene_max_per_person": int(_pick("gene_max_per_person", 20)),
        "gene_flagged_samples_uri": _pick("gene_flagged_samples_uri", ""),
    }
    if spec["mondo_ladder"] == "aou":
        spec["hpo_version"] = str(_pick("hpo_version", "2026-06-23"))
    return spec


def spec_is_multidomain(spec) -> bool:
    """True when the corpus came from the multi-domain assembler (either Mondo
    flavour, or plain extra domains) — the shapes whose cache key carries the
    extra fold. Missing `mondo_native` here would recompute a SNOMED key for an
    exp-0110 run, i.e. a guaranteed MISS followed by a ~20-minute rebuild of the
    wrong corpus, which is exactly the failure `mondo_spec_mismatch` was written
    for after exp 0104's fresh-cluster recovery."""
    return (str(spec.get("dag_source", "snomed")) in _MONDO_DAG_SOURCES
            or bool(spec.get("extra_domains")))


def native_spec_mismatch(spec, manifest) -> bool:
    """True when the SAVED FIT is an exp-0110 native run but the rebuild spec
    resolved to something else.

    The sibling of `mondo_spec_mismatch` for the native label space, and it needs
    its own witness: a native fit's `int2cid` values are plain ints (the Mondo
    curie's numeric part — see `charmpheno.mondo.native_dag`'s docstring on why they cannot
    be curie strings), so the `MONDO:`-prefix test cannot see it. The manifest's
    own `corpus_manifest.dag_source` is the witness instead, which every native
    run records; the only way to reach here is a CLI override that contradicts
    it, and silently rebuilding a DIFFERENT label space under a wrong key is worth
    an exit 2 rather than a drift-gate failure 20 minutes later."""
    cm = manifest.get("corpus_manifest") or {}
    saved = str(cm.get("dag_source") or manifest.get("dag_source") or "")
    return saved == "mondo_native" and str(spec.get("dag_source")) != "mondo_native"


def mondo_spec_mismatch(spec, manifest) -> bool:
    """True when the rebuild spec says snomed but the SAVED FIT is a Mondo run.

    A manifest written before ``corpus_manifest`` recorded ``dag_source`` resolves
    to the snomed default, and a Mondo fit then keys — and, on the MISS that wrong
    key guarantees — REBUILDS the wrong corpus. That cost a fresh-cluster recovery
    of exp 0104 a rebuild attempt (it also surfaced as a billing NPE, but the
    corpus was already wrong before BigQuery was ever reached). The fit itself is
    the witness the manifest lacks: a Mondo run's label space is Mondo ids, so
    ``int2cid`` carries the ``MONDO:`` prefix. Detecting the mismatch here — BEFORE
    the key is computed — turns ~20 minutes of rebuilding the wrong thing (caught
    only by the drift gate, exit 3) into an immediate exit 2 naming the flags."""
    int2cid = manifest.get("int2cid") or []
    cids = int2cid.values() if isinstance(int2cid, dict) else int2cid
    looks_mondo = any(str(c).startswith("MONDO:") for c in cids)
    return looks_mondo and str(spec.get("dag_source")) != "mondo"


def bundle_key_from_manifest(manifest: dict, *, doc_min_length=None, **spec_over):
    """Recompute the bundle cache key from a gated_pc manifest.

    Routes on the corpus the manifest describes: a mondo / extra-domains run gets
    the MULTI-DOMAIN key (the same `multidomain_cache_key` the fit computes, folding
    extra_domains / index_mode / the Mondo build inputs), anything else the
    single-domain key, byte-identical to what it has always been. `doc_min_length`
    and the `spec_over` fields override the manifest (older manifests omit them)."""
    from _case_finding_cache import compute_bundle_cache_key

    spec = corpus_spec_from_manifest(manifest, doc_min_length=doc_min_length,
                                     **spec_over)
    if spec_is_multidomain(spec):
        return multidomain_cache_key(spec)
    return compute_bundle_cache_key(doc_spec=spec["doc_spec"],
                                    **{k: spec[k] for k in _SNOMED_KEY_KEYS})


def rebuild_bundle(spark, spec, *, cache_uri=None):
    """Re-assemble the corpus a finished fit was built against, and write it through.

    The SAME seam the fit uses — `multidomain_load_or_build` (Mondo DAG build +
    SNOMED-climb provider included, on the miss it is about to take) for a
    multi-domain corpus, `load_or_build_case_finding_bundle` for a single-domain
    one — so the bundle this produces lands under the key the fit's own bundle would
    have, and the next readout (or fit) of this corpus is a HIT."""
    if spec_is_multidomain(spec):
        return multidomain_load_or_build(spark, spec, cache_uri=cache_uri)
    from _case_finding_cache import load_or_build_case_finding_bundle
    params = {k: spec[k] for k in _SNOMED_KEY_KEYS}
    return load_or_build_case_finding_bundle(
        spark, cache_uri=cache_uri, billing=spec["billing"],
        # key-only, exactly as the fit passes it (dag_gated_fit's single-domain
        # call site), so a rebuild lands under the key the fit stored under.
        _key_extra={"doc_spec": spec["doc_spec"]}, **params)


def lambda_vocab_sizes(global_params) -> list:
    """The V dimension of each domain's λ, in domain order — the saved fit's own
    record of how wide each vocabulary was. Multi-domain λ is a {domain: (K, V_m)}
    dict; single-domain is one (K, V) array."""
    lam = global_params["lambda"]
    if isinstance(lam, dict):
        return [int(lam[m].shape[1]) for m in sorted(lam)]
    return [int(lam.shape[1])]


def bundle_drift_report(bundle, manifest, fit_vocab_sizes, model=None) -> list:
    """Reasons the corpus in hand cannot be scored against the saved fit (empty = ok).

    Re-assembly is deterministic in practice but nothing guarantees it: the CDR
    advances, an assembly-source edit changes the split or the vocabulary fit, a
    Mondo release re-parents a branch. The λ that comes back is (K, V_m) per domain
    and the heads are indexed by the fitted node set, so the two things that MUST
    still line up are each domain's vocabulary width and the label DAG the model
    was fit with (`model.getDag()`, the bundle's `dag` at fit time); the node set
    itself is the model's, so it cannot drift."""
    problems = []
    vocab_maps = getattr(bundle, "vocab_maps", None)
    if vocab_maps is None:
        vocab_maps = [bundle.vocab_map]
    sizes = [len(vm) for vm in vocab_maps]
    if len(sizes) != len(fit_vocab_sizes):
        problems.append(
            f"the saved fit has {len(fit_vocab_sizes)} domain(s) "
            f"(lambda {fit_vocab_sizes}) but the corpus has {len(sizes)} "
            f"(vocab sizes {sizes})")
    else:
        for i, (v_fit, v_corpus) in enumerate(zip(fit_vocab_sizes, sizes)):
            if int(v_fit) != int(v_corpus):
                problems.append(
                    f"domain {i}: the fit's lambda is V={v_fit} wide, the corpus "
                    f"vocabulary has {v_corpus} concepts")
    if model is not None:
        want = {n: sorted(ps) for n, ps in model.getDag().items()}
        got = {n: sorted(ps) for n, ps in (bundle.dag or {}).items()}
        if want and got != want:
            diff = sorted((str(n) for n in set(got) ^ set(want)))
            moved = sorted(str(n) for n in set(got) & set(want) if got[n] != want[n])
            problems.append(
                f"the corpus label DAG is not the one the model was fit with: "
                f"{len(diff)} node(s) in one and not the other (first: {diff[:5]}), "
                f"{len(moved)} with other parents (first: {moved[:5]})")
    C = manifest.get("C")
    if model is not None and C is not None:
        n = len(model._ns().user_ids)
        if n != int(C):
            problems.append(f"the manifest has C={int(C)} heads, the model's node "
                            f"set {n}")
    return problems


def run_readout(train_scored, test_scored, manifest, *, recall_targets, fdr_targets,
                min_count, out_dir=None, theta_topm=None, readout_max_iter=None,
                readout_l2=None, mask_tag=None, stacked=False, parent_int=None,
                C=None, warm_start=None, engine="spark",
                curve_sample=0):
    """Fit and score the pc_topics_lr heads off two already-TRANSFORMED splits.

    One path (cleanup 2026-10): the per-node L2 logistic heads are fit by the
    batched L-BFGS solve (`readout_arm`, on the `engine` backend), the test split's
    split is scored into score blocks the metrics read where they live (ADR 0051
    step 4), and `stacked=True` adds the closure-product block on those blocks. Taking DataFrames rather than a
    SparkSession + run dir keeps it callable on a local Spark fixture.

    `theta_topm` / `readout_max_iter` / `readout_l2` are None-means-ask-the-manifest,
    so a re-readout of an old fit reproduces its own design; a manifest without a
    recorded width gets `DEFAULT_READOUT_THETA_TOPM`.
    `out_dir` gets `results_readout[_<tag>].json` after each block lands, the solver
    checkpoint while it runs, and the heads sidecar after.

    `stacked=True` (spec 2026-10-06 Part A): the TRAIN mask gets the root observed
    on every row (`observe_root_everywhere`), so the root head is case vs background,
    and `stacked_readout` scores the closure product. Needs `parent_int`.

    `C` overrides the manifest's label width when the frames were widened to the
    readout node space (`readout_dag.widen_labels_to_readout`); `parent_int` is then
    the readout DAG. `warm_start=(V, b_raw)` (`--readout-warm-from`) starts the solve
    from saved heads of the same problem. `engine` ("spark" | "local") is the
    readout backend (`dag_gated_fit.readout_arm`). `curve_sample` > 0 writes the
    thinned ROC/PR curves of that many nodes (a seeded sample of 1..C-1; both arms
    when stacked) to `readout_curves[_<tag>].json` in `out_dir`."""
    C = int(manifest["C"] if C is None else C)
    K = int(manifest.get("K") or 0)
    if not K:
        K = int(train_scored.select("topicDistribution").head()[0].size)
    _cprint(f"[readout]   distributed readout (C={C}, K={K})", flush=True)

    arm = "gated_pc" if not mask_tag else f"gated_pc_{mask_tag}"
    results_name = ("results_readout.json" if not mask_tag
                    else f"results_readout_{mask_tag}.json")
    if stacked:
        if parent_int is None:
            raise SystemExit("[readout] --readout-stacked needs the bundle's "
                             "parent_int (no DAG, no closure)")
        # The one change to the solve: the root is observed on every train row,
        # so its head is case-vs-background instead of the degenerate constant.
        train_scored = observe_root_everywhere(train_scored, C)
        _cprint("[readout]   STACKED arm: root head fit on EVERY train row (case vs "
              "background); heads of nodes >= 1 unchanged (per-node independent "
              "solve)", flush=True)

    def _dump(results):
        if out_dir is not None:
            _dump_partial_results(Path(out_dir), results, name=results_name)

    results = {}
    if theta_topm is not None:
        theta_topm, _src = int(theta_topm), "CLI"
    elif "readout_theta_topm" in manifest:
        theta_topm, _src = int(manifest["readout_theta_topm"] or 0), "manifest"
    else:
        theta_topm, _src = DEFAULT_READOUT_THETA_TOPM, "default"
    if theta_topm >= K:
        theta_topm = 0                          # no truncation below full width
    _cprint(f"[readout]   theta top-m={theta_topm or f'full K={K}'} (from {_src})",
            flush=True)
    readout_max_iter, _mi_src = resolve_readout_max_iter(readout_max_iter, manifest)
    readout_l2, _l2_src = resolve_readout_l2(readout_l2, manifest)
    _cprint(f"[readout]   readout l2={readout_l2:g} (from {_l2_src})", flush=True)
    _cprint(f"[readout]   readout max_iter={readout_max_iter} (from {_mi_src})",
          flush=True)
    curve_nodes = ()
    if int(curve_sample) > 0 and C > 1:
        curve_nodes = tuple(sorted(int(c) for c in np.random.default_rng(0).choice(
            np.arange(1, C), size=min(int(curve_sample), C - 1), replace=False)))
    dist = readout_arm(
        train_scored, test_scored, C, K, recall_targets=recall_targets,
        fdr_targets=fdr_targets, min_count=min_count, label=arm,
        curve_columns=curve_nodes,
        theta_topm=theta_topm, max_iter=readout_max_iter, l2=readout_l2,
        warm_start=warm_start, engine=engine,
        # The solve is the multi-hour part: a death mid-solve costs at most
        # `checkpoint_every` iterations, because the next invocation finds the
        # checkpoint next to the manifest it already reads.
        checkpoint_dir=out_dir)
    results["gated_pc"], blocks, _heads = dist
    curves = {}
    if curve_nodes:
        curves["gated_pc"] = results["gated_pc"].pop("curves")
    _dump(results)
    print(format_arm_readout(f"{arm} (pc_topics_lr)", results["gated_pc"]),
          flush=True)
    try:
        if stacked:
            # The same score blocks the arm was scored on: the closure product is
            # formed where they live, no second scoring pass, no second solve.
            _stk = stacked_readout(
                blocks, parent_int, C, recall_targets=recall_targets,
                fdr_targets=fdr_targets, min_count=min_count,
                prevalent=results["gated_pc"], arm_label=arm,
                curve_columns=curve_nodes)
            if curve_nodes:
                curves["gated_pc_stacked"] = _stk["readout"].pop("curves")
            results["gated_pc_stacked"] = _stk
            _dump(results)
            print(format_stacked_readout(_stk).replace("[driver]", "[readout]"),
                  flush=True)
    finally:
        blocks.unpersist()
    if curves and out_dir is not None:
        cname = ("readout_curves.json" if not mask_tag
                 else f"readout_curves_{mask_tag}.json")
        (Path(out_dir) / cname).write_text(json.dumps(
            {"nodes": list(curve_nodes), "arms": curves}, default=str))
        _cprint(f"[readout]   ROC/PR curves of {len(curve_nodes)} sampled nodes -> "
                f"{cname}", flush=True)
    return results



def materialize_frame(spark, df, path):
    """Write `df` to parquet at `path` (overwrite) and return it re-read and persisted
    (memory and disk), unpersisting the cached original. The returned frame's lineage
    is the parquet scan, so losing an executor costs a re-read, never a recompute of
    whatever produced `df` (exp 0181: a recompute after its broadcast was cleaned)."""
    from pyspark import StorageLevel
    df.write.mode("overwrite").parquet(path)
    out = spark.read.parquet(path).persist(StorageLevel.MEMORY_AND_DISK)
    df.unpersist()
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    run_dir = resolve_run_dir(args.run_dir, who="readout")
    # Every [readout]/[driver] line is teed to a durable readout_log.md IN THE
    # RUN DIR (the workspace disk survives cluster restarts; ~ and /tmp do not).
    # Appended, so a re-readout, an ablation sweep, and a ridge sweep all land
    # in one chronological file beside the results they produced. Separate from
    # the fit's driver_log.md, which `gated_pc_report --summary` digests.
    install_stdout_tee(run_dir / "readout_log.md")
    _cprint(f"[readout]   run dir: {run_dir}", flush=True)
    _argv = list(sys.argv[1:]) if argv is None else list(argv)
    _cprint(f"[readout]   argv: {' '.join(_argv)}", flush=True)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    C = int(manifest["C"])
    rt = [float(x) for x in args.recall_targets.split(",") if x]
    ft = [float(x) for x in args.fdr_targets.split(",") if x]
    min_count = (args.min_label_count if args.min_label_count is not None
                 else int(manifest.get("min_label_count", 20)))

    spec_over = dict(billing=args.billing, dag_source=args.dag_source,
                     mondo_version=args.mondo_version,
                     mondo_branch=args.mondo_branch,
                     mondo_cache_dir=args.mondo_cache_dir)
    # The heads' observation policy (the bundle no longer carries a mask).
    mask_mode = str(manifest.get("label_mask_mode")
                    or (manifest.get("corpus_manifest") or {}).get("label_mask_mode")
                    or "full")
    # The fit records the cache root it used, so a recovery command need not
    # remember it; an explicit --cache-uri still wins.
    cm = manifest.get("corpus_manifest") or {}
    cache_uri = args.cache_uri or cm.get("cache_uri")

    with make_spark_session(app_name="dag-gated-readout") as spark:
        # Driver-disk telemetry, IN-BAND (see disk_telemetry's docstring): this
        # is the solve that keeps dying of ENOSPC from `sc.broadcast` with every
        # ADR 0047 destroy fix active, and the two local `diskwatch` loops that
        # were supposed to catch leak #2 both died with their cluster. Printing
        # from inside the driver puts the disk history in the persisted job log
        # and in driver_log.md, where it survives the machine.
        start_disk_telemetry(
            extra_dirs=[d for d in spark.sparkContext.getConf()
                        .get("spark.local.dir", "").split(",") if d],
            log=lambda msg: _cprint(f"[readout] {msg}", flush=True))

        from _case_finding_cache import try_load
        from charmpheno.omop.case_finding_assembly import LABELS_COL

        with _phase("load the fitted model"):
            # The run's node set of record (spec 2026-10-30): the heads, the readout
            # DAG, the own codes and every per-node table read it from here.
            model = load_fitted_model(run_dir)
            _ns = model._ns()
            _cprint(f"[readout]   fitted model loaded: {len(_ns.nodes)} kept node(s), "
                    f"{len(_ns.pruned)} pruned, {len(_ns.spliced)} spliced "
                    f"(minDocsPerNode={_ns.min_docs_per_node}); C={C}", flush=True)

        with _phase("reload cached bundle"):
            spec = None
            if args.bundle_path:
                base = args.bundle_path.rstrip("/")
                cache_uri, key = base.rsplit("/", 1)
            else:
                if not cache_uri:
                    _cprint("[readout] ERROR: pass --cache-uri or --bundle-path.",
                          flush=True)
                    return 1
                spec = corpus_spec_from_manifest(
                    manifest, doc_min_length=args.doc_min_length, **spec_over)
                if native_spec_mismatch(spec, manifest):
                    _cprint("[readout] ERROR: the saved fit is an exp-0110 NATIVE "
                          "Mondo run (corpus_manifest.dag_source=mondo_native), "
                          "but the rebuild spec resolved dag_source="
                          f"{spec['dag_source']!r} — that keys, and on the MISS "
                          "rebuilds, a different label space. Drop the override, "
                          "or pass --dag-source mondo_native.", flush=True)
                    return 2
                if mondo_spec_mismatch(spec, manifest):
                    _cprint("[readout] ERROR: the saved fit's label space is MONDO "
                          "ids, but the rebuild spec resolved dag_source="
                          f"{spec['dag_source']!r} — this manifest predates "
                          "corpus_manifest recording the Mondo build inputs, so "
                          "the defaults would key (and on the MISS that wrong key "
                          "guarantees, rebuild) the WRONG corpus. Pass the fit's "
                          "own values from the experiment doc's front matter, "
                          "e.g. for exp 0104:", flush=True)
                    _cprint("[readout]   --dag-source mondo --mondo-version "
                          "2026-06-02 --min-positives 100", flush=True)
                    return 2
                key = bundle_key_from_manifest(
                    manifest, doc_min_length=args.doc_min_length, **spec_over)
            bundle = try_load(spark, cache_uri, key)
            if bundle is None and (args.no_rebuild or spec is None):
                # --no-rebuild, or a --bundle-path whose dir does not hold a bundle
                # (there is no spec to rebuild FROM in that case).
                _cprint(f"[readout] ERROR: bundle cache MISS at {cache_uri}/{key}. "
                      "The assembly source may have changed since the fit, or a "
                      "key field differs. Pass --bundle-path at the exact cached "
                      "dir, or --doc-min-length if it was omitted"
                      + (" (drop --no-rebuild to re-assemble it instead)."
                         if args.no_rebuild else "."), flush=True)
                return 2
            if bundle is None:
                # LOAD-OR-BUILD: a cold cache (a fresh cluster, a cleared bucket, or
                # a fit that predates the corpus being cached at all) is not a reason
                # to lose a finished fit. Rebuild through the fit's own seam and
                # write it through, so this is paid once.
                _cprint("[readout] cache MISS — rebuilding bundle from manifest "
                      "params (~20 min at whole-Mondo)", flush=True)
                # billing/cdr are ENVIRONMENT, not corpus identity: the fit takes
                # them from the sourced .workspace_env, and manifests from before
                # they were recorded carry neither. Fall back to the same env vars
                # here — the Makefile target sources .workspace_env before this
                # tool runs — rather than handing spark-bigquery a null
                # parentProject, which dies as an opaque py4j NPE (exp 0104's
                # fresh-cluster recovery, 08-28).
                for field, env_var, flag in (("billing", "GOOGLE_CLOUD_PROJECT",
                                              "--billing"),
                                             ("cdr", "WORKSPACE_CDR", None)):
                    if spec.get(field) is None:
                        env_val = os.environ.get(env_var)
                        if env_val:
                            spec[field] = env_val
                            _cprint(f"[readout]   {field} not in the manifest; "
                                  f"using {env_var} from the environment (the "
                                  "same source the fit used)", flush=True)
                        else:
                            _cprint(f"[readout] ERROR: a rebuild needs {field}, "
                                  "but the manifest predates recording it and "
                                  f"{env_var} is unset"
                                  + (f" — pass {flag}." if flag else
                                     " — source .workspace_env (make setup)."),
                                  flush=True)
                            return 2
                _cprint(f"[readout]   corpus: dag_source={spec['dag_source']} "
                      f"extra_domains={spec['extra_domains']} "
                      f"index_mode={spec['index_mode']} "
                      f"mondo_branch={spec['mondo_branch'] or 'ALL'}", flush=True)
                bundle = rebuild_bundle(
                    spark, spec,
                    cache_uri=(cache_uri if args.cache_write == "on" else None))
                _cprint(f"[readout]   bundle REBUILT"
                      + (f" and written to {cache_uri}/{key} (the next readout of "
                         "this run is a HIT)" if args.cache_write == "on"
                         else " (--cache-write off: not persisted)")
                      + f"; C={C}", flush=True)
            else:
                _cprint(f"[readout]   bundle loaded ({cache_uri}/{key}); C={C}",
                      flush=True)
            # The bridge (engine id -> node cid, parent_int) is the MODEL's node
            # set; the bundle contributes vocabularies, names and the code ladder.
            _br = node_bridge(model, bundle.name_by_id)
            _bmp = write_bundle_meta(run_dir, bundle, model)
            _cprint(f"[readout]   wrote bundle meta -> {_bmp}", flush=True)
            _ncm = getattr(bundle, "native_code_map", None)
            if _ncm and (args.bundle_only or not (run_dir / "code_map.tsv").exists()):
                _lcm = landed_code_map(model, _ncm, _br["int2cid"])
                _cmp = write_code_map(run_dir, _lcm)
                _cprint(f"[readout]   wrote the code map on the fitted node set "
                        f"({len(_lcm)} pairs) -> {_cmp}", flush=True)

        if args.npmi or args.npmi_cross:
            # Exp 0159: gated NPMI from the saved topics + the bundle's documents;
            # no transform, no heads.
            with _phase("gated NPMI"):
                from topic_npmi import run_npmi
                _npz = np.load(run_dir / "gated_pc_result.npz")
                _lk = sorted((k for k in _npz.files if k.startswith("lambda_")),
                             key=lambda k: int(k.split("_", 1)[1]))
                _lams = [_npz[k] for k in _lk] if _lk else [_npz["lambda"]]
                # The documents each block's gate admitted: the fit's own frontier
                # of the gate's labels column (the model's FrontierFn).
                _gcol = str(manifest.get("labels_col") or LABELS_COL)
                _fr = {sp: (attach_engine_frontier(df, model, _gcol)
                            if _gcol in df.columns else
                            attach_engine_frontier(df, model, LABELS_COL))
                       for sp, df in (("train", bundle.train_df),
                                      ("test", bundle.test_df))}
                if args.npmi:
                    run_npmi(_fr["train"], _fr["test"], run_dir, lay=model._layout(),
                             lams=_lams, n_bg=int(manifest["n_bg"]),
                             int2cid=_br["int2cid"], names=_br["name_by_id"],
                             split=args.npmi_split, top_n=args.npmi_top,
                             domains=[int(x) for x in str(args.npmi_domains).split(",")],
                             tag=args.acq_tag,
                             min_pair_count=int(args.npmi_min_pair_count))
                if args.npmi_cross:
                    from row_meaning import eta_of
                    from topic_npmi import run_npmi_cross
                    _lay = model._layout()
                    _excl = None
                    _cm = run_dir / "code_map.tsv"
                    if _cm.exists():
                        import inspect_topics as _it
                        from spark_vi.eval.topic.gated_npmi import own_code_exclusions
                        _vm0 = bundle.vocab_maps[0]
                        if _vm0 and isinstance(next(iter(_vm0)), str):
                            _vm0 = {int(k): v for k, v in _vm0.items()}
                        _excl = own_code_exclusions(_lay, _it.own_code_vocab_idx(
                            _it.load_code_map(_cm), _br["int2cid"], _vm0)) or None
                    _fc = [f"features_{m}" for m in range(len(_lams))]
                    if len(_lams) == 1 and "features_0" not in _fr["train"].columns:
                        _fc = ["features"]
                    run_npmi_cross(_fr["train"], run_dir, lay=_lay, lams=_lams,
                                   eta=eta_of(manifest), n_bg=int(manifest["n_bg"]),
                                   int2cid=_br["int2cid"], names=_br["name_by_id"],
                                   feat_cols=_fc, top_n=args.npmi_top, tag=args.acq_tag,
                                   exclude=_excl)
            return 0

        if args.differential:
            with _phase("differential with reasons (framing 1)"):
                # The members' label cells: the label-year targets on the fitted
                # node set (fit-width, engine-id index), as the heads read them.
                run_differential(
                    attach_heads_targets(bundle.test_df, model, LABELS_COL,
                                         mask_mode=mask_mode),
                    attach_heads_targets(bundle.train_df, model, LABELS_COL,
                                         mask_mode=mask_mode),
                    run_dir, args.differential,
                    adhoc=args.acq_adhoc, heads_tag=args.acq_heads,
                    max_patients=args.diff_max_patients,
                    max_train=args.diff_max_train, tag=args.acq_tag,
                    crossfit=args.diff_crossfit,
                    sidecar_uri=args.prev_sidecar_uri,
                    max_members=(args.diff_survey or None),
                    incident=args.diff_incident, groups_like=args.diff_groups_like,
                    member_rule=args.diff_members,
                    code_select=args.diff_code_select,
                    code_lambda=args.diff_code_lambda, workup=args.diff_workup,
                    workup_window=args.diff_workup_window,
                    workup_drop_done=args.diff_workup_drop_done,
                    workup_new_only=not args.diff_workup_all_facts,
                    workup_length_edges=tuple(
                        int(x) for x in args.diff_workup_length_bins.split(",") if x))
            return 0

        if args.voi_eval:
            import voi_eval as _ve
            # The same DRIFT GATE as the transform path: the count files index facts by
            # the corpus vocabulary and members by the model's node set, so a corpus
            # that drifted since the fit would count against the wrong λ columns.
            drift = bundle_drift_report(
                bundle, manifest, lambda_vocab_sizes(model.result.global_params),
                model)
            if drift:
                _cprint("[readout] ERROR: the corpus does not match the saved fit — "
                      "it has DRIFTED since the fit (a data refresh, or an "
                      "assembly-source change). Refusing to count (--voi-eval):",
                      flush=True)
                for line in drift:
                    _cprint(f"[readout]     - {line}", flush=True)
                _cprint("[readout]   Pass --bundle-path at the bundle this run was "
                      "actually fit against, or re-fit.", flush=True)
                return 2
            with _phase("VOI ranking validation: counting pass (train sample + test)"):
                # The same label-year targets on the fitted node set as --differential;
                # the train split is sampled first (seed 0), then labelled.
                _ve.run_counts(
                    attach_heads_targets(
                        bundle.train_df.sample(False, float(args.voi_eval_train_fraction),
                                               seed=0),
                        model, LABELS_COL, mask_mode=mask_mode),
                    attach_heads_targets(bundle.test_df, model, LABELS_COL,
                                         mask_mode=mask_mode),
                    run_dir, sidecar_uri=args.prev_sidecar_uri,
                    model_node_set=model._ns().to_dict())
            return 0

        if args.bundle_only:
            _cprint("[readout]   --bundle-only: bundle meta + code map written; "
                  "stopping before the transform", flush=True)
            return 0

        with _phase("transform + the heads' targets"):
            # DRIFT GATE, before a single number is computed: the corpus in hand
            # (cached or rebuilt) must be the one this λ / node set was fit against.
            drift = bundle_drift_report(
                bundle, manifest, lambda_vocab_sizes(model.result.global_params),
                model)
            if drift:
                _cprint("[readout] ERROR: the corpus does not match the saved fit — "
                      "it has DRIFTED since the fit (a data refresh, or an "
                      "assembly-source change). Refusing to score:", flush=True)
                for line in drift:
                    _cprint(f"[readout]     - {line}", flush=True)
                _cprint("[readout]   Pass --bundle-path at the bundle this run was "
                      "actually fit against, or re-fit.", flush=True)
                return 3
            if args.raw_baseline:
                # Exp 0147: no θ needed — the baseline reads the bundle's own BOW.
                train_scored, test_scored = bundle.train_df, bundle.test_df
            else:
                train_scored = model.transform(bundle.train_df)
                test_scored = model.transform(bundle.test_df)
            # The heads' per-node targets (spec 2026-10-30 R6, R8): the label year's
            # attested nodes (`labels`, whatever gated the fit) landed on the MODEL's
            # node set; index 0 the root, index e the model's engine node e.
            train_scored = attach_heads_targets(
                train_scored, model, LABELS_COL, mask_mode=mask_mode).cache()
            test_scored = attach_heads_targets(
                test_scored, model, LABELS_COL, mask_mode=mask_mode).cache()
            _cprint(f"[readout]   heads' targets: {LABELS_COL!r} on the fitted node "
                    f"set, labelMaskMode={mask_mode}", flush=True)

        # WP-B (spec 2026-10-07 §D1/§D4): a label-set fit is FLAT, and the
        # bundle's closure mask on a flat forest is a full mask (insight 0096:
        # 70.7M cells). The read gets the hierarchy the fit was denied: the
        # Mondo readout DAG over the label nodes + grouping ancestors, applied to
        # the SCORED frames as column arithmetic. Nothing in the bundle, the
        # cache or a hashed module moves; the manifest's C stays the fit's.
        _rdag = None
        _C_ro = C
        _parent_ro = _br["parent_int"]
        _cm = manifest.get("corpus_manifest") or {}
        from readout_dag import resolve_readout_hierarchy
        if resolve_readout_hierarchy(args.readout_hierarchy, manifest):
            with _phase("readout DAG (Mondo hierarchy over the flat fit)"):
                from readout_dag import (
                    build_readout_dag, format_readout_dag_report,
                    load_mondo_parent_adj, widen_labels_to_readout,
                    write_readout_dag)
                _mv = args.mondo_version or _cm.get("mondo_version")
                _mcd = args.mondo_cache_dir or _cm.get("mondo_cache_dir") or "data/mondo"
                if not _mv:
                    raise SystemExit("[readout] --readout-hierarchy mondo needs the "
                                     "Mondo version (manifest corpus_manifest."
                                     "mondo_version or --mondo-version)")
                _padj, _mnames = load_mondo_parent_adj(_mv, _mcd)
                _rdag = build_readout_dag(_br["int2cid"], _padj, names=_mnames)
                _cprint(format_readout_dag_report(_rdag), flush=True)
                _rp = write_readout_dag(run_dir, _rdag)
                _cprint(f"[readout]   wrote {_rp}", flush=True)
                _mm = mask_mode
                _tr_w = widen_labels_to_readout(train_scored, _rdag, mask_mode=_mm).cache()
                _te_w = widen_labels_to_readout(test_scored, _rdag, mask_mode=_mm).cache()
                # Materialize the widened frames off the cached transforms, then
                # drop the fit-width copies: the solver's repeated passes read
                # the widened train frame, never these.
                # The prevalence check scores the test split only: never
                # materialize the (much larger) train transform for it.
                _n_tr = ("not materialized" if args.prevalence_check
                         else _tr_w.count())
                _n_te = _te_w.count()
                train_scored.unpersist(); test_scored.unpersist()
                train_scored, test_scored = _tr_w, _te_w
                _C_ro, _parent_ro = int(_rdag.C), _rdag.parent_int
                _cprint(f"[readout]   frames widened to the readout node space: "
                      f"C={_C_ro} (fit C={C}), mask mode={_mm}, train docs={_n_tr} "
                      f"test docs={_n_te}", flush=True)

        # Exp 0181 (2026-12-16): the scored frames are cached transforms whose lineage
        # is the CAVI inference, a Python UDF holding a broadcast. When executors die
        # late in the solve, Spark recomputes lost cache blocks from that lineage, after
        # the broadcast has been cleaned up ("Attempted to use Broadcast after it was
        # destroyed"), and the readout fails. Writing them to HDFS once cuts the lineage:
        # a lost block is re-read from parquet, and the CAVI pass runs exactly once.
        _scratch = (f"{str(cache_uri).rstrip('/').rsplit('/', 1)[0]}/readout_scratch/"
                    f"{run_dir.name}" if cache_uri and args.materialize_scored == "on"
                    else None)
        if _scratch and not args.raw_baseline:
            with _phase("materialize the scored frames to HDFS"):
                test_scored = materialize_frame(spark, test_scored, f"{_scratch}/test")
                if not args.prevalence_check:
                    train_scored = materialize_frame(spark, train_scored,
                                                     f"{_scratch}/train")
                _cprint(f"[readout]   scored frames written to {_scratch} and re-read "
                        f"(a lost executor re-reads them; nothing recomputes the "
                        f"transform)", flush=True)

        if args.prevalence_check:
            if _rdag is None:
                raise SystemExit("[readout] --prevalence-check needs the Mondo readout DAG")
            if args.raw_baseline:
                # Exp 0147 re-check from SAVED raw heads: the exact token list the
                # solve used (raw_baseline_tokens.json), test split only, no solve.
                _tj = json.loads((run_dir / _raw_tokens_name(args.raw_select))
                                 .read_text())
                if int(_tj["n"]) != int(args.raw_baseline):
                    raise SystemExit(f"[readout] raw_baseline_tokens.json has n="
                                     f"{_tj['n']}, not --raw-baseline {args.raw_baseline}")
                _sel = [(int(d), int(i)) for d, i in _tj["tokens"]]
                _te_r = attach_raw_presence(test_scored, _sel, _tj["feat_cols"]).cache()
                _cprint(f"[readout]   raw baseline (saved tokens): {len(_sel)} tokens, "
                        f"test docs={_te_r.count()}", flush=True)
                test_scored.unpersist()
                test_scored = _te_r
            # With --readout-nodes, report on the same node subset as the solve that
            # wrote the heads (exp 0181: re-running a ribbon run's check from its saved
            # heads, after the in-run check lost its sidecar with the cluster).
            _pc_keep = None
            if args.readout_nodes:
                from dismech_ribbon import load_label_set
                _pids, _pident, _ = load_label_set(args.readout_nodes)
                _pc_keep = readout_node_keep(
                    _rdag.parent_int, _rdag.int2cid,
                    [int(str(x).split(":", 1)[1]) for x in _pids], _C_ro)
                _cprint(f"[readout]   node subset {_pident}: {sum(_pc_keep)} of "
                        f"{_C_ro} readout heads reported", flush=True)
            with _phase("prevalence check (insight 0100)"):
                run_prevalence_check(
                    test_scored, run_dir, C=_C_ro, parent_int=_parent_ro,
                    heads_tag=args.acq_heads, tag=args.acq_tag,
                    node_subset=_pc_keep,
                    history=(dict(readout_int2cid=_rdag.int2cid, parent_adj=_padj,
                                  sidecar_uri=args.prev_sidecar_uri)
                             if args.prev_history else None))
            return 0

        _manifest_ro = manifest
        if args.raw_baseline:
            if args.readout_theta_topm:
                raise SystemExit("[readout] --raw-baseline: the features are binary "
                                 "codes; drop --readout-theta-topm")
            with _phase(f"raw-code baseline features (exp 0147, top {args.raw_baseline})"):
                _fcols = raw_feature_cols(train_scored)
                _sel = select_raw_codes(train_scored, args.raw_baseline, _fcols)
                if args.raw_select == "model":
                    _freq = set(_sel)
                    _sel = select_model_codes(_load_lambda(run_dir),
                                              int(manifest["n_bg"]), args.raw_baseline)
                    _cprint(f"[readout]   raw baseline, MODEL-selected: {len(_sel)} "
                            f"tokens from the node topics; {len(_freq & set(_sel))} also "
                            f"in the frequency top {args.raw_baseline}", flush=True)
                elif args.raw_select == "relevance":
                    import inspect_topics as _it
                    from spark_vi.eval.topic.gated_npmi import own_code_exclusions
                    _freq = set(_sel)
                    _quota = {}
                    for d, _i in _sel:
                        _quota[d] = _quota.get(d, 0) + 1
                    _lay = model._layout()
                    _vm0 = bundle.vocab_maps[0]
                    if _vm0 and isinstance(next(iter(_vm0)), str):
                        _vm0 = {int(k): v for k, v in _vm0.items()}
                    _own = _it.own_code_vocab_idx(
                        _it.load_code_map(run_dir / "code_map.tsv"),
                        _br["int2cid"], _vm0)
                    _excl = own_code_exclusions(_lay, _own)
                    if not _excl:
                        raise SystemExit("[readout] --raw-select relevance: no own codes "
                                         "mapped into the condition vocab (code_map.tsv "
                                         "vs bundle ids?) — refusing to run unexcluded")
                    _cprint(f"[readout]   relevance selector: own+descendant codes "
                            f"excluded on {len(_excl)} topics", flush=True)
                    _sel = select_relevance_codes(
                        _load_lambda(run_dir), int(manifest["n_bg"]), _quota,
                        rel_lambda=args.raw_rel_lambda, exclude=_excl)
                    _cprint(f"[readout]   raw baseline, RELEVANCE-selected (λ="
                            f"{args.raw_rel_lambda:g}, own+descendant codes excluded, "
                            f"per-domain quota {_quota}): {len(_sel)} tokens; "
                            f"{len(_freq & set(_sel))} also in the frequency top "
                            f"{args.raw_baseline}", flush=True)
                _tr_r = attach_raw_presence(train_scored, _sel, _fcols).cache()
                _te_r = attach_raw_presence(test_scored, _sel, _fcols).cache()
                _by_dom = {}
                for d, _i in _sel:
                    _by_dom[d] = _by_dom.get(d, 0) + 1
                _cprint(f"[readout]   raw baseline: {len(_sel)} tokens by train document "
                        f"frequency over {_fcols} (per domain {_by_dom}); train docs="
                        f"{_tr_r.count()} test docs={_te_r.count()}", flush=True)
                train_scored.unpersist(); test_scored.unpersist()
                train_scored, test_scored = _tr_r, _te_r
                _manifest_ro = dict(manifest, K=len(_sel), readout_theta_topm=0)
                (run_dir / _raw_tokens_name(args.raw_select)).write_text(json.dumps(
                    {"n": len(_sel), "feat_cols": _fcols, "select": args.raw_select,
                     "tokens": [[int(d), int(i)] for d, i in _sel]}))
        _test_unmasked = test_scored
        if args.readout_nodes:
            if _rdag is None:
                raise SystemExit("[readout] --readout-nodes needs the Mondo readout DAG "
                                 "(--readout-hierarchy mondo)")
            from dismech_ribbon import load_label_set
            _ids, _ident, _rb = load_label_set(args.readout_nodes)
            _cids = [int(str(x).split(":", 1)[1]) for x in _ids]
            _keep = readout_node_keep(_rdag.parent_int, _rdag.int2cid, _cids, _C_ro)
            _cprint(f"[readout]   node subset {_ident}: {len(_ids)} terms -> "
                    f"{sum(_keep)} of {_C_ro} readout heads kept (with ancestors and "
                    f"root); the rest masked to constants", flush=True)
            train_scored = mask_to_nodes(train_scored, _keep)
            test_scored = mask_to_nodes(test_scored, _keep)
        with _phase("score"):
            _mtag = None
            if args.readout_theta_topm is not None:
                # A CLI top-m override is a pricing experiment, not the record:
                # tag its outputs so they never overwrite results_readout.json
                # (or a mask run at the manifest's top-m).
                _mtag = f"topm{int(args.readout_theta_topm)}"
            elif ("readout_theta_topm" not in _manifest_ro
                  and float(_manifest_ro.get("readout_theta_mass", 0) or 0) > 0):
                # An older record resolved its width from a mass target (removed);
                # the default width is not that record's design, so tag it.
                _mtag = f"topm{DEFAULT_READOUT_THETA_TOPM}"
                _cprint(f"[readout]   manifest recorded a theta MASS target (no "
                        f"longer supported); reading at the default top-m="
                        f"{DEFAULT_READOUT_THETA_TOPM}, outputs tagged {_mtag}",
                        flush=True)
            if args.raw_baseline:
                _mtag = ({"model": "rawm", "relevance": "rawr"}.get(args.raw_select, "raw")
                         + f"{int(args.raw_baseline)}" + (f"_{_mtag}" if _mtag else ""))
            if args.readout_nodes:
                _ntag = "nodes" + (f"_{args.readout_nodes_tag}"
                                   if args.readout_nodes_tag else "")
                _mtag = _ntag + (f"_{_mtag}" if _mtag else "")
            if args.readout_stacked:
                # Its own tag: the arm re-solves the SAME heads plus a changed
                # root head, and the record's results/heads files stay the
                # prevalent arm's.
                _mtag = "stacked" + (f"_{_mtag}" if _mtag else "")
                _cprint(f"[readout]   STACKED arm requested: results -> "
                      f"results_readout_{_mtag}.json, heads -> "
                      f"readout_heads_gated_pc_{_mtag}.npz (record untouched)",
                      flush=True)
            # A re-solve with a different budget or start is a convergence check,
            # not the record: tag it so the record's results/heads stay put. An
            # explicit cap EQUAL to the manifest's (a recovery) keeps the record's
            # name, as before.
            _warm = None
            if args.readout_warm_from:
                _wl = f"gated_pc_{args.readout_warm_from}"
                _wh = read_heads(run_dir, _wl, C=_C_ro,
                                          K=int(_manifest_ro["K"]))
                if _wh is None:
                    raise SystemExit(f"[readout] --readout-warm-from: no usable "
                                     f"readout_heads_{_wl}.npz in {run_dir}")
                _warm = (_wh[0], _wh[1])
                _mtag = (f"{_mtag}_" if _mtag else "") + "warm"
            if args.readout_max_iter is not None:
                _rec_mi = resolve_readout_max_iter(None, _manifest_ro)[0]
                if int(args.readout_max_iter) != _rec_mi or _warm is not None:
                    _mtag = (f"{_mtag}_" if _mtag else "") + f"it{int(args.readout_max_iter)}"
            if _warm is not None or args.readout_max_iter is not None:
                _cprint(f"[readout]   convergence re-solve: "
                      f"{'warm from ' + args.readout_warm_from if _warm else 'cold'}, "
                      f"max_iter={args.readout_max_iter or 'manifest'} -> tag {_mtag}",
                      flush=True)
            _rname = ("results_readout.json" if not _mtag
                      else f"results_readout_{_mtag}.json")
            run_readout(train_scored, test_scored, _manifest_ro, recall_targets=rt,
                        fdr_targets=ft, min_count=min_count,
                        out_dir=run_dir,
                        theta_topm=(0 if args.raw_baseline
                                    else args.readout_theta_topm),
                        readout_max_iter=args.readout_max_iter,
                        readout_l2=args.readout_l2,
                        mask_tag=_mtag, stacked=bool(args.readout_stacked),
                        parent_int=_parent_ro,
                        C=_C_ro,
                        warm_start=_warm, engine=args.readout_engine,
                        curve_sample=args.readout_curves)
            _cprint(f"[readout]   arm results written to {run_dir / _rname}",
                  flush=True)
            if ((args.raw_baseline or args.readout_nodes or args.prev_history)
                    and args.readout_stacked):
                # --prev-history alone asks for the new-diagnosis check too (exp 0153:
                # a plain readout with it silently skipped the check).
                # The comparison that matters: these heads vs the record's on the
                # SAME unmasked test split under the same prior rule (0143/0145: the
                # record's stacked incident macro AUC 0.702 / 0.694, flat 0.616 /
                # 0.612).
                with _phase(f"prevalence check on the {_mtag} heads"):
                    run_prevalence_check(
                        _test_unmasked, run_dir, C=_C_ro, parent_int=_parent_ro,
                        heads_tag=_mtag, tag=_mtag,
                        node_subset=(_keep if args.readout_nodes else None),
                        history=(dict(readout_int2cid=_rdag.int2cid, parent_adj=_padj,
                                      sidecar_uri=args.prev_sidecar_uri)
                                 if args.prev_history and _rdag is not None else None))
                _test_unmasked.unpersist()
            train_scored.unpersist(); test_scored.unpersist()

            # Echo the other arms' stored summary (only gated_pc can be re-scored).
            # `results` is legitimately absent-or-null on a FIT-ONLY manifest:
            # `dag_gated_fit` writes the npz + manifest as soon as the fit lands
            # (`partial="fit-only"`) so a readout death cannot cost the fit, which
            # is precisely the run this tool exists to rescue — so say what is
            # missing rather than echoing nothing, and never index into it.
            if manifest.get("partial"):
                _cprint(f"[readout]   manifest marked partial="
                      f"{manifest['partial']!r}: the fit landed but its own "
                      "readout did not, so there are no stored arm results to "
                      "echo (the numbers above are this re-readout's).",
                      flush=True)
            for name, res in (manifest.get("results") or {}).items():
                if name in ("gated_pc", "gated_pc_head"):
                    continue
                rk = res.get("ranking", res)   # tolerate old flat-macro manifests
                auc = rk.get("auc"); ap = rk.get("ap")
                _cprint(f"[readout]   (manifest) {name}: AUC="
                      f"{'n/a' if auc is None else f'{auc:.4f}'} "
                      f"AP={'n/a' if ap is None else f'{ap:.4f}'}", flush=True)
    return 0


if __name__ == "__main__":
    # A client-mode spark-submit driver does not end when main() returns: the
    # SparkSubmit JVM that owns this process waits on a non-daemon Dataproc
    # metrics-publisher thread stuck in a socket write (jstack, 2026-09-12),
    # and a CHAINED sweep waits on the JVM. `hard_exit` flushes the durable
    # log, takes the JVM down through the gateway, then os._exit's — see its
    # docstring in _driver_common for the full diagnosis.
    try:
        _rc = main()
    except SystemExit as _e:                      # argparse errors etc.
        if isinstance(_e.code, int):
            _rc = _e.code
        else:
            # A SystemExit("message") is a refusal with its reason (e.g. the
            # prevalence check's sidecar MISS): print it, or the log ends silently
            # with only make's "Error 1" (exp 0198).
            if _e.code is not None:
                print(f"[readout] EXIT: {_e.code}", flush=True)
            _rc = 1
    except BaseException:                         # a crash must not wedge the sweep either
        import traceback
        traceback.print_exc()
        _rc = 1
    hard_exit(_rc)
