"""Leaves-first gate schedule plumbing (exp 0153/0154): front matter -> fit argv,
and the driver flags -> estimator Params."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "analysis" / "cloud"),
           str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_experiment as rex  # noqa: E402

BASE = {"source_table": "t", "person_mod": 1, "vocab_size": 5000, "min_df": 20,
        "min_patient_count": 20, "doc_min_length": 10, "max_iter": 100,
        "min_n": 0, "n_bg": 8, "tpn": 1, "seed": 0, "readout_mode": "distributed"}


def test_gate_warm_front_matter_is_emitted_only_when_set(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    plain = rex.build_dag_gated_args(dict(BASE), "/tmp/out")
    assert "--gate-warm" not in plain and "--gate-no-open-seed" not in plain
    on = rex.build_dag_gated_args(dict(BASE, gate_warm=5), "/tmp/out")
    assert on[on.index("--gate-warm") + 1] == "5" and "--gate-no-open-seed" not in on


def test_gene_front_matter_reaches_fit_argv(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    plain = rex.build_dag_gated_args(dict(BASE), "/tmp/out")
    assert "--gene-domain" not in plain
    args = rex.build_dag_gated_args(dict(
        BASE, gene_domain="merged_con", gene_carriers_uri="gs://bucket/carriers",
        gene_min_gq=25, gene_max_per_person=18,
        gene_flagged_samples_uri="gs://bucket/flagged.tsv"), "/tmp/out")
    assert args[args.index("--gene-domain") + 1] == "merged_con"
    assert args[args.index("--gene-carriers-uri") + 1] == "gs://bucket/carriers"
    assert args[args.index("--gene-min-gq") + 1] == "25"
    assert args[args.index("--gene-max-per-person") + 1] == "18"
    assert args[args.index("--gene-flagged-samples-uri") + 1] == "gs://bucket/flagged.tsv"


def test_doc_floor_mode_front_matter_reaches_fit_argv(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    plain = rex.build_dag_gated_args(dict(BASE), "/tmp/out")
    assert "--doc-floor-mode" not in plain
    args = rex.build_dag_gated_args(dict(BASE, doc_floor_mode="total"), "/tmp/out")
    assert args[args.index("--doc-floor-mode") + 1] == "total"


def test_doc_floor_mode_cli_default_is_total():
    import dag_gated_fit as gpc
    ns = gpc.parse_args(["--cdr", "c", "--billing", "b", "--out-dir", "o"])
    assert ns.doc_floor_mode == "total"
    ns = gpc.parse_args(
        ["--cdr", "c", "--billing", "b", "--out-dir", "o", "--doc-floor-mode", "per_domain"])
    assert ns.doc_floor_mode == "per_domain"


def test_pre_0189_multidomain_experiments_pin_per_domain():
    """The default moved to total on 2026-12-22. Every earlier multi-domain gated
    experiment must say per_domain in its front matter, so re-running it rebuilds
    the corpus it actually ran on."""
    from pathlib import Path
    root = Path(rex.__file__).resolve().parents[1]
    missing = []
    for doc in sorted((root / "docs" / "experiments").glob("[0-9][0-9][0-9][0-9]-*.md")):
        try:
            fm = rex.read_frontmatter(doc)
        except ValueError:  # a log entry without front matter is not runnable
            continue
        if not fm or fm.get("model_class") not in ("dag_gated", "gated_pc") or int(fm.get("id", 0)) >= 189:
            continue
        if "cohort" not in fm:  # readout-only docs on an earlier run: nothing to fit
            continue
        try:
            defaults = rex.load_defaults(fm["cohort"], rex.DEFAULTS_DIR)
        except FileNotFoundError:  # a cohort whose defaults file is gone cannot re-run
            continue
        eff = rex.merge_config(defaults, fm)
        if eff.get("extra_domains") and fm.get("doc_floor_mode") != "per_domain":
            missing.append(doc.name)
    assert not missing, missing


def test_driver_flags_reach_the_estimator():
    """The driver's flags override the recommended preset; the corpus-derived inputs
    (DAG, labels column, feature columns, vocabularies, node -> terms) reach the
    estimator's Params in user ids. Unset flags keep the preset."""
    import argparse
    import dag_gated_fit as gpc
    from spark_vi.mllib.topic.dag_gated_lda import RECOMMENDED_PARAMS
    dag = {"MONDO:0000001": [], "MONDO:0000002": ["MONDO:0000001"]}
    args = argparse.Namespace(
        gate_warm=4, gate_seed_mode="balanced", gate_seed_leaves=True,
        n_bg=2, tpn=2, max_iter=7, tau0=None, kappa=None, subsampling_rate=None,
        gamma_shape=None, cavi_max_iter=None, cavi_tol=None,
        optimize_doc_concentration=None, doc_concentration=None, seed=3,
        min_docs_per_node=None,
        _dag=dag, _labels_col="gate_labels", _domain_cols=["features_0"],
        _vocabularies=[["101", "102", "103"]],
        _node_terms={"MONDO:0000002": [("features_0", "103")]},
        _topic_concentration=[0.25])
    est = gpc._build_estimator(args)
    g = est.getOrDefault
    assert type(est).__name__ == "DagGatedLDAEstimator"
    assert g("gateWarm") == 4 and g("gateOpenSeed") is True
    assert g("gateSeedMode") == "balanced" and g("gateSeedLeaves") is True
    assert g("gateNBg") == 2 and g("gateTpn") == 2 and g("maxIter") == 7
    assert g("seed") == 3
    # unset flags: the preset's values
    assert g("learningOffset") == RECOMMENDED_PARAMS["learningOffset"]
    assert g("subsamplingRate") == RECOMMENDED_PARAMS["subsamplingRate"]
    assert g("docConcentration") == RECOMMENDED_PARAMS["docConcentration"]
    assert g("optimizeDocConcentration") is False
    # the corpus' inputs, and the clinical node-set threshold (>= the egress floor)
    assert g("minDocsPerNode") == gpc.DEFAULT_MIN_DOCS_PER_NODE == 100
    assert g("labelsCol") == "gate_labels"
    assert g("featuresCols") == ["features_0"]
    assert est.getDag() == dag
    assert est.getVocabularies() == [["101", "102", "103"]]
    assert est.getNodeTerms() == {"MONDO:0000002": [("features_0", "103")]}
    assert g("topicConcentration") == [0.25]


def test_the_corpus_helpers_build_vocabularies_and_node_terms():
    import dag_gated_fit as gpc
    assert gpc.vocabularies_of([{101: 1, 100: 0}, {7: 0}]) == [["100", "101"], ["7"]]
    nt = gpc.node_terms_of([(101, "M:1"), (102, "M:1"), (999, "M:2")],
                           {101: 0, 102: 1})
    assert nt == {"M:1": [("features_0", "101"), ("features_0", "102")]}


def test_topic_concentration_resolution():
    """--topic-concentration: unset, one value, one per domain, or inv_vocab."""
    import pytest
    import dag_gated_fit as gpc
    assert gpc.topic_concentration_of(None, [4, 5]) is None
    assert gpc.topic_concentration_of("0.01", [4, 5]) == [0.01]
    assert gpc.topic_concentration_of("0.01,0.2", [4, 5]) == [0.01, 0.2]
    assert gpc.topic_concentration_of("inv_vocab", [4, 5]) == [0.25, 0.2]
    for bad in ("0", "0.1,0.2,0.3", "-1"):
        with pytest.raises(ValueError):
            gpc.topic_concentration_of(bad, [4, 5])


def test_topic_concentration_per_doc_mean():
    """per_doc_mean:k -> eta_m = k * mean tokens per doc / V_m: a row's prior mass is
    k documents' worth of its domain (exp 0191)."""
    import pytest
    import dag_gated_fit as gpc
    eta = gpc.topic_concentration_of("per_doc_mean:20", [4, 5], mean_tokens=[2.0, 10.0])
    assert eta == pytest.approx([20 * 2.0 / 4, 20 * 10.0 / 5])
    assert [e * v for e, v in zip(eta, [4, 5])] == pytest.approx([40.0, 200.0])
    assert gpc.topic_concentration_of("per_doc_mean", [4], mean_tokens=[2.0]) == [0.5]
    assert gpc.per_doc_mean_k("PER_DOC_MEAN:5") == 5.0 and gpc.per_doc_mean_k("inv_vocab") is None
    for bad, mt in (("per_doc_mean:20", None), ("per_doc_mean:20", [2.0]),
                    ("per_doc_mean:0", [2.0, 1.0]), ("per_doc_mean:20", [2.0, 0.0])):
        with pytest.raises(ValueError):
            gpc.topic_concentration_of(bad, [4, 5], mean_tokens=mt)


def test_mean_tokens_per_doc_counts_empty_rows_as_zero(spark):
    from pyspark.ml.linalg import Vectors
    import dag_gated_fit as gpc
    df = spark.createDataFrame(
        [(Vectors.sparse(3, [0, 2], [2.0, 1.0]), Vectors.sparse(2, [], [])),
         (Vectors.sparse(3, [1], [3.0]), Vectors.sparse(2, [1], [1.0]))],
        ["features_0", "features_1"])
    assert gpc.mean_tokens_per_doc(df, ["features_0", "features_1"]) == [3.0, 0.5]


def test_topic_concentration_front_matter_is_emitted_only_when_set(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    plain = rex.build_dag_gated_args(dict(BASE), "/tmp/out")
    assert "--topic-concentration" not in plain
    for fm, want in (("inv_vocab", "inv_vocab"), (0.01, "0.01"),
                     ([0.01, 0.2], "0.01,0.2")):
        a = rex.build_dag_gated_args(dict(BASE, topic_concentration=fm), "/tmp/out")
        assert a[a.index("--topic-concentration") + 1] == want


def test_gate_schedule_options_front_matter_reaches_fit_argv(monkeypatch):
    """gate_clock / gate_background_open / gate_background_init (spark-vi PR #30):
    emitted only when set, so a front matter without them keeps the preset."""
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    plain = rex.build_dag_gated_args(dict(BASE), "/tmp/out")
    for flag in ("--gate-clock", "--gate-background-open", "--gate-background-init"):
        assert flag not in plain
    args = rex.build_dag_gated_args(dict(
        BASE, gate_clock="block", gate_background_open="start",
        gate_background_init="corpus"), "/tmp/out")
    assert args[args.index("--gate-clock") + 1] == "block"
    assert args[args.index("--gate-background-open") + 1] == "start"
    assert args[args.index("--gate-background-init") + 1] == "corpus"


def test_gate_schedule_options_reach_the_estimator():
    """The three flags parse, reach their estimator Params, and default to the
    preset (global / start / random) when unset."""
    import pytest
    import dag_gated_fit as gpc
    base = ["--cdr", "c", "--billing", "b", "--out-dir", "o"]
    ns = gpc.parse_args(base)
    assert ns.gate_clock is None and ns.gate_background_open is None
    assert ns.gate_background_init is None
    from spark_vi.mllib.topic.dag_gated_lda import RECOMMENDED_PARAMS
    est = gpc._build_estimator(ns)
    g = est.getOrDefault
    assert g("gateClock") == "global" and g("gateBackgroundOpen") == "start"
    assert g("gateBackgroundInit") == RECOMMENDED_PARAMS.get("gateBackgroundInit",
                                                             "random")
    ns = gpc.parse_args(base + ["--gate-clock", "block", "--gate-background-open",
                                "start", "--gate-background-init", "corpus"])
    est = gpc._build_estimator(ns)
    g = est.getOrDefault
    assert g("gateClock") == "block" and g("gateBackgroundOpen") == "start"
    assert g("gateBackgroundInit") == "corpus"
    with pytest.raises(SystemExit):
        gpc.parse_args(base + ["--gate-background-init", "mean"])


def test_pre_0197_gated_experiments_pin_random_background_init():
    """The recommended preset moved to gateBackgroundInit 'corpus' after exp 0197.
    Every earlier gated experiment must say 'random' in its front matter, so
    re-running it fits what it actually ran."""
    from pathlib import Path
    root = Path(rex.__file__).resolve().parents[1]
    missing = []
    for doc in sorted((root / "docs" / "experiments").glob("[0-9][0-9][0-9][0-9]-*.md")):
        try:
            fm = rex.read_frontmatter(doc)
        except ValueError:
            continue
        if not fm or fm.get("model_class") not in ("dag_gated", "gated_pc"):
            continue
        if int(fm.get("id", 0)) >= 197 or "cohort" not in fm:
            continue
        if fm.get("gate_background_init") != "random":
            missing.append(doc.name)
    assert not missing, missing
