"""analysis/cloud/voi_eval.py: umbrellas, subtree profiles, model VOI table."""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "analysis" / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "analysis" / "cloud"))

import voi_eval as ve  # noqa: E402

# A(1) -> B(2), C(3), D(4); E(5) under B.
NODE_SET = {
    "nodes": ["A", "B", "C", "D", "E"],
    "parents": [["A", []], ["B", ["A"]], ["C", ["A"]], ["D", ["A"]], ["E", ["B"]]],
    "support": [["A", 9], ["B", 9], ["C", 9], ["D", 9], ["E", 9]],
}


def test_umbrellas_and_subtrees():
    assert ve.umbrella_members(NODE_SET) == {1: [2, 3, 4]}
    sub = ve.subtree(NODE_SET)
    assert sub[2] == [2, 5]
    assert sub[1] == [1, 2, 3, 4, 5]
    assert sub[3] == [3]


def test_model_table_ranks_the_contrasting_fact_first():
    n_bg = 1
    lam = np.zeros((3, 4))
    lam[0] = 1.0                      # background, flat
    lam[1] = [5, 0.0, 2.5, 2.5]       # topic of member 2: 0.5 on fact 0
    lam[2] = [0.0, 5, 2.5, 2.5]       # topic of member 3: 0.5 on fact 1
    ev = np.ones(3)
    blocks = {2: [1], 3: [2]}
    subs = {2: [2], 3: [3]}
    out = ve.model_table(lam, ev, n_bg, blocks, [2, 3], {2: 50, 3: 50}, {3},
                         subtrees=subs)
    eig = out["eig"]
    assert out["members"] == [2, 3]
    assert int(np.argmax(eig)) in (0, 1)
    assert eig[3] == -np.inf
    assert abs(eig[0] - eig[1]) < 1e-9
    assert out["favoured"][0] != out["favoured"][1]


def test_member_profile_uses_the_subtree():
    n_bg = 1
    lam = np.ones((4, 4))
    lam[1] = [5, 5, 0.0, 5]           # B: nothing on fact 2
    lam[2] = [5, 5, 0.0, 5]           # C: nothing on fact 2
    lam[3] = [0.0, 0.0, 10, 0.0]      # E: heavy on fact 2
    ev = np.ones(4)
    blocks = {2: [1], 3: [2], 5: [3]}
    subs = {2: [2, 5], 3: [3]}
    out = ve.model_table(lam, ev, n_bg, blocks, [2, 3], {2: 1, 3: 1}, set(),
                         subtrees=subs)
    P = out["presence"]
    assert P[0, 2] > P[1, 2]


def test_exclusions_union_of_subtree_own_codes():
    own = {2: [0, 1], 5: [3], 9: [7]}
    assert ve.exclusions(own, [2, 5]) == {0, 1, 3}


def test_empirical_mi_is_zero_for_independence_and_positive_for_a_perfect_split():
    assert abs(ve.empirical_mi(np.array([50, 50]), np.array([100, 100]))) < 0.02
    assert abs(ve.empirical_mi(np.array([100, 0]), np.array([100, 100])) - 1.0) < 0.02


def test_score_pair_beats_random_when_the_model_ranks_the_informative_fact_first():
    # 12 candidate facts; facts 0, 1 informative (member 0 only), 2..11 null (50/50).
    # Train prevalence ranks null fact 11 first.
    totals = np.array([100, 100])
    present = np.array([[60, 55] + [50] * 10, [20, 25] + [50] * 10])
    eig = np.array([2.0, 1.9] + [0.1 - 0.001 * i for i in range(10)])
    train = present.copy()
    train[:, 11] = [90, 90]
    r = ve.score_pair(eig, present, totals, train)
    assert r["n_cand"] == 12 and r["eligible"] is True
    assert r["model_5"] > r["random_5"]
    assert r["model_5"] > r["freq_5"]
    assert r["oracle_5"] >= r["model_5"]
    assert r["spearman"] > 0


def test_score_pair_with_three_candidates_is_ineligible_with_nan_metrics():
    totals = np.array([100, 100])
    present = np.array([[100, 50, 50], [0, 50, 50]])
    r = ve.score_pair(np.array([3.0, 2.0, 1.0]), present, totals, present, kmax=(1,))
    assert r["n_cand"] == 3 and r["eligible"] is False
    assert np.isnan(r["spearman"]) and np.isnan(r["model_1"]) and np.isnan(r["oracle_1"])


def test_score_pair_with_too_few_candidates_is_ineligible():
    r = ve.score_pair(np.array([1.0, 2.0]), np.array([[5, 3], [4, 2]]),
                      np.array([100, 100]), np.zeros((2, 2)))
    assert r["eligible"] is False and r["n_cand"] == 0 and np.isnan(r["spearman"])


def test_member_floor_can_make_an_umbrella_ineligible():
    assert ve.kept_members({2: 30, 3: 10}) == [2]


def test_nested_free_drops_an_umbrella_with_an_eligible_one_below():
    sub = ve.subtree(NODE_SET)
    assert ve.nested_free({1, 2}, sub) == {2}
    assert ve.nested_free({1, 3}, sub) == {3}
    assert ve.nested_free({2, 3}, sub) == {2, 3}


def _res(rho, m5, r5, f5, **kw):
    d = dict(umbrella=1, domain="gene", majority=0.4, rare=False, nested_free=True,
             population="all", spearman=rho, model_5=m5, random_5=r5, freq_5=f5, oracle_5=1.0)
    d.update(kw)
    return d


def test_summary_reports_h1_h2_on_nested_free_pairs():
    good = [_res(0.3, 0.5, 0.2, 0.3) for _ in range(3)]
    lines = ve.summary_lines(good)
    assert any("H1" in l and "holds" in l and "does not" not in l for l in lines)
    assert any("H2" in l and "holds" in l and "does not" not in l for l in lines)
    bad = [_res(-0.3, 0.1, 0.2, 0.3, nested_free=True) for _ in range(3)]
    assert any("H1" in l and "does not hold" in l for l in ve.summary_lines(bad))
    assert any("majority <= 0.5" in l for l in lines)


# --------------------------------------------------------------------------------------
# Counting pass (row function + Spark)
# --------------------------------------------------------------------------------------

# Umbrella 1 -> members 2, 3, 4; umbrella 7 -> members 8, 9. Label vectors are fit-width
# (index 0 the root, index e the engine id e), closure already applied.
UMBS = {1: [2, 3, 4], 7: [8, 9]}


def _label(pos, C=10):
    y = [0.0] * C
    for e in pos:
        y[e] = 1.0
    return y


def test_umb_index_maps_each_member_to_its_umbrella_positions():
    idx = ve.umb_index(UMBS)
    assert idx["members"] == {1: [2, 3, 4], 7: [8, 9]}
    assert idx["by_member"][3] == [(1, 1)]
    assert idx["by_member"][9] == [(7, 1)]


def test_row_keys_single_member_row_emits_facts_and_total():
    idx = ve.umb_index(UMBS)
    keys = ve.row_keys(_label([0, 1, 3]), {0: [5, 6], 2: [11]}, idx, None)
    assert sorted(keys) == sorted([
        (1, 1, 0, 5, 1), (1, 1, 0, 6, 1), (1, 1, 2, 11, 1), (1, 1, -1, -1, 1)])


def test_row_keys_two_member_row_is_set_aside():
    idx = ve.umb_index(UMBS)
    assert ve.row_keys(_label([0, 1, 2, 3]), {0: [5]}, idx, None) == []
    # No member positive: nothing either.
    assert ve.row_keys(_label([0, 1]), {0: [5]}, idx, None) == []


def test_row_keys_incident_is_per_umbrella():
    idx = ve.umb_index(UMBS)
    keys = ve.row_keys(_label([0, 1, 4, 7, 8]), {1: [3]}, idx, {1, 4})
    assert sorted(keys) == sorted([
        (1, 2, 1, 3, 0), (1, 2, -1, -1, 0),
        (7, 0, 1, 3, 1), (7, 0, -1, -1, 1)])


def test_count_presence_matches_row_keys_on_a_tiny_frame(spark):
    from pyspark.ml.linalg import Vectors
    from collections import Counter
    rows = [
        (_label([0, 1, 3]), Vectors.sparse(20, [5, 6], [1.0, 2.0]),
         Vectors.sparse(30, [11], [1.0]), [1]),
        (_label([0, 1, 3]), Vectors.sparse(20, [5], [1.0]),
         Vectors.sparse(30, [], []), None),
        (_label([0, 1, 2, 3, 7, 9]), Vectors.sparse(20, [6], [1.0]),
         Vectors.sparse(30, [12], [3.0]), [7]),
        (_label([0]), Vectors.sparse(20, [1], [1.0]), Vectors.sparse(30, [], []), None),
    ]
    df = spark.createDataFrame(rows, ["label", "features_0", "features_1", "prior"])
    out = ve.count_presence(df, UMBS, ["features_0", "features_1"], prior_col="prior")
    idx = ve.umb_index(UMBS)
    want_all, want_inc = Counter(), Counter()
    for y, f0, f1, pr in rows:
        feats = {0: list(f0.indices), 1: list(f1.indices)}
        for u, p, d, v, inc in ve.row_keys(y, feats, idx,
                                           set(pr) if pr is not None else set()):
            want_all[(u, p, d, v)] += 1
            want_inc[(u, p, d, v)] += inc
    got = {(int(u), int(p), int(d), int(v)): (int(a), int(i)) for u, p, d, v, a, i in zip(
        out["umbrella"], out["member_pos"], out["domain"], out["vocab"],
        out["n_all"], out["n_incident"])}
    assert got == {k: (want_all[k], want_inc[k]) for k in want_all}
    assert got[(1, 1, -1, -1)] == (2, 1)
    assert got[(7, 1, -1, -1)] == (1, 0)
    # Train mode (no prior column): every count is incident.
    tr = ve.count_presence(df, UMBS, ["features_0", "features_1"])
    assert np.array_equal(tr["n_all"], tr["n_incident"])


# --------------------------------------------------------------------------------------
# VM subcommands: `tables` (model only) and `score` (held-out)
# --------------------------------------------------------------------------------------

# Same tree as NODE_SET, with Mondo curies: A(1) -> B(2), C(3), D(4); E(5) under B.
RUN_NODES = ["MONDO:0000001", "MONDO:0000002", "MONDO:0000003", "MONDO:0000004",
             "MONDO:0000005"]
RUN_NODE_SET = {
    "nodes": RUN_NODES,
    "parents": [[RUN_NODES[0], []], [RUN_NODES[1], [RUN_NODES[0]]],
                [RUN_NODES[2], [RUN_NODES[0]]], [RUN_NODES[3], [RUN_NODES[0]]],
                [RUN_NODES[4], [RUN_NODES[1]]]],
    "support": [[n, 9] for n in RUN_NODES],
}


def _fake_ctx(dom_names, V=(14, 12)):
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    lams = [rng.uniform(0.5, 5.0, size=(6, v)) for v in V]   # 1 background + 5 nodes
    return SimpleNamespace(
        lams=lams, sh={"evidence": np.ones(6)}, n_bg=1,
        own_idx={1: [13], 2: [12]}, block={e: [e] for e in range(1, 6)},
        code_name=lambda d, v: f"fact-d{d}-v{v}", dom_names=list(dom_names))


def _synthetic_run(tmp_path, *, low_domain1=False, V=(14, 12), test_totals=(200, 100, 5)):
    """Run dir with label_dag.json and the two count files. Umbrella 1, members
    B (pos 0), C (pos 1), D (pos 2); D has 5 test patients so it is dropped."""
    import json
    run = tmp_path / "run"
    run.mkdir()
    (run / "label_dag.json").write_text(json.dumps({"node_set": RUN_NODE_SET}))
    rng = np.random.default_rng(1)
    for split, totals, inc_frac in (("train", (300, 100, 3), 1.0),
                                    ("test", test_totals, 0.5)):
        rows = []
        for pos, tot in enumerate(totals):
            rows.append((1, pos, -1, -1, tot, int(tot * inc_frac)))
            if tot < 20:
                continue
            for d, v_n in enumerate(V):
                for v in range(v_n):
                    if d == 1 and low_domain1:
                        n = 3
                    else:
                        n = int(rng.integers(int(0.2 * tot), int(0.8 * tot)))
                    rows.append((1, pos, d, v, n, int(n * inc_frac)))
        a = np.array(rows, dtype=np.int64)
        np.savez_compressed(run / ve.COUNT_FILES[split],
                            umbrella=a[:, 0].astype(np.int32),
                            member_pos=a[:, 1].astype(np.int32),
                            domain=a[:, 2].astype(np.int32),
                            vocab=a[:, 3].astype(np.int32),
                            n_all=a[:, 4], n_incident=a[:, 5])
    return run


def _patch_vm(monkeypatch, dom_names):
    monkeypatch.setattr(ve, "_context", lambda run: _fake_ctx(dom_names))
    monkeypatch.setattr(ve, "_mondo_info", lambda version, cache: (
        {RUN_NODES[0]}, {n: f"name {n[-1]}" for n in RUN_NODES}))


def test_tables_never_reads_test_fact_counts(tmp_path, monkeypatch, capsys):
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    real = ve._load_counts
    calls = []

    def guarded(path, totals_only=False):
        calls.append((Path(path).name, totals_only))
        if Path(path).name == ve.COUNT_FILES["test"] and not totals_only:
            raise AssertionError("tables read the test fact rows")
        out = real(path, totals_only=totals_only)
        if totals_only:
            assert (out["domain"] == -1).all()
        return out

    monkeypatch.setattr(ve, "_load_counts", guarded)
    assert ve.main(["tables", str(run)]) == 0
    assert (ve.COUNT_FILES["test"], True) in calls
    lines = (run / "voi_model_tables.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    for col in ("umbrella", "name", "domain", "rank", "fact", "eig", "favoured"):
        assert col in head
    body = [dict(zip(head, l.split("\t"))) for l in lines[1:]]
    assert {r["domain"] for r in body} == {"condition", "measurement"}
    assert all(int(r["rank"]) <= 15 for r in body)
    # the umbrella's and the members' attestation codes are never candidates
    assert not any(r["domain"] == "condition" and r["vocab"] in ("12", "13")
                   for r in body)
    out = capsys.readouterr().out
    assert "MONDO:" not in out and "name " not in out     # pooled print only


def test_score_requires_examples_choice(tmp_path, monkeypatch):
    import pytest
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    with pytest.raises(SystemExit):
        ve.main(["score", str(run)])


def test_score_end_to_end_on_a_synthetic_run(tmp_path, monkeypatch, capsys):
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    assert ve.main(["score", str(run), "--no-examples"]) == 0
    out = capsys.readouterr().out
    assert "H1" in out and "H2" in out
    assert "MONDO:" not in out and "name " not in out
    lines = (run / "voi_scores.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    body = [dict(zip(head, l.split("\t"))) for l in lines[1:]]
    assert {(r["population"], r["domain"]) for r in body} == {
        ("all", "condition"), ("all", "measurement"),
        ("incident", "condition"), ("incident", "measurement")}
    assert all(r["eligible"] == "1" and r["n_members"] == "2" for r in body)
    # majority among kept members B (200) and C (100); incident 100 / 150 too
    assert all(abs(float(r["majority"]) - 2 / 3) < 1e-3 for r in body)
    assert all(r["rare"] == "1" and r["nested_free"] == "1" for r in body)
    assert not (run / "voi_examples.md").exists()


def test_score_examples_gene_rule_model_only(tmp_path, monkeypatch, capsys):
    run = _synthetic_run(tmp_path, low_domain1=True)
    _patch_vm(monkeypatch, ["condition", "gene"])
    ex = tmp_path / "examples.tsv"
    ex.write_text("# picked from the model tables\numbrella\tnote\n"
                  f"{RUN_NODES[0]}\tgene example\n{RUN_NODES[2]}\tnot an umbrella\n")
    assert ve.main(["score", str(run), "--examples", str(ex)]) == 0
    md = (run / "voi_examples.md").read_text()
    assert "name 1" in md
    cond, gene = md.split("### gene", 1)
    assert "model-only, not validated" in gene
    assert "model-only, not validated" not in cond
    assert "fact-d0-v" in cond and "fact-d1-v" in gene
    assert f"## {RUN_NODES[2]}" in md and "not an umbrella" in md
    out = capsys.readouterr().out
    assert "MONDO:" not in out


def test_tables_refuses_engine_ids_that_disagree_with_the_manifest(tmp_path, monkeypatch):
    import json
    import pytest
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    good = {str(i + 1): i + 1 for i in range(5)}
    (run / "manifest.json").write_text(json.dumps({"corpus_manifest": {"int2cid": good}}))
    assert ve.main(["tables", str(run)]) == 0
    bad = dict(good, **{"2": 3, "3": 2})
    (run / "manifest.json").write_text(json.dumps({"corpus_manifest": {"int2cid": bad}}))
    with pytest.raises(SystemExit):
        ve.main(["tables", str(run)])


def test_incident_model_table_drops_a_member_below_the_incident_floor(tmp_path, monkeypatch):
    # D (engine 4) has 30 test patients (kept in 'all') but 15 incident (dropped there):
    # the incident pair's MODEL members exclude it, not just the held-out measure.
    run = _synthetic_run(tmp_path, test_totals=(200, 100, 30))
    _patch_vm(monkeypatch, ["condition", "measurement"])
    run, node_set, ctx, rare, _, curie, train, tables = ve._setup(run, "v", "c")
    test = ve._load_counts(run / ve.COUNT_FILES["test"])
    recs = ve._score_all(ctx, node_set, rare, curie, train, test, tables)
    by_pop = {}
    for r in recs:
        by_pop.setdefault(r["population"], []).append(r)
    assert all(r["members"] == [2, 3, 4] and r["n_members"] == 3 for r in by_pop["all"])
    assert by_pop["incident"]
    assert all(r["members"] == [2, 3] and r["n_members"] == 2 for r in by_pop["incident"])


def _guard_test_facts(monkeypatch):
    real = ve._load_counts

    def guarded(path, totals_only=False):
        if Path(path).name == ve.COUNT_FILES["test"] and not totals_only:
            raise AssertionError("test fact rows loaded before the examples were checked")
        return real(path, totals_only=totals_only)

    monkeypatch.setattr(ve, "_load_counts", guarded)


def test_score_refuses_bad_examples_before_reading_test_facts(tmp_path, monkeypatch):
    import pytest
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    _guard_test_facts(monkeypatch)
    no_col = tmp_path / "no_col.tsv"
    no_col.write_text("node\nMONDO:0000001\n")
    typo = tmp_path / "typo.tsv"
    typo.write_text("umbrella\nMONDO:0009999\n")
    empty = tmp_path / "empty.tsv"
    empty.write_text("# nothing picked\numbrella\n")
    for bad in (no_col, typo, empty, tmp_path / "missing.tsv"):
        with pytest.raises(SystemExit):
            ve.main(["score", str(run), "--examples", str(bad)])
    assert not (run / "voi_scores.tsv").exists()
