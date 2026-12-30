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
    bad_lines = ve.summary_lines(bad)
    assert any("H1" in l and "does not hold" in l for l in bad_lines)
    # freq_5 (0.3) > model_5 (0.1) in every pair: H2 does not hold either
    assert any("H2" in l and "does not hold" in l for l in bad_lines)
    assert any("majority <= 0.5" in l for l in lines)


def test_summary_with_a_nan_median_spearman_does_not_claim_h1():
    # Every Spearman nan (e.g. constant EIG over the candidates): the median is nan and
    # H1 must not hold, even though model_5 beats random_5 everywhere.
    nan = [_res(float("nan"), 0.5, 0.2, 0.3) for _ in range(3)]
    lines = ve.summary_lines(nan)
    assert any("H1" in l and "does not hold" in l for l in lines)
    assert any("nested-free 3 pairs: median Spearman nan" in l for l in lines)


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


def test_row_keys_two_member_row_is_set_aside_and_counted_once():
    idx = ve.umb_index(UMBS)
    # Positive on members 2, 3 and 4 of umbrella 1: no fact keys, one set-aside total.
    assert ve.row_keys(_label([0, 1, 2, 3, 4]), {0: [5]}, idx, None) == [
        (1, ve.SET_ASIDE_MULTI, -1, -1, 1)]
    assert ve.row_keys(_label([0, 1, 2, 3]), {0: [5]}, idx, {1}) == [
        (1, ve.SET_ASIDE_MULTI, -1, -1, 0)]


def test_row_keys_umbrella_only_row_is_set_aside():
    idx = ve.umb_index(UMBS)
    # Positive at umbrella 1 but on none of its members.
    assert ve.row_keys(_label([0, 1]), {0: [5]}, idx, None) == [
        (1, ve.SET_ASIDE_UMBRELLA_ONLY, -1, -1, 1)]
    # Neither the umbrella nor a member positive: nothing.
    assert ve.row_keys(_label([0]), {0: [5]}, idx, None) == []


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
    assert got[(1, ve.SET_ASIDE_MULTI, -1, -1)] == (1, 1)
    # Sorted by key, the layout the VM reads.
    keys = list(zip(out["umbrella"], out["member_pos"], out["domain"], out["vocab"]))
    assert keys == sorted(keys)
    assert out["umbrella"].dtype == np.int32 and out["n_all"].dtype == np.int64
    # Train mode (no prior column): every count is incident.
    tr = ve.count_presence(df, UMBS, ["features_0", "features_1"])
    assert np.array_equal(tr["n_all"], tr["n_incident"])
    # Fact floor: fact keys whose n_all summed over the umbrella's members is < 2 are
    # dropped; every total and set-aside row (domain < 0) stays.
    fl = ve.count_presence(df, UMBS, ["features_0", "features_1"], prior_col="prior",
                           min_fact_total=2)
    fact_tot = Counter()
    for (u, p, d, v), n in want_all.items():
        if d >= 0:
            fact_tot[(u, d, v)] += n
    want_fl = {k: (want_all[k], want_inc[k]) for k in want_all
               if k[2] < 0 or fact_tot[(k[0], k[2], k[3])] >= 2}
    got_fl = {(int(u), int(p), int(d), int(v)): (int(a), int(i)) for u, p, d, v, a, i in zip(
        fl["umbrella"], fl["member_pos"], fl["domain"], fl["vocab"],
        fl["n_all"], fl["n_incident"])}
    assert got_fl == want_fl
    assert (1, 1, 0, 5) in got_fl and (1, 1, 0, 6) not in got_fl
    assert got_fl[(1, ve.SET_ASIDE_MULTI, -1, -1)] == (1, 1)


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
    (run / ve.WIDEN_FILE).write_text("std_cid\tnode_cid\n")   # widened, nothing added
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
    assert lines[0] == "# picks_sha256=none"
    lines = lines[1:]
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
    run, node_set, ctx, rare, _, curie, train, _, tables = ve._setup(run, "v", "c")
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


# --------------------------------------------------------------------------------------
# Review fixes: vocab bounds, set-aside counts, node-set consistency, pick blindness,
# exclusions
# --------------------------------------------------------------------------------------

def _arr(rows):
    a = np.array(rows, dtype=np.int64)
    return {"umbrella": a[:, 0].astype(np.int32), "member_pos": a[:, 1].astype(np.int32),
            "domain": a[:, 2].astype(np.int32), "vocab": a[:, 3].astype(np.int32),
            "n_all": a[:, 4], "n_incident": a[:, 5]}


def test_fact_index_refuses_a_vocab_index_beyond_the_table():
    import pytest
    arr = _arr([(1, 0, 0, 2, 30, 30), (1, 1, 0, 5, 40, 40), (1, 0, -1, -1, 99, 99)])
    fi = ve._FactIndex(arr)
    m = fi.matrix(1, 0, [0, 1], 6, "n_all")
    assert m[0, 2] == 30 and m[1, 5] == 40
    with pytest.raises(ValueError):
        fi.matrix(1, 0, [0, 1], 5, "n_all")      # vocab 5 >= V = 5: a drifted corpus


def test_totals_ignore_set_aside_rows():
    arr = _arr([(1, 0, -1, -1, 30, 10), (1, 1, -1, -1, 40, 20),
                (1, ve.SET_ASIDE_MULTI, -1, -1, 7, 3),
                (1, ve.SET_ASIDE_UMBRELLA_ONLY, -1, -1, 50, 25)])
    assert ve._totals(arr, "n_all") == {(1, 0): 30, (1, 1): 40}
    assert ve._set_aside(arr, "n_all") == {"two or more members": 7, "umbrella only": 50}
    assert ve._set_aside(arr, "n_incident") == {"two or more members": 3,
                                                "umbrella only": 25}


def test_check_node_set_refuses_a_label_dag_that_is_not_the_models():
    import pytest
    ve.check_node_set(NODE_SET, dict(NODE_SET, pruned=[], n_docs=9))
    moved = dict(NODE_SET, parents=[["A", []], ["B", ["A"]], ["C", ["A"]], ["D", ["A"]],
                                    ["E", ["C"]]])
    with pytest.raises(SystemExit, match="label_dag.json"):
        ve.check_node_set(NODE_SET, moved)
    with pytest.raises(SystemExit, match="label_dag.json"):
        ve.check_node_set(NODE_SET, dict(NODE_SET, nodes=["A", "C", "B", "D", "E"]))


def _scores_header(run):
    return (run / "voi_scores.tsv").read_text().splitlines()[0]


def test_score_refuses_a_rescore_unless_flagged_with_the_same_picks(tmp_path, monkeypatch):
    import hashlib
    import pytest
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    ex = tmp_path / "examples.tsv"
    ex.write_text(f"umbrella\n{RUN_NODES[0]}\n")
    assert ve.main(["score", str(run), "--examples", str(ex)]) == 0
    h = hashlib.sha256(ex.read_bytes()).hexdigest()
    assert _scores_header(run) == f"# picks_sha256={h}"
    _guard_test_facts(monkeypatch)
    # Refusal 1: scores exist and --rescore-same-picks is not given (same picks).
    with pytest.raises(SystemExit, match="rescore-same-picks"):
        ve.main(["score", str(run), "--examples", str(ex)])
    # Refusal 2: --rescore-same-picks given, but the picks changed.
    ex2 = tmp_path / "examples2.tsv"
    ex2.write_text(f"umbrella\n{RUN_NODES[1]}\n")
    with pytest.raises(SystemExit, match="picks"):
        ve.main(["score", str(run), "--examples", str(ex2), "--rescore-same-picks"])
    with pytest.raises(SystemExit):
        ve.main(["score", str(run), "--no-examples", "--rescore-same-picks"])
    assert _scores_header(run) == f"# picks_sha256={h}"
    # Allowed: the same picks, flagged.
    monkeypatch.undo()
    _patch_vm(monkeypatch, ["condition", "measurement"])
    assert ve.main(["score", str(run), "--examples", str(ex), "--rescore-same-picks"]) == 0
    assert _scores_header(run) == f"# picks_sha256={h}"


def test_tables_and_score_refuse_a_run_with_no_exclusion_codes(tmp_path, monkeypatch):
    import pytest
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    ctx = _fake_ctx(["condition", "measurement"])
    ctx.own_idx = {}
    monkeypatch.setattr(ve, "_context", lambda run: ctx)
    with pytest.raises(SystemExit, match="exclu"):
        ve.main(["tables", str(run)])
    with pytest.raises(SystemExit, match="exclu"):
        ve.main(["score", str(run), "--no-examples"])


def test_tables_and_score_print_pooled_exclusions_and_set_aside(tmp_path, monkeypatch,
                                                                 capsys):
    run = _synthetic_run(tmp_path)
    # Add set-aside rows to both count files: 25 / 5 two-member, 40 / 30 umbrella-only.
    for split in ("train", "test"):
        p = run / ve.COUNT_FILES[split]
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        extra = _arr([(1, ve.SET_ASIDE_MULTI, -1, -1, 25, 5),
                      (1, ve.SET_ASIDE_UMBRELLA_ONLY, -1, -1, 40, 30)])
        np.savez_compressed(p, **{k: np.concatenate([a[k], extra[k]]) for k in a})
    _patch_vm(monkeypatch, ["condition", "measurement"])
    assert ve.main(["tables", str(run)]) == 0
    out = capsys.readouterr().out
    assert "with at least one excluded code: 1" in out
    assert "set aside, two or more members positive: train 25; test 25 (incident <20)" in out
    assert "set aside, positive only at the umbrella: train 40; test 40 (incident 30)" in out
    assert "MONDO:" not in out
    assert ve.main(["score", str(run), "--no-examples"]) == 0
    out = capsys.readouterr().out
    assert "with at least one excluded code: 1" in out
    assert "set aside, positive only at the umbrella: train 40; test 40 (incident 30)" in out
    assert "MONDO:" not in out


# --- pre-score amendment: exclusions widened by the OMOP concept hierarchy --------------

def test_widen_code_map_adds_descendants_of_attesting_codes_only():
    own = {10: {100}, 20: {200, 201}}
    pairs = [(100, 101), (100, 102), (999, 103), (201, 200), (200, 101)]
    out = ve.widen_code_map(own, pairs)
    assert out == {10: {101, 102}, 20: {101}}     # 999 attests nothing; 200 already 20's


def test_widened_idx_unions_descendants_into_engine_nodes():
    own_idx = {1: {5}, 2: set()}
    extra = {1000: {7001, 7002}, 2000: {7003, 9999}}   # 9999 not in the vocabulary
    int2cid = {0: 1, 1: 1000, 2: 2000}
    vm0 = {7001: 11, 7002: 12, 7003: 13}
    assert ve.widened_idx(own_idx, extra, int2cid, vm0) == {1: {5, 11, 12}, 2: {13}}


def test_tables_drop_the_widened_codes_from_the_candidates(tmp_path, monkeypatch, capsys):
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    assert ve.main(["tables", str(run)]) == 0
    rows = [l.split("\t") for l in (run / "voi_model_tables.tsv").read_text().splitlines()[1:]]
    assert any(r[4] == "condition" and r[6] == "11" for r in rows)
    ctx = _fake_ctx(["condition", "measurement"])
    ctx.excl_idx = {1: {13, 11}, 2: {12}}
    monkeypatch.setattr(ve, "_context", lambda run: ctx)
    assert ve.main(["tables", str(run)]) == 0
    rows = [l.split("\t") for l in (run / "voi_model_tables.tsv").read_text().splitlines()[1:]]
    cond = [r for r in rows if r[4] == "condition"]
    assert cond and not any(r[6] in ("11", "12", "13") for r in cond)


def test_score_refuses_without_the_widened_exclusions_unless_no_widen(tmp_path, monkeypatch):
    run = _synthetic_run(tmp_path)
    _patch_vm(monkeypatch, ["condition", "measurement"])
    (run / ve.WIDEN_FILE).unlink()
    import pytest
    with pytest.raises(SystemExit, match="widen"):
        ve.main(["score", str(run), "--no-examples"])
    assert not (run / "voi_scores.tsv").exists()
    assert ve.main(["score", str(run), "--no-examples", "--no-widen"]) == 0


def test_widen_writes_the_descendant_code_map(tmp_path, monkeypatch, capsys):
    import json
    run = tmp_path / "run"
    run.mkdir()
    (run / "code_map.tsv").write_text("std_cid\tnode_cid\n100\t1000\n200\t2000\n")
    (run / "bundle_meta.json").write_text(json.dumps(
        {"vocab_maps": [{"100": 0, "101": 1, "200": 2, "201": 3}, {"5": 0}]}))
    (run / "manifest.json").write_text(json.dumps(
        {"corpus_manifest": {"cdr": "proj.ds", "billing": "bill"}}))
    seen = {}

    def fake_maps(vocab_cids, cdr, billing, **kw):
        seen.update(maps=sorted(vocab_cids))
        return [(101, 300)]                       # 101 maps to 300 (outside the vocab)

    def fake_pairs(vocab_cids, cdr, billing, **kw):
        seen.update(vocab=sorted(vocab_cids), cdr=cdr, billing=billing)
        return [(100, 300), (200, 201), (100, 100)]
    monkeypatch.setattr(ve, "bq_maps_to", fake_maps)
    monkeypatch.setattr(ve, "bq_descendant_pairs", fake_pairs)
    assert ve.main(["widen", str(run)]) == 0
    assert seen == {"maps": [100, 101, 200, 201], "vocab": [100, 101, 200, 201, 300],
                    "cdr": "proj.ds", "billing": "bill"}
    lines = (run / ve.WIDEN_FILE).read_text().splitlines()
    assert lines[0] == "std_cid\tnode_cid"
    # 300 is below 100 (node 1000); 101 maps to 300, so it joins node 1000 too
    assert sorted(lines[1:]) == ["101\t1000", "201\t2000", "300\t1000"]
    out = capsys.readouterr().out
    assert "3 condition codes" in out and "2 nodes" in out


def test_widen_code_map_adds_codes_that_map_to_an_excluded_code():
    own = {10: {100}}
    out = ve.widen_code_map(own, [(100, 101)], maps_to=[(900, 100), (901, 101), (902, 555)])
    assert out == {10: {101, 900, 901}}           # 902 maps to a code no node holds


def test_lineage_adds_members_direct_parents_not_further_ancestors():
    ns = {"nodes": ["R", "A", "B", "C", "D", "X", "Y"],
          "parents": [["R", []], ["A", ["R"]], ["B", ["A"]], ["C", ["B"]],
                      ["D", ["B", "X"]], ["X", ["Y"]], ["Y", ["R"]]],
          "support": []}
    lin = ve.lineage(ns)
    # umbrella B (3): subtree {B, C, D} + D's other parent X (6); not A, Y or R
    assert lin[3] == [3, 4, 5, 6]
