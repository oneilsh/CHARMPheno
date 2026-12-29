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
