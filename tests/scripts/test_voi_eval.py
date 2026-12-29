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
