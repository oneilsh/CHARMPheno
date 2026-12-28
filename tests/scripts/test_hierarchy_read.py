"""analysis/cloud/hierarchy_read.py on two synthetic runs."""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "analysis" / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "analysis" / "cloud"))

import hierarchy_read as hr  # noqa: E402

# Readout DAG: root(0) -> P(1, cid 10) -> C1..C6 (cids 11..16); G (cid 20) is a
# grouping ancestor of P that is not a set member. Members: 11..16 and P.
PARENTS = {"0": [], "7": [0], "1": [7], **{str(i): [1] for i in range(2, 7)}, "8": [1]}
I2C = {"0": -1, "7": 20, "1": 10, "2": 11, "3": 12, "4": 13, "5": 14, "6": 15, "8": 16}


def _run(tmp, name, p_flat, member_flat, member_stacked):
    d = tmp / name
    d.mkdir()
    (d / "readout_dag.json").write_text(json.dumps({"parent_int": PARENTS, "int2cid": I2C}))
    nodes = ["MONDO:0000020", "MONDO:0000010"] + [f"MONDO:00000{c}" for c in range(11, 17)]
    parents = [["MONDO:0000020", []], ["MONDO:0000010", ["MONDO:0000020"]]] + \
              [[f"MONDO:00000{c}", ["MONDO:0000010"]] for c in range(11, 17)]
    (d / "label_dag.json").write_text(json.dumps({"node_set": {"nodes": nodes, "parents": parents}}))
    stacked = {"7": 0.70, "1": 0.72, **{str(i): member_stacked for i in (2, 3, 4, 5, 6, 8)}}
    flat = {"7": 0.60, "1": p_flat, **{str(i): member_flat for i in (2, 3, 4, 5, 6, 8)}}
    per = lambda m: {k: {"auc_incident": v} for k, v in m.items()}
    (d / "p.json").write_text(json.dumps({"history_stacked": {"per_node": per(stacked)},
                                          "history_flat": {"per_node": per(flat)}}))
    return d


def test_depths_heights_and_ancestors(tmp_path):
    a = hr.Run(_run(tmp_path, "a", 0.65, 0.60, 0.75), "p.json")
    assert a.depth[20] == 1 and a.depth[10] == 2 and a.depth[11] == 3
    assert a.height[20] == 2 and a.height[10] == 1 and a.height[11] == 0
    assert hr.proper_ancestors(11, a.parents) == {10, 20}


def test_the_ancestor_test_sees_a_loss_in_the_parent_head(tmp_path):
    A = hr.Run(_run(tmp_path, "a", 0.65, 0.60, 0.75), "p.json")
    B = hr.Run(_run(tmp_path, "b", 0.60, 0.60, 0.73), "p.json")   # parent head worse
    members = {10} | set(range(11, 17))
    lines = hr.ancestor_lines(A, B, members)
    flat_members = [ln for ln in lines if "history_flat · set members" in ln][0]
    assert "median B−A +0.0000" in flat_members
    stacked_members = [ln for ln in lines if "history_stacked · set members" in ln][0]
    assert "7 nodes" in stacked_members
    assert any("ancestors that are not set members: 1 nodes" in ln for ln in lines)
    assert any("Spearman" in ln for ln in lines)


def test_bands_hide_small_groups_and_pairs_report_child_minus_parent(tmp_path):
    A = hr.Run(_run(tmp_path, "a", 0.65, 0.60, 0.75), "p.json")
    members = {10} | set(range(11, 17))
    lines = hr.by_band_lines(A, members, "depth")
    row3 = [ln for ln in lines if ln.startswith("| <= 3 ")][0]
    assert "| 7 |" in row3 and "0.746" in row3        # (6 x .75 + .72) / 7
    hlines = hr.by_band_lines(A, members, "height")
    assert [ln for ln in hlines if ln.startswith("| 1 |")][0].count("|") == 6
    pairs = hr.pair_lines(A, members)
    st = [ln for ln in pairs if ln.startswith("- history_stacked")][0]
    assert "7 child-parent pairs" in st   # 6 children of P, and P under G
    assert hr.spearman([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0
