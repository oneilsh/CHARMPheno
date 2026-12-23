"""Row meaning score (analysis/cloud/row_meaning.py): the pooled data-backing counts,
the single-domain case and the paired share deltas."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUD = REPO_ROOT / "analysis" / "cloud"
for _p in (str(CLOUD), str(REPO_ROOT / "spark-vi")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import row_meaning as rm  # noqa: E402

ETA = 0.01


def _run(tmp_path, name, lams, *, eta=True, n_bg=1):
    d = tmp_path / name
    d.mkdir()
    if len(lams) == 1:
        np.savez(d / "gated_pc_result.npz", **{"lambda": lams[0]})
    else:
        np.savez(d / "gated_pc_result.npz", **{f"lambda_{m}": x for m, x in enumerate(lams)})
    man = {"K": lams[0].shape[0], "n_bg": n_bg,
           "domain_names": ["condition", "drug", "measurement"][:len(lams)]}
    if eta:
        man["topic_concentration"] = {"eta": [ETA] * len(lams)}
    (d / "manifest.json").write_text(json.dumps(man))
    return d


def _lam(thin_rows, K=3, V=40):
    """Rows at the prior (thin) or with 3 well-backed words (big data, concentrated)."""
    lam = np.full((K, V), ETA)
    for k in range(K):
        if k not in thin_rows:
            lam[k, 3 * k:3 * k + 3] = 5000.0
    return lam


def test_eta_missing_is_an_error():
    with pytest.raises(ValueError, match="topic_concentration"):
        rm.eta_of({"K": 3})


def test_score_run_counts_thin_rows_and_hidden_words(tmp_path):
    d = _run(tmp_path, "a", [_lam({1}), _lam({1, 2})])
    out = rm.score_run(d)
    node = out["backing"]["node"]
    assert node["condition"]["rows"] == 2 and node["condition"]["rows_thin"] == 1
    assert node["drug"]["rows_thin"] == 2
    # a backed row shows 3 of its top 10; a thin row shows 0
    assert node["condition"]["words_hidden_share"] == pytest.approx(7 / 10)
    assert out["backing"]["bg"]["condition"]["rows_thin"] == 0
    assert "uncoupled" not in (d / "row_meaning.md").read_text().split("coupling")[0]
    assert (d / "row_meaning.json").exists()


def test_single_domain_run(tmp_path):
    d = _run(tmp_path, "s", [_lam({2})])
    out = rm.score_run(d)
    assert out["cross"] == "single domain"
    assert "single domain" in (d / "row_meaning.md").read_text()
    assert out["backing"]["node"]["condition"]["rows_thin"] == 1


def test_compare_reports_share_deltas(tmp_path, capsys):
    a = _run(tmp_path, "a", [_lam({1}), _lam({1})])
    b = _run(tmp_path, "b", [_lam(set()), _lam({1})])
    for d in (a, b):
        (d / "npmi_cross.json").write_text(json.dumps({"rows": [
            dict(_xrow(1, "node", 0.1, [0.1, 0.1]), cid=11),
            dict(_xrow(2, "node", 0.1, [0.1, 0.1]), cid=12)]}))
    rm.compare(a, b)
    out = capsys.readouterr().out
    assert "2 shared" in out
    assert "node · condition: thin rows -50.0 pp" in out
    assert "node · drug: thin rows +0.0 pp" in out


def _xrow(topic, kind, whole, cpl, unc=(), topic_unc=False):
    return dict(topic=topic, kind=kind, node=(topic if kind == "node" else None),
                cid=None, name=None, depth=1, thin_domains=[],
                coupling_all={str(m): v for m, v in enumerate(cpl)},
                coupling_gated={str(m): v for m, v in enumerate(cpl)},
                whole_all=whole, whole_gated=whole, scorable_domains=3,
                uncoupled_rows=list(unc), topic_uncoupled=topic_unc)


def test_score_run_reads_the_cross_json(tmp_path):
    nan = float("nan")
    d = _run(tmp_path, "x", [_lam(set(), K=4), _lam(set(), K=4), _lam(set(), K=4)],
             n_bg=2)
    rows = [
        _xrow(0, "bg", 0.2, [0.2, 0.2, 0.2]),
        _xrow(1, "bg", -0.1, [nan, nan, nan], topic_unc=True),
        _xrow(2, "node", 0.3, [0.4, 0.4, -0.1], unc=[2]),
        _xrow(3, "node", 0.1, [0.1, 0.1, nan]),
    ]
    (d / "npmi_cross.json").write_text(json.dumps({"top_n": 10, "rows": rows}))
    out = rm.score_run(d)
    node, bg = out["cross"]["node"], out["cross"]["bg"]
    dom2 = node["domains"]["measurement"]
    assert dom2["rows_uncoupled"] == 1 and dom2["rows_scorable"] == 1
    assert dom2["rows_uncoupled_share"] == pytest.approx(1.0)
    assert dom2["rows_cant_tell"] == 1
    assert node["domains"]["condition"]["rows_uncoupled"] == 0
    assert node["domains"]["condition"]["rows_scorable"] == 2
    assert node["topics"] == 2 and node["topics_uncoupled"] == 0
    assert node["median_whole_all"] == pytest.approx(0.2)
    assert bg["topics_uncoupled"] == 1 and bg["median_whole_all"] == pytest.approx(0.05)
    assert bg["domains"]["condition"]["rows_cant_tell"] == 1
    assert bg["domains"]["condition"]["rows_scorable"] == 1
    md = (d / "row_meaning.md").read_text()
    assert "topic 2" not in md.lower() and "topic 3" not in md.lower()
    assert all(not ln.lstrip("- ").startswith(("topic", "t2", "t3")) for ln in md.splitlines())


def test_thin_rows_are_not_cant_tell_and_two_domain_topics_are_not_flagged(tmp_path):
    nan = float("nan")
    d = _run(tmp_path, "t", [_lam(set(), K=3), _lam(set(), K=3), _lam(set(), K=3)])
    a = _xrow(1, "node", 0.2, [0.2, 0.2, nan])
    a["thin_domains"] = [2]
    b = _xrow(2, "node", 0.0, [-0.1, -0.1, nan], unc=[])
    b["scorable_domains"] = 2
    (d / "npmi_cross.json").write_text(json.dumps({"top_n": 7, "rows": [a, b]}))
    out = rm.score_run(d)
    m = out["cross"]["node"]["domains"]["measurement"]
    assert m["rows_nothing_shown_not_scored"] == 1 and m["rows_cant_tell"] == 1
    c = out["cross"]["node"]["domains"]["condition"]
    assert c["rows_scorable"] == 2 and c["rows_flaggable"] == 1
    assert out["top_n"] == 7


def test_compare_prints_background_deltas_and_pairing_unavailable(tmp_path, capsys):
    nan = float("nan")
    runs = []
    for n, w in (("a", 0.1), ("b", 0.3)):
        d = _run(tmp_path, n, [_lam(set(), K=3)] * 3)
        (d / "npmi_cross.json").write_text(json.dumps({"rows": [
            _xrow(0, "bg", w, [w, w, w]), _xrow(1, "node", w, [w, w, w]),
            _xrow(2, "node", w, [w, w, w])]}))
        runs.append(d)
    rm.compare(*runs)
    out = capsys.readouterr().out
    assert "bg: topics uncoupled" in out and "median whole NPMI all +0.2000" in out
    assert "node pairing unavailable" in out


def _lam_mixed(K=3, V=40):
    """row 0: thin (at the prior); row 1: data but flat at the corpus rate (every word
    equal, well above the floor); row 2: concentrated on its own words."""
    lam = np.full((K, V), ETA)
    lam[1, 6:9] = 5000.0             # same profile as row 2: nothing above the corpus rate
    lam[2, 6:9] = 5000.0
    return lam


def test_thin_and_no_credible_are_reported_separately(tmp_path):
    d = _run(tmp_path, "m", [_lam_mixed(), _lam_mixed()], n_bg=0)
    out = rm.score_run(d)
    v = out["backing"]["node"]["condition"]
    assert v["rows_thin"] == 1 and v["rows_no_credible"] == 2
    # the thin row is not scored; a no-credible row counts as fully hidden
    assert v["words_hidden_share"] == pytest.approx(1.0)
    md = (d / "row_meaning.md").read_text()
    assert "nothing over the corpus rate" in md


def test_compare_pairs_shared_nodes_only(tmp_path, capsys):
    rowsA = [_xrow(0, "bg", 0.1, [0.1] * 3), _xrow(1, "node", 0.1, [0.1] * 3),
             _xrow(2, "node", 0.1, [0.1] * 3, unc=[2])]
    rowsB = [_xrow(0, "bg", 0.1, [0.1] * 3), _xrow(1, "node", 0.1, [0.1] * 3)]
    for r, c in zip(rowsA[1:], (101, 102)):
        r["cid"] = c
    rowsB[1]["cid"] = 101
    a = _run(tmp_path, "a", [_lam(set())] * 3, n_bg=1)
    b = _run(tmp_path, "b", [_lam(set())] * 3, n_bg=1)
    for d, rows in ((a, rowsA), (b, rowsB)):
        (d / "npmi_cross.json").write_text(json.dumps({"rows": rows}))
    # B only has topics 0 and 1: shrink its lambda to 2 topics
    np.savez(b / "gated_pc_result.npz",
             **{f"lambda_{m}": _lam(set(), K=2) for m in range(3)})
    rm.compare(a, b)
    out = capsys.readouterr().out
    assert "1 shared (A has 2, B has 1)" in out
    assert "unpaired" in out and "pp" in out
    # on the shared node (cid 101) neither run has an uncoupled row
    assert "node · measurement: uncoupled rows +0.0 pp" in out
