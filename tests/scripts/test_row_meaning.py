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
        np.savez(d / "gated_pc_result.npz", lambda_=lams[0], **{"lambda": lams[0]})
    else:
        np.savez(d / "gated_pc_result.npz", **{f"lambda_{m}": x for m, x in enumerate(lams)})
    man = {"K": lams[0].shape[0], "n_bg": n_bg,
           "domain_names": ["condition", "drug"][:len(lams)]}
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
    assert node["condition"]["words_hidden_share"] == pytest.approx((7 + 10) / 20)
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
    rm.compare(a, b)
    out = capsys.readouterr().out
    assert "condition: thin rows -50.0%" in out
    assert "drug: thin rows +0.0%" in out
