"""inspect_topics hides words/rows the data does not back and flags uncoupled rows."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis" / "cloud"))
import inspect_topics as it  # noqa: E402


def _backing(shown, thin):
    return SimpleNamespace(shown=np.asarray(shown, bool), thin=np.asarray(thin, bool))


def _lines(**kw):
    # one topic, one domain, 6 words, descending weight; vocab idx i -> cid i
    lam = np.array([[6.0, 5, 4, 3, 2, 1]])
    inv = [{i: i for i in range(6)}]
    names = {}
    return it.topic_word_lines(0, [lam], inv, names, {i: f"w{i}" for i in range(6)},
                               ["cond"], 4, **kw)


def test_hidden_words_counted_in_top_slots_only():
    b = [_backing([[1, 0, 1, 0, 1, 1]], [False])]      # w1, w3 hidden; top-4 = w0..w3
    (line,) = _lines(backing=b)
    assert "w1" not in line and "w3" not in line
    assert "w0" in line and "w2" in line and "w4" in line   # w4 backfills a slot
    assert "(+2 hidden)" in line


def test_thin_row_hidden():
    (line,) = _lines(backing=[_backing([[0] * 6], [True])])
    assert "_(row hidden: thin)_" in line and "w0" not in line


def test_show_all_returns_raw_words():
    (line,) = _lines()
    assert "w0" in line and "hidden" not in line


def test_uncoupled_marker():
    (line,) = _lines(uncoupled={0})
    assert line.endswith(" · uncoupled")


def test_uncoupled_marks_rule():
    assert it.uncoupled_marks({"scorable_domains": 3, "uncoupled_rows": [1],
                               "topic_uncoupled": False}) == ({1}, False)
    assert it.uncoupled_marks({"scorable_domains": 2, "uncoupled_rows": [],
                               "topic_uncoupled": True}) == (set(), True)
    assert it.uncoupled_marks(None) == (set(), False)
    assert it.topic_flag({0: {"scorable_domains": 2, "topic_uncoupled": True}}, 0) \
        == " · domains uncoupled"


def _run(tmp_path, eta=True, cross=None):
    K, V, n_bg = 3, 8, 1
    lam0 = np.full((K, V), 0.1)
    lam0[1, 0] = 80.0        # backed word, topic 1
    lam0[1, 1] = 0.6         # sharp-ish but starved of data: hidden
    lam1 = np.full((K, V), 0.1)
    np.savez(tmp_path / "gated_pc_result.npz", lambda_0=lam0, lambda_1=lam1,
             alpha=np.full(K, 0.5))
    man = {"K": K, "C": 2, "n_bg": n_bg, "tpn": 1, "domain_names": ["cond", "gene"],
           "domain_vocab_sizes": [V, V],
           "corpus_manifest": {"int2cid": {"0": 1000, "1": 1001},
                               "name_by_id": {"1000": "root", "1001": "nodeA"}}}
    if eta:
        man["topic_concentration"] = {"eta": [0.1, 0.1]}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    vm = tmp_path / "vm.json"
    vm.write_text(json.dumps({"vocab_maps": [{str(2000 + i): i for i in range(V)}] * 2}))
    if cross is not None:
        (tmp_path / "npmi_cross.json").write_text(json.dumps({"top_n": 10, "rows": cross}))
    return tmp_path


def _report(p, **kw):
    meta = {"int2cid": {"0": 1000, "1": 1001}, "vocab_maps": [{str(2000 + i): i for i in range(8)}] * 2}
    (p / "meta.json").write_text(json.dumps(meta))
    return it.build_report(p, top_topics=5, top_loadings=2, t_words=3,
                           bundle_meta_path=str(p / "meta.json"), **kw)


def test_report_hides_thin_rows_and_shows_raw_with_flag(tmp_path):
    p = _run(tmp_path)
    rep = _report(p)
    assert "_(row hidden: thin)_" in rep
    raw = _report(p, show_all_words=True)
    assert "_(row hidden: thin)_" not in raw


def test_missing_eta_raises_unless_show_all(tmp_path):
    p = _run(tmp_path, eta=False)
    with pytest.raises(ValueError, match="topic_concentration.*--show-all-words"):
        _report(p)
    assert "Topics view" in _report(p, show_all_words=True)


def test_report_flags_uncoupled_from_cross_json(tmp_path):
    cross = [dict(topic=1, kind="node", scorable_domains=2, uncoupled_rows=[],
                  topic_uncoupled=True)]
    p = _run(tmp_path, cross=cross)
    assert "domains uncoupled" in _report(p)
    (tmp_path / "x").mkdir()
    p2 = _run(tmp_path / "x")
    assert "uncoupled" not in _report(p2)


def test_no_credible_row_gets_its_own_marker():
    # data above the floor, nothing over its corpus rate: not thin, nothing shown
    b = SimpleNamespace(shown=np.zeros((1, 6), bool), thin=np.array([False]),
                        no_credible=np.array([True]))
    (line,) = _lines(backing=[b])
    assert "_(row hidden: no word above its corpus rate)_" in line
    b2 = SimpleNamespace(shown=np.zeros((1, 6), bool), thin=np.array([True]),
                         no_credible=np.array([False]))
    (line2,) = _lines(backing=[b2])
    assert "_(row hidden: thin)_" in line2
