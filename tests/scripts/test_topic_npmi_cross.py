"""run_npmi_cross helpers (analysis/cloud/topic_npmi.py); the counting itself is
tested in spark-vi/tests/eval/test_cross_npmi.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUD = REPO_ROOT / "analysis" / "cloud"
for _p in (str(CLOUD), str(REPO_ROOT / "spark-vi")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import topic_npmi as tn  # noqa: E402
from spark_vi.dag.layout import DagLayout  # noqa: E402
from spark_vi.eval.topic.credible import credible_words  # noqa: E402
from spark_vi.eval.topic.cross_npmi import concat_tops  # noqa: E402


def test_own_codes_never_form_cross_pairs():
    lam0 = np.full((2, 12), 0.01)
    lam0[0, :6] = 5000.0
    lam0[1, 6:12] = 5000.0
    lam0[1, 7] = 9000.0          # topic 1's top word is its own attesting code
    lam1 = np.full((2, 8), 0.01)
    lam1[0, :4] = 5000.0
    lam1[1, 4:8] = 5000.0
    lams = [lam0, lam1]
    back = credible_words({0: lam0, 1: lam1}, 0.01, min_data=20.0)
    plain = tn.shown_tops(lams, back, top_n=5)
    assert plain[0][1, 0] == 7
    excl = tn.shown_tops(lams, back, top_n=5, exclude={1: [7]})
    assert 7 not in excl[0][1]
    assert 0 in excl[0][0]       # other topics untouched
    tops, pos = concat_tops(excl, [12, 8])
    assert 7 not in tops[1][pos == 0]
    # domain 1 is never filtered by the domain-0 exclusion
    assert 4 in excl[1][1]


def test_shown_tops_pads_unbacked_slots():
    lam = np.full((2, 10), 0.01)
    lam[0, :2] = 5000.0
    lam[1, 5:9] = 5000.0
    back = credible_words({0: lam}, 0.01, min_data=20.0)
    t = tn.shown_tops([lam], back, top_n=5)[0]
    assert (t[0, :2] >= 0).all() and (t[0, 2:] == -1).all()


@pytest.mark.slow
def test_run_npmi_cross_end_to_end(spark, tmp_path):
    """Two domains, nodes 1 -> {2, 3}, one background topic. Node 2's gate admits the
    30 documents in which its condition words (4, 5) and drug words (0, 1) co-occur;
    30 other documents carry unrelated words, so the all-documents reference sees the
    planted cross pair as positively coupled."""
    from pyspark.ml.linalg import Vectors, VectorUDT
    from pyspark.sql.types import ArrayType, LongType, StructField, StructType
    lay = DagLayout({1: 0, 2: 1, 3: 1}, n_bg=1, tpn=1)
    rows = [(Vectors.sparse(8, [4, 5], [1.0, 1.0]), Vectors.sparse(8, [0, 1], [1.0, 1.0]), [2])
            for _ in range(30)]
    rows += [(Vectors.sparse(8, [0, 1], [1.0, 1.0]), Vectors.sparse(8, [2, 3], [1.0, 1.0]), [])
             for _ in range(30)]
    df = spark.createDataFrame(rows, StructType([
        StructField("features_0", VectorUDT()), StructField("features_1", VectorUDT()),
        StructField("frontier", ArrayType(LongType()))]))
    lam0 = np.full((4, 8), 0.01)
    lam1 = np.full((4, 8), 0.01)
    for k, (a, b) in enumerate([(0, 2), (2, 4), (4, 0), (6, 6)]):
        lam0[k, a:a + 2] = 5000.0
        lam1[k, b:b + 2] = 5000.0
    run = tmp_path / "run"
    run.mkdir()
    out = tn.run_npmi_cross(df, run, lay=lay, lams=[lam0, lam1], eta=[0.01, 0.01],
                            n_bg=1, int2cid={1: 101, 2: 102, 3: 103},
                            names={102: "node two"},
                            feat_cols=["features_0", "features_1"], top_n=2, tag="t")
    keys = {"topic", "kind", "node", "cid", "depth", "thin_domains", "coupling_all",
            "coupling_gated", "whole_all", "whole_gated", "uncoupled_rows",
            "topic_uncoupled"}
    assert len(out) == 4 and all(keys <= set(r) for r in out)
    two = next(r for r in out if r["node"] == 2)
    assert two["cid"] == 102 and two["coupling_all"][0] > 0 and two["coupling_all"][1] > 0
    assert two["whole_all"] > 0 and not two["topic_uncoupled"]
    js = json.loads((run / "npmi_cross_t.json").read_text())
    assert len(js["rows"]) == 4 and keys <= set(js["rows"][0])
    md = (run / "npmi_cross_t.md").read_text()
    assert "node topics" in md and "node two" not in md


def test_single_domain_run_skips_the_pass(tmp_path):
    out = tn.run_npmi_cross(None, tmp_path, lay=None, lams=[np.full((2, 4), 1.0)],
                            eta=[0.01], n_bg=1, int2cid={}, names={}, feat_cols=["f"])
    assert out == [] and not (tmp_path / "npmi_cross.json").exists()
