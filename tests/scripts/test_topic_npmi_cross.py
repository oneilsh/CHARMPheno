"""run_npmi_cross helpers (analysis/cloud/topic_npmi.py); the counting itself is
tested in spark-vi/tests/eval/test_cross_npmi.py."""
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUD = REPO_ROOT / "analysis" / "cloud"
for _p in (str(CLOUD), str(REPO_ROOT / "spark-vi")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import topic_npmi as tn  # noqa: E402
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
