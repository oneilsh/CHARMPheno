"""Cross-domain NPMI (spark_vi.eval.topic.cross_npmi): concatenation, the counts, the
scores split by domain pair, the floors."""
import warnings

import numpy as np
import pytest

from spark_vi.dag.layout import DagLayout
from spark_vi.eval.topic import cross_npmi as cx
from spark_vi.eval.topic import gated_npmi as gn

LAY = DagLayout({1: 0}, n_bg=1, tpn=1)      # topic 0 = background, topic 1 = node 1
PAD = -1


def _tops(*per_domain_top0, sizes):
    """tops_by_domain for K=2 topics: topic 0 gets the given words, topic 1 is padding."""
    out = []
    for ws in per_domain_top0:
        a = np.full((2, len(ws)), PAD, dtype=np.int64)
        a[0] = ws
        out.append(a)
    return out


def _docs(sizes, memberships):
    """memberships: list of per-doc lists of (domain, word). -> per-domain dense vectors."""
    docs = []
    for ms in memberships:
        vs = [np.zeros(s) for s in sizes]
        for m, w in ms:
            vs[m][w] = 1.0
        docs.append(vs)
    return docs


def _counts(sizes, tops_by_domain, memberships):
    docs = _docs(sizes, memberships)
    return cx.cross_domain_npmi_local(docs, [[] for _ in docs], LAY, tops_by_domain,
                                      sizes=sizes, n_bg=1)


def test_concat_tops_offsets_and_padding():
    sizes = [5, 3, 4]
    t0 = np.array([[0, 4], [2, PAD]])
    t1 = np.array([[1, 2], [PAD, PAD]])
    t2 = np.array([[1, 3], [0, PAD]])
    tops, pos_domain = cx.concat_tops([t0, t1, t2], sizes)
    assert tops.shape == (2, 6)
    assert tops[0].tolist() == [0, 4, 6, 7, 9, 11]       # domain 2 word 1 -> 8 + 1
    assert tops[1].tolist() == [2, PAD, PAD, PAD, 8, PAD]
    assert pos_domain.tolist() == [0, 0, 1, 1, 2, 2]


def test_concat_tops_middle_domain_all_padding():
    sizes = [5, 3, 4]
    t0 = np.array([[0, 4]])
    t1 = np.array([[PAD, PAD]])
    t2 = np.array([[1, 3]])
    tops, pos_domain = cx.concat_tops([t0, t1, t2], sizes)
    assert tops[0].tolist() == [0, 4, PAD, PAD, 9, 11]    # domain-2 offset is still 8
    assert pos_domain.tolist() == [0, 0, 1, 1, 2, 2]


def test_padding_never_indexed():
    idx = gn.build_index(np.array([[0, PAD], [PAD, PAD]]), [0, 1])
    assert PAD not in idx and list(idx) == [0]


def test_doc_words_offsets_sparse_and_dense():
    from pyspark.ml.linalg import Vectors
    w = cx.doc_words([np.array([0, 1, 0, 0, 1.0]), Vectors.sparse(3, [2], [1.0]),
                      Vectors.dense([0, 0, 0, 1.0])], [0, 5, 8])
    assert sorted(w.tolist()) == [1, 4, 7, 11]


def _planted(sizes=(5, 3, 4)):
    tbd = _tops([0], [0], [0], sizes=sizes)
    mem = []
    for i in range(200):
        ms = []
        if i < 80:
            ms += [(0, 0), (1, 0)]          # A, B coupled (p = .4 each)
        if 56 <= i < 136:
            ms += [(2, 0)]                  # C: 80 docs, overlap with A = 24 < 32 expected
        mem.append(ms)
    return list(sizes), tbd, mem


def test_planted_coupling_positive_hitchhiker_uncoupled():
    sizes, tbd, mem = _planted()
    g, e = _counts(sizes, tbd, mem)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    s = cx.score_cross(g, e, pos_domain)[0]
    assert s["coupling_all"][1] > 0.2
    assert s["coupling_all"][2] <= 0.05
    assert 2 in s["uncoupled_rows"] and 1 not in s["uncoupled_rows"]
    assert s["scorable_domains"] == 3 and s["topic_uncoupled"] is False
    assert abs(s["pairs"][(0, 1)]["all"] - 1.0) < 1e-9
    assert s["pairs"][(0, 1)]["n_all"] == 1


def test_pair_under_floor_reads_cant_tell():
    sizes = [5, 3]
    tbd = _tops([0], [0], sizes=sizes)
    mem = [[(0, 0), (1, 0)]] * 19 + [[(0, 0)]] * 40 + [[(1, 0)]] * 40 + [[]] * 40
    g, e = _counts(sizes, tbd, mem)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    s = cx.score_cross(g, e, pos_domain)[0]
    assert np.isnan(s["pairs"][(0, 1)]["all"])
    assert np.isnan(s["coupling_all"][1]) and s["scorable_domains"] == 0


def test_two_scorable_domains_flags_topic_not_row():
    sizes = [5, 3, 4]
    tbd = _tops([0], [0], [PAD], sizes=sizes)
    # A and B independent: A in 80, B in 80, overlap 24 (below the 32 expected)
    mem = [[(0, 0)] * (i < 80) + [(1, 0)] * (56 <= i < 136) for i in range(200)]
    mem = [[x for x in m] for m in mem]
    g, e = _counts(sizes, tbd, mem)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    s = cx.score_cross(g, e, pos_domain)[0]
    assert s["scorable_domains"] == 2
    assert s["topic_uncoupled"] is True and s["uncoupled_rows"] == []


def test_within_domain_pairs_excluded():
    sizes = [5, 3]
    tbd = _tops([0, 1], [0], sizes=sizes)
    # words 0 and 1 of domain 0 always co-occur (within-domain NPMI = 1); the
    # cross pairs are independent-ish: domain-1 word in 80 docs, overlap 32 of 80
    mem = [[(0, 0), (0, 1)] * (i < 80) + [(1, 0)] * (48 <= i < 128) for i in range(200)]
    g, e = _counts(sizes, tbd, mem)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    s = cx.score_cross(g, e, pos_domain)[0]
    assert abs(s["whole_all"]) < 0.05           # not pulled toward the within-domain 1.0
    assert s["pairs"][(0, 1)]["n_all"] == 2


def test_all_rows_thin_topic_scores_nan():
    sizes = [5, 3, 4]
    tbd = [np.full((2, 2), PAD, dtype=np.int64) for _ in sizes]
    g, e = _counts(sizes, tbd, [[(0, 0)]] * 50)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = cx.score_cross(g, e, pos_domain)[0]
    assert all(np.isnan(v) for v in s["coupling_all"].values())
    assert s["scorable_domains"] == 0 and s["uncoupled_rows"] == []
    assert s["topic_uncoupled"] is False and np.isnan(s["whole_all"])


def test_floor_is_per_reference():
    sizes = [5, 3]
    tbd = _tops([0], [0], sizes=sizes)
    docs = _docs(sizes, [[(0, 0), (1, 0)]] * 60 + [[]] * 60)
    fr = [[1]] * 15 + [[]] * 105          # node-1 block admits 15 docs; bg admits all
    g, e = cx.cross_domain_npmi_local(docs, fr, LAY, tbd, sizes=sizes, n_bg=1)
    _, pos_domain = cx.concat_tops(tbd, sizes)
    # topic 1 (node block) has n_gated 15 < floor and padded tops; use topic 0's counts
    # with a gated n forced under the floor
    g = {0: (15,) + g[0][1:], 1: g[1]}
    s = cx.score_cross(g, e, pos_domain)[0]
    assert np.isnan(s["pairs"][(0, 1)]["gated"])
    assert abs(s["pairs"][(0, 1)]["all"] - 1.0) < 1e-9


@pytest.mark.slow
def test_spark_matches_local(spark):
    from pyspark.ml.linalg import Vectors
    sizes, tbd, mem = _planted()
    frs = [[1] if i % 3 == 0 else [] for i in range(len(mem))]
    gl, el = cx.cross_domain_npmi_local(_docs(sizes, mem), frs, LAY, tbd, sizes=sizes, n_bg=1)
    rows = []
    for ms in mem:
        vs = []
        for m, s in enumerate(sizes):
            idx = sorted(w for d, w in ms if d == m)
            vs.append(Vectors.sparse(s, idx, [1.0] * len(idx)) if m % 2 == 0
                      else Vectors.dense([1.0 if w in idx else 0.0 for w in range(s)]))
        rows.append(tuple(vs) + (frs[len(rows)],))
    from pyspark.ml.linalg import VectorUDT
    from pyspark.sql.types import ArrayType, IntegerType, StructField, StructType
    schema = StructType([StructField(c, VectorUDT()) for c in ("f0", "f1", "f2")]
                        + [StructField("frontier", ArrayType(IntegerType()))])
    df = spark.createDataFrame(rows, schema)
    gs, es = cx.cross_domain_npmi_counts(df, LAY, tbd, feat_cols=["f0", "f1", "f2"],
                                         sizes=sizes, n_bg=1)
    for a, b in ((gl, gs), (el, es)):
        for k in a:
            assert a[k][0] == b[k][0]
            assert (a[k][1] == b[k][1]).all() and (a[k][2] == b[k][2]).all()
