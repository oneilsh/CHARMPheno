"""Cross-domain NPMI: do a topic's rows in DIFFERENT vocabulary domains co-occur in the
same documents beyond chance?

Why. A multi-domain topic model gives each topic one topic-word row per vocabulary
domain (a row over one vocabulary and a row over another). If the topic describes
one pattern, the words its rows put on top should turn up together in the same
documents more often than their base rates predict, even though they come from
different vocabularies. Within-domain coherence cannot see this: a row can be
internally coherent and still unrelated to the topic's other rows. This module scores
exactly the cross-domain pairs, so the other rows' words are the evidence for or
against a row, not the row's own.

Method. Each topic's per-domain top words are concatenated into one global word-id
space (domain m offset by sum(sizes[:m])), so a document is one set of global ids and
the existing position-indexed counter in `spark_vi.eval.topic.gated_npmi` counts
document and pair frequencies for every position at once. Positions i and j are a
cross-domain cell when they lie in different domains; only those cells are scored,
split by domain pair. NPMI is Bouma (2009) as `coherence._npmi_pair` defines it, on
binary document co-occurrence, the document-co-occurrence coherence of Mimno et al.
(2011) and Lau et al. (2014). Each reference is floored on its own counts: a reference
with fewer than `floor` documents is not scored, and a cell needs a joint document
count >= `min_pair_count`. This differs from `gated_npmi.score` on purpose, which
blanks both references when the gated one is under the floor: here the all-documents
reference does not describe the gated population, so a thin gate does not stop it.

Which reference decides "uncoupled". Both references are counted, but the verdicts
(`uncoupled_rows`, `topic_uncoupled`) use the ALL-documents reference. Inside the
gate's documents a topic's defining words are near-universal, so a real
cross-domain association reads ~0 there (every document has both words, nothing is
surprising); against all documents it shows as a positive score.

Why two scorable domains flag the topic, not a row. With two domains there is one
pair, and both rows share its one score; neither row can be singled out as the
odd one, so the verdict goes to the topic (`topic_uncoupled`). With three or more
scorable domains a row's coupling is its mean over pairs involving it, and a row
that sits near zero while the others are coupled is the hitchhiker (`uncoupled_rows`).

One pass for every topic; per-partition accumulators are allocated executor-side, the
reduction identity is a None sentinel, broadcasts are destroyed after the pass
(docs/design/broadcasts.md).

References: Bouma (2009), "Normalized (pointwise) mutual information in collocation
extraction", GSCL. Mimno, Wallach, Talley, Leenders & McCallum (2011), "Optimizing
semantic coherence in topic models", EMNLP. Lau, Newman & Baldwin (2014), "Machine
reading tea leaves", EACL.
"""
from __future__ import annotations

import math

import numpy as np

from spark_vi.eval.topic import gated_npmi as gn

__all__ = ["UNCOUPLED_NPMI", "concat_tops", "doc_words", "cross_domain_npmi_counts",
           "cross_domain_npmi_local", "score_cross"]

UNCOUPLED_NPMI = 0.0


def concat_tops(tops_by_domain, sizes):
    """`tops_by_domain[m]` is (K, N_m) word ids in domain m's own vocabulary, -1 where
    a row has fewer words to show. Returns `tops` (K, sum N_m) in the global id space
    (domain m shifted by sum(sizes[:m]); padding stays -1, whatever the domain's
    offset) and `pos_domain` (sum N_m,), the domain of each position."""
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    parts, dom = [], []
    for m, t in enumerate(tops_by_domain):
        t = np.asarray(t, dtype=np.int64)
        parts.append(np.where(t >= 0, t + offs[m], -1))
        dom.append(np.full(t.shape[1], m, dtype=np.int64))
    return np.concatenate(parts, axis=1), np.concatenate(dom)


def doc_words(vectors, offsets):
    """A document's distinct global word ids from its per-domain sparse or dense
    vectors (one per domain; `offsets[m]` is domain m's id offset)."""
    out = []
    for v, off in zip(vectors, offsets):
        if hasattr(v, "indices"):
            ix = np.asarray(v.indices, dtype=np.int64)
        else:
            a = v.toArray() if hasattr(v, "toArray") else np.asarray(v)
            ix = np.flatnonzero(a)
        out.append(ix + int(off))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def _offsets(sizes):
    return [int(x) for x in np.concatenate([[0], np.cumsum(sizes)[:-1]])]


def cross_domain_npmi_local(docs, frontiers, lay, tops_by_domain, *, sizes, n_bg):
    """The counts of `cross_domain_npmi_counts` without Spark. `docs` is a list of
    per-domain vector lists, `frontiers` the matching list of frontier node lists."""
    tops, _ = concat_tops(tops_by_domain, sizes)
    K, P = tops.shape
    index = gn.build_index(tops, range(K))
    offs = _offsets(sizes)
    acc = gn.new_acc()
    for vs, fr in zip(docs, frontiers):
        gn.accumulate(acc, doc_words(vs, offs), fr, index, lay, n_bg, P)
    return gn.finish_counts(acc, K, P)


def cross_domain_npmi_counts(df, lay, tops_by_domain, *, feat_cols, sizes, n_bg,
                             frontier_col="frontier"):
    """One Spark pass, the shape of `gated_npmi.gated_npmi_counts`: two dicts
    {topic: (n, df counts (P,), pair counts (P, P))} (gated, all-docs) over the P
    concatenated top-word positions. `feat_cols` holds one ML vector column per
    domain, in the order of `tops_by_domain` and `sizes`."""
    if len(feat_cols) != len(sizes) or len(tops_by_domain) != len(sizes):
        raise ValueError("feat_cols, tops_by_domain and sizes must have one entry per domain")
    tops, _ = concat_tops(tops_by_domain, sizes)
    K, P = tops.shape
    offs = _offsets(sizes)
    M = len(feat_cols)
    sc = df.sparkSession.sparkContext
    lay_b = sc.broadcast(lay)
    idx_b = sc.broadcast(gn.build_index(tops, range(K)))

    def _part(rows, _lay=lay_b, _idx=idx_b, _P=P, _nbg=n_bg, _offs=offs, _M=M):
        L, I = _lay.value, _idx.value
        acc = None
        for r in rows:
            if acc is None:
                acc = gn.new_acc()
            gn.accumulate(acc, doc_words(list(r[:_M]), _offs), r[_M], I, L, _nbg, _P)
        yield acc

    try:
        tot = (df.select(*feat_cols, frontier_col).rdd
               .mapPartitions(_part).treeReduce(gn._combine, depth=2))
    finally:
        for b in (lay_b, idx_b):
            try:
                b.destroy()
            except Exception:
                b.unpersist()
    return gn.finish_counts(tot, K, P)


def _pair_scores(n, dfc, pairs, pos_domain, min_pair_count, floor):
    """{(a, b): (mean cell NPMI or nan, n cells scored)} over cross-domain cells of
    one reference; nan for every pair when the reference is under `floor`."""
    from spark_vi.eval.topic.coherence import _npmi_pair
    M = int(pos_domain.max()) + 1 if len(pos_domain) else 0
    vals = {(a, b): [] for a in range(M) for b in range(a + 1, M)}
    if n >= floor and n > 0:
        P = len(pos_domain)
        for i in range(P):
            for j in range(i + 1, P):
                a, b = int(pos_domain[i]), int(pos_domain[j])
                c = pairs[i, j]
                if a != b and c >= min_pair_count and dfc[i] > 0 and dfc[j] > 0:
                    vals[(a, b)].append(_npmi_pair(dfc[i] / n, dfc[j] / n, c / n))
    return {k: ((float(np.mean(v)) if v else float("nan")), len(v))
            for k, v in vals.items()}


def _mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def score_cross(gated, every, pos_domain, *, min_pair_count=20, floor=20):
    """Per topic: `pairs` {(a, b): {"gated", "all", "n_gated", "n_all"}} for a < b (mean
    NPMI over that domain pair's cross cells, nan = cannot tell; n = cells scored);
    `coupling_all` / `coupling_gated` {m: mean of the non-nan pair scores involving
    domain m, nan if none}; `whole_all` / `whole_gated` (mean of the topic's non-nan
    pair scores); `scorable_domains` (int, domains with a non-nan all-docs pair);
    `uncoupled_rows` (domains with coupling_all <= UNCOUPLED_NPMI, only when at least
    3 domains are scorable); `topic_uncoupled` (exactly 2 scorable domains whose pair
    score is <= UNCOUPLED_NPMI). Only cells whose positions lie in different domains
    enter; the verdicts use the all-docs reference (module docstring)."""
    pos_domain = np.asarray(pos_domain)
    if next(iter(gated.values()))[1].shape[0] != len(pos_domain):
        raise ValueError("pos_domain must have one entry per counted position")
    M = int(pos_domain.max()) + 1 if len(pos_domain) else 0
    out = {}
    for k in gated:
        ng, dg, pg = gated[k]
        na, da, pa = every[k]
        sg = _pair_scores(ng, dg, pg, pos_domain, min_pair_count, floor)
        sa = _pair_scores(na, da, pa, pos_domain, min_pair_count, floor)
        pairs = {p: {"gated": sg[p][0], "all": sa[p][0],
                     "n_gated": sg[p][1], "n_all": sa[p][1]} for p in sa}

        def coupling(which):
            return {m: _mean([v[which] for (a, b), v in pairs.items() if m in (a, b)])
                    for m in range(M)}
        c_all, c_g = coupling("all"), coupling("gated")
        scorable = [m for m in range(M) if not math.isnan(c_all[m])]
        uncoupled = ([m for m in scorable if c_all[m] <= UNCOUPLED_NPMI]
                     if len(scorable) >= 3 else [])
        topic_unc = False
        if len(scorable) == 2:
            a, b = scorable
            topic_unc = bool(pairs[(a, b)]["all"] <= UNCOUPLED_NPMI)
        out[k] = dict(pairs=pairs, coupling_all=c_all, coupling_gated=c_g,
                      whole_all=_mean([v["all"] for v in pairs.values()]),
                      whole_gated=_mean([v["gated"] for v in pairs.values()]),
                      scorable_domains=len(scorable), uncoupled_rows=uncoupled,
                      topic_uncoupled=topic_unc)
    return out
