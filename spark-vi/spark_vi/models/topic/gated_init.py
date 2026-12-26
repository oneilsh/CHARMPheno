"""Data-driven gate seeds for the DAG-gated LDA engine (`DagGatedOnlineLDA`).

The engine's lambda starts from its random Gamma draw; under the leaves-first gate
schedule (`set_gate_schedule`) each node block is additionally seeded from the
documents its gate admits, the moment it opens (and, with `leaves=True`, the leaf
blocks at iteration 0). This module builds those seed rows in one distributed pass
over the cached document RDD (docs/design/broadcasts.md closure discipline), or over an in-memory
sequence of documents for a fit without Spark (LocalRunner): the same accumulation
code runs either way. The DAG spectral
(anchor-word) init that used to live here was removed (docs/design/dag-gated.md); the flat
anchor-word init for the STM stays in `spectral_init.py`.
"""
from __future__ import annotations

import logging

import numpy as np
from spark_vi.core.broadcast import destroy_broadcast as _destroy_broadcast

logger = logging.getLogger(__name__)

# Accumulator row key for "every document" (the late background's seed). A string,
# so it can never collide with an integer DAG node id.
_ALL_DOCS = "all documents"


def _seed_reduce_depth(n_rows: int, V: int) -> int:
    """treeReduce depth for a (n_rows, V) float32 accumulator: the driver receives
    about P^(1/depth) partials, so an array of hundreds of MB needs a deeper tree
    than one of a few MB."""
    return 4 if n_rows * V * 4 > 50_000_000 else 2


def gate_open_seed_counts(docs, lay, V: int, *, mode: str = "subtree",
                          own_idx: dict | None = None, leaves: bool = False,
                          background: bool = False):
    """The leaves-first schedule's open-time seed: a (K, V) array whose rows for each
    LATE-OPENING block (node height >= 1) hold the summed word counts of the
    documents whose gate admits that block — u in closure(frontier), i.e. a frontier
    node in u's subtree, following every child edge on a multi-parent DAG — and
    zeros elsewhere (leaves and background open at iteration 0 and need no seed).

    Why counts, not a fit: the seed only has to make a block competitive when it
    opens (`DagGatedOnlineLDA.set_gate_schedule`); the gated EM then strips what the
    already-sharp children and background explain. The cost is one pass of the
    E-step's own sparse scatter without CAVI. Closure discipline: the layout rides a broadcast,
    per-partition accumulators are allocated executor-side, the reduction identity is
    a None sentinel, and the broadcast is destroyed after the pass.
    `docs` is an RDD of documents or an in-memory iterable of them (a fit without
    Spark); either way the items carry `.indices`, `.counts`, `.frontier`
    (GatedBOWDocument), and the two give the same seed.

    `mode="balanced"`: a parent with one dominant child would otherwise
    open looking like that child (taking that child's words). The row is instead the EQUAL-weight mean of each child's normalized
    subtree word distribution plus one share for the documents coded at the parent
    itself (frontier contains it), so a word specific to one child weighs about
    1/(children + 1) and a word all children share keeps full weight. `own_idx`
    ({node: [vocab idx]}, each node's own attesting codes as ids in the
    CONCATENATED vocabulary — the estimator shifts the primary domain's local ids
    by that domain's offset) removes every proper descendant's own codes from the
    parent's row before normalization. This
    accumulates float32 (rows, V) arrays per partition — the late nodes' children and
    the late nodes only — with a deeper reduction tree when they are large, so a
    pass at K≈3,800 stays at about 200 MB a task and well under 1 GB on the driver.

    `leaves=True` also fills the LEAF rows (height 0) with the word counts
    of the documents each leaf's gate admits, its own documents, for the estimator to
    apply at iteration 0. With every node block seeded from its own documents, the
    spectral init has nothing left to do under the schedule (`init: random`), and its
    per-node batched scans (hours at K in the thousands) are skipped.

    `background=True` also fills the BACKGROUND rows with the summed word counts of
    ALL documents (labelled-background ones included), in the same pass and in
    either mode: the seed for a background block that opens late
    (`set_gate_schedule(background_open="after_leaves" | "last")`). The background
    is then the corpus mean, as a node's seed is the mean of its documents. Its
    float32 cells are exact below 2^24 counts per word, approximate above (a seed
    only needs the shape)."""
    if mode not in ("subtree", "balanced"):
        raise ValueError(f"unknown seed mode {mode!r}")
    if mode == "balanced":
        return _balanced_seed(docs, lay, V, own_idx or {}, leaves=leaves,
                              background=background)
    late = [u for u in lay.nodes if lay.height(u) >= 1 or leaves]
    row_of = {u: i for i, u in enumerate(late)}
    if background:
        row_of[_ALL_DOCS] = len(row_of)
    out = np.zeros((lay.K, V), dtype=np.float64)
    if not row_of:
        return out
    tot = _accumulate(docs, _subtree_part, _sum_or_none, lay, row_of, V,
                      depth=_seed_reduce_depth(len(row_of), V))
    if tot is not None:
        for u, i in row_of.items():
            if u == _ALL_DOCS:
                out[:lay.n_bg] = tot[i]
            else:
                out[lay.block[u]] = tot[i]
    return out


def all_documents_counts(docs, lay, V: int) -> np.ndarray:
    """(V,) summed word counts of ALL documents: the background rows of
    `gate_open_seed_counts(..., background=True)` alone, in one pass that
    accumulates a single row (so a caller that needs only the late background's
    seed does not pay for every late node's row). Same float32 accumulation, so
    the two agree exactly below 2^24 counts per word. `docs`: an RDD or an
    in-memory iterable, as in `gate_open_seed_counts`."""
    tot = _accumulate(docs, _subtree_part, _sum_or_none, lay, {_ALL_DOCS: 0}, V,
                      depth=_seed_reduce_depth(1, V))
    if tot is None:
        return np.zeros(V, dtype=np.float64)
    return tot[0].astype(np.float64)


def leaves_first_seeds(docs, lay, V: int, *, mode: str = "subtree",
                       own_idx: dict | None = None, leaves: bool = False,
                       background: bool = False, background_init: bool = False):
    """`(open_seed, init_seed)` for `DagGatedOnlineLDA.set_gate_schedule`: the seed
    pass (`gate_open_seed_counts`) split the way the schedule applies it. With
    `leaves`, the leaf rows (height 0) move to `init_seed`, applied at iteration 0,
    and `open_seed` keeps the rows applied as later blocks open; without it
    `init_seed` is None. With `background`, the background rows (all documents'
    counts) stay in `open_seed`: a late background opens like any later block.

    With `background_init`, `init_seed`'s background rows hold all documents' word
    counts (`all_documents_counts`' row), the iteration-0 corpus-average background
    of `set_gate_schedule(background_init="corpus")`; without `leaves` the returned
    `init_seed` then holds only those rows; the engine still scales the background
    to the mean row mass of the leaf rows (seeded or not; a seeded leaf takes the
    random rows' mass, so the scale is the same either way). The row comes from the same pass (the
    pass's all-documents accumulator, `background=True`), so it costs no extra pass
    over the documents; `open_seed`'s background rows stay as `background` sets them.
    `docs`: an RDD or an in-memory iterable, as in `gate_open_seed_counts`."""
    seed = gate_open_seed_counts(docs, lay, V, mode=mode, own_idx=own_idx,
                                 leaves=leaves, background=background or background_init)
    corpus = seed[:lay.n_bg].copy() if background_init else None
    if background_init and not background:
        seed[:lay.n_bg] = 0.0
    if not leaves and not background_init:
        return seed, None
    init = np.zeros_like(seed)
    if leaves:
        for u in lay.nodes:
            if lay.height(u) == 0:
                for k in lay.block[u]:
                    init[k] = seed[k]
                    seed[k] = 0.0
    if background_init:
        init[:lay.n_bg] = corpus
    return seed, init


def _is_rdd(docs) -> bool:
    """A Spark RDD (duck-typed, so this module never imports pyspark)."""
    return hasattr(docs, "mapPartitions") and hasattr(docs, "context")


def _accumulate(docs, part, comb, lay, rows, V, *, depth):
    """Run `part(docs_iter, lay, rows, V)` (a generator yielding one accumulator or
    None) over `docs` and merge with `comb`.

    An RDD: per partition, with `lay` and `rows` on broadcasts (no
    structure in the task closure) destroyed after the pass, and a treeReduce of
    `depth`. Anything else is an in-memory iterable of documents: one accumulator
    over all of them. Same float32 accumulation either way; word counts are integers,
    so the sums are exact below 2^24 per cell and the two paths agree exactly."""
    if not _is_rdd(docs):
        return next(part(iter(docs), lay, rows, V))
    lay_b = docs.context.broadcast(lay)
    rows_b = docs.context.broadcast(rows)

    def _part(it, _lay=lay_b, _rows=rows_b, _V=V, _f=part):
        return _f(it, _lay.value, _rows.value, _V)

    try:
        return docs.mapPartitions(_part).treeReduce(comb, depth=depth)
    finally:
        _destroy_broadcast(lay_b)
        _destroy_broadcast(rows_b)


def _subtree_part(docs, L, R, V):
    """Per-partition accumulator of the subtree seed: for each document, its counts
    added to every late row its gate admits (and to the all-documents row, when R
    has one)."""
    acc = None
    every = R.get(_ALL_DOCS)
    for d in docs:
        us = ({u for f in d.frontier for u in L.closure(f) if u in R}
              if d.frontier else set())
        if not us and every is None:
            continue
        if acc is None:
            acc = np.zeros((len(R), V), dtype=np.float32)
        idx = np.asarray(d.indices, dtype=np.int64)
        cnt = np.asarray(d.counts, dtype=np.float32)
        for u in us:
            acc[R[u], idx] += cnt
        if every is not None:
            acc[every, idx] += cnt
    yield acc


def _sum_or_none(a, b):
    """treeReduce combine with the None identity (docs/design/broadcasts.md), for one array or a
    tuple of arrays."""
    if a is None:
        return b
    if b is None:
        return a
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            x += y
        return a
    a += b
    return a


def _balanced_part(docs, L, rows, V):
    """Per-partition accumulators of the balanced seed: S (each node's subtree
    documents' counts) and O (the counts of documents coded at the node itself),
    plus the all-documents row of S when R has one."""
    R, Ro = rows
    every = R.get(_ALL_DOCS)
    acc = None
    for d in docs:
        if not d.frontier and every is None:
            continue
        if acc is None:
            acc = (np.zeros((len(R), V), dtype=np.float32),
                   np.zeros((len(Ro), V), dtype=np.float32))
        idx = np.asarray(d.indices, dtype=np.int64)
        cnt = np.asarray(d.counts, dtype=np.float32)
        for u in {u for f in d.frontier for u in L.closure(f) if u in R}:
            acc[0][R[u], idx] += cnt
        for f in d.frontier:
            if f in Ro:
                acc[1][Ro[f], idx] += cnt
        if every is not None:
            acc[0][every, idx] += cnt
    yield acc


def _balanced_seed(docs, lay, V: int, own_idx: dict, *, leaves: bool = False,
                   background: bool = False):
    """`gate_open_seed_counts(mode="balanced")`: one pass accumulating, per node, the
    word counts of its subtree's documents (S) and of the documents coded at the node
    itself (O); the driver combines them child-balanced. Same broadcast / None-identity discipline;
    `docs` as in `gate_open_seed_counts`."""
    nodes = list(lay.nodes)
    out = np.zeros((lay.K, V), dtype=np.float64)
    late = [u for u in nodes if lay.height(u) >= 1]
    leaf = [u for u in nodes if lay.height(u) == 0] if leaves else []
    if not late and not leaf and not background:
        return out
    # Only the rows the seed reads: S (subtree counts) for the children of late
    # nodes (and every leaf when `leaves`), O (own coded documents) for the late
    # nodes. float32 accumulators.
    kids = sorted({c for u in late for c in lay.children.get(u, []) if c != 0}
                  | set(leaf))
    row_of = {u: i for i, u in enumerate(kids)}           # S rows
    if background:
        row_of[_ALL_DOCS] = len(row_of)                   # every document's counts
    orow_of = {u: i for i, u in enumerate(late)}          # O rows
    tot = _accumulate(docs, _balanced_part, _sum_or_none, lay, (row_of, orow_of), V,
                      depth=_seed_reduce_depth(len(row_of) + len(late), V))
    if tot is None:
        return out
    S, O = (t.astype(np.float64) for t in tot)

    def norm(v):
        t = v.sum()
        return v / t if t > 0 else None

    for u in late:
        drop = set()
        for c in lay.descendants(u):
            drop.update(int(i) for i in own_idx.get(c, ()))
        drop = np.asarray(sorted(i for i in drop if 0 <= i < V), dtype=np.int64)
        shares = []
        for c in lay.children.get(u, []):
            if c in row_of:
                v = S[row_of[c]].copy()
                v[drop] = 0.0
                n = norm(v)
                if n is not None:
                    shares.append(n)
        v = O[orow_of[u]].copy()
        v[drop] = 0.0
        n = norm(v)
        if n is not None:
            shares.append(n)
        if shares:
            out[lay.block[u]] = np.mean(shares, axis=0)
    for u in leaf:
        v = S[row_of[u]]
        if v.sum() > 0:
            out[lay.block[u]] = v
    if background:
        out[:lay.n_bg] = S[row_of[_ALL_DOCS]]
    return out
