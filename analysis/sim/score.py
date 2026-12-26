"""Scores for one fit of the realistic gate-schedule simulator.

What this computes
------------------
`score(world, fit)` attributes every token of the corpus to topic blocks under the
fitted model, then reads the spec's per-fit scores
([the spec](../../docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md),
"Scores (per fit)") off that attribution, the fitted lambda and the world's truth
(`analysis.sim.world.Truth`). `node_table` gives the same quantities per kept node,
for the per-node output.

Attribution (`attribute`)
-------------------------
For each document, one CAVI pass with the final lambda and alpha over the document's
**full production gate**, `lay.allowed_set(frontier)` with no `max_height`: the
background block plus every block in the closure of its frontier. This is the gate
every schedule ends on (the background is open at the end of any timing), so variants
are compared on the model they deliver, not on their last training round. The pass is
the engine's own (`_cavi_doc_inference`, with `_hashed_gamma_init` and the model's
`cavi_max_iter` / `cavi_tol` / `gamma_shape` / `random_seed`), so a document's
responsibilities are exactly what one more E-step would compute:

    phi_dwk = expElogtheta_dk * expElogbeta_kw / sum_{k' in allowed} (same),

summed within each block (a block is the background, or one kept node's `tpn`
topics). A document whose gate is the background alone is attributed to it without
CAVI (every responsibility is in that one block).

Per source. The world records each document's tokens per source
(`Truth.source_counts`); a bag of words does not. A word's responsibilities are the
same for every token of that word in the document, whichever source drew it, so each
source's count of the word is split over the blocks by those responsibilities. When
two sources share a word in one document, each source's count gets the same
per-token split, i.e. the word's attributed mass is divided between the sources in
proportion to their counts. That is the only split the model's posterior supports: the
model does not see sources, so no other rule could be read off it. Each source's
attributed mass therefore sums to its token count.

Accumulated as `mass[source, block]` (`Attribution.mass`), plus `realised[source,
block]`: the source's token count credited to the block, for the JS distance's
weights. A source's targets are the kept blocks whose `Truth.block_keys` list it (its
landing; for a partly shared set, every member's landing). In document d its tokens
are credited only to its **deepest targets in d's gate**: the targets in the gate that
are not strict ancestors of another target in the gate. A single-target source is
credited to its target whenever the gate holds it; a partly shared set with a member
pruned onto the parent is credited to the parent only in documents where no other
member's block is open, so the parent's expected row does not count tokens its
children carry. `mass_contested` holds a partly shared set's attributed mass over
**contested** documents only, those whose gate holds a member block other than the
parent's landing (the soft split reads it).

The scores, and the choices made
--------------------------------
- **A planted node's own block** is its landing (`Truth.landing`): itself if kept, a
  pruned node's nearest kept ancestors, a spliced node's kept descendant. A landing of
  more than one kept node counts mass in any of them as captured. A node with an
  empty landing (pruned with no kept ancestor) has no block and is not scored.
- **Leak**: the share of background-source tokens attributed to node blocks, over the
  documents whose gate holds a node block (`leak`), since a document gated to the
  background alone cannot leak; `leak_all` divides by every background token.
- **Shared-layer capture**, per kept interior node `u` (one with kept children in the
  engine DAG): the shared-layer sources whose landing holds `u`, their captured share,
  pooled over tokens. `shared_capture` is the mean over interior nodes with any such
  tokens; also by height, by whether `u` has documents of its own (some frontier
  holds it), and by single-child vs multi-child parent (kept children in the engine
  DAG). A shared layer landing only on engine leaves (a planted parent whose children
  were all pruned into it) has no children to compete with: it is kept out of the
  `shared_capture` mean and reported on its own as `shared_capture_leaf_landing`
  (mean over those leaves; `n_shared_sources_on_leaves` counts the sources).
  Shared layers on different lines of descent may reuse a concept (the world allows
  it, as real sibling families share workup codes), so a comorbid document's copy of
  that word cannot be told apart by any model: an irreducible capture loss, the same
  for every variant, so it cancels in paired differences. Where the uncaptured mass went is
  pooled in `shared_to_bg` and `shared_to_desc` (blocks of `u`'s kept descendants).
- **Specific capture**, per kept node: its specific sources (and those of nodes landing
  on it), captured share pooled over tokens, mean over leaves and over interior nodes
  separately. A word that is a specific concept of more than one planted node is
  excluded from every specific source (its source would be scored against two
  nodes); `n_spec_words_excluded` / `n_spec_tokens_excluded` report how many. On
  the default world (seed 0) 84 of the 88 excluded words are truly ambiguous (their
  nodes land on different kept blocks); the other 4 land on one block and are excluded
  anyway, for a simple rule.
- **Soft split**, per partly shared set `(p; members)`, over its contested documents
  (`mass_contested`: the gate holds a member block other than the parent's landing,
  so parent and child actually compete): mass in the parent's landing over mass in
  the parent's and members' landings (members' blocks less the parent's), as a
  distribution over sets (mean, quartiles); `partial_to_bg` pools the share lost to
  the background over all documents. No target.
- **JS** (`block_js`): Jensen-Shannon divergence, base 2 (so in [0, 1]), between a
  kept block's normalised data row (lambda - eta, clipped at 0, summed over the
  block's topics, normalised) and its expected distribution: the mixture of its
  `Truth.block_keys` sources, each source's planted distribution weighted by its
  realised token count credited to the block (`realised`: documents where the
  block is one of the source's deepest targets in the gate, "Attribution").
  Exact: the expected row is what a block would hold if it absorbed exactly its
  planted sources' tokens in its documents, in expectation over the word draws. A
  block with no data mass, or whose sources have no tokens in its documents, has no
  JS (counted as `n_js_undefined`). Using the planted within-source distributions
  rather than each block's realised word counts leaves a small JS floor from the
  finite word draws in small blocks; the corpus is shared within a seed, so the floor
  is the same across paired variants.
- **Starved**: blocks with data mass (lambda summed over the block less eta x V per
  topic) below 1 token. **Flat**: the production flat-block rule of
  `DagGatedLDAModel.nodeStatistics` / `dropUnsupportedNodes`, recomputed from its
  non-Spark core `spark_vi.eval.topic.sharpness.support_fraction_by_domain`: a block
  is flat when every one of its topics has support fraction > `FLAT_THRESHOLD`
  (single domain), 0.9 as in 0190 (`drop_max_support_fraction`).

Empty groups (e.g. no interior node without own documents) score NaN.

Depends on numpy and spark-vi (`dag_gated_lda.expElogbeta_from_lambda`, the LDA CAVI
helpers, `eval.topic.sharpness`). Nothing in a hashed module.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from spark_vi.eval.topic.sharpness import support_fraction_by_domain
from spark_vi.models.topic.dag_gated_lda import expElogbeta_from_lambda
from spark_vi.models.topic.lda import _cavi_doc_inference, _hashed_gamma_init

FLAT_THRESHOLD = 0.9      # 0190's drop_max_support_fraction ("the stable core")
STARVED_MASS = 1.0        # data mass below one token
BG = "bg"


@dataclass
class Attribution:
    """Token attribution of one fit (module docstring, "Attribution").

    - `keys`: source keys in row order (`("bg",)` first); `key_row`: key -> row.
    - `blocks`: `"bg"`, then the kept nodes' user ids in engine order; `block_col`.
    - `mass`: (n_sources, n_blocks), attributed tokens (specific sources less their
      excluded words); `realised`: (n_sources, n_blocks), each source's full token
      count credited to its deepest targets in each document's gate.
    - `mass_contested`: (n_sources, n_blocks), partly shared sets' attributed mass
      over their contested documents (other rows zero).
    - `own_docs`: `{engine id: documents whose frontier holds it}`.
    - `bg_tokens_nodeless`: background tokens in documents gated to the background
      alone (they cannot leak).
    - `word_mass`: `{(key, word): (n_blocks,)}` when asked for (tests), else None.
    """
    keys: list
    key_row: dict
    blocks: list
    block_col: dict
    mass: np.ndarray
    realised: np.ndarray
    mass_contested: np.ndarray
    own_docs: dict
    bg_tokens_nodeless: float
    n_spec_words_excluded: int
    n_spec_tokens_excluded: float
    seconds: float
    word_mass: dict | None = field(default=None)

    def get(self, key, block) -> float:
        """Tokens of source `key` attributed to `block` (`"bg"` or a user id)."""
        return float(self.mass[self.key_row[key], self.block_col[block]])


def _gp(fit):
    gp = fit.global_params
    lam = np.asarray(gp["lambda"], dtype=np.float64)
    if lam.ndim != 2:
        raise NotImplementedError("score is single-domain only")
    eta = float(np.asarray(gp.get("eta", fit.model.eta)).ravel()[0])
    alpha = np.broadcast_to(np.asarray(gp.get("alpha", fit.model.alpha),
                                       dtype=np.float64), (lam.shape[0],))
    return lam, eta, alpha


def _topic_cols(world):
    """Block column of every topic, and the block names."""
    lay, ns = world.lay, world.ns
    blocks = [BG] + [ns.user_ids[e] for e in lay.nodes]
    col = np.zeros(lay.K, dtype=np.int64)
    for i, e in enumerate(lay.nodes, start=1):
        col[lay.block[e]] = i
    return col, blocks


def _spec_excluded(truth, V):
    """(V,) mask of words that are a specific concept of more than one planted node."""
    n = Counter()
    for key, (idx, _) in truth.sources.items():
        if key[0] == "spec":
            n.update(set(np.asarray(idx).tolist()))
    mask = np.zeros(V, dtype=bool)
    mask[[w for w, c in n.items() if c > 1]] = True
    return mask


def attribute(world, fit, *, doc_ids=None, keep_word_mass=False,
              spec_exclusion=True) -> Attribution:
    """Attribute every token (of `doc_ids`, default all documents) to blocks
    (module docstring, "Attribution")."""
    t0 = time.perf_counter()
    lay, truth, model = world.lay, world.truth, fit.model
    lam, _, alpha = _gp(fit)
    eb_full = expElogbeta_from_lambda(lam)
    topic_col, blocks = _topic_cols(world)
    block_col = {b: i for i, b in enumerate(blocks)}
    keys = [("bg",)] + [k for k in truth.sources]
    key_row = {k: i for i, k in enumerate(keys)}
    n_src, n_blk = len(keys), len(blocks)
    mass = np.zeros((n_src, n_blk))
    realised = np.zeros((n_src, n_blk))
    excl = (_spec_excluded(truth, world.V) if spec_exclusion
            else np.zeros(world.V, dtype=bool))
    word_mass = {} if keep_word_mass else None
    max_iter = int(getattr(model, "cavi_max_iter", 100))
    tol = float(getattr(model, "cavi_tol", 1e-3))
    gshape = float(getattr(model, "gamma_shape", 100.0))
    rseed = getattr(model, "random_seed", None)

    # each source's target blocks (engine ids), strict ancestors, contested members
    eid = world.ns.engine_id
    ecol = {e: block_col[world.ns.user_ids[e]] for e in lay.nodes}
    targets = {}
    for u, ks in truth.block_keys.items():
        if u in eid:
            for k in ks:
                targets.setdefault(k, set()).add(eid[u])
    strict_anc = {e: set(lay.closure(e)) - {e, 0} for e in lay.nodes}
    member_cols = {}
    for sid, (p, members) in truth.partial_sets.items():
        pc = {block_col[x] for x in truth.landing.get(p, ())}
        member_cols[sid] = {block_col[x] for m in members
                            for x in truth.landing.get(m, ())} - pc
    mass_contested = np.zeros((n_src, n_blk))
    deep_cache = {}

    def deepest(front, gate_nodes, key):
        ck = (front, key)
        if ck not in deep_cache:
            t = targets.get(key, set()) & gate_nodes
            deep_cache[ck] = [ecol[x] for x in sorted(t)
                              if not any(x in strict_anc[y] for y in t if y != x)]
        return deep_cache[ck]

    gate_cache = {}
    own_docs = Counter()
    bg_nodeless = 0.0
    n_excl_tok = 0.0
    ids = range(len(world.docs)) if doc_ids is None else doc_ids
    for d in ids:
        doc = world.docs[d]
        front = frozenset(int(f) for f in doc.frontier)
        own_docs.update(front)
        if front not in gate_cache:
            allowed = lay.allowed_set(sorted(front))
            cols = np.unique(topic_col[allowed])
            gate_nodes = set().union(*(lay.closure(f) for f in front)) - {0}
            gate_cache[front] = (allowed, cols,
                                 np.searchsorted(cols, topic_col[allowed]), gate_nodes)
        allowed, cols, local, gate_nodes = gate_cache[front]
        srcs = truth.source_counts[d]
        rows = np.array([key_row[k] for k in srcs], dtype=np.int64)
        used = []
        for k, (idx, cnt) in srcs.items():
            if k[0] == "spec" and excl[idx].any():
                drop = excl[idx]
                n_excl_tok += float(cnt[drop].sum())
                used.append((idx, np.where(drop, 0.0, cnt)))
            else:
                used.append((idx, cnt))
        for r, (k, (_, c)) in zip(rows, srcs.items()):
            if k == ("bg",):
                realised[r, 0] += c.sum()
            else:
                realised[r, deepest(front, gate_nodes, k)] += c.sum()
        if cols.size == 1:                            # background alone: no CAVI
            for r, (k, (idx, c)) in zip(rows, zip(srcs, used)):
                mass[r, 0] += c.sum()
                if word_mass is not None:
                    for w, cc in zip(idx.tolist(), c.tolist()):
                        v = np.zeros(n_blk)
                        v[0] = cc
                        word_mass[(k, w)] = word_mass.get((k, w), 0) + v
            bg_nodeless += float(srcs[("bg",)][1].sum()) if ("bg",) in srcs else 0.0
            continue
        eb = eb_full[np.ix_(allowed, doc.indices)]
        if rseed is None:
            g0 = np.random.gamma(gshape, 1.0 / gshape, size=allowed.size)
        else:
            g0 = _hashed_gamma_init(doc.indices, doc.counts, allowed.size, gshape, rseed)
        _, eth, phi_norm, _ = _cavi_doc_inference(
            indices=np.arange(doc.indices.size), counts=doc.counts, expElogbeta=eb,
            alpha=alpha[allowed], gamma_init=g0, max_iter=max_iter, tol=tol)
        resp = eth[:, None] * eb / phi_norm[None, :]  # (|allowed|, n_words)
        rb = np.zeros((cols.size, doc.indices.size))
        np.add.at(rb, local, resp)                    # summed within blocks
        for r, (k, (idx, c)) in zip(rows, zip(srcs, used)):
            pos = np.searchsorted(doc.indices, idx)
            m = rb[:, pos] @ c
            mass[r, cols] += m
            if k[0] == "partial" and member_cols[k[1]].intersection(cols.tolist()):
                mass_contested[r, cols] += m
            if word_mass is not None:
                for j, (w, cc) in enumerate(zip(idx.tolist(), c.tolist())):
                    v = np.zeros(n_blk)
                    v[cols] = rb[:, pos[j]] * cc
                    word_mass[(k, w)] = word_mass.get((k, w), 0) + v
    return Attribution(keys=keys, key_row=key_row, blocks=blocks, block_col=block_col,
                       mass=mass, realised=realised, mass_contested=mass_contested,
                       own_docs=dict(own_docs),
                       bg_tokens_nodeless=bg_nodeless,
                       n_spec_words_excluded=int(excl.sum()),
                       n_spec_tokens_excluded=n_excl_tok,
                       seconds=time.perf_counter() - t0, word_mass=word_mass)


def _js2(p, q) -> float:
    """Jensen-Shannon divergence in bits between two distributions (0 log 0 = 0)."""
    m = 0.5 * (p + q)

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))
    return max(0.0, 0.5 * kl(p) + 0.5 * kl(q))


def block_js(world, fit, attr=None) -> dict:
    """`{kept user id: JS}` (module docstring, "JS"); blocks without one are left out."""
    attr = attr if attr is not None else attribute(world, fit)
    lam, eta, _ = _gp(fit)
    data = np.clip(lam - eta, 0.0, None)
    lay, truth = world.lay, world.truth
    out = {}
    for e in lay.nodes:
        u = world.ns.user_ids[e]
        row = data[lay.block[e]].sum(axis=0)
        exp = np.zeros(world.V)
        c = attr.block_col[u]
        for key in truth.block_keys.get(u, ()):
            n = attr.realised[attr.key_row[key], c]
            if n > 0:
                idx, p = truth.sources[key]
                np.add.at(exp, idx, n * np.asarray(p))
        if row.sum() <= 0 or exp.sum() <= 0:
            continue
        out[u] = _js2(row / row.sum(), exp / exp.sum())
    return out


def _landing_groups(world, attr, kind):
    """`{kept user id: [(row, landing cols)]}`: the `kind` sources whose node lands
    on it."""
    out = {}
    for v, land in world.truth.landing.items():
        key = (kind, v)
        if key not in attr.key_row or not land:
            continue
        cols = [attr.block_col[x] for x in land]
        for u in land:
            out.setdefault(u, []).append((attr.key_row[key], cols))
    return out


def node_table(world, fit, attr=None, js=None) -> list:
    """One dict per kept node, in engine order: `node`, `engine_id`, `height`,
    `n_children` (kept, engine DAG), `own_docs`, `spec_tokens` / `spec_captured`,
    `shared_tokens` / `shared_captured` / `shared_to_bg` / `shared_to_desc`,
    `js` (None if undefined), `data_mass`, `support_fraction`, `starved`, `flat`."""
    attr = attr if attr is not None else attribute(world, fit)
    js = js if js is not None else block_js(world, fit, attr)
    lay = world.lay
    lam, eta, _ = _gp(fit)
    frac, _, data = support_fraction_by_domain(lam, eta)
    spec = _landing_groups(world, attr, "spec")
    shared = _landing_groups(world, attr, "shared")
    M = attr.mass
    rows = []
    for e in lay.nodes:
        u = world.ns.user_ids[e]
        kids = lay.children.get(e, [])
        desc_cols = [attr.block_col[world.ns.user_ids[x]] for x in lay.descendants(e)]
        st = sc = 0.0
        for r, cols in spec.get(u, ()):
            st += M[r].sum()
            sc += M[r, cols].sum()
        ht = hc = hbg = hdesc = 0.0
        for r, cols in shared.get(u, ()):
            ht += M[r].sum()
            hc += M[r, cols].sum()
            hbg += M[r, 0]
            hdesc += M[r, [c for c in desc_cols if c not in cols]].sum()
        blk = lay.block[e]
        dm = float(data[blk, 0].sum())
        sf = float(frac[blk, 0].min())
        rows.append(dict(node=u, engine_id=int(e), height=int(lay.height(e)),
                         n_children=len(kids), own_docs=int(attr.own_docs.get(e, 0)),
                         spec_tokens=st, spec_captured=sc, shared_tokens=ht,
                         shared_captured=hc, shared_to_bg=hbg, shared_to_desc=hdesc,
                         js=js.get(u), data_mass=dm, support_fraction=sf,
                         starved=dm < STARVED_MASS, flat=sf > FLAT_THRESHOLD))
    return rows


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def _ratio_mean(rows, num, den) -> float:
    return _mean(r[num] / r[den] for r in rows if r[den] > 0)


def score(world, fit) -> dict:
    """The per-fit scores (module docstring, "The scores")."""
    t0 = time.perf_counter()
    attr = attribute(world, fit)
    js = block_js(world, fit, attr)
    table = node_table(world, fit, attr, js)
    M = attr.mass
    bg = M[attr.key_row[("bg",)]]
    bg_leak = float(bg[1:].sum())
    bg_gated = float(bg.sum()) - attr.bg_tokens_nodeless

    interior = [r for r in table if r["n_children"] > 0]
    leaves = [r for r in table if r["n_children"] == 0]
    heights = sorted({r["height"] for r in interior})
    sh_tok = sum(r["shared_tokens"] for r in interior)

    # shared layers that land only on engine leaves (not scored)
    leafish = {r["node"] for r in leaves}
    n_sh_leaves = sum(1 for v, land in world.truth.landing.items()
                      if ("shared", v) in attr.key_row and land
                      and all(x in leafish for x in land))

    # soft split over the partly shared sets
    shares, lost, ptot = [], 0.0, 0.0
    land = world.truth.landing
    for sid, (p, members) in world.truth.partial_sets.items():
        r = attr.key_row[("partial", sid)]
        pc = {attr.block_col[x] for x in land.get(p, ())}
        cc = {attr.block_col[x] for m in members for x in land.get(m, ())} - pc
        mp = attr.mass_contested[r, sorted(pc)].sum()
        mc = attr.mass_contested[r, sorted(cc)].sum()
        lost += M[r, 0]
        ptot += M[r].sum()
        if pc and cc and mp + mc > 0:
            shares.append(mp / (mp + mc))
    q = (np.percentile(shares, [25, 50, 75]) if shares
         else [float("nan")] * 3)

    js_h = {}
    for r in table:
        if r["js"] is not None:
            js_h.setdefault(r["height"], []).append(r["js"])

    return {
        "leak": bg_leak / bg_gated if bg_gated > 0 else float("nan"),
        "leak_all": bg_leak / float(bg.sum()) if bg.sum() > 0 else float("nan"),
        "shared_capture": _ratio_mean(interior, "shared_captured", "shared_tokens"),
        "shared_capture_by_height": {
            h: _ratio_mean([r for r in interior if r["height"] == h],
                           "shared_captured", "shared_tokens") for h in heights},
        "shared_capture_own": _ratio_mean([r for r in interior if r["own_docs"] > 0],
                                          "shared_captured", "shared_tokens"),
        "shared_capture_no_own": _ratio_mean(
            [r for r in interior if r["own_docs"] == 0],
            "shared_captured", "shared_tokens"),
        "shared_capture_single_child": _ratio_mean(
            [r for r in interior if r["n_children"] == 1],
            "shared_captured", "shared_tokens"),
        "shared_capture_multi_child": _ratio_mean(
            [r for r in interior if r["n_children"] > 1],
            "shared_captured", "shared_tokens"),
        "shared_to_bg": (sum(r["shared_to_bg"] for r in interior) / sh_tok
                         if sh_tok > 0 else float("nan")),
        "shared_to_desc": (sum(r["shared_to_desc"] for r in interior) / sh_tok
                           if sh_tok > 0 else float("nan")),
        "shared_capture_leaf_landing": _ratio_mean(leaves, "shared_captured",
                                                   "shared_tokens"),
        "spec_capture_leaf": _ratio_mean(leaves, "spec_captured", "spec_tokens"),
        "spec_capture_interior": _ratio_mean(interior, "spec_captured", "spec_tokens"),
        "soft_split": {"mean": _mean(shares), "q25": float(q[0]), "q50": float(q[1]),
                       "q75": float(q[2]), "n": len(shares)},
        "partial_to_bg": lost / ptot if ptot > 0 else float("nan"),
        "js_by_height": {h: _mean(v) for h, v in sorted(js_h.items())},
        "js_mean": _mean(js.values()),
        "n_js_undefined": len(table) - len(js),
        "starved": sum(r["starved"] for r in table),
        "starved_nodes": [r["node"] for r in table if r["starved"]],
        "flat": sum(r["flat"] for r in table),
        "flat_nodes": [r["node"] for r in table if r["flat"]],
        "n_blocks": len(table),
        "n_interior": len(interior),
        "n_interior_single_child": sum(r["n_children"] == 1 for r in interior),
        "n_interior_multi_child": sum(r["n_children"] > 1 for r in interior),
        "n_interior_no_own": sum(r["own_docs"] == 0 for r in interior),
        "n_shared_sources_on_leaves": n_sh_leaves,
        "n_spec_words_excluded": attr.n_spec_words_excluded,
        "n_spec_tokens_excluded": attr.n_spec_tokens_excluded,
        "attribution_s": round(attr.seconds, 2),
        "score_s": round(time.perf_counter() - t0, 2),
    }
