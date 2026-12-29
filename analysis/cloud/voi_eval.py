"""Held-out validation of the code-level VOI ranking across umbrellas (spec
docs/superpowers/specs/2026-12-29-voi-ranking-validation-design.md).

This module holds the model side: which nodes are umbrellas, which topics describe a
member, and the model's expected-information-gain (EIG) table. Later pieces (the Spark
counting pass, scoring, the CLI) extend it. The profile/presence/EIG arithmetic is
reused from `voi_tables` (Nelson 2005 expected information gain); nothing here changes it.

Why each piece has the shape it has
-----------------------------------
* Umbrella = a kept node with >= 2 kept children; members = those children. Using direct
  children (not all label descendants, as `voi_tables.candidate_sets` does) makes members
  siblings, so "which member is this patient in" is a well-posed question.
* Member profile = the evidence-weighted mixture of the topics of the member AND its kept
  descendants. A patient of the member may be labelled anywhere in its subtree, so a
  profile built from the member's own block alone would miss what its subtypes emit.
* Facts are ranked within one domain: EIG is comparable across facts of a domain but, across
  domains, depends on each domain's record length (the gene domain is capped at 20 tokens
  per person). So one table per (umbrella, domain); `lam_dom` is a single domain.
* The prior over members comes from the TRAINING patients (counts defined exactly like the
  test patients), never from test counts, so the table is a function of model parameters
  and training data only.
* Excluded facts are codes that attest the umbrella's members' subtrees: the code that
  names the diagnosis is trivially informative and tells a clinician nothing new.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Executors import this module for `row_keys` (the counting pass), so the top level
# needs numpy only: the driver-only helpers (`hierarchy_read`, `voi_tables`, framings,
# Spark) are imported inside the functions that use them, and only `voi_eval.py` rides
# the readout's --py-files.

__all__ = ["umbrella_members", "subtree", "model_table", "exclusions",
           "empirical_mi", "score_pair", "kept_members", "nested_free", "summary_lines",
           "umb_index", "row_keys", "count_presence", "run_counts"]

FACT_FLOOR = 20     # a fact needs >= 20 members-patients with it and >= 20 without (egress floor)
MEMBER_FLOOR = 20   # a member needs >= 20 held-out patients to count
MIN_CANDIDATES = 10


def _children(node_set):
    """engine id -> sorted engine ids of kept children (engine id = 1 + index)."""
    eid = {c: i + 1 for i, c in enumerate(node_set["nodes"])}
    kids = {i: set() for i in eid.values()}
    for cur, pars in node_set["parents"]:
        for p in pars:
            if p in eid and cur in eid:
                kids[eid[p]].add(eid[cur])
    return {e: sorted(k) for e, k in kids.items()}


def umbrella_members(node_set):
    """{engine id of a node with >= 2 kept children: sorted engine ids of those children}."""
    return {e: k for e, k in _children(node_set).items() if len(k) >= 2}


def subtree(node_set):
    """{engine id: sorted engine ids of the node and all its kept descendants}."""
    kids = _children(node_set)
    out = {}
    for e in kids:
        seen, stack = set(), [e]
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(kids.get(n, ()))
        out[e] = sorted(seen)
    return out


def exclusions(own_idx, sub):
    """Vocab indices (domain 0) that attest any node in `sub` (the umbrella's subtree)."""
    out = set()
    for e in sub:
        out |= {int(v) for v in (own_idx.get(e) or ())}
    return out


def model_table(lam_dom, evidence, n_bg, blocks, members, prior_counts, exclude, *,
                L=40.0, rho=0.3, subtrees):
    """Model VOI table for one umbrella in one domain.

    `blocks` {engine id: topic indices}; a member's profile mixes the topics of every node
    in `subtrees[member]` (from `subtree`). `subtrees` is required: a member's profile must
    cover its whole subtree, so there is no silent own-block fallback.
    Members with no topics are dropped. Returns `members` (used, in order), `prior`,
    `presence` ((S, V) presence probabilities), `eig` ((V,), excluded facts = -inf) and
    `favoured` ((V,) positions into `members` whose posterior rises most if the fact is
    present).
    """
    from voi_tables import (background_profile, disease_profile, eig_table,
                            presence_prob)
    bg = background_profile(lam_dom, n_bg, evidence)
    used, profiles = [], []
    for m in members:
        nodes = subtrees[m]
        topics = sorted({int(t) for n in nodes for t in blocks.get(n, ())})
        prof = disease_profile(lam_dom, topics, evidence)
        if prof is not None:
            used.append(m)
            profiles.append(prof)
    if len(used) < 2:
        raise ValueError("fewer than 2 members with a profile")
    prior = np.array([float(prior_counts.get(m, 0) or 0) for m in used])
    prior = prior / prior.sum() if prior.sum() > 0 else np.full(len(used), 1.0 / len(used))
    P = np.stack([presence_prob(p, bg, L=L, rho=rho) for p in profiles])
    eig, post1 = eig_table(prior, P)
    eig = np.array(eig, dtype=np.float64)
    favoured = np.argmax(post1 - prior[:, None], axis=0)
    for v in exclude:
        eig[int(v)] = -np.inf
    return {"members": used, "prior": [float(x) for x in prior], "presence": P,
            "eig": eig, "favoured": favoured}


# --------------------------------------------------------------------------------------
# Held-out scoring
# --------------------------------------------------------------------------------------

def _mm_entropy_bits(counts):
    """Plug-in entropy of a count vector plus the Miller-Madow bias correction, in bits.

    The plug-in estimate underestimates entropy by about (K - 1) / (2N) nats (K = nonzero
    cells, N = samples; Miller 1955, "Note on the bias of information estimates"). Facts
    here are rare, so cells are small and the correction matters.
    """
    c = np.asarray(counts, dtype=np.float64).ravel()
    c = c[c > 0]
    n = c.sum()
    if n <= 0:
        return 0.0
    p = c / n
    h = -np.sum(p * np.log(p)) + (len(c) - 1) / (2.0 * n)
    return float(h / np.log(2.0))


def empirical_mi(present, totals):
    """Miller-Madow-corrected mutual information (bits) between member and fact presence.

    `present[m]` patients of member m have the fact, out of `totals[m]`. MI = H(M) + H(F)
    - H(M, F), each entropy Miller-Madow corrected; floored at 0 because the corrected
    estimate can dip below zero under independence.
    """
    present = np.asarray(present, dtype=np.float64)
    totals = np.asarray(totals, dtype=np.float64)
    absent = totals - present
    joint = np.concatenate([present, absent])
    mi = (_mm_entropy_bits(totals)
          + _mm_entropy_bits([present.sum(), absent.sum()])
          - _mm_entropy_bits(joint))
    return max(0.0, mi)


def kept_members(test_totals):
    """Members (keys of `test_totals`) with >= 20 held-out patients, sorted."""
    return sorted(m for m, n in test_totals.items() if n >= MEMBER_FLOOR)


def nested_free(eligible, sub):
    """Eligible umbrellas with no OTHER eligible umbrella in their subtree.

    `sub` is `subtree()` output. A nested umbrella's members overlap its parent's, so the
    pooled test uses only umbrellas that do not contain another tested umbrella.
    """
    return {u for u in eligible
            if not any(o != u and o in set(sub.get(u, ())) for o in eligible)}


def score_pair(eig, test_present, test_totals, train_present, *, kmax=(5, 10)):
    """Score one (umbrella, domain): does the model's EIG order facts by held-out information?

    `eig` (V,) with -inf for excluded facts; `test_present`/`train_present` (M, V) member x
    fact patient counts; `test_totals` (M,). Candidates have >= 20 test patients with the
    fact and >= 20 without, and finite eig. Per k: `model_k` = mean empirical MI of the
    model's top-k; `random_k` = mean MI over all candidates (the expectation of a random
    pick); `freq_k` = top-k by training prevalence; `oracle_k` = top-k by empirical MI.
    Fewer than 10 candidates -> `eligible` False and nan metrics.
    """
    from hierarchy_read import spearman
    eig = np.asarray(eig, dtype=np.float64)
    test_present = np.asarray(test_present, dtype=np.float64)
    train_present = np.asarray(train_present, dtype=np.float64)
    totals = np.asarray(test_totals, dtype=np.float64)
    n_with = test_present.sum(axis=0) if test_present.size else np.zeros(len(eig))
    n_without = totals.sum() - n_with
    cand = np.flatnonzero((n_with >= FACT_FLOOR) & (n_without >= FACT_FLOOR)
                          & np.isfinite(eig) & (eig > -np.inf))
    out = {"n_cand": int(len(cand)), "eligible": bool(len(cand) >= MIN_CANDIDATES),
           "spearman": float("nan")}
    for k in kmax:
        for name in ("model", "random", "freq", "oracle"):
            out[f"{name}_{k}"] = float("nan")
    if len(cand) < MIN_CANDIDATES:
        return out
    mi = np.array([empirical_mi(test_present[:, v], totals) for v in cand])
    out["spearman"] = float(spearman(eig[cand], mi))
    by_model = np.argsort(-eig[cand], kind="mergesort")
    by_freq = np.argsort(-train_present.sum(axis=0)[cand], kind="mergesort")
    by_mi = np.argsort(-mi, kind="mergesort")
    for k in kmax:
        out[f"model_{k}"] = float(mi[by_model[:k]].mean())
        out[f"random_{k}"] = float(mi.mean())
        out[f"freq_{k}"] = float(mi[by_freq[:k]].mean())
        out[f"oracle_{k}"] = float(mi[by_mi[:k]].mean())
    return out


def _block(rs):
    """Descriptive counts for a list of pair results; (n, median rho, n>0, >random, >freq, ratio)."""
    rho = np.array([r["spearman"] for r in rs], dtype=float)
    ok = ~np.isnan(rho)
    med = float(np.median(rho[ok])) if ok.any() else float("nan")
    n_pos = int((rho[ok] > 0).sum())
    n_rand = sum(r["model_5"] > r["random_5"] for r in rs)
    n_freq = sum(r["model_5"] > r["freq_5"] for r in rs)
    ratios = [r["model_5"] / r["oracle_5"] for r in rs if r["oracle_5"] and r["oracle_5"] > 0]
    ratio = float(np.median(ratios)) if ratios else float("nan")
    return len(rs), med, n_pos, int(n_rand), int(n_freq), ratio


def _fmt(label, rs):
    n, med, n_pos, n_rand, n_freq, ratio = _block(rs)
    return (f"{label}: {n} pairs; median Spearman {med:.3f} ({n_pos} > 0); "
            f"model_5 > random_5 in {n_rand}; model_5 > freq_5 in {n_freq}; "
            f"median model_5/oracle_5 {ratio:.2f}")


def summary_lines(results):
    """Pooled summary (counts and medians only; no umbrella names or ids).

    Per population and domain: descriptive counts on all pairs, then H1 (median Spearman > 0
    and model_5 > random_5 in more than half) and H2 (model_5 > freq_5 in more than half) on
    the nested-free pairs. Then the same descriptive counts by majority bin
    (<= 0.5, (0.5, 0.8], > 0.8) and for rare-tagged umbrellas, without verdicts.
    """
    lines = []
    keys = sorted({(r["population"], r["domain"]) for r in results}, key=str)
    for pop, dom in keys:
        rs = [r for r in results if r["population"] == pop and r["domain"] == dom]
        lines.append(_fmt(f"[{pop} / {dom}] all", rs))
        nf = [r for r in rs if r["nested_free"]]
        n, med, n_pos, n_rand, n_freq, _ = _block(nf)
        h1 = n > 0 and med > 0 and n_rand > n / 2
        h2 = n > 0 and n_freq > n / 2
        lines.append(f"[{pop} / {dom}] nested-free {n} pairs: median Spearman {med:.3f}, "
                     f"model_5 > random_5 {n_rand}, model_5 > freq_5 {n_freq}")
        lines.append(f"[{pop} / {dom}] H1 {'holds' if h1 else 'does not hold'}")
        lines.append(f"[{pop} / {dom}] H2 {'holds' if h2 else 'does not hold'}")
        bins = [("majority <= 0.5", lambda m: m <= 0.5),
                ("0.5 < majority <= 0.8", lambda m: 0.5 < m <= 0.8),
                ("majority > 0.8", lambda m: m > 0.8)]
        for name, f in bins:
            sel = [r for r in rs if f(r["majority"])]
            if sel:
                lines.append(_fmt(f"[{pop} / {dom}] {name}", sel))
        rare = [r for r in rs if r["rare"]]
        if rare:
            lines.append(_fmt(f"[{pop} / {dom}] rare-tagged", rare))
    return lines


# --------------------------------------------------------------------------------------
# Counting pass (Spark): member x fact patient counts per umbrella, train and test
# --------------------------------------------------------------------------------------

COUNT_FILES = {"train": "voi_eval_counts_train.npz", "test": "voi_eval_counts_test.npz"}


def umb_index(umbrellas):
    """The structure `row_keys` reads, from `umbrella_members` output.

    `by_member` {member engine id: [(umbrella, position of the member in it)]} (a member
    can sit under two umbrellas in a multi-parent DAG); `members` {umbrella: [member
    engine ids]}. Built on the driver and broadcast (ADR 0047).
    """
    members = {int(u): [int(m) for m in ms] for u, ms in umbrellas.items()}
    by_member = {}
    for u, ms in sorted(members.items()):
        for pos, m in enumerate(ms):
            by_member.setdefault(m, []).append((u, pos))
    return {"by_member": by_member, "members": members}


def row_keys(label, feats, umb_index, prior):
    """Count keys one patient row contributes: `[(umbrella, member_pos, domain, vocab,
    incident)]`.

    `label` is the fit-width closure label vector (index e = engine id e); `feats`
    {domain: vocab indices present}. A row qualifies for an umbrella when exactly one of
    its members is positive (the closure puts a patient labelled anywhere in a member's
    subtree on that member, so this is "in exactly one member's subtree"); rows positive
    on two members are set aside, as the test population is defined. A qualifying row
    emits one key per fact present and one member total `(u, pos, -1, -1, incident)`.
    `incident` is 1 when `prior` is None (train) or the umbrella is not in `prior` (the
    engine ids with a pre-index attestation at or under them).
    """
    by_member = umb_index["by_member"]
    hits = {}
    for e, v in enumerate(label):
        if v is not None and v > 0:
            for u, pos in by_member.get(e, ()):
                hits.setdefault(u, []).append(pos)
    out = []
    for u, ps in hits.items():
        if len(ps) != 1:
            continue
        pos = ps[0]
        inc = 1 if prior is None or u not in prior else 0
        for d, idx in feats.items():
            for v in idx:
                out.append((u, pos, int(d), int(v), inc))
        out.append((u, pos, -1, -1, inc))
    return out


def _present(vec):
    """Vocab indices present in a feature cell (SparseVector, dense vector or None)."""
    if vec is None:
        return ()
    idx = getattr(vec, "indices", None)
    if idx is not None:
        vals = getattr(vec, "values", None)
        return [int(i) for i, x in zip(idx, vals)
                if x != 0] if vals is not None else [int(i) for i in idx]
    arr = np.asarray(vec.toArray() if hasattr(vec, "toArray") else vec)
    return [int(i) for i in np.flatnonzero(arr)]


def count_presence(df, umbrellas, feat_cols, *, prior_col=None, label_col="label"):
    """Member x fact patient counts per umbrella over `df` (one row per patient).

    `mapPartitions` over `row_keys` then `reduceByKey`: each key `(umbrella, member_pos,
    domain, vocab)` gets `n_all` (qualifying patients with the fact; for domain -1 the
    member's qualifying patients) and `n_incident` (those with no pre-index attestation
    under the umbrella; equals `n_all` without `prior_col`). Domain d is the position of
    the feature column in `feat_cols`. The umbrella structures and column names ride ONE
    broadcast, destroyed before returning (ADR 0047: nothing array-shaped in a task
    closure). Returns int32 key arrays and int64 count arrays, sorted by key.
    """
    from spark_vi.core.broadcast import destroy_broadcast
    feat_cols = [str(c) for c in feat_cols]
    cols = [label_col, *feat_cols] + ([prior_col] if prior_col else [])
    sc = df.sparkSession.sparkContext
    bc = sc.broadcast({"index": umb_index(umbrellas), "feat_cols": feat_cols,
                       "label_col": label_col, "prior_col": prior_col})

    def _local(rows, _bc=bc):
        cfg = _bc.value
        idx, fcs, lc, pc = (cfg["index"], cfg["feat_cols"], cfg["label_col"],
                            cfg["prior_col"])
        for row in rows:
            label = row[lc]
            if label is None:
                continue
            feats = {d: _present(row[c]) for d, c in enumerate(fcs)}
            prior = None if pc is None else {int(x) for x in (row[pc] or ())}
            for u, pos, d, v, inc in row_keys(label, feats, idx, prior):
                yield (u, pos, d, v), (1, inc)

    try:
        got = (df.select(*cols).rdd.mapPartitions(_local)
               .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])).collect())
    finally:
        destroy_broadcast(bc)
    got.sort()
    n = len(got)
    out = {"umbrella": np.empty(n, np.int32), "member_pos": np.empty(n, np.int32),
           "domain": np.empty(n, np.int32), "vocab": np.empty(n, np.int32),
           "n_all": np.empty(n, np.int64), "n_incident": np.empty(n, np.int64)}
    for i, ((u, p, d, v), (a, inc)) in enumerate(got):
        out["umbrella"][i], out["member_pos"][i] = u, p
        out["domain"][i], out["vocab"][i] = d, v
        out["n_all"][i], out["n_incident"][i] = a, inc
    return out


def _feature_cols(df):
    import re
    fc = sorted((c for c in df.columns if re.fullmatch(r"features_\d+", c)),
                key=lambda c: int(c.split("_", 1)[1]))
    return fc or ["features"]


def _kept_int2cid(node_set):
    """{engine id: Mondo cid} for the kept nodes (engine id = 1 + index in `nodes`)."""
    from charmpheno.mondo.native_dag import mondo_cid
    out = {}
    for i, c in enumerate(node_set["nodes"]):
        try:
            out[i + 1] = int(mondo_cid(c))
        except ValueError:
            continue
    return out


def _with_test_prior(test_df, run_dir, node_set, sidecar_uri, col="_voi_prior"):
    """`test_df` + `col`: per person, the kept engine ids whose Mondo term (or a term
    under it) was first attested BEFORE the person's index (the conversion sidecar).

    The `framings._whole_history_prior` pattern: a join and a collect_set, so nothing
    per person reaches the driver; null where the person has none."""
    import prevalence_check as pv
    from pyspark.sql import functions as F
    from framings import _test_prior_pairs
    from readout_dag import load_mondo_parent_adj
    run_dir = Path(run_dir)
    cm = (json.loads((run_dir / "manifest.json").read_text())
          .get("corpus_manifest") or {})
    parent_adj, _ = load_mondo_parent_adj(cm.get("mondo_version"),
                                          cm.get("mondo_cache_dir") or "data/mondo")
    pairs = _test_prior_pairs(test_df, run_dir, sidecar_uri).cache()
    nodes = [int(r[0]) for r in pairs.select("node_cid").distinct().collect()]
    n2r = pv.sidecar_nodes_to_readout(nodes, _kept_int2cid(node_set), parent_adj)
    spark = test_df.sparkSession
    mdf = spark.createDataFrame([(int(n), int(r)) for n, rs in n2r.items() for r in rs],
                                "node_cid long, rnode int")
    hist = (pairs.join(F.broadcast(mdf), "node_cid").groupBy("person_id")
            .agg(F.collect_set("rnode").alias(col)))
    print(f"[voi-eval]   test prior: {len(nodes):,} sidecar Mondo nodes attested before "
          f"the index, {len(n2r):,} of them at or under a kept node", flush=True)
    return test_df.join(hist, "person_id", "left"), pairs


def run_counts(train_df, test_df, run_dir, *, sidecar_uri=None):
    """Counting pass of the readout's `--voi-eval` mode: `count_presence` over the
    training sample (prior None: every row incident) and the test split (prior from the
    conversion sidecar), each written to the run dir (`COUNT_FILES`). Both frames carry
    the fit-width `label` (`attach_heads_targets`). Logs pooled counts only."""
    run_dir = Path(run_dir)
    node_set = json.loads((run_dir / "label_dag.json").read_text())["node_set"]
    umbs = umbrella_members(node_set)
    print(f"[voi-eval]   {len(umbs):,} umbrellas (kept nodes with >= 2 kept children)",
          flush=True)
    test_p, pairs = _with_test_prior(test_df, run_dir, node_set, sidecar_uri)
    try:
        for split, df, pc in (("train", train_df, None), ("test", test_p, "_voi_prior")):
            arr = count_presence(df, umbs, _feature_cols(df), prior_col=pc)
            path = run_dir / COUNT_FILES[split]
            np.savez_compressed(path, **arr)
            tot = arr["domain"] == -1
            print(f"[voi-eval]   {split}: {len(arr['umbrella']):,} count rows over "
                  f"{len(np.unique(arr['umbrella'][tot])):,} umbrellas touched -> "
                  f"{path.name}", flush=True)
    finally:
        pairs.unpersist()
