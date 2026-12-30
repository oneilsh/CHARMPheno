"""Held-out validation of the code-level VOI ranking across umbrellas (spec
docs/superpowers/specs/2026-12-29-voi-ranking-validation-design.md).

This module holds the model side (which nodes are umbrellas, which topics describe a
member, the model's expected-information-gain (EIG) table), the held-out scoring, the
Spark counting pass (the readout's `--voi-eval` mode) and the workspace-VM CLI
(`tables`, then `score`; see the block above `main`). The profile/presence/EIG arithmetic is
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
           "umb_index", "row_keys", "count_presence", "check_node_set", "run_counts",
           "main"]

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


def lineage(node_set):
    """{umbrella engine id: sorted engine ids whose attestation codes are excluded}: the
    umbrella's subtree plus every kept ancestor of every member.

    Why the ancestors: a code that attests a Mondo ancestor of a member names the member's
    own disease at a coarser grain ("multiple congenital cysts of kidney" attests
    polycystic kidney disease, the parent of autosomal dominant polycystic kidney disease;
    the hemoglobin SS codes attest inherited hemoglobinopathy, the parent of sickle cell
    disease). Codes of unrelated diseases (a comorbidity such as aortic dissection) stay
    candidates. Kept ancestors stand in for Mondo's: the fitted DAG keeps Mondo's
    ancestry among kept nodes. Exp 0200 pre-score amendment."""
    kids = _children(node_set)
    pars = {e: set() for e in kids}
    for p, ks in kids.items():
        for k in ks:
            pars[k].add(p)

    def anc(e):
        seen, stack = set(), list(pars.get(e, ()))
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(pars.get(n, ()))
        return seen
    sub = subtree(node_set)
    return {u: sorted(set(sub[u]).union(*(anc(m) for m in ms)))
            for u, ms in umbrella_members(node_set).items()}


def exclusions(own_idx, sub):
    """Vocab indices (domain 0) that attest any node in `sub` (the umbrella's subtree)."""
    out = set()
    for e in sub:
        out |= {int(v) for v in (own_idx.get(e) or ())}
    return out


WIDEN_FILE = "code_map_descendants.tsv"   # the exp 0200 pre-score amendment


def widen_code_map(own_by_node, pairs, maps_to=()):
    """{node_cid: {std_cid}}: the condition codes the OMOP concept hierarchy places below
    a node's attestation codes, that do not already attest that node.

    Why: `code_map.tsv` lists only the standard codes that Mondo's cross-references
    reach. A more specific code below one of them (SNOMED "hypertrophic obstructive
    cardiomyopathy" under "hypertrophic cardiomyopathy", "hemoglobin SS disease without
    crisis" under sickle cell disease) names the same diagnosis; left in, it ranks as an
    informative fact only because it IS the diagnosis. `pairs` are (ancestor, descendant)
    rows of `concept_ancestor` (a transitive closure, so one hop suffices); a descendant
    of an attesting code joins every node that code attests. `maps_to` are (code,
    standard code) "Maps to" rows: a code whose standard equivalent is now a node's
    (non-standard concepts have no hierarchy rows; exp 0200 found a second "hypertrophic
    cardiomyopathy" concept with none) joins that node too. Exp 0200, decided before
    `score` read any test fact."""
    by_anc = {}
    for node, stds in own_by_node.items():
        for c in stds:
            by_anc.setdefault(int(c), set()).add(int(node))
    out = {}
    for a, d in pairs:
        for node in by_anc.get(int(a), ()):
            if int(d) not in own_by_node[node]:
                out.setdefault(node, set()).add(int(d))
    holders = {}
    for node in own_by_node:
        for c in set(own_by_node[node]) | out.get(node, set()):
            holders.setdefault(c, set()).add(node)
    for c, t in maps_to:
        for node in holders.get(int(t), ()):
            if int(c) not in own_by_node[node]:
                out.setdefault(node, set()).add(int(c))
    return out


def widened_idx(own_idx, extra_by_node, int2cid, vm0):
    """Per engine node: its attestation vocab indices plus the widened codes' (codes
    outside the condition vocabulary are dropped; root 0 has none)."""
    out = {int(e): {int(v) for v in vs} for e, vs in own_idx.items()}
    for e, cid in int2cid.items():
        if int(e) == 0:
            continue
        add = {int(vm0[c]) for c in extra_by_node.get(int(cid), ()) if c in vm0}
        if add:
            out.setdefault(int(e), set()).update(add)
    return out


def bq_descendant_pairs(vocab_cids, cdr, billing, *, bq_bin="bq", batch=1000):
    """(ancestor, descendant) rows of `<cdr>.concept_ancestor` whose descendant is one of
    `vocab_cids` (the condition vocabulary), strict descendants only. A targeted
    client-side `bq query` per batch (no Spark); a seam the tests replace."""
    import csv
    import subprocess
    ids = sorted({int(c) for c in vocab_cids})
    out = []
    for i in range(0, len(ids), batch):
        in_list = ",".join(str(c) for c in ids[i:i + batch])
        sql = (f"SELECT ancestor_concept_id, descendant_concept_id "
               f"FROM `{cdr}.concept_ancestor` WHERE descendant_concept_id IN ({in_list}) "
               f"AND min_levels_of_separation > 0")
        cmd = [bq_bin, "--project_id", billing, "--format", "csv", "query",
               "--use_legacy_sql=false", "--max_rows", "100000000", "--quiet", sql]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"[voi-eval] bq query failed (batch {i // batch}): "
                             f"{res.stderr.strip()}")
        rdr = csv.reader(res.stdout.splitlines())
        next(rdr, None)
        out += [(int(r[0]), int(r[1])) for r in rdr if len(r) >= 2 and r[0].strip()]
    return out


def bq_maps_to(vocab_cids, cdr, billing, *, bq_bin="bq", batch=1000):
    """(code, standard code) valid "Maps to" rows of `<cdr>.concept_relationship` for
    `vocab_cids` (self-maps dropped). Targeted client-side `bq query`; a test seam."""
    import csv
    import subprocess
    ids = sorted({int(c) for c in vocab_cids})
    out = []
    for i in range(0, len(ids), batch):
        in_list = ",".join(str(c) for c in ids[i:i + batch])
        sql = (f"SELECT concept_id_1, concept_id_2 FROM `{cdr}.concept_relationship` "
               f"WHERE concept_id_1 IN ({in_list}) AND relationship_id = 'Maps to' "
               f"AND concept_id_1 != concept_id_2 AND invalid_reason IS NULL")
        cmd = [bq_bin, "--project_id", billing, "--format", "csv", "query",
               "--use_legacy_sql=false", "--max_rows", "100000000", "--quiet", sql]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"[voi-eval] bq query failed (maps-to batch {i // batch}): "
                             f"{res.stderr.strip()}")
        rdr = csv.reader(res.stdout.splitlines())
        next(rdr, None)
        out += [(int(r[0]), int(r[1])) for r in rdr if len(r) >= 2 and r[0].strip()]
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

# Set-aside rows: `(umbrella, SET_ASIDE_*, -1, -1)` keys count the patients of an umbrella
# that do NOT qualify, so the run can report how many were set aside. Every consumer of
# the member rows reads `member_pos >= 0` only (`_totals`, `_FactIndex`).
SET_ASIDE_MULTI = -2           # positive on two or more members
SET_ASIDE_UMBRELLA_ONLY = -3   # positive at the umbrella, on none of its members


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
    subtree on that member, so this is "in exactly one member's subtree"). A qualifying
    row emits one key per fact present and one member total `(u, pos, -1, -1, incident)`.
    Rows that do not qualify are set aside, as the test population is defined, and
    counted once per umbrella with no fact keys: `(u, SET_ASIDE_MULTI, -1, -1, incident)`
    when positive on two or more members, `(u, SET_ASIDE_UMBRELLA_ONLY, -1, -1,
    incident)` when positive at the umbrella itself but on none of its members.
    `incident` is 1 when `prior` is None (train) or the umbrella is not in `prior` (the
    engine ids with a pre-index attestation at or under them).
    """
    by_member, members = umb_index["by_member"], umb_index["members"]
    hits, positive_umbs = {}, []
    for e, v in enumerate(label):
        if v is not None and v > 0:
            for u, pos in by_member.get(e, ()):
                hits.setdefault(u, []).append(pos)
            if e in members:
                positive_umbs.append(e)
    out = []
    for u in positive_umbs:
        if u not in hits:
            inc = 1 if prior is None or u not in prior else 0
            out.append((u, SET_ASIDE_UMBRELLA_ONLY, -1, -1, inc))
    for u, ps in hits.items():
        inc = 1 if prior is None or u not in prior else 0
        if len(ps) != 1:
            out.append((u, SET_ASIDE_MULTI, -1, -1, inc))
            continue
        pos = ps[0]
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


def count_presence(df, umbrellas, feat_cols, *, prior_col=None, label_col="label",
                   min_fact_total=None):
    """Member x fact patient counts per umbrella over `df` (one row per patient).

    `mapPartitions` over `row_keys` then `reduceByKey`: each key `(umbrella, member_pos,
    domain, vocab)` gets `n_all` (qualifying patients with the fact; for domain -1 the
    member's qualifying patients, or the set-aside patients when `member_pos < 0`) and
    `n_incident` (those with no pre-index attestation under the umbrella; equals `n_all`
    without `prior_col`). Domain d is the position of the feature column in `feat_cols`.
    The umbrella structures and column names ride ONE broadcast, destroyed before
    returning (ADR 0047: nothing array-shaped in a task closure).

    `min_fact_total` (the test split passes `FACT_FLOOR`) drops, before anything reaches
    the driver, every fact key (domain >= 0) of an (umbrella, domain, vocab) whose n_all
    summed over the umbrella's members is below it: fewer patients have that fact than
    the candidate floor asks for in any population or member subset, so it can never be
    a candidate. Rows with domain < 0 always stay. The training split is NOT filtered:
    the frequency baseline ranks by training prevalence and must see every fact.

    The result streams to the driver partition by partition (`toLocalIterator`) into
    typed arrays (32 bytes per key, not a list of Python tuples), then is sorted by key.
    Returns int32 key arrays and int64 count arrays.
    """
    from array import array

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

    key_cols = ("umbrella", "member_pos", "domain", "vocab")
    buf = {c: array("i") for c in key_cols}
    buf.update(n_all=array("q"), n_incident=array("q"))
    counts = None
    try:
        counts = (df.select(*cols).rdd.mapPartitions(_local)
                  .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1])))
        kept = counts
        if min_fact_total is not None:
            floor = int(min_fact_total)       # a scalar in the closure, nothing more
            counts = counts.cache()
            facts = counts.filter(lambda kv: kv[0][2] >= 0)
            ok = (facts.map(lambda kv: ((kv[0][0], kv[0][2], kv[0][3]), kv[1][0]))
                  .reduceByKey(lambda a, b: a + b)
                  .filter(lambda kv: kv[1] >= floor)
                  .mapValues(lambda _: None))
            kept = (counts.filter(lambda kv: kv[0][2] < 0)
                    .union(facts.map(lambda kv: ((kv[0][0], kv[0][2], kv[0][3]), kv))
                           .join(ok).map(lambda kv: kv[1][0])))
        for (u, p, d, v), (a, inc) in kept.toLocalIterator():
            buf["umbrella"].append(u)
            buf["member_pos"].append(p)
            buf["domain"].append(d)
            buf["vocab"].append(v)
            buf["n_all"].append(a)
            buf["n_incident"].append(inc)
    finally:
        if counts is not None and counts.is_cached:
            counts.unpersist()
        destroy_broadcast(bc)
    out = {c: np.frombuffer(buf[c], dtype=np.int32).copy() for c in key_cols}
    out.update({c: np.frombuffer(buf[c], dtype=np.int64).copy()
                for c in ("n_all", "n_incident")})
    order = np.lexsort((out["vocab"], out["domain"], out["member_pos"], out["umbrella"]))
    return {k: v[order] for k, v in out.items()}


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


def check_node_set(file_ns, model_ns):
    """Refuse (SystemExit) when `label_dag.json`'s node set is not the fitted model's.

    The counting pass indexes the label vector (built on the MODEL's node set by
    `attach_heads_targets`) by engine ids taken from `label_dag.json`, and the VM
    subcommands read the same file; if the two disagree in node order or parents, every
    count lands on the wrong member. `model_ns` is `model._ns().to_dict()`; ids are
    compared as strings, as JSON writes them."""
    def norm(ns):
        nodes = [str(n) for n in ns["nodes"]]
        parents = {str(n): sorted(str(p) for p in ps) for n, ps in ns["parents"]}
        return nodes, parents
    f_nodes, f_par = norm(file_ns)
    m_nodes, m_par = norm(model_ns)
    if f_nodes != m_nodes:
        raise SystemExit(f"[voi-eval] label_dag.json's node set is not the fitted model's: "
                         f"{len(f_nodes)} vs {len(m_nodes)} kept nodes, "
                         f"{len(set(f_nodes) ^ set(m_nodes))} in one only (or the engine "
                         "order differs)")
    moved = sum(f_par.get(n) != m_par.get(n) for n in m_nodes)
    if moved or set(f_par) != set(m_par):
        raise SystemExit(f"[voi-eval] label_dag.json's node set is not the fitted model's: "
                         f"{moved} node(s) with other parents")


def run_counts(train_df, test_df, run_dir, *, model_node_set, sidecar_uri=None):
    """Counting pass of the readout's `--voi-eval` mode: `count_presence` over the
    training sample (prior None: every row incident) and the test split (prior from the
    conversion sidecar; fact keys below `FACT_FLOOR` patients dropped before the driver
    collect), each written to the run dir (`COUNT_FILES`). Both frames carry the
    fit-width `label` (`attach_heads_targets`, on the model's node set
    `model_node_set` = `model._ns().to_dict()`, which must equal `label_dag.json`'s,
    `check_node_set`). Logs pooled counts only."""
    run_dir = Path(run_dir)
    node_set = json.loads((run_dir / "label_dag.json").read_text())["node_set"]
    check_node_set(node_set, model_node_set)
    umbs = umbrella_members(node_set)
    print(f"[voi-eval]   {len(umbs):,} umbrellas (kept nodes with >= 2 kept children)",
          flush=True)
    test_p, pairs = _with_test_prior(test_df, run_dir, node_set, sidecar_uri)
    try:
        # Train unfiltered (the frequency baseline reads every fact); test facts below
        # the candidate floor never reach the driver.
        for split, df, pc, floor in (("train", train_df, None, None),
                                     ("test", test_p, "_voi_prior", FACT_FLOOR)):
            arr = count_presence(df, umbs, _feature_cols(df), prior_col=pc,
                                 min_fact_total=floor)
            path = run_dir / COUNT_FILES[split]
            np.savez_compressed(path, **arr)
            tot = (arr["domain"] == -1) & (arr["member_pos"] >= 0)
            print(f"[voi-eval]   {split}: {len(arr['umbrella']):,} count rows over "
                  f"{len(np.unique(arr['umbrella'][tot])):,} umbrellas touched -> "
                  f"{path.name}", flush=True)
    finally:
        pairs.unpersist()


# --------------------------------------------------------------------------------------
# VM subcommands: `tables` (model only) and `score` (held-out), on the workspace VM
# --------------------------------------------------------------------------------------
#
#   PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud python3 analysis/cloud/voi_eval.py tables <run>
#   PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud python3 analysis/cloud/voi_eval.py score <run> \
#       (--examples picked.tsv | --no-examples)
#
# Build order (spec, "Build order and worked examples"): `tables` reads model parameters,
# the label DAG, the TRAINING counts and the test member totals (patient counts per
# member, needed to drop members under the floor); never a test fact row. The maintainer
# picks the worked examples from its output; only then does `score` read the test facts.

TOP_TABLE = 15      # rows per (umbrella, domain) in voi_model_tables.tsv
TOP_EXAMPLE = 10    # rows per domain in a worked example
POPULATIONS = ("all", "incident")


def _load_counts(path, totals_only=False):
    """One count file (`count_presence` arrays) as a dict of numpy arrays.

    `totals_only` keeps the member-total rows (`domain == -1`) and drops every fact row
    before anything else sees them: `tables` reads the test file this way, so the model
    tables cannot depend on held-out facts. The only `np.load` of a count file.
    """
    with np.load(path) as z:
        arr = {k: np.asarray(z[k]) for k in z.files}
    if totals_only:
        keep = arr["domain"] == -1
        arr = {k: v[keep] for k, v in arr.items()}
    return arr


def _context(run):
    """The `voi_tables` context of a finished run (lambda per domain, evidence, blocks,
    attestation-code vocab indices, fact names). A seam the tests replace."""
    import voi_tables as vt
    run = Path(run)
    bm, cm, nm = run / "bundle_meta.json", run / "code_map.tsv", run / "concept_names.csv"
    if not cm.exists():
        raise SystemExit("[voi-eval] needs <run>/code_map.tsv (the attestation codes "
                         "excluded from the candidate facts)")
    ctx = vt.load_voi_context(run, bundle_meta_path=str(bm) if bm.exists() else None,
                              own_codes_path=str(cm),
                              names_path=str(nm) if nm.exists() else None)
    wf = run / WIDEN_FILE
    if wf.exists():
        import inspect_topics as it
        _, int2cid = it.node_order(json.loads((run / "manifest.json").read_text()))
        vm0 = {c: i for i, c in ctx.inv_maps[0].items()}
        ctx.excl_idx = widened_idx(ctx.own_idx, it.load_code_map(str(wf)), int2cid, vm0)
    return ctx


def _excl_idx(ctx):
    """The exclusion index: widened (`WIDEN_FILE` loaded) or the code map's own."""
    return getattr(ctx, "excl_idx", None) or ctx.own_idx


def _mondo_info(version, cache):
    """(rare-tagged Mondo curies, {curie: name}) of a release. A seam the tests replace."""
    from aou_mondo.ontology import load_mondo
    from eval_sets import mondo_tags
    m = load_mondo(version, cache)
    return mondo_tags(m.nodes_df, m.edges_df)[0], m.label_of


def _totals(arr, col):
    """{(umbrella, member_pos): count} from the member-total rows (set-aside rows,
    `member_pos < 0`, excluded)."""
    t = (arr["domain"] == -1) & (arr["member_pos"] >= 0)
    return {(int(u), int(p)): int(n) for u, p, n in
            zip(arr["umbrella"][t], arr["member_pos"][t], arr[col][t])}


SET_ASIDE_NAMES = {SET_ASIDE_MULTI: "two or more members",
                   SET_ASIDE_UMBRELLA_ONLY: "umbrella only"}


def _set_aside(arr, col):
    """{set-aside kind: patients summed over umbrellas} from the set-aside rows."""
    t = arr["domain"] == -1
    mp, n = arr["member_pos"][t], arr[col][t]
    return {name: int(n[mp == code].sum()) for code, name in SET_ASIDE_NAMES.items()}


def _floored(n):
    """A pooled patient count for the log: below the egress floor (1..19) -> '<20'."""
    return f"<{FACT_FLOOR}" if 0 < n < FACT_FLOOR else str(n)


def _set_aside_lines(train, test):
    """Pooled set-aside counts per split (summed over umbrellas: a patient set aside
    under two umbrellas counts twice). Counts only, floored."""
    tr, te, ti = _set_aside(train, "n_all"), _set_aside(test, "n_all"), \
        _set_aside(test, "n_incident")
    what = {"two or more members": "two or more members positive",
            "umbrella only": "positive only at the umbrella"}
    return [f"set aside, {what[k]}: train {_floored(tr[k])}; test {_floored(te[k])} "
            f"(incident {_floored(ti[k])}) [patients summed over umbrellas]" for k in what]


class _FactIndex:
    """Row lookup by (umbrella, domain) into a count file's fact rows, built once."""

    def __init__(self, arr):
        self.arr = arr
        key = arr["umbrella"].astype(np.int64) * 64 + (arr["domain"].astype(np.int64) + 1)
        self.order = np.argsort(key, kind="stable")
        ks = key[self.order]
        self.keys, self.starts = np.unique(ks, return_index=True)
        self.ends = np.append(self.starts[1:], len(ks))

    def matrix(self, u, d, positions, V, col):
        """(len(positions), V) patient counts; row i = member at `positions[i]`."""
        out = np.zeros((len(positions), V), dtype=np.float64)
        i = np.searchsorted(self.keys, int(u) * 64 + int(d) + 1)
        if i >= len(self.keys) or self.keys[i] != int(u) * 64 + int(d) + 1:
            return out
        rows = self.order[self.starts[i]:self.ends[i]]
        mp = self.arr["member_pos"][rows].astype(np.int64)
        vv = self.arr["vocab"][rows].astype(np.int64)
        nn = self.arr[col][rows]
        # Vectorised (the files hold millions of rows): member position -> output row
        # through a lookup table; keys are unique, so plain assignment is exact.
        # A vocab index outside the model's table means the counts come from another
        # corpus than the fit's lambda: refuse rather than drop facts silently.
        if len(vv) and (int(vv.min()) < 0 or int(vv.max()) >= V):
            raise ValueError(f"[voi-eval] count rows hold vocab indices outside 0..{V - 1} "
                             f"(min {int(vv.min())}, max {int(vv.max())}): the count files "
                             "do not match the fitted model's vocabulary")
        member = mp >= 0
        mp, vv, nn = mp[member], vv[member], nn[member]
        if not len(mp):
            return out
        lut = np.full(max(int(mp.max()), max(positions)) + 1, -1, dtype=np.int64)
        lut[np.asarray(positions, dtype=np.int64)] = np.arange(len(positions))
        r = lut[mp]
        ok = r >= 0
        out[r[ok], vv[ok]] = nn[ok]
        return out


def _model_tables(ctx, node_set, train_tot, test_tot):
    """{(umbrella, domain): model_table output} for every umbrella with >= 2 kept members
    (>= 20 test patients, `kept_members`) that have a profile. The prior is the kept
    members' qualifying TRAINING patients; excluded facts are the domain-0 attestation
    codes of every node in the umbrella's `lineage` (its subtree and every member's kept
    ancestors), widened by the concept hierarchy when `WIDEN_FILE` is present. `test_tot` is the population's member
    totals: n_all for the all-patients population, n_incident for the incident one."""
    umbs, sub, lin = umbrella_members(node_set), subtree(node_set), lineage(node_set)
    out = {}
    for u, members in sorted(umbs.items()):
        tt = {m: test_tot.get((u, pos), 0) for pos, m in enumerate(members)}
        kept = kept_members(tt)
        if len(kept) < 2:
            continue
        pos_of = {m: pos for pos, m in enumerate(members)}
        prior = {m: train_tot.get((u, pos_of[m]), 0) for m in kept}
        excl0 = exclusions(_excl_idx(ctx), lin[u])
        for d, lam in enumerate(ctx.lams):
            try:
                tab = model_table(lam, ctx.sh["evidence"], ctx.n_bg, ctx.block, kept,
                                  prior, excl0 if d == 0 else set(), subtrees=sub)
            except ValueError:
                continue
            tab["positions"] = [pos_of[m] for m in tab["members"]]
            out[(u, d)] = tab
    return out


def _topic_behind(ctx, sub, d, member, v):
    """The topic of `member`'s subtree that puts the most of its domain-d mass on fact v."""
    topics = sorted({int(t) for n in sub[member] for t in ctx.block.get(n, ())})
    if not topics:
        return None
    lam = np.asarray(ctx.lams[d])[topics]
    beta = lam[:, v] / lam.sum(axis=1)
    return topics[int(np.argmax(beta))]


def _ranked(eig, k):
    """Top-k fact indices by EIG, excluded (-inf) facts skipped."""
    order = np.argsort(-eig, kind="mergesort")
    return [int(v) for v in order[:k] if np.isfinite(eig[v])]


def _check_engine_ids(run, node_set):
    """Engine id = 1 + index in `label_dag.json`'s node list here; the topic blocks of
    `voi_tables` come from the manifest's `int2cid`. Refuse a run where they disagree
    (a mismatch would silently attach every member to another node's topics)."""
    mp = Path(run) / "manifest.json"
    if not mp.exists():
        return
    i2c = (json.loads(mp.read_text()).get("corpus_manifest") or {}).get("int2cid") or {}
    i2c = {int(k): int(v) for k, v in i2c.items()}
    bad = 0
    for i, c in enumerate(node_set["nodes"]):
        c = str(c)
        if c.startswith("MONDO:") and (i + 1) in i2c and i2c[i + 1] != int(c[6:]):
            bad += 1
    if bad:
        raise SystemExit(f"[voi-eval] {bad} kept nodes have a different engine id in "
                         "label_dag.json and manifest.json")


def _clean(x):
    """A name safe in a TSV cell and a markdown table cell."""
    return str(x).replace("\t", " ").replace("|", "/")


def _check_exclusions(ctx, node_set):
    """Refuse a context with no attestation codes at all (a code map that matched
    nothing would leave every diagnosis code a candidate and inflate the model's
    ranking); return the pooled count line of umbrellas with at least one excluded code."""
    if not any(ctx.own_idx.values() if ctx.own_idx else ()):
        raise SystemExit("[voi-eval] no attestation codes found in the code map "
                         "(code_map.tsv matched no condition vocabulary index): the "
                         "exclusions would be empty, refusing")
    umbs, lin = umbrella_members(node_set), lineage(node_set)
    n = sum(bool(exclusions(_excl_idx(ctx), lin[u])) for u in umbs)
    line = f"umbrellas with at least one excluded code: {n} of {len(umbs)}"
    ex = getattr(ctx, "excl_idx", None)
    if ex is None:
        return line + "\nexclusions not widened (no " + WIDEN_FILE + ")"
    own = {v for vs in ctx.own_idx.values() for v in vs}
    added = {v for vs in ex.values() for v in vs} - own
    return (line + f"\nexclusions widened by the OMOP concept hierarchy: +{len(added)} "
            f"condition vocabulary codes ({WIDEN_FILE})")


def _setup(run, mondo_version, mondo_cache):
    """Shared start of `tables` and `score`: the node set, the context, the Mondo names,
    the training counts, the test member TOTALS only (`totals_only`), and the model
    tables. Refuses a context with no exclusion codes before any count file is read."""
    run = Path(run)
    node_set = json.loads((run / "label_dag.json").read_text())["node_set"]
    _check_engine_ids(run, node_set)
    ctx = _context(run)
    _check_exclusions(ctx, node_set)
    rare, label_of = _mondo_info(mondo_version, mondo_cache)
    label_of = {k: _clean(v) for k, v in label_of.items()}
    curie = {i + 1: str(c) for i, c in enumerate(node_set["nodes"])}
    train = _load_counts(run / COUNT_FILES["train"])
    test_totals = _load_counts(run / COUNT_FILES["test"], totals_only=True)
    tables = _model_tables(ctx, node_set, _totals(train, "n_all"),
                           _totals(test_totals, "n_all"))
    return run, node_set, ctx, rare, label_of, curie, train, test_totals, tables


def _dom_name(ctx, d):
    return str(ctx.dom_names[d]) if d < len(ctx.dom_names) else f"dom{d}"


def cmd_tables(run, mondo_version, mondo_cache):
    """Write voi_model_tables.tsv (top 15 per (umbrella, domain)); print pooled counts."""
    run, node_set, ctx, rare, label_of, curie, train, test_totals, tables = _setup(
        run, mondo_version, mondo_cache)
    sub = subtree(node_set)
    umbs = umbrella_members(node_set)
    path = run / "voi_model_tables.tsv"
    with open(path, "w") as fh:
        fh.write("umbrella\tname\trare\tn_members\tdomain\trank\tvocab\tfact\teig\t"
                 "favoured\tfavoured_name\tprior_favoured\ttopic\n")
        for (u, d), tab in sorted(tables.items()):
            for r, v in enumerate(_ranked(tab["eig"], TOP_TABLE), 1):
                f = int(tab["favoured"][v])
                m = tab["members"][f]
                fh.write(f"{curie[u]}\t{label_of.get(curie[u], '')}\t"
                         f"{int(curie[u] in rare)}\t{len(tab['members'])}\t"
                         f"{_dom_name(ctx, d)}\t{r}\t{v}\t{_clean(ctx.code_name(d, v))}\t"
                         f"{tab['eig'][v]:.5f}\t{curie[m]}\t{label_of.get(curie[m], '')}\t"
                         f"{tab['prior'][f]:.3f}\t{_topic_behind(ctx, sub, d, m, v)}\n")
    us = {u for u, _ in tables}
    print(f"# VOI model tables: {run.name}. Counts only.")
    print(f"umbrellas (kept nodes with >= 2 kept children): {len(umbs)}")
    print(_check_exclusions(ctx, node_set))
    print(f"  with >= 2 kept members (>= {MEMBER_FLOOR} test patients each) and a "
          f"profile: {len(us)} (rare-tagged {sum(curie[u] in rare for u in us)})")
    for d in range(len(ctx.lams)):
        print(f"  (umbrella, {_dom_name(ctx, d)}) pairs with a table: "
              f"{sum(1 for _, dd in tables if dd == d)}")
    print("\n".join(_set_aside_lines(train, test_totals)))
    print(f"per-pair top {TOP_TABLE} -> {path} (workspace-internal)")
    return 0


def _score_all(ctx, node_set, rare, curie, train, test, tables):
    """Per (umbrella, domain, population): the record `summary_lines` reads.

    `tables` are the model tables on the members kept in the all-patients population.
    For the incident population the model table is REBUILT on that population's kept
    members (>= 20 incident test patients; prior from the training totals of those
    members): the spec drops a member below the floor from both the model's member set
    and the held-out measure, so both answer the same question. `majority` is the
    largest scored member's share of the scored members' patients in that population.
    """
    tr_idx, te_idx = _FactIndex(train), _FactIndex(test)
    train_tot = _totals(train, "n_all")
    recs = []
    for pop in POPULATIONS:
        col = "n_all" if pop == "all" else "n_incident"
        te_tot = _totals(test, col)
        pop_tables = (tables if pop == "all"
                      else _model_tables(ctx, node_set, train_tot, te_tot))
        for (u, d), tab in sorted(pop_tables.items()):
            V = len(tab["eig"])
            pos = tab["positions"]
            totals = np.array([te_tot.get((u, p), 0) for p in pos], dtype=np.float64)
            s = score_pair(tab["eig"], te_idx.matrix(u, d, pos, V, col), totals,
                           tr_idx.matrix(u, d, pos, V, "n_all"))
            s.update(umbrella=u, d=d, domain=_dom_name(ctx, d), population=pop,
                     n_members=len(pos), members=list(tab["members"]),
                     majority=float(totals.max() / totals.sum()),
                     rare=curie[u] in rare, nested_free=False)
            recs.append(s)
    sub = subtree(node_set)
    for pop in POPULATIONS:
        for d in range(len(ctx.lams)):
            el = {r["umbrella"] for r in recs
                  if r["population"] == pop and r["d"] == d and r["eligible"]}
            free = nested_free(el, sub)
            for r in recs:
                if r["population"] == pop and r["d"] == d and r["umbrella"] in free:
                    r["nested_free"] = True
    return recs


SCORE_COLS = ("n_cand", "spearman", "model_5", "random_5", "freq_5", "oracle_5",
              "model_10", "random_10", "freq_10", "oracle_10")


PICKS_PREFIX = "# picks_sha256="


def _picks_hash(examples):
    """sha256 of the examples file's bytes, or "none" for --no-examples."""
    import hashlib
    if examples is None:
        return "none"
    return hashlib.sha256(Path(examples).read_bytes()).hexdigest()


def _check_rescore(path, picks_hash, rescore_same_picks):
    """Pick blindness, enforced: `score` runs once per run dir. With voi_scores.tsv
    already there, refuse unless `--rescore-same-picks` is given AND the file was scored
    with the same picks (same examples-file hash; a file without the header line counts
    as different). Seeing the held-out results and then changing the picks is exactly
    what the build order forbids. Checked before any test fact is read."""
    path = Path(path)
    if not path.exists():
        return
    with open(path) as fh:
        first = fh.readline().rstrip("\n")
    old = first[len(PICKS_PREFIX):] if first.startswith(PICKS_PREFIX) else None
    if not rescore_same_picks:
        raise SystemExit(f"[voi-eval] {path} exists: the run was already scored. Pass "
                         "--rescore-same-picks (with the same examples file) to re-score; "
                         "the picks cannot change once the held-out results are seen")
    if old != picks_hash:
        raise SystemExit(f"[voi-eval] {path} was scored with other picks (sha256 "
                         f"{old or 'unrecorded'}, now {picks_hash}): the picks cannot "
                         "change once the held-out results are seen")


def _write_scores(path, recs, curie, label_of, picks_hash):
    with open(path, "w") as fh:
        fh.write(f"{PICKS_PREFIX}{picks_hash}\n")
        fh.write("umbrella\tname\tpopulation\tdomain\tn_members\tmajority\trare\t"
                 "eligible\tnested_free\t" + "\t".join(SCORE_COLS) + "\n")
        for r in recs:
            c = curie[r["umbrella"]]
            vals = [str(r["n_cand"])] + [f"{r[k]:.5f}" for k in SCORE_COLS[1:]]
            fh.write(f"{c}\t{label_of.get(c, '')}\t{r['population']}\t{r['domain']}\t"
                     f"{r['n_members']}\t{r['majority']:.3f}\t{int(r['rare'])}\t"
                     f"{int(r['eligible'])}\t{int(r['nested_free'])}\t"
                     + "\t".join(vals) + "\n")


def _read_examples(path):
    """Umbrella curies from a TSV with an `umbrella` column (header line; '#' comments).

    Refuses (SystemExit) a missing file, a missing `umbrella` column or no picks: `score`
    reads this BEFORE any test fact, so a bad file cannot surface only after the held-out
    results are on screen (the pick must stay blind)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"[voi-eval] examples file not found: {path}")
    lines = [l.rstrip("\n") for l in path.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if not lines or "umbrella" not in lines[0].split("\t"):
        raise SystemExit(f"[voi-eval] {path}: no 'umbrella' column in the header")
    i = lines[0].split("\t").index("umbrella")
    picks = [l.split("\t")[i].strip() for l in lines[1:] if len(l.split("\t")) > i]
    picks = [c for c in picks if c]
    if not picks:
        raise SystemExit(f"[voi-eval] {path}: no umbrellas listed")
    return picks


def _check_picks(picks, curie, tables):
    """Blind check of the picks against the node set and the model tables (no test
    facts). A curie that is not a kept node is a typo: refuse. A kept node with no model
    table is reported by count (it gets a note in voi_examples.md)."""
    kept = set(curie.values())
    unknown = [c for c in picks if c not in kept]
    if unknown:
        raise SystemExit(f"[voi-eval] examples: not kept nodes of this run: "
                         f"{', '.join(unknown)}")
    with_table = {curie[u] for u, _ in tables}
    n_none = sum(c not in with_table for c in picks)
    print(f"worked examples: {len(picks)} picks, {n_none} without a model table "
          "(not an umbrella with >= 2 kept members)")


def _example_md(ctx, node_set, curie, label_of, test, tables, picks):
    """Markdown for the worked examples (workspace-internal).

    Per picked umbrella and domain: the model's top 10 facts with EIG, the favoured
    member, the topic behind it, and the fact's empirical information in the umbrella's
    qualifying test patients (all population). A fact that does not clear the candidate
    floor (>= 20 test patients with it and >= 20 without) gets no held-out number; a
    domain where NO fact clears the floor is shown as model-only, not validated (the
    spec's gene rule; no threshold is relaxed). `cells >= 20` says whether every
    member x present/absent cell holds >= 20 patients: only those rows may be published.
    """
    sub = subtree(node_set)
    by_curie = {c: e for e, c in curie.items()}
    te_idx, te_tot = _FactIndex(test), _totals(test, "n_all")
    out = ["# VOI worked examples (workspace-internal; publish only rows with "
           "cells >= 20 = yes)", ""]
    for c in picks:
        u = by_curie.get(c)
        doms = sorted(d for uu, d in tables if uu == u) if u is not None else []
        out.append(f"## {c} {label_of.get(c, '')}".rstrip())
        out.append("")
        if not doms:
            out += ["No model table: not an umbrella with >= 2 kept members.", ""]
            continue
        for d in doms:
            tab = tables[(u, d)]
            pos = tab["positions"]
            V = len(tab["eig"])
            totals = np.array([te_tot.get((u, p), 0) for p in pos], dtype=np.float64)
            present = te_idx.matrix(u, d, pos, V, "n_all")
            n_with = present.sum(axis=0)
            clears = (n_with >= FACT_FLOOR) & (totals.sum() - n_with >= FACT_FLOOR)
            n_cand = int((clears & np.isfinite(tab["eig"])).sum())
            mem = ", ".join(f"{label_of.get(curie[m], curie[m])} (prior {p:.2f}, "
                            f"{int(t)} test patients)"
                            for m, p, t in zip(tab["members"], tab["prior"], totals))
            out.append(f"### {_dom_name(ctx, d)}")
            out.append("")
            out.append(f"Members: {mem}.")
            validated = n_cand > 0
            if not validated:
                out += ["", "**model-only, not validated**: no fact of this domain clears "
                        f"the candidate floor ({FACT_FLOOR} with, {FACT_FLOOR} without).", "",
                        "| rank | fact | EIG | favoured member | topic |",
                        "|--:|---|--:|---|---|"]
            else:
                note = ("" if n_cand >= MIN_CANDIDATES else
                        f" Pair not eligible ({n_cand} candidates < {MIN_CANDIDATES}).")
                out += ["", f"{n_cand} facts clear the candidate floor.{note}", "",
                        "| rank | fact | EIG | favoured member | topic | empirical MI (bits) "
                        "| cells >= 20 |", "|--:|---|--:|---|---|--:|---|"]
            for r, v in enumerate(_ranked(tab["eig"], TOP_EXAMPLE), 1):
                m = tab["members"][int(tab["favoured"][v])]
                t = _topic_behind(ctx, sub, d, m, v)
                owner = next((e for e, ts in ctx.block.items() if t in ts), None)
                tname = (f"T{t} ({label_of.get(curie.get(owner, ''), '')})"
                         if t is not None else "")
                row = (f"| {r} | {_clean(ctx.code_name(d, v))} | {tab['eig'][v]:.4f} | "
                       f"{label_of.get(curie[m], curie[m])} | {tname} |")
                if validated:
                    if clears[v]:
                        mi = empirical_mi(present[:, v], totals)
                        cells = bool((present[:, v] >= FACT_FLOOR).all()
                                     and (totals - present[:, v] >= FACT_FLOOR).all())
                        row += f" {mi:.4f} | {'yes' if cells else 'no'} |"
                    else:
                        row += " below floor | no |"
                out.append(row)
            out.append("")
    return "\n".join(out) + "\n"


def cmd_widen(run, bq_bin="bq", batch=1000):
    """Write `<run>/code_map_descendants.tsv` (`widen_code_map` over the condition
    vocabulary); print pooled counts (codes and nodes, no patients)."""
    import inspect_topics as it
    run = Path(run)
    own = it.load_code_map(str(run / "code_map.tsv"))
    vm0 = {int(c) for c in json.loads((run / "bundle_meta.json").read_text())["vocab_maps"][0]}
    cm = json.loads((run / "manifest.json").read_text()).get("corpus_manifest", {})
    if not cm.get("cdr") or not cm.get("billing"):
        raise SystemExit("[voi-eval] widen: no cdr/billing in the run's manifest.json")
    maps = bq_maps_to(vm0, cm["cdr"], cm["billing"], bq_bin=bq_bin, batch=batch)
    pairs = bq_descendant_pairs(vm0 | {t for _, t in maps}, cm["cdr"], cm["billing"],
                                bq_bin=bq_bin, batch=batch)
    extra = widen_code_map(own, pairs, maps)
    with open(run / WIDEN_FILE, "w") as fh:
        fh.write("std_cid\tnode_cid\n")
        for node in sorted(extra):
            for c in sorted(extra[node]):
                fh.write(f"{c}\t{node}\n")
    codes = {c for cs in extra.values() for c in cs}
    print(f"[voi-eval] widen: {len(maps)} 'Maps to' rows, {len(pairs)} concept_ancestor rows "
          f"over {len(vm0)} condition vocabulary codes; {len(codes)} condition codes added "
          f"to the exclusions of {len(extra)} nodes -> {run / WIDEN_FILE}")
    return 0


def cmd_score(run, examples, mondo_version, mondo_cache, rescore_same_picks=False,
              no_widen=False):
    """Score every (umbrella, domain) on both populations; write voi_scores.tsv (first
    line: the picks' sha256) and, with picks, voi_examples.md; print pooled counts and
    `summary_lines`.

    The examples file is read and checked first (and the run refused if it was already
    scored, `_check_rescore`), against the blind model tables only, before the test fact
    counts are loaded."""
    if not no_widen and not (Path(run) / WIDEN_FILE).exists():
        raise SystemExit(f"[voi-eval] score needs <run>/{WIDEN_FILE} (run `voi_eval.py "
                         "widen <run>` first: the exp 0200 pre-score amendment), or "
                         "--no-widen")
    picks = _read_examples(examples) if examples is not None else None
    path = Path(run) / "voi_scores.tsv"
    picks_hash = _picks_hash(examples)
    _check_rescore(path, picks_hash, rescore_same_picks)
    run, node_set, ctx, rare, label_of, curie, train, _, tables = _setup(
        run, mondo_version, mondo_cache)
    if picks is not None:
        _check_picks(picks, curie, tables)
    test = _load_counts(run / COUNT_FILES["test"])
    recs = _score_all(ctx, node_set, rare, curie, train, test, tables)
    _write_scores(path, recs, curie, label_of, picks_hash)
    print(f"# VOI ranking validation: {run.name}. Counts and medians only.")
    print(_check_exclusions(ctx, node_set))
    print("\n".join(_set_aside_lines(train, test)))
    for pop in POPULATIONS:
        rs = [r for r in recs if r["population"] == pop]
        el = [r for r in rs if r["eligible"]]
        us = {r["umbrella"] for r in el}
        print(f"[{pop}] (umbrella, domain) pairs scored (>= 2 kept members): {len(rs)}; "
              f"eligible (>= {MIN_CANDIDATES} candidate facts): {len(el)} over {len(us)} "
              f"umbrellas (rare-tagged {sum(curie[u] in rare for u in us)}); nested-free "
              f"{sum(r['nested_free'] for r in el)}")
    print("\n".join(summary_lines([r for r in recs if r["eligible"]])))
    print(f"per-pair scores -> {path} (workspace-internal)")
    if picks is not None:
        ex = run / "voi_examples.md"
        ex.write_text(_example_md(ctx, node_set, curie, label_of, test, tables, picks))
        print(f"worked examples: {len(picks)} umbrellas -> {ex} (workspace-internal)")
    else:
        print("worked examples: none requested (--no-examples)")
    return 0


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        description="VOI ranking validation on the workspace VM (spec 2026-12-29): "
                    "`tables` (model only), then `score` (held-out).")
    sp = p.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("widen", help="exclusions widened by the OMOP concept hierarchy")
    w.add_argument("run", type=Path)
    w.add_argument("--bq-bin", default="bq")
    w.add_argument("--batch-size", type=int, default=1000)
    for name in ("tables", "score"):
        s = sp.add_parser(name)
        s.add_argument("run", type=Path, help="the fitted run dir with the count files")
        s.add_argument("--mondo-version", default="2026-06-02")
        s.add_argument("--mondo-cache", default="data/mondo")
        if name == "score":
            g = s.add_mutually_exclusive_group(required=True)
            g.add_argument("--examples", type=Path,
                           help="TSV with an 'umbrella' column (Mondo curies), picked "
                                "from voi_model_tables.tsv before scoring")
            g.add_argument("--no-examples", action="store_true")
            s.add_argument("--no-widen", action="store_true",
                           help="score with the code map's exclusions only (not the "
                                "exp 0200 rule)")
            s.add_argument("--rescore-same-picks", action="store_true",
                           help="re-score a run already scored, with the same examples "
                                "file (sha256 in voi_scores.tsv's first line)")
    a = p.parse_args(argv)
    if a.cmd == "widen":
        return cmd_widen(a.run, a.bq_bin, a.batch_size)
    if a.cmd == "tables":
        return cmd_tables(a.run, a.mondo_version, a.mondo_cache)
    return cmd_score(a.run, a.examples, a.mondo_version, a.mondo_cache,
                     rescore_same_picks=a.rescore_same_picks, no_widen=a.no_widen)


if __name__ == "__main__":
    import sys
    sys.exit(main())
