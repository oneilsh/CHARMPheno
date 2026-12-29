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

import numpy as np

from hierarchy_read import spearman
from voi_tables import (background_profile, disease_profile, eig_table,
                        presence_prob)

__all__ = ["umbrella_members", "subtree", "model_table", "exclusions",
           "empirical_mi", "score_pair", "kept_members", "nested_free", "summary_lines"]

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
