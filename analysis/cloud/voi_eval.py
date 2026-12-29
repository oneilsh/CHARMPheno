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

from voi_tables import (background_profile, disease_profile, eig_table,
                        presence_prob)

__all__ = ["umbrella_members", "subtree", "model_table", "exclusions"]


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
