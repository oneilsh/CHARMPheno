"""The All of Us disclosure floor, and the dashboard's cell publishing and tripwire.

Any cell under 20 is not disclosable: `EGRESS_FLOOR` is the one constant.

The functions below are ported unchanged (only the floor constant renamed) from
`charmpheno:main:analysis/cloud/mondo_usage_cloud.py` (commit 7f7883c), the reference
implementation AGENTS.md names: `usage_state`, `suppress_count`, `publish_cell` (AoU bin
midpoints), `cell_sums`, `rollup_cells` and the tripwire `assert_cells_safe`. Design:
`charmpheno:main:docs/superpowers/specs/2026-11-02-mondo-usage-mapping-provenance-design.md`,
Revisions 2 and 3. Pure.
"""
from __future__ import annotations

EGRESS_FLOOR = 20
_MIN_CELL = EGRESS_FLOOR


def usage_state(n: int, min_cell: int = _MIN_CELL) -> tuple[str, str, int | None]:
    """Three-state AoU small-cell rule for a per-term distinct-person count.

    Returns ``(state, display, public_count)``:
      * n <= 0         -> ("unused",     "0",            0)    — term not used
      * 0 < n <= floor -> ("used_small", f"≤{floor}", None) — USED, count withheld
      * n >  floor     -> ("reported",   str(n),         n)    — exact

    The floor is inclusive (mask counts of 1..floor, publish only n > floor),
    matching the All of Us Data Browser's "≤ 20" display — nothing at or
    below the floor is ever emitted exactly. The middle state is the crux: a term
    used by 1..floor patients is a first-class USED term (kept, counted toward
    "fraction of Mondo used", never dropped and never shown as 0), but its exact
    count is never emitted.
    """
    n = int(n)
    if n <= 0:
        return "unused", "0", 0
    if n <= min_cell:
        return "used_small", f"≤{min_cell}", None
    return "reported", str(n), n


def suppress_count(n, min_cell: int = _MIN_CELL) -> str:
    """AoU small-cell display for a patient count: ``≤{floor}`` when 1..floor,
    else the exact integer. ``None``/missing -> ``"n/a"``. Used for every
    patient-derived figure that leaves the cluster (the safe summary), so nothing
    at or below the floor is ever emitted."""
    if n is None:
        return "n/a"
    n = int(n)
    if n <= 0:
        return "0"
    return f"≤{min_cell}" if n <= min_cell else str(n)


# The export carries code IDENTITIES only (vocab + code), never concept names: name text
# would be egress from the workbench, and SNOMED/CPT4/etc. names are licensed. The
# dashboard resolves human-readable names client-side for the public-domain vocabularies
# (ICD-9-CM, ICD-10-CM, HCPCS) from a public terminology service (NIH Clinical Tables);
# licensed vocabularies keep code-only display + an Athena click-through.


# --- additive diagnosis cells (spec Revision 2, 2026-11-02) -----------------------------
# Every published patient figure is built from per-(term, source code) CELLS: the number of
# distinct patients with that source code attributed to the term — a "diagnosis" is a
# (patient, source code) pair, counted once however many rows the patient has for it. A
# cell is published as the MIDPOINT of its AoU bin (Revision 3): the Data Browser's bins
# are 1-20, 21-40, ... and it shows each count as the bin's top; we show the bin's middle
# (10, 30, 50, ...). Same bins = no finer than AoU's own release, and aligned with its grid
# so combining with it adds nothing; midpoints avoid the round-up's upward bias, which
# would compound up the hierarchy. Every
# aggregate — term count, named / climbed-only split, subtree roll-up — is a SUM OF
# PUBLISHED CELLS, never a separately computed true number, so arithmetic on the payload
# can only recover the imputed 10s: a masked cell's true value enters no published figure.
# (Rounding exact aggregates separately would let the two roundings constrain each other;
# summing published cells cannot.)
IMPUTED = 10        # the 1-20 bin's midpoint


def publish_cell(n, min_cell: int = _MIN_CELL) -> int:
    """Published value of one cell: 0 stays 0; otherwise the midpoint of its ``min_cell``-
    wide bin, ``w*ceil(n/w) - w/2`` (1-20 -> 10, 21-40 -> 30, 441-460 -> 450). Pure."""
    n = int(n or 0)
    if n <= 0:
        return 0
    return min_cell * (-(-n // min_cell)) - min_cell // 2


def cell_sums(cells) -> dict:
    """Sums over one term's PUBLISHED cells (dicts with ``n`` and ``step``):
    ``{"all", "named", "climbed", "imputed", "n_cells"}`` where named = steps 1-3,
    climbed = step 4 (named + climbed == all) and ``imputed`` counts the 10s. Pure."""
    out = {"all": 0, "named": 0, "climbed": 0, "imputed": 0, "n_cells": 0}
    for c in cells:
        n = int(c["n"])
        out["all"] += n
        out["n_cells"] += 1
        out["climbed" if int(c.get("step") or 0) == 4 else "named"] += n
        out["imputed"] += int(n == IMPUTED)
    return out


def rollup_cells(cells_of: dict, parents_of: dict) -> dict:
    """Subtree roll-up for every node, from PUBLISHED cells only.

    ``cells_of[term]`` lists the term's published cells (``id`` = source concept, ``n``,
    ``step``); ``parents_of[term]`` its DAG parents. A node's roll-up covers its whole
    descendant closure (each term once, however many paths reach it) and counts each
    DISTINCT source code once: a code attributed to several terms in the subtree would
    otherwise count its patients twice, so it contributes its largest cell there, in the
    part given by its lowest step (lowest step wins, as within a term). Returns
    ``{node: {"all", "named", "climbed", "imputed"}}`` with named + climbed == all, for
    nodes with a non-empty subtree. Pure."""
    memo: dict = {}

    def closure(t):                                  # t and all its ancestors
        if t in memo:
            return memo[t]
        out = memo[t] = {t}
        for p in parents_of.get(t, []):
            out |= closure(p)
        return out

    agg: dict = {}
    for t, cells in cells_of.items():
        if not cells:
            continue
        for a in closure(t):
            codes = agg.setdefault(a, {})
            for c in cells:
                st, n = int(c.get("step") or 0), int(c["n"])
                cur = codes.get(c["id"])
                codes[c["id"]] = (min(cur[0], st), max(cur[1], n)) if cur else (st, n)
    out = {}
    for a, codes in agg.items():
        r = {"all": 0, "named": 0, "climbed": 0, "imputed": 0}
        for st, n in codes.values():
            r["all"] += n
            r["climbed" if st == 4 else "named"] += n
            r["imputed"] += int(n == IMPUTED)
        out[a] = r
    return out


def assert_cells_safe(nodes, cells_of: "dict | None" = None,
                      min_cell: int = _MIN_CELL) -> None:
    """Post-condition tripwire for the published payload: every cell is 0 or a bin
    midpoint (≡ floor/2 mod floor); every aggregate equals the sum of the published cells it is built
    from (term count vs ALL its cells when ``cells_of`` is given; split parts vs the
    count; roll-up parts vs each other); no ``frac``; legacy (no-cell) totals are masked
    or above the floor."""
    def fail(nd, why):
        raise AssertionError(f"unsafe node {nd.get('id')}: {why}")
    for nd in nodes:
        if nd.get("kind") == "root":
            continue
        if nd.get("frac") is not None or nd.get("frac_display") or nd.get("frac_range"):
            fail(nd, "frac published")
        for c in nd.get("source_codes") or []:
            if "n" in c and not (c["n"] == 0 or c["n"] % min_cell == min_cell // 2):
                fail(nd, f"cell {c.get('vocab')} {c.get('code')} = {c['n']}")
        if nd.get("cells"):
            cnt = nd.get("count")
            if cells_of is not None and cnt != cell_sums(cells_of.get(nd["id"], []))["all"]:
                fail(nd, "count != sum of its cells")
            sp = nd.get("split")
            if sp and sp["named"] + sp["climbed"] != cnt:
                fail(nd, "split parts do not sum to the count")
            ro = nd.get("roll")
            if ro and (ro["named"] + ro["climbed"] != ro["all"] or ro["all"] < (cnt or 0)):
                fail(nd, "roll-up parts inconsistent")
        elif nd.get("count") is not None and 0 < nd["count"] <= min_cell:
            fail(nd, f"legacy count {nd['count']} inside 1..{min_cell}")
