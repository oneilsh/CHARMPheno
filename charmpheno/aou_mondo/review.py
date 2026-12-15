"""The link-review queue (dashboard phase 2): flags on terms and the queue's rows.

Plan docs/superpowers/plans/2026-12-14-usage-dashboard-phase-2.md. Pure: vocabulary-only
inputs (the build's flag rows, the ladder) and published cells.

A flagged link is a standard-exact link `(standard concept, Mondo term)` that the
hierarchy-consistency test scored (guards-v3 flags; ADR
2026-12-14-hierarchy-test-flags-not-drops). Its **impact** is what rides on it: the codes
whose rows resolve through it (exact at step 2, or climbed at step 4 through it as their
highest-scoring flagged anchor, as `CodeLadder.flag_of` attributes a climbed row), and the
sum of their PUBLISHED cells (`publish_cell`). A sum of published cells is safe on the
spec's argument (each cell reveals only its bin); no true count is summed.
"""
from __future__ import annotations

from aou_mondo.disclosure import EGRESS_FLOOR, publish_cell

# Review states, most urgent first (the term badge shows the most urgent).
REVIEW_URGENCY = ("pending", "declared", "kept", "excluded")
LEVELS = ("flag", "near")

# No concept names: SNOMED CT names are licensed, and the page names codes itself (NIH
# Clinical Tables for ICD; Athena links for SNOMED), as the payloads do.
REVIEW_COLUMNS = ["mondo_id", "mondo_label", "source_vocabulary_id", "source_concept_id",
                  "source_concept_code", "standard_concept_id", "n_unrelated", "level",
                  "snomed_twin", "review"]


def term_flags(flags_df) -> dict:
    """`{mondo_id: {"n", "level", "review"}}` over each term's flagged links (excluded
    ones included): the highest score, `flag` before `near`, the most urgent review."""
    out: dict = {}
    for m, n, lvl, rv in zip(flags_df["mondo_id"], flags_df["n_unrelated"],
                             flags_df["level"], flags_df["review"]):
        m = str(m)
        cur = out.get(m)
        if cur is None:
            out[m] = {"n": int(n), "level": str(lvl), "review": str(rv)}
            continue
        cur["n"] = max(cur["n"], int(n))
        if LEVELS.index(str(lvl)) < LEVELS.index(cur["level"]):
            cur["level"] = str(lvl)
        if REVIEW_URGENCY.index(str(rv)) < REVIEW_URGENCY.index(cur["review"]):
            cur["review"] = str(rv)
    return out


def link_of(std, term, step, climb_via, scores) -> tuple | None:
    """The flagged link `(standard concept, term)` a cell resolves through, or None: a
    step-2 cell its own link; a step-4 cell the highest-scoring flagged anchor it climbed
    through (ties: the lowest concept id). `scores`: `{(concept, term): n_unrelated}`."""
    if std is None:
        return None
    std, term = int(std), str(term)
    if step == 2:
        return (std, term) if (std, term) in scores else None
    if step == 4:
        ancs = [int(a) for a in climb_via.get(std, (None, []))[1]]
        cand = [(scores[(a, term)], -a) for a in ancs if (a, term) in scores]
        if cand:
            best = max(cand)
            return (-best[1], term)
    return None


def link_impact(cells, climb_via, scores, min_cell: int = EGRESS_FLOOR) -> dict:
    """`{(concept, term): {"codes", "codes_exact", "codes_climbed", "diagnoses"}}` from one
    strategy's Mondo-axis cells (axis, target, origin, step, n, std). `diagnoses` sums
    published cells only."""
    import pandas as pd
    out: dict = {}
    for t, step, n, std in zip(cells["target"], cells["step"], cells["n"], cells["std"]):
        std = None if pd.isna(std) else int(std)
        k = link_of(std, t, int(step), climb_via, scores)
        if k is None:
            continue
        e = out.setdefault(k, {"codes": 0, "codes_exact": 0, "codes_climbed": 0,
                               "diagnoses": 0})
        e["codes"] += 1
        e["codes_exact" if int(step) == 2 else "codes_climbed"] += 1
        e["diagnoses"] += publish_cell(int(n), min_cell)
    return out


def _unrelated(r) -> list:
    """The Mondo terms behind a row's score (at most build.UNRELATED_EXAMPLES of
    `n_unrelated`), as [[id, label], ...]: Mondo text only, publishable."""
    ids = getattr(r, "unrelated_terms", None)
    if ids is None or _isna(ids) or not str(ids).strip():
        return []
    ids = str(ids).split()
    labs = getattr(r, "unrelated_labels", None)
    labs = [] if labs is None or _isna(labs) else str(labs).split(" | ")
    return [[u, labs[i] if i < len(labs) else u] for i, u in enumerate(ids)]


def with_concept_names(review: dict, flags_df) -> dict:
    """A copy of `review` whose rows also carry `standard_concept_name` and
    `source_concept_name`. SNOMED CT names are licensed: the result is for the
    workbench-only review.html, never for review.json or anything under dashboard/."""
    names = {}
    for m, sc, tc, sn, srn in zip(flags_df["mondo_id"], flags_df["source_concept_id"],
                                  flags_df["standard_concept_id"],
                                  flags_df["standard_concept_name"],
                                  flags_df.get("source_concept_name",
                                               [None] * len(flags_df))):
        names[(str(m), int(sc), int(tc))] = (None if _isna(sn) else str(sn),
                                             None if _isna(srn) else str(srn))
    rows = []
    for r in review["rows"]:
        sn, srn = names.get((str(r["mondo_id"]), int(r["source_concept_id"]),
                             int(r["standard_concept_id"])), (None, None))
        rows.append({**r, "standard_concept_name": sn, "source_concept_name": srn})
    return {**review, "meta": {**review["meta"], "local_only": True}, "rows": rows}


def review_payload(flags_df, *, meta: dict, release=None, unguarded=None, guard_log=None,
                   min_cell: int = EGRESS_FLOOR) -> dict:
    """`review.json`: one row per flag row of the guards-on build, with its link's impact.
    `release` / `unguarded`: `(cells, ladder)` of the `aou_mondo` and
    `aou_mondo_guards_off` strategies (either may be None). A link in the release takes
    its impact from the release; an excluded link (absent from the release ladder) from
    the unguarded strategy; otherwise impact is null. `guard_log` (the guards-on build's)
    names, for a row whose link is not in the release, the guards that removed it
    (`removed_by`): such a row needs no review, whatever its review state."""
    removed: dict = {}
    if guard_log is not None and len(guard_log):
        for g, m, sc, tc in zip(guard_log["guard"], guard_log["mondo_id"],
                                guard_log["source_concept_id"],
                                guard_log["standard_concept_id"]):
            if tc is None or tc != tc or sc is None or sc != sc:
                continue
            removed.setdefault((str(m), int(sc), int(tc)), set()).add(str(g))
    scores: dict = {}
    for m, tc, n in zip(flags_df["mondo_id"], flags_df["standard_concept_id"],
                        flags_df["n_unrelated"]):
        k = (int(tc), str(m))
        scores[k] = max(scores.get(k, 0), int(n))
    imp_rel = imp_off = {}
    alive: set = set()
    link_state: dict = {}
    if release is not None:
        cells, lad = release
        imp_rel = link_impact(cells[cells["axis"] == "mondo"], lad.climb_via, scores,
                              min_cell)
        alive = {(int(c), str(m)) for c, ms in lad.standard_exact.items() for m in ms}
        link_state = {k: f[2] for k, f in getattr(lad, "link_flags", {}).items()}
    if unguarded is not None:
        cells, lad = unguarded
        imp_off = link_impact(cells[cells["axis"] == "mondo"], lad.climb_via, scores,
                              min_cell)
    zero = {"codes": 0, "codes_exact": 0, "codes_climbed": 0, "diagnoses": 0}
    rows = []
    extra = [c for c in ("unrelated_terms", "unrelated_labels") if c in flags_df.columns]
    for r in flags_df[REVIEW_COLUMNS + extra].itertuples(index=False):
        k = (int(r.standard_concept_id), str(r.mondo_id))
        if release is not None and k in alive:
            impact, src = imp_rel.get(k, zero), "aou_mondo"
        elif unguarded is not None:
            impact, src = imp_off.get(k, zero), "aou_mondo_guards_off"
        else:
            impact, src = None, None
        row = {c: (None if _isna(v) else _plain(v)) for c, v in zip(REVIEW_COLUMNS, r)}
        row["in_release"] = k in alive if release is not None else None
        # the link's own state: its strongest row's (a declared SNOMED same_as row makes
        # the whole link declared, whatever its ICD rows say)
        row["link_review"] = link_state.get(k)
        if row["in_release"] is False:
            row["removed_by"] = sorted(removed.get(
                (str(r.mondo_id), int(r.source_concept_id), int(r.standard_concept_id)), ()))
        row["unrelated"] = _unrelated(r)
        row["impact"] = dict(impact) if impact is not None else None
        row["impact_from"] = src
        rows.append(row)
    rows.sort(key=lambda x: (-(x["impact"] or {}).get("diagnoses", 0) * x["n_unrelated"],
                             x["mondo_id"], str(x["source_concept_code"])))
    return {"meta": {**meta, "min_cell": min_cell,
                     "impact_rule": "codes resolving through the link (exact, or climbed "
                     "through it as their highest-scoring flagged anchor); diagnoses = sum "
                     "of those codes' published cells"},
            "rows": rows}


def assert_review_safe(review: dict, min_cell: int = EGRESS_FLOOR) -> None:
    """The review file's tripwire. Its only person figure is `impact.diagnoses`, a sum of
    `codes` published cells. Each published cell is a bin midpoint, min_cell/2 plus a
    multiple of min_cell, so the sum is at least codes * min_cell/2 and congruent to it
    modulo min_cell. A true count summed in by mistake almost always breaks that."""
    half = min_cell // 2
    allowed = {"codes", "codes_exact", "codes_climbed", "diagnoses"}
    for r in review["rows"]:
        imp = r.get("impact")
        if imp is None:
            continue
        if set(imp) - allowed:
            raise AssertionError(f"review row carries unexpected impact fields: {set(imp)}")
        c, d = int(imp["codes"]), int(imp["diagnoses"])
        if d < c * half or (d - c * half) % min_cell:
            raise AssertionError(f"review impact {d} is not a sum of {c} published cells")


def _isna(v) -> bool:
    try:
        return v != v  # NaN
    except Exception:  # noqa: BLE001
        return False


def _plain(v):
    import numpy as np
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v
