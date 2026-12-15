"""Counting diagnoses on the ladder: the links, the SQL, and a pandas reference.

Replaces the Spark tiers of `charmpheno:main:analysis/cloud/mondo_usage_cloud.py`
(`source_climb` branch and `catalog_steps_df` / `code_std_df` / `rolled_up_only_persons`,
commit 7f7883c). Plan: docs/superpowers/plans/2026-12-14-usage-dashboard-phase-1.md.

A condition row resolves by its (source, standard) concept pair, as `CodeLadder.resolve`
does: a source-keyed link (step 1) wins; otherwise the standard-keyed links apply (steps 2
to 4; the ladder's tables are already disjoint by precedence). The row's **origin** is its
source concept, or its standard concept when no source concept was recorded (null or 0).

A **cell** is one (axis, target, origin): the distinct persons with a row through that
origin resolving to that target. Its **step** is the lowest step among those rows (a code
reaching a term directly on some rows and by climbing on others is a direct code there),
and its **std** is the standard concept those rows went through at that step, the one with
the most persons (tie: lowest id), with `multi_std` when there were several.

The SQL is plain enough to run unchanged on BigQuery and DuckDB (the tests). `{t:name}`
placeholders are filled by the backend: a CDR table (`condition_occurrence`, `person`), or
`links`, the backend's subquery over the encoded link set (`encode_links`).
Everything here is pure; nothing patient-level is returned except per-cell and per-concept
counts, which stay on the workbench until they pass through `publish_cell`.
"""
from __future__ import annotations

import pandas as pd

LINK_COLUMNS = ["key_kind", "concept_id", "axis", "target", "step"]


def fill_tables(sql: str, table) -> str:
    """Replace each `{t:name}` placeholder with `table(name)`."""
    import re
    return re.sub(r"\{t:([a-z_]+)\}", lambda m: table(m.group(1)), sql)


def link_rows(ladder) -> pd.DataFrame:
    """The ladder as link rows `(key_kind, concept_id, axis, target, step)`: `source` rows
    for rung 1, `standard` rows for rungs 2 to 4, only for rungs switched on."""
    r = ladder.rungs
    rows = []
    if r.source_exact:
        rows += [("source", c, "mondo", t, 1) for c, ts in ladder.source_exact.items()
                 for t in ts]
    if r.standard_exact:
        rows += [("standard", c, "mondo", t, 2) for c, ts in ladder.standard_exact.items()
                 for t in ts]
    if r.hpo_exact:
        rows += [("standard", c, "hpo", t, 3) for c, ts in ladder.hpo_exact.items()
                 if c not in ladder.standard_exact for t in ts]
    if r.climb:
        rows += [("standard", c, "mondo", t, 4) for c, ts in ladder.climbed.items()
                 if c not in ladder.standard_exact and c not in ladder.hpo_exact for t in ts]
    df = pd.DataFrame(rows, columns=LINK_COLUMNS)
    return df.astype({"concept_id": "int64", "step": "int64"}).sort_values(
        LINK_COLUMNS).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Link encoding                                                                #
# --------------------------------------------------------------------------- #
def encode_links(links: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Links with integer targets, for the SQL: `(concept_id, target, step)` where target is
    the number in `MONDO:0001234` / `HP:0001234`, and the step fixes the key kind (1:
    source) and the axis (3: hpo). Returns the frame and `{(axis, int): id}` to decode."""
    st = links["step"].astype(int)
    if not (((links["key_kind"] == "source") == (st == 1)).all()
            and ((links["axis"] == "hpo") == (st == 3)).all()):
        raise ValueError("links: step must determine key kind and axis")
    target_of: dict = {}
    enc = []
    for t, a in zip(links["target"], links["axis"]):
        prefix, _, num = str(t).partition(":")
        if prefix not in ("MONDO", "HP") or not num.isdigit():
            raise ValueError(f"links: unexpected target id {t!r}")
        if target_of.setdefault((a, int(num)), str(t)) != str(t):
            raise ValueError(f"links: target ids collide on {a} {num}")
        enc.append(int(num))
    return (pd.DataFrame({"concept_id": links["concept_id"].astype("int64").values,
                          "target": pd.Series(enc, dtype="int64").values,
                          "step": st.values}), target_of)


def decode_targets(df: pd.DataFrame, target_of: dict) -> pd.DataFrame:
    """Integer targets back to ids, in place of `target` (rows with a target only)."""
    df = df.copy()
    df["target"] = [None if pd.isna(t) else target_of[(a, int(t))]
                    for a, t in zip(df["axis"], df["target"])]
    return df


# --------------------------------------------------------------------------- #
# SQL                                                                          #
# --------------------------------------------------------------------------- #
# ONE statement reads condition_occurrence once (billed once) and returns every figure the
# run needs in a long format, one `kind` per figure (see `parse_counts`). The first run's
# per-figure queries, a self-joined attribution and `NOT IN (subquery)` anti-joins burned
# 634 slot-hours in 28 minutes on one query (experiment 2026-12-14-usage-port-guards-off,
# run 3). Here: repeat diagnoses collapse first (DISTINCT person, source, standard), and
# every anti-join is a LEFT JOIN ... IS NULL.
#
# Placeholders: `{t:condition_occurrence}` (the CDR table), `{t:links}` (a subquery with
# columns concept_id, target, step: the backend's encoding of `encode_links`), and
# `{sample}` (empty, or a person-hash filter for a trial run).
COUNT_SQL = """
WITH cond AS (
  SELECT DISTINCT person_id, condition_source_concept_id AS src,
         condition_concept_id AS std
  FROM {t:condition_occurrence}
  WHERE (condition_source_concept_id IS NOT NULL OR condition_concept_id IS NOT NULL)
        {sample}),
links AS (
  SELECT concept_id, target, step,
         CASE WHEN step = 3 THEN 'hpo' ELSE 'mondo' END AS axis
  FROM {t:links}),
src_ids AS (SELECT DISTINCT concept_id FROM links WHERE step = 1),
std_ids AS (SELECT DISTINCT concept_id FROM links WHERE step > 1),
hits AS (
  SELECT c.person_id, c.src AS origin, l.axis, l.target, l.step, c.std AS k_std
  FROM cond c JOIN links l ON l.concept_id = c.src AND l.step = 1
  UNION ALL
  SELECT c.person_id,
         CASE WHEN c.src IS NOT NULL AND c.src <> 0 THEN c.src ELSE c.std END AS origin,
         l.axis, l.target, l.step, c.std AS k_std
  FROM cond c
  LEFT JOIN src_ids x ON x.concept_id = c.src
  JOIN links l ON l.concept_id = c.std AND l.step > 1
  WHERE x.concept_id IS NULL),
code_step AS (
  SELECT axis, target, origin, MIN(step) AS cs FROM hits GROUP BY axis, target, origin),
best AS (
  SELECT h.person_id, h.target, MIN(s.cs) AS b
  FROM hits h JOIN code_step s
    ON s.axis = h.axis AND s.target = h.target AND s.origin = h.origin
  WHERE h.axis = 'mondo'
  GROUP BY h.person_id, h.target),
unm AS (
  SELECT DISTINCT c.src FROM cond c
  LEFT JOIN src_ids x ON x.concept_id = c.src
  LEFT JOIN std_ids y ON y.concept_id = c.std
  WHERE x.concept_id IS NULL AND y.concept_id IS NULL)
SELECT 'cell' AS kind, axis, target, origin, MIN(step) AS step,
       CAST(NULL AS BIGINT) AS std, COUNT(DISTINCT person_id) AS n
FROM hits GROUP BY axis, target, origin
UNION ALL
SELECT 'bystd', axis, target, origin, step, k_std, COUNT(DISTINCT person_id)
FROM hits WHERE k_std IS NOT NULL GROUP BY axis, target, origin, step, k_std
UNION ALL
SELECT 'step', axis, NULL, NULL, step, NULL, COUNT(DISTINCT person_id)
FROM hits GROUP BY axis, step
UNION ALL
SELECT 'axis', axis, NULL, NULL, NULL, NULL, COUNT(DISTINCT person_id)
FROM hits GROUP BY axis
UNION ALL
SELECT 'rolled', 'mondo', NULL, NULL, NULL, NULL, COUNT(DISTINCT person_id)
FROM best WHERE b = 4
UNION ALL
SELECT 'coded', NULL, NULL, NULL, NULL, NULL, COUNT(DISTINCT person_id) FROM cond
UNION ALL
SELECT 'unm', NULL, NULL, src, NULL, NULL, NULL FROM unm
UNION ALL
SELECT 'std', NULL, NULL, NULL, NULL, std, COUNT(DISTINCT person_id)
FROM cond WHERE std IS NOT NULL AND std <> 0 GROUP BY std
"""

TOTAL_SQL = "SELECT COUNT(DISTINCT person_id) AS n FROM {t:person}"


def sample_clause(pct: int | None) -> str:
    """A person filter keeping about `pct`% of persons (by person_id), for a trial run;
    empty for a full run."""
    if not pct:
        return ""
    if not 0 < int(pct) < 100:
        raise ValueError("sample percent must be between 1 and 99")
    return f"AND MOD(person_id, 100) < {int(pct)}"


def count_sql(sample_pct: int | None = None) -> str:
    """`COUNT_SQL` with its `{sample}` filled (`sample_clause`)."""
    return COUNT_SQL.replace("{sample}", sample_clause(sample_pct))


def parse_counts(long: pd.DataFrame) -> dict:
    """Split `COUNT_SQL`'s long result (targets decoded) into what the run uses:
    `cells` (axis, target, origin, step, n, std, n_std: the lowest step, its persons, and
    the standard concept at that step with the most persons, tie lowest id), and the
    cohort-wide figures `persons_by_step` {(axis, step): n}, `persons_by_axis`,
    `persons_rolled_up_only`, `persons_coded`, `unmatched_sources` (list of source ids,
    None for no source), `persons_by_std` (std, np) and `hpo_std` (target, k_std)."""
    k = long["kind"]
    cell = long[k == "cell"][["axis", "target", "origin", "step", "n"]].copy()
    by = long[k == "bystd"]
    rep = {}
    for (a, t, o), g in by.groupby(["axis", "target", "origin"]):
        lo = g["step"].min()
        at = g[g["step"] == lo]
        best = sorted(zip(at["n"], at["std"]), key=lambda x: (-int(x[0]), int(x[1])))[0]
        rep[(a, t, int(o))] = (int(best[1]), len(at))
    cell["std"] = [rep.get((a, t, int(o)), (None, None))[0] for a, t, o in
                   zip(cell["axis"], cell["target"], cell["origin"])]
    cell["n_std"] = [rep.get((a, t, int(o)), (None, None))[1] for a, t, o in
                     zip(cell["axis"], cell["target"], cell["origin"])]
    cell = cell.astype({"origin": "int64", "step": "int64", "n": "int64",
                        "std": "Int64", "n_std": "Int64"})
    one = lambda kind: int(long.loc[k == kind, "n"].sum())  # noqa: E731
    hs = by[by["axis"] == "hpo"][["target", "std"]].drop_duplicates()
    return {
        "cells": cell.reset_index(drop=True),
        "persons_by_step": {(a, int(s)): int(n) for a, s, n in
                            long.loc[k == "step", ["axis", "step", "n"]].values},
        "persons_by_axis": {a: int(n) for a, n in long.loc[k == "axis", ["axis", "n"]].values},
        "persons_rolled_up_only": one("rolled"),
        "persons_coded": one("coded"),
        "unmatched_sources": [None if pd.isna(x) else int(x)
                              for x in long.loc[k == "unm", "origin"]],
        "persons_by_std": long.loc[k == "std", ["std", "n"]].rename(
            columns={"n": "np"}).astype("int64").reset_index(drop=True),
        "hpo_std": hs.rename(columns={"std": "k_std"}).reset_index(drop=True),
    }


# --------------------------------------------------------------------------- #
# Pandas reference (the specification the SQL is tested against)              #
# --------------------------------------------------------------------------- #
def hits_frame(cond: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Every (row, target) attribution. `cond`: condition_occurrence columns `person_id`,
    `condition_source_concept_id`, `condition_concept_id` (None for null)."""
    c = cond.rename(columns={"condition_source_concept_id": "src",
                             "condition_concept_id": "std"})
    c = c[c["src"].notna() | c["std"].notna()]
    src_l = links[links["key_kind"] == "source"]
    std_l = links[links["key_kind"] == "standard"]
    src_ids = set(src_l["concept_id"])
    out = []
    for p, s, d in zip(c["person_id"], c["src"], c["std"]):
        s = None if pd.isna(s) else int(s)
        d = None if pd.isna(d) else int(d)
        if s is not None and s in src_ids:
            out += [(p, s, a, t, st, d) for a, t, st in
                    src_l.loc[src_l["concept_id"] == s, ["axis", "target", "step"]].values]
            continue
        origin = s if s not in (None, 0) else d
        if d is not None:
            out += [(p, origin, a, t, st, d) for a, t, st in
                    std_l.loc[std_l["concept_id"] == d, ["axis", "target", "step"]].values]
    return pd.DataFrame(out, columns=["person_id", "origin", "axis", "target", "step",
                                      "k_std"])


def reference_counts(cond: pd.DataFrame, links: pd.DataFrame) -> dict:
    """What `parse_counts(COUNT_SQL result)` must equal, computed row by row in pandas."""
    h = hits_frame(cond, links)
    rows = []
    for (a, t, o), g in h.groupby(["axis", "target", "origin"]):
        step = int(g["step"].min())
        at = g[(g["step"] == step) & g["k_std"].notna()]
        np_ = at.groupby("k_std")["person_id"].nunique()
        std, n_std = (None, None)
        if len(np_):
            std = int(sorted(np_.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])
            n_std = len(np_)
        rows.append((a, t, int(o), step, int(g["person_id"].nunique()), std, n_std))
    cells = pd.DataFrame(rows, columns=["axis", "target", "origin", "step", "n", "std",
                                        "n_std"]).astype({"std": "Int64", "n_std": "Int64"})
    cs = {(a, t, o): s for (a, t, o, s) in cells[["axis", "target", "origin", "step"]].values}
    hm = h[h["axis"] == "mondo"]
    best: dict = {}
    for p, t, o in zip(hm["person_id"], hm["target"], hm["origin"]):
        best[(p, t)] = min(best.get((p, t), 9), cs[("mondo", t, int(o))])
    c = cond.rename(columns={"condition_source_concept_id": "src",
                             "condition_concept_id": "std"})
    c = c[c["src"].notna() | c["std"].notna()]
    src_ids = set(links.loc[links["key_kind"] == "source", "concept_id"])
    std_ids = set(links.loc[links["key_kind"] == "standard", "concept_id"])
    unm = sorted({None if pd.isna(s) else int(s) for s, d in zip(c["src"], c["std"])
                  if (pd.isna(s) or int(s) not in src_ids)
                  and (pd.isna(d) or int(d) not in std_ids)}, key=lambda x: (x is None, x))
    cs_std = c[c["std"].notna() & (c["std"] != 0)]
    return {
        "cells": cells,
        "persons_by_step": {(a, int(s)): int(g["person_id"].nunique())
                            for (a, s), g in h.groupby(["axis", "step"])},
        "persons_by_axis": {a: int(g["person_id"].nunique()) for a, g in h.groupby("axis")},
        "persons_rolled_up_only": len({p for (p, _t), b in best.items() if b == 4}),
        "persons_coded": int(c["person_id"].nunique()),
        "unmatched_sources": unm,
        "persons_by_std": cs_std.groupby("std")["person_id"].nunique().reset_index().rename(
            columns={"person_id": "np"}).astype("int64"),
        "hpo_std": h[h["axis"] == "hpo"][["target", "k_std"]].dropna().drop_duplicates(),
    }


# --------------------------------------------------------------------------- #
# Cells -> per-term catalog                                                    #
# --------------------------------------------------------------------------- #
def source_catalog(cells: pd.DataFrame, identity: dict, *, paths_of=None,
                   min_cell: int | None = None, flag_of=None) -> tuple[dict, dict]:
    """Per-term catalog of originating codes, as the driver's `assemble_axis` builds it,
    from one axis's cells. `identity`: `{concept_id: (vocabulary_id, concept_code)}`;
    `paths_of`: `{(std, term): (chain | None, ambiguous)}` for climbed pairs.

    Returns `(source_codes_of, concept_ids)`: `{term: {"list": [rec], "n": k}}`, where each
    rec carries `id, vocab, code, step` and the PUBLISHED cell `n` (`publish_cell`), plus
    `std` / `multi_std` (steps 2 to 4) and `path` / `path_ambiguous` (step 4), and
    `flag` (`[n_unrelated, level, review]`, steps 2 and 4) when `flag_of(std, term, step)` returns one; and the set
    of concepts the recs reference (for the payload's `concepts` table)."""
    from aou_mondo.disclosure import EGRESS_FLOOR, publish_cell
    min_cell = EGRESS_FLOOR if min_cell is None else min_cell
    out: dict = {}
    concept_ids: set = set()
    for r in cells.sort_values(["target", "origin"]).itertuples(index=False):
        cid, step, mid = int(r.origin), int(r.step), str(r.target)
        vocab, code = identity.get(cid, ("?", str(cid)))
        rec = {"id": cid, "vocab": str(vocab), "code": str(code), "step": step,
               "n": publish_cell(int(r.n), min_cell)}
        std = None if pd.isna(r.std) else int(r.std)
        if step > 1 and std is not None:
            rec["std"] = std
            concept_ids.add(std)
            if not pd.isna(r.n_std) and int(r.n_std) > 1:
                rec["multi_std"] = True
        if flag_of is not None and step in (2, 4) and std is not None:
            f = flag_of(std, mid, step)
            if f:
                rec["flag"] = [int(f[0]), str(f[1]), str(f[2])]
        if step == 4 and std is not None:
            chain, amb = (paths_of or {}).get((std, mid), (None, False))
            rec["path"] = chain
            if chain:
                concept_ids.update(chain)
                rec.pop("std", None)                  # == path[0]
            if amb:
                rec["path_ambiguous"] = True
        ent = out.setdefault(mid, {"list": [], "n": 0})
        ent["list"].append(rec)
        ent["n"] += 1
    return out, concept_ids


def climb_path_pairs(ladder) -> list[tuple]:
    """`(std, term, anc, levels)` for every climbed (standard concept, term) pair: the
    mapped SNOMED ancestor carrying that term at the nearest distance (tie: lowest id),
    the input of `usage.build_climb_paths` (the driver's `collect_climb_paths`)."""
    out = []
    for c, ts in ladder.climbed.items():
        lev, ancs = ladder.climb_via.get(c, (None, []))
        for t in ts:
            carrying = sorted(a for a in ancs if t in ladder.standard_exact.get(a, ()))
            if carrying and lev is not None:
                out.append((int(c), str(t), carrying[0], int(lev)))
    return out
