"""Label sizing: what a ladder setting does to per-person Mondo labels and to node support.

The question (asked for CHARMPheno's clinical paper): if a DAG-gated topic model takes its
document labels from this ladder, how do the label rule's choices change the labels and
the node set? The choices compared, each a `ladder.Rungs` setting (a *config*):

  * `era`               standard-exact + climb: CHARMPheno's model today (`condition_era`
                        has no source concept);
  * `era_hpo`           + the HPO rung: codes with an exact HPO term no longer climb to a
                        Mondo disorder (they stay tokens in the model; only labels move);
  * `source_climb`      + source-exact: an ICD code that is a term's own xref labels that
                        term, whatever OMOP's 'Maps to' says;
  * `source_climb_hpo`  both.

Every config is also read **exact-only** (labels from steps 1-2, no climbed labels), from
the same rows: a label's best step is kept.

Model-free and patient-level only inside BigQuery: ONE statement reads
`condition_occurrence` once (repeat diagnoses collapsed first, as `counting.COUNT_SQL`)
and returns aggregates only:

  node   (cfg, node, n, n_exact)   persons with a label at the node or below it (Mondo is-a
                                   closure), and those with an EXACT label there or below:
                                   the node support a DAG-gated fit prunes on, and the part
                                   of it that climbed codes alone do not carry
  self   (cfg, node, n, n_exact)   the same for labels at the node itself
  nlab   (cfg, k, n)               persons by labels per person (capped at `NLAB_CAP`);
  nexact (cfg, k, n)               the same for exact labels
  pat    (pm, pe, n)               persons by which configs give them any label (bitmask pm)
                                   and any exact label (pe)
  chg    (i, j, n, only_i, only_j) per config pair: persons whose label set differs, and
                                   labels only in config i / only in j
  coded  n                         persons with any condition row

`summarize` turns these into pooled figures and counts of nodes (`summary_safe` floors
every person count under the egress floor). Per-node rows stay on the workbench.

The pandas reference (`reference_rows`) is the specification the SQL is tested against.
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from aou_mondo.ladder import COUNT_SPACES

DEFAULT_CONFIGS = ("era", "era_hpo", "source_climb", "source_climb_hpo")
NLAB_CAP = 50
_MAX_CFG = 4                     # the mask has 4 bits
_TERM = 1 << 24                  # Mondo / closure numbers are < 2^24


def sizing_configs() -> dict:
    """`{name: (Rungs, Guards)}`: every label rule the sizing can count. Guards are the
    release's (guards-v3) unless the rule adds one."""
    from aou_mondo.build import Guards
    # the four original configs and the disorder-only ones keep guards-v3 (no subtype
    # capture), as experiments 2026-12-15-1936-label-sizing and -2021-label-rules ran
    # them; "_subtype" adds it; "release" is the current release (guards-v4)
    v3 = Guards(subtype_capture=False)
    sub = Guards(subtype_capture=True)
    return {
        "era": (COUNT_SPACES["era"], v3),
        "era_hpo": (COUNT_SPACES["era_hpo"], v3),
        "source_climb": (COUNT_SPACES["source_climb"], v3),
        "source_climb_hpo": (COUNT_SPACES["source_climb_hpo"], v3),
        "era_disorders": (COUNT_SPACES["era_disorders"], v3),
        "era_disorders_subtype": (COUNT_SPACES["era_disorders"], sub),
        "source_climb_disorders": (COUNT_SPACES["source_climb_disorders"], v3),
        "source_climb_disorders_subtype": (COUNT_SPACES["source_climb_disorders"], sub),
        # the clinical paper's label rule (CHARMPheno plan 2026-12-15-aou-mondo-labels)
        "release": (COUNT_SPACES["source_climb_hpo"], Guards()),
    }


def config_ladders(names, build_fn) -> list:
    """One ladder per config name: `build_fn(rungs, guards)` returns a `MappingBuild`
    (builds with equal settings are made once)."""
    if len(names) > _MAX_CFG:
        raise ValueError(f"at most {_MAX_CFG} configs")
    cfgs = sizing_configs()
    unknown = [n for n in names if n not in cfgs]
    if unknown:
        raise ValueError(f"unknown configs {unknown}; known: {sorted(cfgs)}")
    memo: dict = {}
    out = []
    for n in names:
        rungs, guards = cfgs[n]
        key = (repr(rungs), repr(guards))
        if key not in memo:
            memo[key] = build_fn(rungs, guards)
        out.append(memo[key].ladder)
    return out


def _num(term: str) -> int:
    prefix, _, num = str(term).partition(":")
    if prefix != "MONDO" or not num.isdigit() or int(num) >= _TERM:
        raise ValueError(f"unexpected Mondo id {term!r}")
    return int(num)


def config_links(ladders) -> pd.DataFrame:
    """The Mondo-axis links of every config, merged: `(concept_id, target, step, mask)`,
    target the Mondo number, mask the configs (bit i = ladders[i]) that have the link.
    Source-keyed links are step 1, standard-keyed steps 2 and 4. HPO links are left out:
    the HPO rung matters to labels only by what it keeps out of the climb, which the
    ladders already encode."""
    from aou_mondo.counting import link_rows
    masks: dict = {}
    for i, lad in enumerate(ladders):
        lr = link_rows(lad)
        lr = lr[lr["axis"] == "mondo"]
        for c, t, st in zip(lr["concept_id"], lr["target"], lr["step"]):
            k = (int(c), _num(t), int(st))
            masks[k] = masks.get(k, 0) | (1 << i)
    # the SQL gives source precedence by one shared set of source keys: every config
    # with the source rung must have the same source links
    smask = source_mask(ladders)
    odd = {m for (_c, _t, st), m in masks.items() if st == 1 and m != smask}
    if odd:
        raise ValueError("configs with the source rung differ in their source links")
    rows = [(c, t, st, m) for (c, t, st), m in sorted(masks.items())]
    return pd.DataFrame(rows, columns=["concept_id", "target", "step", "mask"]).astype("int64")


def source_mask(ladders) -> int:
    """The configs with the source-exact rung: for them a row whose source concept is a
    source key resolves by source alone (its standard links do not apply)."""
    return sum(1 << i for i, lad in enumerate(ladders) if lad.rungs.source_exact)


def closure_pairs(targets, parent_adj) -> pd.DataFrame:
    """`(term, anc)` Mondo numbers: every target with itself and each of its Mondo
    ancestors (is-a closure), the support a DAG-gated fit counts at a node."""
    from aou_mondo.graph import AncestorMemo
    memo = AncestorMemo(parent_adj)
    rows = set()
    for t in sorted({str(x) for x in targets}):
        rows.add((_num(t), _num(t)))
        for a in memo.strict(t):
            if str(a).startswith("MONDO:"):
                rows.add((_num(t), _num(a)))
    return pd.DataFrame(sorted(rows), columns=["term", "anc"]).astype("int64")


def pack_config_links(links: pd.DataFrame) -> list[int]:
    """One INT64 per link: `(((concept_id << 24) + target) * 4 + step - 1) * 16 + mask`."""
    out = []
    for c, t, st, m in zip(links["concept_id"], links["target"], links["step"],
                           links["mask"]):
        c, t, st, m = int(c), int(t), int(st), int(m)
        if not (0 <= c < 2 ** 32 and 0 <= t < _TERM and 1 <= st <= 4 and 0 < m < 16):
            raise ValueError(f"link out of packing range: {(c, t, st, m)}")
        out.append((((c << 24) + t) * 4 + st - 1) * 16 + m)
    return out


def pack_closure(clo: pd.DataFrame) -> list[int]:
    return [int(t) * _TERM + int(a) for t, a in zip(clo["term"], clo["anc"])]


# Placeholders: {t:condition_occurrence}; {t:cfg_links} (concept_id, target, step, mask);
# {t:closure} (term, anc); {t:cfgs} (cfg); {srcmask}; {sample}.
LABEL_SQL = """
WITH cond AS (
  SELECT DISTINCT person_id, condition_source_concept_id AS src,
         condition_concept_id AS std
  FROM {t:condition_occurrence}
  WHERE (condition_source_concept_id IS NOT NULL OR condition_concept_id IS NOT NULL)
        {sample}),
links AS (SELECT concept_id, target, step, mask FROM {t:cfg_links}),
src_ids AS (SELECT DISTINCT concept_id FROM links WHERE step = 1),
hits AS (
  SELECT c.person_id, l.target, l.step, l.mask
  FROM cond c JOIN links l ON l.concept_id = c.src AND l.step = 1
  UNION ALL
  SELECT c.person_id, l.target, l.step,
         CASE WHEN x.concept_id IS NULL THEN l.mask ELSE l.mask & ~{srcmask} END AS mask
  FROM cond c
  LEFT JOIN src_ids x ON x.concept_id = c.src
  JOIN links l ON l.concept_id = c.std AND l.step > 1),
lab AS (
  SELECT h.person_id, g.cfg, h.target, MIN(h.step) AS bs
  FROM hits h JOIN {t:cfgs} g ON ((h.mask >> g.cfg) & 1) = 1
  GROUP BY h.person_id, g.cfg, h.target),
clo AS (SELECT term, anc FROM {t:closure}),
sup AS (
  SELECT l.cfg, c.anc AS node, l.person_id, MIN(l.bs) AS bs
  FROM lab l JOIN clo c ON c.term = l.target
  GROUP BY l.cfg, c.anc, l.person_id),
per AS (
  SELECT cfg, person_id, COUNT(*) AS nlab,
         SUM(CASE WHEN bs <= 2 THEN 1 ELSE 0 END) AS nexact
  FROM lab GROUP BY cfg, person_id),
pat AS (
  SELECT person_id, BIT_OR(1 << cfg) AS pm,
         BIT_OR(CASE WHEN nexact > 0 THEN 1 << cfg ELSE 0 END) AS pe
  FROM per GROUP BY person_id),
lab2 AS (
  SELECT person_id, target, BIT_OR(1 << cfg) AS m FROM lab GROUP BY person_id, target),
pairs AS (
  SELECT a.cfg AS i, b.cfg AS j FROM {t:cfgs} a JOIN {t:cfgs} b ON a.cfg < b.cfg),
diff AS (
  SELECT p.i, p.j, l.person_id, (l.m >> p.i) & 1 AS in_i, (l.m >> p.j) & 1 AS in_j
  FROM lab2 l CROSS JOIN pairs p
  WHERE ((l.m >> p.i) & 1) <> ((l.m >> p.j) & 1))
SELECT 'node' AS kind, cfg AS a, node AS b, COUNT(*) AS n,
       SUM(CASE WHEN bs <= 2 THEN 1 ELSE 0 END) AS n2, CAST(NULL AS BIGINT) AS n3
FROM sup GROUP BY cfg, node
UNION ALL
SELECT 'self', cfg, target, COUNT(*), SUM(CASE WHEN bs <= 2 THEN 1 ELSE 0 END), NULL
FROM lab GROUP BY cfg, target
UNION ALL
SELECT 'nlab', cfg, LEAST(nlab, {cap}), COUNT(*), NULL, NULL
FROM per GROUP BY cfg, LEAST(nlab, {cap})
UNION ALL
SELECT 'nexact', cfg, LEAST(nexact, {cap}), COUNT(*), NULL, NULL
FROM per GROUP BY cfg, LEAST(nexact, {cap})
UNION ALL
SELECT 'pat', pm, pe, COUNT(*), NULL, NULL FROM pat GROUP BY pm, pe
UNION ALL
SELECT 'chg', i, j, COUNT(DISTINCT person_id), SUM(in_i), SUM(in_j) FROM diff GROUP BY i, j
UNION ALL
SELECT 'coded', NULL, NULL, COUNT(DISTINCT person_id), NULL, NULL FROM cond
"""


def label_sql(srcmask: int, sample_pct: int | None = None) -> str:
    from aou_mondo.counting import sample_clause
    return (LABEL_SQL.replace("{srcmask}", str(int(srcmask)))
            .replace("{cap}", str(NLAB_CAP))
            .replace("{sample}", sample_clause(sample_pct)))


def tidy(long: pd.DataFrame) -> pd.DataFrame:
    """The SQL's long result with integer columns and a stable order."""
    df = long.copy()
    for c in ("a", "b", "n", "n2", "n3"):
        df[c] = df[c].astype("Int64")
    return df.sort_values(["kind", "a", "b"], na_position="first").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Pandas reference                                                             #
# --------------------------------------------------------------------------- #
def reference_rows(cond: pd.DataFrame, links: pd.DataFrame, clo: pd.DataFrame,
                   ncfg: int, srcmask: int) -> pd.DataFrame:
    """What `tidy(LABEL_SQL result)` must equal, row by row in pandas."""
    c = cond.rename(columns={"condition_source_concept_id": "src",
                             "condition_concept_id": "std"})
    c = c[c["src"].notna() | c["std"].notna()].drop_duplicates()
    src_l = links[links["step"] == 1]
    std_l = links[links["step"] > 1]
    src_ids = set(src_l["concept_id"])
    hits = []
    for p, s, d in zip(c["person_id"], c["src"], c["std"]):
        s = None if pd.isna(s) else int(s)
        d = None if pd.isna(d) else int(d)
        if s is not None:
            hits += [(p, t, st, m) for t, st, m in
                     src_l.loc[src_l["concept_id"] == s, ["target", "step", "mask"]].values]
        if d is not None:
            for t, st, m in std_l.loc[std_l["concept_id"] == d,
                                      ["target", "step", "mask"]].values:
                hits.append((p, t, st, m & ~srcmask if s in src_ids else m))
    lab: dict = {}
    for p, t, st, m in hits:
        for g in range(ncfg):
            if (int(m) >> g) & 1:
                k = (p, g, int(t))
                lab[k] = min(lab.get(k, 9), int(st))
    anc_of: dict = {}
    for t, a in zip(clo["term"], clo["anc"]):
        anc_of.setdefault(int(t), []).append(int(a))
    sup: dict = {}
    for (p, g, t), b in lab.items():
        for a in anc_of.get(t, ()):
            k = (g, a, p)
            sup[k] = min(sup.get(k, 9), b)
    rows = []

    def agg(d, key):
        out: dict = {}
        for k, b in d.items():
            kk = key(k)
            n, n2 = out.get(kk, (0, 0))
            out[kk] = (n + 1, n2 + (1 if b <= 2 else 0))
        return out
    for (g, a), (n, n2) in agg(sup, lambda k: (k[0], k[1])).items():
        rows.append(("node", g, a, n, n2, None))
    for (g, t), (n, n2) in agg(lab, lambda k: (k[1], k[2])).items():
        rows.append(("self", g, t, n, n2, None))
    per: dict = {}
    for (p, g, _t), b in lab.items():
        nl, ne = per.get((g, p), (0, 0))
        per[(g, p)] = (nl + 1, ne + (1 if b <= 2 else 0))
    for kind, idx in (("nlab", 0), ("nexact", 1)):
        cnt: dict = {}
        for (g, _p), v in per.items():
            k = (g, min(v[idx], NLAB_CAP))
            cnt[k] = cnt.get(k, 0) + 1
        rows += [(kind, g, k, n, None, None) for (g, k), n in cnt.items()]
    pm: dict = {}
    for (g, p), (_nl, ne) in per.items():
        a, e = pm.get(p, (0, 0))
        pm[p] = (a | (1 << g), e | ((1 << g) if ne > 0 else 0))
    cnt = {}
    for v in pm.values():
        cnt[v] = cnt.get(v, 0) + 1
    rows += [("pat", a, e, n, None, None) for (a, e), n in cnt.items()]
    m2: dict = {}
    for (p, g, t) in lab:
        m2[(p, t)] = m2.get((p, t), 0) | (1 << g)
    for i in range(ncfg):
        for j in range(i + 1, ncfg):
            ps, oi, oj = set(), 0, 0
            for (p, _t), m in m2.items():
                bi, bj = (m >> i) & 1, (m >> j) & 1
                if bi != bj:
                    ps.add(p)
                    oi += bi
                    oj += bj
            if ps:
                rows.append(("chg", i, j, len(ps), oi, oj))
    rows.append(("coded", None, None, int(c["person_id"].nunique()), None, None))
    return tidy(pd.DataFrame(rows, columns=["kind", "a", "b", "n", "n2", "n3"]))


# --------------------------------------------------------------------------- #
# Summary (pooled figures and counts of nodes)                                 #
# --------------------------------------------------------------------------- #
def summarize(rows: pd.DataFrame, names, *, thresholds=(100,), min_cell: int = 20) -> dict:
    """Pooled figures per config and per config pair from `tidy` rows. Person counts are
    returned raw here; `summary_safe` floors them before anything is written or printed.
    Node figures are counts of nodes."""
    k = rows["kind"]
    node = rows[k == "node"]
    out: dict = {"configs": list(names), "thresholds": list(thresholds), "per_config": {},
                 "pairs": {}, "persons_coded": int(rows.loc[k == "coded", "n"].sum())}
    pat = rows[k == "pat"]
    for g, name in enumerate(names):
        nd = node[node["a"] == g]
        sf = rows[(k == "self") & (rows["a"] == g)]
        nl = rows[(k == "nlab") & (rows["a"] == g)]
        ne = rows[(k == "nexact") & (rows["a"] == g)]
        labelled = int(pat.loc[_bit(pat["a"], g), "n"].sum())
        exact_lab = int(pat.loc[_bit(pat["b"], g), "n"].sum())
        tot_l = int((nl["b"] * nl["n"]).sum())
        tot_e = int((ne["b"] * ne["n"]).sum())
        cfg = {"persons_labelled": labelled, "persons_exact_labelled": exact_lab,
               "labels": tot_l, "exact_labels": tot_e,
               "labels_per_labelled_person": round(tot_l / labelled, 2) if labelled else 0,
               "median_labels": _median(nl), "terms_labelled": int(len(sf)),
               "climbed_label_share": round(1 - tot_e / tot_l, 4) if tot_l else 0,
               "by_threshold": {}}
        for T in thresholds:
            kept = nd[nd["n"] >= T]
            kept_x = nd[nd["n2"] >= T]
            n_all, n_ex = int(kept["n"].sum()), int(kept["n2"].sum())
            share = 1 - kept["n2"] / kept["n"]
            cfg["by_threshold"][str(T)] = {
                "nodes_supported": int(len(kept)),
                "nodes_supported_exact_only": int(len(kept_x)),
                "nodes_supported_only_with_climbed": int(len(kept) - len(kept_x)),
                "pooled_climbed_only_support_share": round(1 - n_ex / n_all, 4) if n_all
                else 0,
                "nodes_climbed_only_share_over_50pct": int((share > 0.5).sum()),
                "nodes_climbed_only_share_over_90pct": int((share > 0.9).sum()),
                # node ids only (no counts): for review by name
                "ids_climbed_only_share_over_90pct": [
                    f"MONDO:{int(x):07d}" for x in sorted(kept.loc[share > 0.9, "b"])],
                "ids_supported_only_with_climbed": [
                    f"MONDO:{int(x):07d}" for x in
                    sorted(set(kept["b"].astype(int)) - set(kept_x["b"].astype(int)))],
            }
        out["per_config"][name] = cfg
    sup = {g: {T: set(node[(node["a"] == g) & (node["n"] >= T)]["b"].astype(int))
               for T in thresholds} for g in range(len(names))}
    chg = rows[k == "chg"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = chg[(chg["a"] == i) & (chg["b"] == j)]
            li = int(pat.loc[_bit(pat["a"], i) & ~_bit(pat["a"], j), "n"].sum())
            lj = int(pat.loc[_bit(pat["a"], j) & ~_bit(pat["a"], i), "n"].sum())
            pair = {"persons_label_set_differs": int(r["n"].sum()),
                    "labels_only_in_first": int(r["n2"].sum()),
                    "labels_only_in_second": int(r["n3"].sum()),
                    "persons_labelled_only_in_first": li,
                    "persons_labelled_only_in_second": lj, "by_threshold": {}}
            for T in thresholds:
                a, b = sup[i][T], sup[j][T]
                pair["by_threshold"][str(T)] = {
                    "nodes_only_in_first": len(a - b), "nodes_only_in_second": len(b - a),
                    "ids_only_in_first": [f"MONDO:{x:07d}" for x in sorted(a - b)],
                    "ids_only_in_second": [f"MONDO:{x:07d}" for x in sorted(b - a)]}
            out["pairs"][f"{names[i]} vs {names[j]}"] = pair
    return out


def _bit(series: pd.Series, g: int) -> pd.Series:
    """Bit g of an integer column, as a boolean Series."""
    import numpy as np
    return pd.Series((np.asarray(series, dtype="int64") >> g) & 1 == 1, index=series.index)


def _median(hist: pd.DataFrame):
    """Median of a (k = b, persons = n) histogram, or None when empty."""
    if hist.empty:
        return None
    h = hist.sort_values("b")
    half = h["n"].sum() / 2
    acc = 0
    for kk, n in zip(h["b"], h["n"]):
        acc += n
        if acc >= half:
            return int(kk)
    return int(h["b"].iloc[-1])


_PERSON_KEYS = ("persons_coded", "persons_labelled", "persons_exact_labelled",
                "persons_label_set_differs", "persons_labelled_only_in_first",
                "persons_labelled_only_in_second")


def summary_safe(summary: dict, min_cell: int = 20) -> dict:
    """The summary with every person count at or under the floor shown as `≤floor`
    (`disclosure.suppress_count`). Label totals are person-label sums; they are floored
    too. Counts of nodes and shares of pooled sums stay."""
    from aou_mondo.disclosure import suppress_count

    def walk(d):
        out = {}
        for key, v in d.items():
            if isinstance(v, dict):
                out[key] = walk(v)
            elif key in _PERSON_KEYS or key in ("labels", "exact_labels",
                                                "labels_only_in_first",
                                                "labels_only_in_second"):
                out[key] = suppress_count(int(v), min_cell)
            else:
                out[key] = v
        return out
    return walk(summary)


def node_table(rows: pd.DataFrame, names, label_of, *, min_cell: int = 20) -> pd.DataFrame:
    """Per-node support per config (WORKBENCH ONLY: per-node person counts), floored:
    a count at or under the floor is shown as `≤floor`."""
    from aou_mondo.disclosure import suppress_count
    node = rows[rows["kind"] == "node"]
    wide = {}
    for g, name in enumerate(names):
        for nd, n, n2 in node[node["a"] == g][["b", "n", "n2"]].itertuples(index=False):
            ent = wide.setdefault(int(nd), {})
            ent[f"{name}_n"] = suppress_count(int(n), min_cell)
            ent[f"{name}_n_exact"] = suppress_count(int(n2), min_cell)
    out = pd.DataFrame([{"mondo_id": f"MONDO:{nd:07d}",
                         "label": label_of.get(f"MONDO:{nd:07d}", ""), **v}
                        for nd, v in sorted(wide.items())])
    return out


# --------------------------------------------------------------------------- #
# What the HPO rung claims (vocabulary only)                                   #
# --------------------------------------------------------------------------- #
HPO_CLAIM_COLUMNS = ["concept_id", "hp_ids", "climb_level", "mondo_id", "mondo_internal"]


def hpo_claim_rows(plain_ladder, hpo_ladder, child_adj) -> pd.DataFrame:
    """The codes the HPO rung takes out of the climb: standard concepts that climb in
    `plain_ladder` (no HPO rung) and have an exact HPO term in `hpo_ladder`. One row per
    (code, Mondo term it climbed to): the HPO term(s), the SNOMED separation of the climb
    (1 = the term's concept is the code's immediate SNOMED parent), and whether the term
    has Mondo children (a grouping term) or not. Vocabulary only: no patient data."""
    rows = []
    for c in sorted(set(plain_ladder.climbed) & set(hpo_ladder.hpo_exact)):
        lev = plain_ladder.climb_via.get(c, (None, []))[0]
        hp = " ".join(sorted(hpo_ladder.hpo_exact[c]))
        for t in plain_ladder.climbed[c]:
            rows.append((int(c), hp, lev, str(t), bool(child_adj.get(str(t)))))
    return pd.DataFrame(rows, columns=HPO_CLAIM_COLUMNS)


def hpo_claim_summary(claims: pd.DataFrame) -> dict:
    """Counts of codes (not persons) by climb level and by target kind."""
    codes = claims.drop_duplicates("concept_id")
    by_level = codes["climb_level"].value_counts().sort_index()
    out = {"codes": int(len(codes)), "code_term_pairs": int(len(claims)),
           "codes_by_climb_level": {str(int(k)): int(v) for k, v in by_level.items()},
           "pairs_by_level_and_target": {}}
    for (lv, internal), g in claims.groupby(["climb_level", "mondo_internal"]):
        key = f"level {int(lv)} -> {'grouping' if internal else 'leaf'} term"
        out["pairs_by_level_and_target"][key] = int(len(g))
    return out
