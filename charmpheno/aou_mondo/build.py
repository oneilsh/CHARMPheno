"""Build the guarded code ladder from a Mondo release and an OMOP vocabulary.

  1. `same_as` xrefs of the disease nodes (`omop_mapping.source_xrefs`), minus the
     curated exclusions;                                          -> rung 1 (source-exact)
  2. the mondo2omop port (`same_as` -> concept -> Maps to -> standard Condition), minus
     the xref exclusions, the curated 'Maps to' exclusions and the multi-map guard, and
     scored (flagged) by the hierarchy-consistency test;
                                                                  -> rung 2 (standard-exact)
  3. HPO xrefs (an SSSOM set) on standard SNOMED concepts with no exact term;
                                                                  -> rung 3 (HPO-exact)
  4. the nearest mapped standard ancestors of every other concept in the climb's
     universe, tie-reduced to the most specific Mondo terms.      -> rung 4 (climb)

Ported from the Spark build `build_mondo_native_fit_inputs`
(`charmpheno:claude/dismech-ribbon:charmpheno/charmpheno/mondo/native_dag.py`, commit
f1eaa28) and the `source_climb` branch of
`charmpheno:main:analysis/cloud/mondo_usage_cloud.py` (commit 7f7883c), with Spark
replaced by `aou_mondo.vocab` (ADR 2026-12-14-bigquery-and-pandas-not-spark).

Guard order (guards-v5): xref exclusions; hierarchy scores, computed on the mapping
before the curated link exclusions so a score does not depend on the review; curated
'Maps to' exclusions; subtype capture (since guards-v4); multi-map guard; most-specific
terms at both exact rungs (since guards-v5). Through guards-v2 (CHARMPheno's order) the
hierarchy test dropped rows at that point; since guards-v3 it flags them
(`Guards.hierarchy_mode`, ADR 2026-12-14-hierarchy-test-flags-not-drops), and the links
reviewed as wrong are dropped by `guards.EXCLUDED_MAPS_TO`.

Every guard drop is logged in `MappingBuild.guard_log` (one row per dropped mapping
row), so a guards-off and a guards-on build can be compared term by term. Every flag is
in `MappingBuild.flags` (one row per scored mapping row), and the surviving flagged
links carry their score and review state into the ladder tables. The report carries
counts of codes and terms only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from aou_mondo import guards as G
from aou_mondo.identity import GUARD_VERSION, PACKAGE_VERSION, MappingIdentity
from aou_mondo.ladder import CodeLadder, Rungs, reduce_tie_map
from aou_mondo.omop_mapping import XREF_VOCABULARIES, build_mondo_to_omop, source_xrefs


HIERARCHY_MODES = ("flag", "drop")


@dataclass(frozen=True)
class Guards:
    """Which guards run. `hierarchy_mode` "flag" (the default since guards-v3) scores
    links and drops nothing; "drop" is the guards-v1/v2 behavior, kept for comparison
    (ADR 2026-12-14-hierarchy-test-flags-not-drops)."""
    excluded_xrefs: bool = True
    hierarchy: bool = True
    excluded_maps_to: bool = True
    multimap: bool = True
    hierarchy_mode: str = "flag"
    # guards-v4: `guards.subtype_capture_rows` (report 2026-12-15-subtype-capture-links)
    subtype_capture: bool = True
    # guards-v5: `guards.nested_term_pairs` at steps 1 and 2 (no code keeps a term's ancestor)
    most_specific: bool = True
    hierarchy_min_unrelated: int = G.HIERARCHY_MIN_UNRELATED

    def __post_init__(self):
        if self.hierarchy_mode not in HIERARCHY_MODES:
            raise ValueError(f"hierarchy_mode must be one of {HIERARCHY_MODES}")

    def names(self) -> tuple[str, ...]:
        """For the identity tuple, e.g. ("excluded_xrefs", "hierarchy-flag",
        "excluded_maps_to", "multimap")."""
        on = []
        if self.excluded_xrefs:
            on.append("excluded_xrefs")
        if self.hierarchy:
            h = f"hierarchy-{self.hierarchy_mode}"
            if self.hierarchy_min_unrelated != G.HIERARCHY_MIN_UNRELATED:
                h += f"@{self.hierarchy_min_unrelated}"
            on.append(h)
        if self.excluded_maps_to:
            on.append("excluded_maps_to")
        if self.multimap:
            on.append("multimap")
        if self.subtype_capture:
            on.append("subtype_capture")
        if self.most_specific:
            on.append("most_specific")
        return tuple(on)


GUARDS_OFF = Guards(excluded_xrefs=False, hierarchy=False, excluded_maps_to=False,
                    multimap=False, subtype_capture=False, most_specific=False)

GUARD_LOG_COLUMNS = ["guard", "mondo_id", "source_vocabulary_id", "source_concept_id",
                     "source_concept_code", "standard_concept_id", "detail", "mondo_label",
                     "standard_concept_name"]

FLAG_COLUMNS = ["mondo_id", "mondo_label", "source_vocabulary_id", "source_concept_id",
                "source_concept_code", "standard_concept_id", "standard_concept_name",
                "n_unrelated", "level", "snomed_twin", "review", "source_concept_name",
                "unrelated_terms", "unrelated_labels"]
# how many of the terms behind a score a flag row lists: `unrelated_terms` (space-separated
# ids) and `unrelated_labels` (their Mondo labels, joined by " | ")
UNRELATED_EXAMPLES = 25

# One build per guard alone, for attributing each code's change to a guard (handoff §7.1),
# plus the guards-v2 behavior, to compare the release against (guards-v3: the two differ
# only by the 6 reviewed-and-kept links, and any flagged link the review did not cover).
_ALONE = dict(excluded_xrefs=False, hierarchy=False, excluded_maps_to=False,
              multimap=False, subtype_capture=False, most_specific=False)
GUARD_SETTINGS = {
    "guards_off": GUARDS_OFF,
    "only_excluded_xrefs": Guards(**{**_ALONE, "excluded_xrefs": True}),
    "only_hierarchy_drop": Guards(**{**_ALONE, "hierarchy": True}, hierarchy_mode="drop"),
    "only_excluded_maps_to": Guards(**{**_ALONE, "excluded_maps_to": True}),
    "only_multimap": Guards(**{**_ALONE, "multimap": True}),
    "only_subtype_capture": Guards(**{**_ALONE, "subtype_capture": True}),
    "only_most_specific": Guards(**{**_ALONE, "most_specific": True}),
    "guards_v2_equivalent": Guards(excluded_maps_to=False, hierarchy_mode="drop",
                                   subtype_capture=False, most_specific=False),
    "guards_v3_equivalent": Guards(subtype_capture=False, most_specific=False),
    "guards_v4_equivalent": Guards(most_specific=False),
    "guards_on": Guards(),
}
# Extra comparisons beyond each setting vs guards_off: (before, after).
GUARD_COMPARISONS = [("guards_v2_equivalent", "guards_on"),
                     ("guards_v3_equivalent", "guards_on"),
                     ("guards_v4_equivalent", "guards_on")]


@dataclass
class MappingBuild:
    ladder: CodeLadder
    mapping: pd.DataFrame          # the guarded mondo2omop rows (rung 2's source)
    source_xrefs: pd.DataFrame     # mondo_id, vocabulary_id, concept_code, concept_id
    guard_log: pd.DataFrame        # GUARD_LOG_COLUMNS
    identity: MappingIdentity
    flags: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=FLAG_COLUMNS))
    report: dict = field(default_factory=dict)


def build_mapping(mondo, vocab, *, rungs: Rungs = Rungs(), guards: Guards = Guards(),
                  hpo_sssom: pd.DataFrame | None = None, hpo_first_only: bool = False,
                  climb_universe=None, excluded_maps_to=None,
                  reviewed_keep_maps_to=None) -> MappingBuild:
    """The guarded ladder for `mondo` (`ontology.MondoRelease`) over `vocab`
    (`vocab.VocabSource`).

    `hpo_sssom` is required when `rungs.hpo_exact` is on. `climb_universe` bounds which
    standard concepts are climbed (None = every standard Condition concept; see
    `VocabSource.nearest_mapped_ancestors`); it does not change any code's resolution,
    only which codes appear in the table.

    `excluded_maps_to` / `reviewed_keep_maps_to` default to the curated
    `guards.EXCLUDED_MAPS_TO` / `guards.REVIEWED_KEEP_MAPS_TO`; tests pass their own."""
    excluded_maps_to = (G.EXCLUDED_MAPS_TO if excluded_maps_to is None
                        else frozenset(excluded_maps_to))
    reviewed_keep_maps_to = (G.REVIEWED_KEEP_MAPS_TO if reviewed_keep_maps_to is None
                             else frozenset(reviewed_keep_maps_to))
    if rungs.hpo_exact and hpo_sssom is None:
        raise ValueError("rungs.hpo_exact needs an hpo_sssom mapping set")
    nodes, edges, parent_adj = mondo.nodes_df, mondo.edges_df, mondo.parent_adj
    log: list[tuple] = []
    report: dict = {"mondo_version": mondo.version}

    # --- 1. same_as xrefs and the source-exact rung -------------------------------
    concept = vocab.concepts(XREF_VOCABULARIES)
    concept = concept.astype({"concept_id": "int64", "concept_code": str})
    same_as = source_xrefs(mondo_edges_df=edges, mondo_nodes_df=nodes)
    report["n_same_as_xrefs"] = len(same_as)
    if guards.excluded_xrefs:
        bad = same_as[[(str(m), str(v), str(c)) in G.EXCLUDED_MONDO_XREFS for m, v, c in
                       zip(same_as["mondo_id"], same_as["vocabulary_id"],
                           same_as["concept_code"])]]
        same_as, n = G.drop_excluded_xrefs(same_as)
        report["n_xref_excluded"] = int(n)
        log += [("excluded_xrefs", m, v, None, c, None, "curated wrong xref")
                for m, v, c in zip(bad["mondo_id"], bad["vocabulary_id"],
                                   bad["concept_code"])]
    src = same_as.merge(concept[["concept_id", "vocabulary_id", "concept_code"]],
                        on=["concept_code", "vocabulary_id"], how="inner")
    source_exact: dict = {}
    for cid, mid in zip(src["concept_id"], src["mondo_id"]):
        source_exact.setdefault(int(cid), set()).add(str(mid))
    report["n_source_exact_codes"] = len(source_exact)

    # --- 2. mondo2omop, guarded ----------------------------------------------------
    cr = vocab.maps_to(sorted(source_exact))
    mapping = build_mondo_to_omop(mondo_edges_df=edges, mondo_nodes_df=nodes,
                                  concept_df=concept, concept_relationship_df=cr)
    mapping = mapping.astype({"concept_id": "int64", "standard_concept_id": "int64"})
    report["n_exact_rows_unguarded"] = len(mapping)
    if guards.excluded_xrefs:
        # build_mondo_to_omop re-derives same_as from the nodes, so the exclusions are
        # applied to its rows too (logged once, above).
        mapping, _ = G.drop_excluded_xrefs(mapping)

    flags, unrelated_of = [], {}
    if guards.hierarchy:
        mapping, flags, unrelated_of = _hierarchy_guard(
            mapping, vocab, parent_adj, guards, log, report,
            excluded_maps_to, reviewed_keep_maps_to)
    if guards.excluded_maps_to:
        mapping, bad = G.drop_excluded_maps_to(mapping, excluded_maps_to)
        report["n_maps_to_excluded"] = len(bad)
        report["n_maps_to_excluded_terms"] = int(bad["mondo_id"].nunique())
        log += [("excluded_maps_to", m, v, int(sc), c, int(tc), "curated wrong Maps to")
                for m, v, sc, c, tc in zip(bad["mondo_id"], bad["vocabulary_id"],
                                           bad["concept_id"], bad["concept_code"],
                                           bad["standard_concept_id"])]
    if guards.subtype_capture:
        kept, dropped, captured = G.subtype_capture_rows(
            zip(mapping["mondo_id"], mapping["vocabulary_id"], mapping["concept_id"],
                mapping["standard_concept_id"]), parent_adj)
        bad = {(m, sc, tc) for m, _v, sc, tc in dropped}
        hit = mapping[[(str(m), int(sc), int(tc)) in bad for m, sc, tc in
                       zip(mapping["mondo_id"], mapping["concept_id"],
                           mapping["standard_concept_id"])]]
        log += [("subtype_capture", m, v, int(sc), c, int(tc),
                 f"general concept of ancestor {captured[(str(m), int(tc))]}")
                for m, v, sc, c, tc in zip(hit["mondo_id"], hit["vocabulary_id"],
                                           hit["concept_id"], hit["concept_code"],
                                           hit["standard_concept_id"])]
        mapping = mapping[[(str(m), int(sc), int(tc)) not in bad for m, sc, tc in
                           zip(mapping["mondo_id"], mapping["concept_id"],
                               mapping["standard_concept_id"])]]
        report["n_subtype_capture_links"] = len(captured)
    if guards.multimap:
        mapping = _multimap_guard(mapping, vocab, parent_adj, log, report)
    if guards.most_specific:
        mapping, source_exact = _most_specific_guard(mapping, source_exact, src,
                                                     parent_adj, log, report)

    standard_exact: dict = {}
    for c, m in zip(mapping["standard_concept_id"], mapping["mondo_id"]):
        standard_exact.setdefault(int(c), set()).add(str(m))
    report["n_standard_exact_codes"] = len(standard_exact)

    # --- 3. HPO-exact --------------------------------------------------------------
    hpo_exact: dict = {}
    hpo_version = None
    if rungs.hpo_exact:
        from aou_mondo.hpo import hpo_by_code, sssom_version
        hpo_version = sssom_version(hpo_sssom)
        by_code = hpo_by_code(hpo_sssom, vocabulary="SNOMED", first_only=hpo_first_only)
        sn = concept[(concept["vocabulary_id"] == "SNOMED")
                     & (concept["standard_concept"] == "S")]
        for cid, code in zip(sn["concept_id"], sn["concept_code"]):
            if code in by_code and int(cid) not in standard_exact:
                hpo_exact[int(cid)] = set(by_code[code])
        report["n_hpo_sssom_snomed_codes"] = len(by_code)
        report["n_hpo_exact_codes"] = len(hpo_exact)

    # --- 4. the climb -----------------------------------------------------------------
    climbed: dict = {}
    climb_via: dict = {}
    if rungs.climb:
        near = vocab.nearest_mapped_ancestors(
            sorted(standard_exact), sorted(set(standard_exact) | set(hpo_exact)),
            universe=climb_universe)
        for d, a, lv in zip(near["descendant_concept_id"], near["ancestor_concept_id"],
                            near["levels"]):
            ent = climb_via.setdefault(int(d), (int(lv), []))
            ent[1].append(int(a))
        climb_via = {d: (lv, sorted(a)) for d, (lv, a) in climb_via.items()}
        pairs = [(d, m) for d, (_lv, ancs) in climb_via.items()
                 for a in ancs for m in standard_exact.get(a, ())]
        climbed = {d: ts for d, ts in reduce_tie_map(pairs, parent_adj).items() if ts}
        if rungs.climb_disorders_only and climbed:
            from aou_mondo.ladder import SNOMED_DISEASE
            dis = vocab.ancestor_pairs([SNOMED_DISEASE], sorted(climbed))
            disorders = {int(x) for x in dis["descendant_concept_id"]}
            report["n_climb_findings_dropped"] = len(set(climbed) - disorders)
            climbed = {d: ts for d, ts in climbed.items() if d in disorders}
            climb_via = {d: v for d, v in climb_via.items() if d in disorders}
        report["n_climbed_codes"] = len(climbed)
        report["n_climb_orthogonal_ties"] = sum(1 for ts in climbed.values() if len(ts) > 1)

    cname = dict(zip(concept["concept_id"].astype(int), concept["concept_name"]))
    log = [r + (mondo.label_of.get(str(r[1])),
                cname.get(int(r[5])) if r[5] is not None else None) for r in log]
    if "snomed_suspects" in report:
        report["snomed_suspects"] = [
            {"mondo_id": m, "mondo_label": mondo.label_of.get(m), "standard_concept_id": t,
             "standard_concept_name": cname.get(int(t)), "n_unrelated": n}
            for m, t, n in report["snomed_suspects"]]

    def behind(m, tc):
        us = unrelated_of.get((m, tc), [])[:UNRELATED_EXAMPLES]
        return " ".join(us), " | ".join(str(mondo.label_of.get(u) or u) for u in us)
    flags_df = pd.DataFrame(
        [(m, mondo.label_of.get(m), v, sc, c, tc, cname.get(tc), n, lvl, tw, rv,
          cname.get(int(sc)), *behind(m, tc))
         for m, v, sc, c, tc, n, lvl, tw, rv in flags], columns=FLAG_COLUMNS)
    link_flags = _link_flags(flags_df, mapping)
    report["n_flagged_links_in_release"] = sum(
        1 for f in link_flags.values() if f[1] == "flag")
    report["flagged_links_in_release_by_review"] = _count_by(
        f[2] for f in link_flags.values() if f[1] == "flag")

    ladder = CodeLadder(rungs=rungs, source_exact=source_exact,
                        standard_exact=standard_exact, hpo_exact=hpo_exact,
                        climbed=climbed, climb_via=climb_via, link_flags=link_flags)
    identity = MappingIdentity(
        package_version=PACKAGE_VERSION, mondo_version=str(mondo.version),
        hpo_source_version=hpo_version, omop_vocabulary_version=str(vocab.version()),
        guard_version=GUARD_VERSION, rungs=rungs.names(), guards=guards.names())
    return MappingBuild(
        ladder=ladder, mapping=mapping,
        source_xrefs=src[["mondo_id", "vocabulary_id", "concept_code", "concept_id"]],
        guard_log=pd.DataFrame(log, columns=GUARD_LOG_COLUMNS), identity=identity,
        report=report, flags=flags_df)


def _count_by(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


# Review states, strongest first: when several source rows reach the same (term,
# standard concept) link, the link shows the strongest.
_REVIEW_RANK = {"declared": 0, "kept": 1, "pending": 2, "excluded": 3}


def _link_flags(flags_df, mapping) -> dict:
    """`{(standard_concept_id, mondo_id): (n_unrelated, level, review)}` for the flagged
    links that survive into the release (the guarded mapping), with the review state of
    the surviving source rows only."""
    alive = set(zip(mapping["mondo_id"].astype(str), mapping["concept_id"].astype(int),
                    mapping["standard_concept_id"].astype(int)))
    out: dict = {}
    for m, sc, tc, n, lvl, rv in zip(flags_df["mondo_id"], flags_df["source_concept_id"],
                                     flags_df["standard_concept_id"],
                                     flags_df["n_unrelated"], flags_df["level"],
                                     flags_df["review"]):
        if (str(m), int(sc), int(tc)) not in alive:
            continue
        k = (int(tc), str(m))
        if k not in out or _REVIEW_RANK[rv] < _REVIEW_RANK[out[k][2]]:
            out[k] = (int(n), lvl, rv)
    return out


def _hierarchy_guard(mapping, vocab, parent_adj, guards, log, report, excluded, kept):
    """Score every exact row (the hierarchy-consistency test); in "drop" mode also drop
    the non-SNOMED rows at or over the threshold (guards-v1/v2). Returns the mapping and
    the flag rows (n_unrelated >= HIERARCHY_NEAR_FLOOR), each
    (m, vocab, source id, source code, target, n, level, snomed_twin, review), and
    `{(m, target): [the Mondo terms behind the score]}` for the flagged pairs."""
    cand = sorted({int(x) for x in mapping["standard_concept_id"]})
    report["n_hierarchy_dropped"] = 0
    if not cand:
        return mapping, [], {}
    terms_of = {}
    for c, m in zip(mapping["standard_concept_id"], mapping["mondo_id"]):
        terms_of.setdefault(int(c), set()).add(str(m))
    pairs = vocab.ancestor_pairs(cand, sorted(terms_of))
    subsumed: dict = {}
    for a, d in zip(pairs["ancestor_concept_id"], pairs["descendant_concept_id"]):
        subsumed.setdefault(int(a), set()).update(terms_of.get(int(d), ()))
    rows = list(zip(mapping["mondo_id"], mapping["vocabulary_id"], mapping["concept_id"],
                    mapping["standard_concept_id"]))
    code_of = dict(zip(mapping["concept_id"].astype(int), mapping["concept_code"]))
    lo, hi = G.HIERARCHY_NEAR_FLOOR, guards.hierarchy_min_unrelated
    score = G.unrelated_counts([(m, tc) for m, _v, _sc, tc in rows], subsumed, parent_adj)
    snomed_links = {(str(m), int(tc)) for m, v, _sc, tc in rows if v == "SNOMED"}
    flags = []
    for m, v, sc, tc in sorted({(str(m), str(v), int(sc), int(tc)) for m, v, sc, tc in rows}):
        n = score[(m, tc)]
        if n >= lo:
            flags.append((m, v, sc, code_of.get(sc), tc, n,
                          "flag" if n >= hi else "near",
                          v != "SNOMED" and (m, tc) in snomed_links,
                          G.link_review(m, v, code_of.get(sc), tc,
                                        excluded=excluded, kept=kept)))
    memo = G.AncestorMemo(parent_adj)
    unrelated_of = {(f[0], f[4]): G.unrelated_terms(f[0], f[4], subsumed, parent_adj, memo)
                    for f in flags}
    fl = [f for f in flags if f[6] == "flag"]
    report["n_hierarchy_flagged_rows"] = len(fl)
    report["n_hierarchy_flagged_terms"] = len({f[0] for f in fl})
    report["n_hierarchy_near_rows"] = sum(1 for f in flags if f[6] == "near")
    report["hierarchy_flagged_by_review"] = _count_by(f[8] for f in fl)
    report["n_hierarchy_flagged_snomed_twin"] = sum(1 for f in fl if f[7])
    if guards.hierarchy_mode == "flag":
        return mapping, flags, unrelated_of

    res = G.overbroad_exact_rows(rows, subsumed, parent_adj, min_unrelated=hi)
    bad = {(m, sc, tc) for m, _v, sc, tc in res.dropped}
    log += [("hierarchy", m, v, sc, code_of.get(sc), tc,
             f"unrelated={res.near_counts.get((m, tc))}") for m, v, sc, tc in res.dropped]
    report["n_hierarchy_dropped"] = len(res.dropped)
    report["n_hierarchy_terms"] = len({m for m, *_ in res.dropped})
    report["n_hierarchy_near_kept"] = sum(
        1 for k, n in res.near_counts.items() if n < hi)
    report["hierarchy_snomed_suspects"] = len(res.snomed_suspects)
    report["snomed_suspects"] = sorted(
        ((m, t, n) for (m, t), n in res.snomed_suspects.items()), key=lambda x: -x[2])
    keep = [(str(m), int(sc), int(tc)) not in bad for m, sc, tc in
            zip(mapping["mondo_id"], mapping["concept_id"], mapping["standard_concept_id"])]
    return mapping[keep], flags, unrelated_of



def _most_specific_guard(mapping, source_exact, src, parent_adj, log, report):
    """guards-v5: drop, at both exact rungs, a term reached by a code together with one of
    its Mondo descendants (`guards.nested_term_pairs`). Logged per dropped row."""
    drop2 = G.nested_term_pairs(
        zip(mapping["standard_concept_id"].astype(int), mapping["mondo_id"].astype(str)),
        parent_adj)
    hit = [(int(tc), str(m)) in drop2 for tc, m in
           zip(mapping["standard_concept_id"], mapping["mondo_id"])]
    bad = mapping[hit]
    log += [("most_specific", m, v, int(sc), c, int(tc),
             f"step 2: ancestor of {drop2[(int(tc), str(m))]}")
            for m, v, sc, c, tc in zip(bad["mondo_id"], bad["vocabulary_id"],
                                       bad["concept_id"], bad["concept_code"],
                                       bad["standard_concept_id"])]
    mapping = mapping[[not h for h in hit]]
    drop1 = G.nested_term_pairs(((k, t) for k, ts in source_exact.items() for t in ts),
                                parent_adj)
    vocab_of = dict(zip(src["concept_id"].astype(int), src["vocabulary_id"]))
    code_of = dict(zip(src["concept_id"].astype(int), src["concept_code"]))
    log += [("most_specific", m, vocab_of.get(k), k, code_of.get(k), None,
             f"step 1: ancestor of {d}") for (k, m), d in sorted(drop1.items())]
    source_exact = {k: {t for t in ts if (k, t) not in drop1}
                    for k, ts in source_exact.items()}
    report["n_most_specific_standard_codes"] = len({k for k, _ in drop2})
    report["n_most_specific_standard_links"] = len(drop2)
    report["n_most_specific_source_codes"] = len({k for k, _ in drop1})
    return mapping, source_exact

def _multimap_guard(mapping, vocab, parent_adj, log, report):
    src_tg: dict = {}
    for sc, tc in zip(mapping["concept_id"], mapping["standard_concept_id"]):
        src_tg.setdefault(int(sc), set()).add(int(tc))
    multi = sorted({t for tg in src_tg.values() if len(tg) > 1 for t in tg})
    report["n_multimap_sources"] = sum(1 for tg in src_tg.values() if len(tg) > 1)
    report["n_multimap_dropped"] = 0
    if not multi:
        return mapping
    pairs = vocab.ancestor_pairs(multi, multi)
    terms_of: dict = {}
    for tc, m in zip(mapping["standard_concept_id"], mapping["mondo_id"]):
        terms_of.setdefault(int(tc), set()).add(str(m))
    _kept, dropped = G.drop_ancestor_multimap_targets(
        src_tg, zip(pairs["ancestor_concept_id"], pairs["descendant_concept_id"]),
        terms_of_target=terms_of, parent_adj=parent_adj)
    report["n_multimap_dropped"] = len(dropped)
    report["n_multimap_dropped_targets"] = len({t for _, t in dropped})
    bad = set(dropped)
    hit = mapping[[(int(sc), int(tc)) in bad for sc, tc in
                   zip(mapping["concept_id"], mapping["standard_concept_id"])]]
    log += [("multimap", m, v, int(sc), c, int(tc), "ancestor or shared-context target")
            for m, v, sc, c, tc in zip(hit["mondo_id"], hit["vocabulary_id"],
                                       hit["concept_id"], hit["concept_code"],
                                       hit["standard_concept_id"])]
    return mapping[[(int(sc), int(tc)) not in bad for sc, tc in
                    zip(mapping["concept_id"], mapping["standard_concept_id"])]]


def mapping_stats(build: MappingBuild, mondo) -> dict:
    """Vocabulary-only figures that describe a built mapping (counts of Mondo terms and
    concepts; no patient data): for the methods text and the explainer page."""
    from aou_mondo.omop_mapping import disease_nodes
    lad = build.ladder
    nodes = disease_nodes(mondo.nodes_df, mondo.child_adj)
    human = set(nodes["id"].astype(str))
    sub = nodes.get("subsets")
    rare = set() if sub is None else {
        str(i) for i, s in zip(nodes["id"], sub.fillna(""))
        if any(f in str(s).split("|") for f in ("rare", "gard_rare", "nord_rare",
                                                 "orphanet_rare", "inferred_rare",
                                                 "mondo_rare"))}
    t1 = {t for ts in lad.source_exact.values() for t in ts}
    t2 = {t for ts in lad.standard_exact.values() for t in ts}
    t4 = {t for ts in lad.climbed.values() for t in ts}
    reached = t1 | t2 | t4
    # one code -> several Mondo terms, per step: any, and "unrelated" (at least two
    # terms neither of which is a Mondo ancestor of the other)
    from aou_mondo.graph import AncestorMemo
    memo = AncestorMemo(mondo.parent_adj)

    def multi(table):
        n_any = n_unrel = 0
        for ts in table.values():
            ts = sorted(set(map(str, ts)))
            if len(ts) < 2:
                continue
            n_any += 1
            if any(not memo.comparable(a, b) for i, a in enumerate(ts) for b in ts[i + 1:]):
                n_unrel += 1
        return {"codes": len(table), "to_2plus_terms": n_any, "to_2plus_unrelated_terms": n_unrel}
    xv = build.source_xrefs.drop_duplicates(["mondo_id", "vocabulary_id", "concept_code"])
    rep = build.report
    # standard-exact links (term, standard concept) by the source vocabularies that
    # produce them: which links exist only because of one vocabulary's xrefs
    via: dict = {}
    for m, v, tc in zip(build.mapping["mondo_id"], build.mapping["vocabulary_id"],
                        build.mapping["standard_concept_id"]):
        via.setdefault((str(m), int(tc)), set()).add(str(v))
    only = {}
    for vs in via.values():
        if len(vs) == 1:
            k = next(iter(vs))
            only[k] = only.get(k, 0) + 1
    return {
        "identity": build.identity.key(),
        "mondo_human_disease_terms": len(human),
        "mondo_rare_terms": len(rare),
        "xrefs_matched_in_vocabulary_by_vocab": {
            str(v): int(n) for v, n in xv["vocabulary_id"].value_counts().items()},
        "terms_with_a_matched_xref": int(xv["mondo_id"].nunique()),
        "standard_links": len(via),
        "standard_links_from_one_vocab_only": dict(sorted(only.items())),
        "source_codes_rung1": len(lad.source_exact),
        "standard_codes_rung2": len(lad.standard_exact),
        "standard_codes_hpo_rung3": len(lad.hpo_exact),
        "standard_codes_climb_rung4": len(lad.climbed),
        "climbed_codes_with_orthogonal_ties": int(rep.get("n_climb_orthogonal_ties", 0)),
        "multi_term_rung1_source": multi(lad.source_exact),
        "multi_term_rung2_standard": multi(lad.standard_exact),
        "multi_term_rung4_climb": multi(lad.climbed),
        "terms_reached_rung1": len(t1),
        "terms_reached_rung2": len(t2),
        "terms_reached_by_climb_only": len(t4 - t1 - t2),
        "terms_reached_any": len(reached),
        "rare_terms_reached_any": len(reached & rare),
        "guard_xrefs_excluded": int(rep.get("n_xref_excluded", 0)),
        "guard_maps_to_excluded": int(rep.get("n_maps_to_excluded", 0)),
        "guard_subtype_capture_links": int(rep.get("n_subtype_capture_links", 0)),
        "guard_most_specific_standard_codes": int(rep.get("n_most_specific_standard_codes", 0)),
        "guard_most_specific_source_codes": int(rep.get("n_most_specific_source_codes", 0)),
        "guard_multimap_dropped": int(rep.get("n_multimap_dropped", 0)),
        "flagged_links_in_release": int(rep.get("n_flagged_links_in_release", 0)),
    }
