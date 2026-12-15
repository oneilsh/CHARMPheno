"""The mapping guards: curation findings in their own right (handoff §3).

Ported from `charmpheno:claude/dismech-ribbon:charmpheno/charmpheno/mondo/native_dag.py`
(commit f1eaa28; `native-mondo-v6`). Each guard is pure: it takes plain rows and dicts,
never a database handle, so its decisions can be tested and reported on directly.

  1. `drop_excluded_xrefs`: reviewed wrong Mondo `same_as` xrefs (`EXCLUDED_MONDO_XREFS`).
  2. `overbroad_exact_rows` / `unrelated_counts`: the hierarchy-consistency test. Since
     guards-v3 it FLAGS links for review (`link_review`) instead of dropping them; the
     links reviewed as wrong are dropped through `EXCLUDED_MAPS_TO`, and the ones reviewed
     as right are recorded in `REVIEWED_KEEP_MAPS_TO`. ADR
     2026-12-14-hierarchy-test-flags-not-drops.
  3. `drop_ancestor_multimap_targets`: the multi-map guard on one-to-many 'Maps to'.
  4. `subtype_capture_rows` (guards-v4): a general SNOMED concept that Mondo lists as a
     subtype's `same_as`, while the subtype's Mondo ancestor has its own ICD code mapping
     to it, goes back to the ancestor.
  5. `nested_term_pairs` (guards-v5): when one code reaches a Mondo term and that term's
     Mondo ancestor at an exact rung, the ancestor is dropped for that code. The climb
     already reduces its ties the same way (`ladder.reduce_tie_map`).

The build applies them in this order (`aou_mondo.build`): xref exclusions, hierarchy
scores (computed on the mapping before the curated link exclusions, so scores do not
depend on the review), curated 'Maps to' exclusions, subtype capture, multi-map guard,
most-specific terms.

Two kinds of curated entry, because there are two kinds of error:

- a WRONG XREF (Mondo says term = code, and it is not): `EXCLUDED_MONDO_XREFS` removes
  the xref, so the code matches the term by neither exact step;
- a WRONG 'MAPS TO' (the xref is right, but OMOP maps the code to a broader standard
  concept): `EXCLUDED_MAPS_TO` removes only that standard-exact link, so the code still
  matches the term directly (source-exact).

API change from CHARMPheno: `overbroad_exact_rows` returns its SNOMED suspects in its
result instead of stashing them on a function attribute.
"""
from __future__ import annotations

from typing import NamedTuple

from aou_mondo.graph import AncestorMemo

# --------------------------------------------------------------------------- #
# 1. Curated wrong cross-references                                            #
# --------------------------------------------------------------------------- #
# Mondo `same_as` xrefs found WRONG on inspection, as (mondo_id, vocabulary_id,
# concept_code). Dropped before mapping; each is a Mondo curation issue to report
# upstream. Kept short and explicit on purpose: the hierarchy test REPORTS suspect
# SNOMED xrefs (`OverbroadResult.snomed_suspects`) but never drops them, so an entry
# here is a reviewed decision, not an automatic one. Adding one bumps GUARD_VERSION.
EXCLUDED_MONDO_XREFS = frozenset({
    # 'thrombophilia due to thrombin defect' -> SCTID 111293003 'Venous thrombosis':
    # every DVT code climbed to it and rolled up to thrombophilia (162 codes, 106 DVT).
    # Found in charmpheno:claude/dismech-ribbon exp 0137.
    ("MONDO:0008559", "SNOMED", "111293003"),
    # guards-v2, reviewed 2026-12-14 from the hierarchy test's SNOMED suspects
    # (experiment 2026-12-14-guards-one-at-a-time):
    # 'epilepsy with generalized tonic-clonic seizures' -> SCTID 352818000, whose standard
    # concept in the CDR is 380378 'Epilepsy' (64 unrelated Mondo terms under it).
    # If 352818000 is itself a correct, non-standard 'tonic-clonic epilepsy' code, the
    # fault is the OMOP 'Maps to'; excluding the xref also drops its source-exact rung.
    ("MONDO:0005754", "SNOMED", "352818000"),
    # 'TWIST1-related craniosynostosis' -> SCTID 57219006, standard 4210998
    # 'Craniosynostosis syndrome' (43 unrelated Mondo terms under it).
    ("MONDO:0007399", "SNOMED", "57219006"),
})


def drop_excluded_xrefs(same_as_df, excluded=EXCLUDED_MONDO_XREFS):
    """`same_as_df` (`id` or `mondo_id`, `vocabulary_id`, `concept_code`) minus the
    curated wrong cross-references. Returns `(kept_df, n_dropped)`."""
    idc = "mondo_id" if "mondo_id" in same_as_df.columns else "id"
    bad = [(str(m), str(v), str(c)) in excluded for m, v, c in
           zip(same_as_df[idc], same_as_df["vocabulary_id"], same_as_df["concept_code"])]
    return same_as_df[[not b for b in bad]], sum(bad)


# --------------------------------------------------------------------------- #
# 2. Hierarchy-consistency test, and the reviewed links                        #
# --------------------------------------------------------------------------- #
HIERARCHY_MIN_UNRELATED = 10
HIERARCHY_NEAR_FLOOR = 3

# The curated 'Maps to' decisions, keyed (mondo_id, source vocabulary_id, source
# concept_code, standard concept_id). Each link is: Mondo term -(Mondo same_as)->
# source code -(OMOP 'Maps to')-> standard SNOMED concept. Standard concept ids are OMOP
# ids (stable across OMOP releases); names are as in the CDR v9 vocabulary
# (v5.0 30-AUG-24). Adding, moving or removing an entry bumps GUARD_VERSION.
#
# Review of 2026-12-14 (guards-v3): the 24 links the hierarchy test dropped under
# guards-v1/v2 that changed the mapping (25 more were no-ops: the term reached the same
# concept through its own SNOMED xref). Reviewed by concept name with the maintainer,
# not by expert curation. Record: docs/reports/2026-12-14-hierarchy-drop-review.md;
# experiment 2026-12-14-guards-one-at-a-time; ADR 2026-12-14-hierarchy-test-flags-not-drops.
# Each entry: Mondo term | ICD-10-CM name | standard target, and why.
EXCLUDED_MAPS_TO = frozenset({
    # lymphocytic colitis | Lymphocytic colitis | Colitis: subtype -> class
    ("MONDO:0000704", "ICD10CM", "K52.832", 4272488),
    # cornea plana | Other congenital corneal malformations |
    #   Congenital structural abnormality of cornea: broad class
    ("MONDO:0000733", "ICD10CM", "Q13.4", 4134614),
    # vertebral artery occlusion | Occlusion and stenosis of vertebral artery |
    #   Finding of head and neck region: body-region context
    ("MONDO:0001258", "ICD10CM", "I65.0", 255919),
    #   ... | Disease of non-coronary systemic artery: broad class
    ("MONDO:0001258", "ICD10CM", "I65.0", 43022059),
    # gastrointestinal tularemia | Gastrointestinal tularemia |
    #   Disorder of gastrointestinal tract: organ system (the case that motivated the test,
    #   charmpheno:claude/dismech-ribbon exp 0137)
    ("MONDO:0001916", "ICD10CM", "A21.3", 4000610),
    # dystrophies primarily involving the RPE | (same) | Retinal dystrophy: subset -> parent
    ("MONDO:0001924", "ICD10CM", "H35.54", 380395),
    # anal margin basal cell carcinoma | Basal cell carcinoma of anal skin |
    #   Basal cell carcinoma of skin: one site -> all sites
    ("MONDO:0002940", "ICD10CM", "C44.510", 4112752),
    # dermatophytosis of scalp or beard | Tinea barbae and tinea capitis |
    #   Disorder of head: body-region context
    ("MONDO:0002967", "ICD10CM", "B35.0", 4042836),
    # periodontitis | Periodontosis | Periodontal disease: broad class. The xref itself is
    #   loose (periodontosis is not periodontitis): report to Mondo.
    ("MONDO:0005076", "ICD10CM", "K05.4", 134398),
    # polyp | Polyp of female genital tract | Mass of female genital structure. The xref
    #   itself is loose (generic polyp -> female genital polyp): report to Mondo.
    ("MONDO:0005079", "ICD10CM", "N84", 4115107),
    # multiple carboxylase deficiency | Biotin-dependent carboxylase deficiency |
    #   Enzymopathy: broad class
    ("MONDO:0015454", "ICD10CM", "D81.81", 442575),
    # tick-borne encephalitis | Tick-borne viral encephalitis | Viral encephalitis
    ("MONDO:0017572", "ICD10CM", "A84", 372547),
    # osteochondrosis | Spinal osteochondrosis | Disorder of vertebral column
    ("MONDO:0018381", "ICD10CM", "M42", 44782549),
    # acute myelomonocytic leukemia M4 | Acute myelomonocytic leukemia |
    #   Acute myeloid leukemia, disease: subtype -> parent
    ("MONDO:0018871", "ICD10CM", "C92.5", 140352),
    # congenital mitral valve insufficiency and/or stenosis | Congenital malformations of
    #   aortic and mitral valves | Congenital anomaly of heart valve: all valves
    ("MONDO:0019817", "ICD10CM", "Q23", 4322316),
    # apocrine sweat gland disorder | Disorders of apocrine sweat glands |
    #   Disorder of sweat gland: apocrine and eccrine
    ("MONDO:0024467", "ICD10CM", "L75", 441655),
    # indeterminate sex and/or pseudohermaphroditism | Indeterminate sex and
    #   pseudohermaphroditism | Congenital malformation of genital organs: broad class
    ("MONDO:0024665", "ICD10CM", "Q56", 76797),
    # cystic fibrosis-related diabetes | Other specified diabetes mellitus |
    #   Diabetes mellitus: broad class. The xref itself is loose (E13 is a catch-all):
    #   report to Mondo.
    ("MONDO:7770003", "ICD10CM", "E13", 201820),
})

# Links the hierarchy test flags that were reviewed and KEPT: the target is the disease's
# own concept, which SNOMED subdivides more finely than Mondo (same review as above).
# Recorded so a review is not repeated; the dashboard shows them as reviewed.
REVIEWED_KEEP_MAPS_TO = frozenset({
    ("MONDO:0000819", "ICD10CM", "Q00.0", 377368),     # anencephaly | Anencephalus
    ("MONDO:0002175", "ICD10CM", "H35.3", 42537727),   # degeneration of macula and
                                                       # posterior pole | Degeneration of
                                                       # posterior pole of eye
    ("MONDO:0003634", "ICD10CM", "R80", 75650),        # proteinuria | Proteinuria
    ("MONDO:0008558", "ICD10CM", "D69.3", 4103532),    # autoimmune thrombocytopenic
                                                       # purpura | Immune thrombocytopenia
    ("MONDO:0016064", "ICD10CM", "Q35", 135923),       # cleft palate | Cleft palate
    ("MONDO:0021002", "ICD10CM", "Q70", 4162283),      # syndactyly | Syndactyly
})


def maps_to_key(mondo_id, vocabulary_id, concept_code, standard_concept_id) -> tuple:
    return (str(mondo_id), str(vocabulary_id), str(concept_code), int(standard_concept_id))


def drop_excluded_maps_to(mapping_df, excluded=EXCLUDED_MAPS_TO):
    """`mapping_df` (build_mondo_to_omop rows) minus the curated wrong 'Maps to' links.
    Returns `(kept_df, dropped_df)`."""
    bad = [maps_to_key(m, v, c, t) in excluded for m, v, c, t in
           zip(mapping_df["mondo_id"], mapping_df["vocabulary_id"],
               mapping_df["concept_code"], mapping_df["standard_concept_id"])]
    keep = [not b for b in bad]
    return mapping_df[keep], mapping_df[bad]


def link_review(mondo_id, vocabulary_id, concept_code, standard_concept_id, *,
                excluded=EXCLUDED_MAPS_TO, kept=REVIEWED_KEEP_MAPS_TO) -> str:
    """The review state of one flagged link: `declared` (a SNOMED `same_as`: Mondo's own
    equivalent, reviewed only through `EXCLUDED_MONDO_XREFS`), `excluded`, `kept`, or
    `pending`."""
    if str(vocabulary_id) == "SNOMED":
        return "declared"
    k = maps_to_key(mondo_id, vocabulary_id, concept_code, standard_concept_id)
    return "excluded" if k in excluded else "kept" if k in kept else "pending"


def unrelated_counts(pairs, subsumed_terms, parent_adj) -> dict:
    """`{(mondo_id, standard_concept_id): n}`: for each (term m, target t), the number of
    Mondo terms whose own exact concepts SNOMED places strictly under t but which Mondo
    does not place under m. The hierarchy test's score; it depends only on (m, t)."""
    anc = AncestorMemo(parent_adj)
    out = {}
    for m, tc in pairs:
        m, tc = str(m), int(tc)
        if (m, tc) not in out:
            out[(m, tc)] = sum(1 for u in subsumed_terms.get(tc, ())
                               if u != m and not anc.is_ancestor(m, u))
    return out


def unrelated_terms(m, tc, subsumed_terms, parent_adj, memo=None) -> list:
    """The Mondo terms behind `unrelated_counts[(m, tc)]`, sorted: those whose own exact
    concepts SNOMED places strictly under `tc` but which Mondo does not place under `m`."""
    anc = memo or AncestorMemo(parent_adj)
    m = str(m)
    return sorted(u for u in subsumed_terms.get(int(tc), ())
                  if u != m and not anc.is_ancestor(m, u))


class OverbroadResult(NamedTuple):
    kept: list            # rows kept
    dropped: list         # rows dropped
    near_counts: dict     # {(mondo_id, target): n_unrelated} for non-SNOMED rows >= near_floor
    snomed_suspects: dict  # {(mondo_id, target): n_unrelated} for SNOMED rows that would fail


def overbroad_exact_rows(rows, subsumed_terms, parent_adj, *,
                         min_unrelated=HIERARCHY_MIN_UNRELATED,
                         near_floor=HIERARCHY_NEAR_FLOOR) -> OverbroadResult:
    """Hierarchy-consistency test on exact-map rows, in DROP mode (guards-v1/v2; since
    guards-v3 the build only flags, unless `Guards.hierarchy_mode == "drop"`).

    `rows` are `(mondo_id, source_vocabulary_id, source_concept_id,
    standard_concept_id)`. `subsumed_terms` is `{standard_concept_id t: {mondo_id}}`:
    the Mondo terms whose own exact concepts are strict SNOMED descendants of t.

    A non-SNOMED row (ICD10CM, MeSH) of term m with target t is dropped when t subsumes
    the exact concepts of at least `min_unrelated` Mondo terms that are NOT m's Mondo
    descendants. SNOMED says t is above them; Mondo says m is not; so the mapping put
    m too high. Rows from Mondo's own SNOMED `same_as` are never dropped (they are
    Mondo's declared equivalent), but a failing one is reported in `snomed_suspects`
    for review into `EXCLUDED_MONDO_XREFS` (the thrombophilia case was exactly this).

    Why this test: an earlier anchor test (every ICD target at or under the term's
    SNOMED concept) dropped dilated cardiomyopathy, Down syndrome, Lyme disease and
    others whose ICD code maps to a sibling or synonym of their SNOMED xref, while
    leaving tularemia (-> 'Disorder of gastrointestinal tract') untouched. This test
    asks what those captures get wrong: is the concept broader than the disease, by
    the disease hierarchy's own account? DCM's concept subsumes peripartum and
    familial DCM, which Mondo places under DCM, so DCM is left alone.

    Threshold: true captures subsume tens to hundreds of unrelated terms (pregnancy
    findings, GI-tract disorders, vertebral-column disorders), but a disease concept
    SNOMED subdivides more finely than Mondo clears 3 (Down syndrome, acute kidney
    injury, ITP, acne were lost at 3). Default 10. `near_counts` reports every
    non-SNOMED row at or above `near_floor`, so the borderline band is visible and
    the threshold is calibrated on data.

    Limitation (insight 2026-12-14-hierarchy-test-measures-granularity-disagreement): the
    score cannot tell an over-broad target from the disease's own concept that SNOMED
    subdivides more finely than Mondo (osteoarthritis, proteinuria, cleft palate). Hence
    flag-and-review in guards-v3."""
    rows = [(str(m), str(v), int(sc), int(tc)) for m, v, sc, tc in rows]
    score = unrelated_counts([(m, tc) for m, _v, _sc, tc in rows], subsumed_terms,
                             parent_adj)
    kept, dropped, near, suspects = [], [], {}, {}
    for r in rows:
        m, v, _sc, tc = r
        n_un = score[(m, tc)]
        if v == "SNOMED":
            if n_un >= int(min_unrelated):
                suspects[(m, tc)] = n_un
            kept.append(r)
            continue
        if n_un >= int(near_floor):
            near[(m, tc)] = n_un
        (dropped if n_un >= int(min_unrelated) else kept).append(r)
    return OverbroadResult(kept, dropped, near, suspects)


# --------------------------------------------------------------------------- #
# 3. Multi-map guard                                                           #
# --------------------------------------------------------------------------- #
def shared_context_targets(terms_of_target, parent_adj) -> set:
    """Standard concepts that are the exact concept of two or more Mondo terms neither
    of which is an is-a ancestor of the other: a shared context concept, not any one
    disease's (444094 'Finding related to pregnancy' <- peripartum CM, preeclampsia)."""
    anc = AncestorMemo(parent_adj)
    out = set()
    for t, terms in terms_of_target.items():
        ts = sorted(terms)
        if any(not anc.comparable(a, b) for i, a in enumerate(ts) for b in ts[i + 1:]):
            out.add(int(t))
    return out


def drop_ancestor_multimap_targets(source_targets, ancestor_pairs, *,
                                   terms_of_target=None, parent_adj=None):
    """Drop, per source code, every 'Maps to' target that is an is-a ancestor of another
    target of the same source code, or (fan-in test) a shared context concept.

    `source_targets` is `{source_concept_id: {standard_concept_id, ...}}`;
    `ancestor_pairs` the strict `(ancestor, descendant)` concept_ancestor pairs among
    those targets. Returns `(kept {source: set}, dropped [(source, target)])`.

    Why: OMOP maps many ICD-10-CM codes to two standard concepts, the disorder and a
    broad context finding. O90.3 'Peripartum cardiomyopathy' -> {Dilated peripartum
    cardiomyopathy, Finding related to pregnancy (444094)}. Mondo's `same_as O90.3`
    made 444094 an exact concept of peripartum cardiomyopathy, and the climb then sent
    every pregnancy code without a term of its own up to it: every pregnant woman in
    All of Us was labelled peripartum cardiomyopathy. Keeping only the most specific
    targets of each source code removes the context finding and keeps the disorder.

    Fan-in (`terms_of_target` over ALL exact pairs, plus Mondo's `parent_adj`): a
    test that does not depend on SNOMED placing the context finding above the
    disorder; see `shared_context_targets`. Applied only to targets of multi-target
    source codes: a 1:1 map is never touched.

    Sources: charmpheno:claude/dismech-ribbon exp 0136 and insight 0097;
    charmpheno:main insight 0076."""
    anc = {}
    for a, d in ancestor_pairs:
        anc.setdefault(int(d), set()).add(int(a))
    shared = (shared_context_targets(terms_of_target, parent_adj)
              if terms_of_target is not None and parent_adj is not None else set())
    kept, dropped = {}, []
    for src, tg in source_targets.items():
        tg = {int(t) for t in tg}
        broad = {t for t in tg if any(t in anc.get(u, ()) for u in tg if u != t)}
        if len(tg) > 1:
            broad |= (tg & shared)
        kept[int(src)] = tg - broad
        dropped.extend((int(src), t) for t in sorted(broad))
    return kept, dropped


def subtype_capture_rows(rows, parent_adj):
    """The SUBTYPE-CAPTURE rule (label sizing, experiment 2026-12-15-1936-label-sizing).
    Pure.

    `rows` are the guarded exact mapping rows `(mondo_id, vocabulary_id, source concept_id,
    standard_concept_id)`. A link (t, s) is a subtype capture when every row of t reaching
    s is t's SNOMED `same_as` (no non-SNOMED code of t maps to s), and a strict Mondo
    ancestor a of t has a non-SNOMED (ICD, MeSH) row mapping to the same s. Then s is the
    general concept: OMOP standardizes the ancestor's own code to it, and Mondo has hung
    it on a subtype. Moyamoya disease's ICD I67.5 maps to SNOMED 'Moyamoya disease', which
    Mondo lists as `same_as` of the genetic subtype 'moyamoya disease 1': without the rule
    every I67.5 patient is labelled with the subtype (and likewise limb-girdle and
    congenital muscular dystrophy under G71.0, EPO-receptor polycythemia under D75.0).

    Returns `(kept_rows, dropped_rows, captured)`, `captured` `{(t, s): a}` (one ancestor
    named per link, the lowest id). The ancestor keeps s through its own row, so the
    general code labels the general term."""
    from aou_mondo.graph import AncestorMemo
    rows = [(str(m), str(v), int(sc), int(tc)) for m, v, sc, tc in rows]
    by_target: dict = {}
    for m, v, _sc, tc in rows:
        ent = by_target.setdefault(tc, {})
        ent.setdefault(m, set()).add(v)
    anc = AncestorMemo(parent_adj)
    captured: dict = {}
    for tc, terms in by_target.items():
        icd_terms = {m for m, vs in terms.items() if vs - {"SNOMED"}}
        for t, vs in terms.items():
            if vs != {"SNOMED"}:
                continue
            ups = sorted(a for a in icd_terms if a != t and anc.is_ancestor(a, t))
            if ups:
                captured[(t, tc)] = ups[0]
    kept = [r for r in rows if (r[0], r[3]) not in captured]
    dropped = [r for r in rows if (r[0], r[3]) in captured]
    return kept, dropped, captured


def nested_term_pairs(pairs, parent_adj) -> dict:
    """The MOST-SPECIFIC rule for the exact rungs (guards-v5). Pure.

    `pairs` are `(key, mondo_id)`: a code (a source concept at step 1, an OHDSI standard
    concept at step 2) and a term it reaches. When a code reaches a term t and also a
    strict Mondo ancestor a of t, the pair (key, a) is redundant (a person labelled t has
    a through the Mondo hierarchy) and makes the mapping say the code is both the
    specific and the general disease. The climb has always dropped such ancestors from
    its ties (`ladder.reduce_tie_map`); this applies the same rule to the exact rungs, so
    no code is ever mapped to a term together with that term's ancestor. On CDR v9 it
    touches 44 OHDSI standard concepts at step 2 and none at step 1 (experiment
    2026-12-15-2149-mapping-stats, run 2).

    Returns `{(key, ancestor): descendant}` for each pair to drop, naming one more
    specific term the code keeps (the lowest id)."""
    from aou_mondo.graph import AncestorMemo
    groups: dict = {}
    for k, t in pairs:
        groups.setdefault(k, set()).add(str(t))
    anc = AncestorMemo(parent_adj)
    drop: dict = {}
    for k, terms in groups.items():
        if len(terms) < 2:
            continue
        for t in sorted(terms):
            below = sorted(s for s in terms if s != t and anc.is_ancestor(t, s))
            if below:
                drop[(k, t)] = below[0]
    return drop
