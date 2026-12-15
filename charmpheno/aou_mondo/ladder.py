"""The code ladder: each condition record -> the most specific Mondo term(s) it maps to.

One implementation, every rung switchable (handoff §4.1). Precedence, first hit wins,
never climb past an exact:

  1. source-exact:   the record's SOURCE concept is one of a term's own `same_as` codes;
  2. standard-exact: its STANDARD concept is a term's `same_as -> Maps to` concept;
  3. HPO-exact:      its standard concept is an HPO term's SNOMED xref (credited to a
                     separate HPO axis, and removed from the climb);
  4. climb:          the nearest mapped SNOMED ancestors of its standard concept in
                     `concept_ancestor`, tie-reduced to the most specific Mondo term(s).

Rung 1 is keyed by the source concept; rungs 2-4 by the standard concept. So a ladder is
two lookup tables built from the vocabulary alone, with no patient data in them: the
released mapping table (`CodeLadder.tables`). Patients enter only when a consumer applies
the ladder to its own records (`CodeLadder.resolve`).

The count spaces of the CHARMPheno dashboard are rung settings (`COUNT_SPACES`):
`source` is rung 1 alone, `standard` rung 2 alone, `source_climb` rungs 1, 2, 4 (plus 3
with `--with-hpo`). The topic model on `condition_era` has no source concept, so it runs
rungs 2 and 4 (`era`), or 2 to 4 (`era_hpo`).

Turning rung 2 off does not change which codes climb: the climb is defined against the
exact map (only codes with no exact term climb), whichever rungs are used to resolve.

Ported from `charmpheno:main:analysis/cloud/mondo_usage_cloud.py` (`source_climb`,
`nearest_mapped_standard_ancestors`, `reduce_tie_map`; commit 7f7883c) and
`charmpheno:claude/dismech-ribbon:charmpheno/charmpheno/mondo/native_dag.py`
(`resolve_code_terms`; commit f1eaa28).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from aou_mondo.graph import AncestorMemo

STEP_OF_VIA = {"source_exact": 1, "standard_exact": 2, "hpo_exact": 3, "climbed": 4}
VIA_OF_STEP = {v: k for k, v in STEP_OF_VIA.items()}


@dataclass(frozen=True)
class Rungs:
    source_exact: bool = True
    standard_exact: bool = True
    hpo_exact: bool = False
    climb: bool = True
    # only SNOMED disorders (descendants of 'Disease', SNOMED_DISEASE) climb; clinical
    # findings (symptoms, signs, abnormal results) attest no Mondo term by climbing
    climb_disorders_only: bool = False

    def names(self) -> tuple[str, ...]:
        return tuple(n for n in ("source_exact", "standard_exact", "hpo_exact", "climb",
                                 "climb_disorders_only") if getattr(self, n))


COUNT_SPACES = {
    "source": Rungs(source_exact=True, standard_exact=False, hpo_exact=False, climb=False),
    "standard": Rungs(source_exact=False, standard_exact=True, hpo_exact=False, climb=False),
    "source_climb": Rungs(source_exact=True, standard_exact=True, hpo_exact=False, climb=True),
    "source_climb_hpo": Rungs(source_exact=True, standard_exact=True, hpo_exact=True,
                              climb=True),
    "era": Rungs(source_exact=False, standard_exact=True, hpo_exact=False, climb=True),
    # the model on condition_era with the HPO rung: HPO-claimed codes do not climb to a
    # Mondo term (they label nothing; the model keeps them as tokens)
    "era_hpo": Rungs(source_exact=False, standard_exact=True, hpo_exact=True, climb=True),
    # only SNOMED disorders climb (descendants of 'Disease', 4274025): the general rule
    # for keeping symptom and finding codes from labelling disorders (label sizing)
    "era_disorders": Rungs(source_exact=False, standard_exact=True, hpo_exact=False,
                           climb=True, climb_disorders_only=True),
    "source_climb_disorders": Rungs(source_exact=True, standard_exact=True,
                                    hpo_exact=False, climb=True,
                                    climb_disorders_only=True),
}

# SNOMED 'Disease' (OMOP concept_id 4274025). In OMOP's SNOMED, concept_class_id is
# 'Clinical Finding' for disorders and cross-cutting findings alike; descent from Disease
# separates them (charmpheno:claude/hybrid-domain-reliability-review-ckn2bq:
# analysis/cloud/anchor_hierarchy_cloud.py, `--restrict-under 4274025`).
SNOMED_DISEASE = 4274025


# --------------------------------------------------------------------------- #
# The climb                                                                    #
# --------------------------------------------------------------------------- #
def nearest_mapped_standard_ancestors(edges) -> dict[int, list[int]]:
    """For each descendant, the mapped ancestor(s) at the smallest separation >= 1.

    `edges` are `(descendant_concept_id, ancestor_concept_id, levels_of_separation)`
    from `concept_ancestor`, pre-filtered so every ancestor is a mapped standard
    concept and every descendant has no exact Mondo match. Ties (two or more mapped
    ancestors equally near) are all kept; `reduce_tie_map` then drops nested ones.
    A descendant with no mapped ancestor is absent (it stays unmatched).

    `concept_ancestor` only holds standard concepts (SNOMED in the condition domain),
    which is why the ladder climbs the standard concept and never the ICD source."""
    best: dict[int, tuple[int, set]] = {}
    for d, a, lv in edges:
        d, a, lv = int(d), int(a), int(lv)
        if lv < 1:                       # level 0 is self / exact, never a climb
            continue
        cur = best.get(d)
        if cur is None or lv < cur[0]:
            best[d] = (lv, {a})
        elif lv == cur[0]:
            cur[1].add(a)
    return {d: sorted(anc) for d, (lv, anc) in best.items()}


def reduce_tie_map(pairs, parent_adj) -> dict:
    """Reduce each climb tie-set to its most specific members in the Mondo DAG.

    The climb attributes a code to its nearest mapped ancestor(s) by SNOMED distance,
    but a tie can hold a specific term and its more general Mondo ancestors ({carbuncle,
    pyoderma, skin disorder}). The ladder promises the most specific mapped term, so a
    tied term that is a Mondo ancestor of another tied term is dropped. Genuine
    orthogonal ties ({hereditary disease, endocrine system disorder}) are kept.

    `pairs` are `(key, mondo_id)`; returns `{key: sorted[most specific ids]}`."""
    groups: dict = {}
    for k, t in pairs:
        groups.setdefault(k, set()).add(str(t))
    anc = AncestorMemo(parent_adj)
    out: dict = {}
    for k, terms in groups.items():
        out[k] = sorted(t for t in terms
                        if not any(anc.is_ancestor(t, s) for s in terms if s != t))
    return out


def resolve_code_terms(standard_pairs, climb_pairs, parent_adj) -> dict:
    """Rungs 2 and 4 as one `{standard_concept_id: sorted[mondo_id]}` map (CHARMPheno's
    model ladder). An exact hit wins outright; only codes with no exact hit climb."""
    exact: dict = {}
    for cid, mid in standard_pairs:
        exact.setdefault(int(cid), set()).add(str(mid))
    climbed = reduce_tie_map([(int(c), str(m)) for c, m in climb_pairs
                              if int(c) not in exact], parent_adj)
    out = {c: sorted(ms) for c, ms in exact.items()}
    out.update({int(c): ms for c, ms in climbed.items() if ms})
    return out


# --------------------------------------------------------------------------- #
# The ladder as lookup tables                                                  #
# --------------------------------------------------------------------------- #
class Resolution(NamedTuple):
    step: int             # 1..4 (STEP_OF_VIA)
    via: str
    axis: str             # "mondo" or "hpo"
    targets: tuple        # sorted target ids (Mondo or HPO curies)


@dataclass
class CodeLadder:
    """The four rungs as lookup tables, plus the climb's provenance.

    source_exact    {source_concept_id: {mondo_id}}
    standard_exact  {standard_concept_id: {mondo_id}}
    hpo_exact       {standard_concept_id: {hp_id}} (codes with no exact Mondo term)
    climbed         {standard_concept_id: [mondo_id]} (tie-reduced; no exact, no HPO)
    climb_via       {standard_concept_id: (level, [mapped ancestor concept ids])}
    link_flags      {(standard_concept_id, mondo_id): (n_unrelated, level, review)}
                    the hierarchy test's flags on standard-exact links (guards-v3;
                    level "flag" or "near", review as `guards.link_review`)
    """
    rungs: Rungs
    source_exact: dict = field(default_factory=dict)
    standard_exact: dict = field(default_factory=dict)
    hpo_exact: dict = field(default_factory=dict)
    climbed: dict = field(default_factory=dict)
    climb_via: dict = field(default_factory=dict)
    link_flags: dict = field(default_factory=dict)

    def flag_of(self, standard_concept_id, mondo_id, via=None):
        """The flag (n_unrelated, level, review) a row inherits, or None: a
        standard-exact row its own link's; a climbed row the highest-scoring flag among
        the links (anchor, term) it climbed through."""
        if via is None:
            return self.link_flags.get((int(standard_concept_id), str(mondo_id)))
        fs = [self.link_flags.get((int(a), str(mondo_id))) for a in via]
        fs = [f for f in fs if f]
        return max(fs, key=lambda f: f[0]) if fs else None

    def resolve(self, source_concept_id, standard_concept_id) -> Resolution | None:
        """The first rung (in precedence order, among those switched on) that resolves a
        record with this (source, standard) concept pair, or None."""
        r = self.rungs
        src = _as_int(source_concept_id)
        std = _as_int(standard_concept_id)
        if r.source_exact and src in self.source_exact:
            return Resolution(1, "source_exact", "mondo", tuple(sorted(self.source_exact[src])))
        if r.standard_exact and std in self.standard_exact:
            return Resolution(2, "standard_exact", "mondo",
                              tuple(sorted(self.standard_exact[std])))
        if std in self.standard_exact:
            return None             # an exact code never climbs, even with rung 2 off
        if r.hpo_exact and std in self.hpo_exact:
            return Resolution(3, "hpo_exact", "hpo", tuple(sorted(self.hpo_exact[std])))
        if r.climb and std in self.climbed:
            return Resolution(4, "climbed", "mondo", tuple(self.climbed[std]))
        return None

    def tables(self):
        """The ladder as two long frames (the released mapping table's two keys):

        source:   source_concept_id, target_id, step, via, axis
        standard: standard_concept_id, target_id, step, via, axis, climb_level,
                  climb_ancestor_ids, flag_n_unrelated, flag_level, flag_review
        Only rungs switched on are emitted. The flag columns are empty for rows that no
        flagged link reaches (`flag_of`)."""
        import pandas as pd
        r = self.rungs
        src_rows = ([(c, t, 1, "source_exact", "mondo") for c, ts in
                     sorted(self.source_exact.items()) for t in sorted(ts)]
                    if r.source_exact else [])
        std_rows = []
        none = (None, None, None)
        if r.standard_exact:
            std_rows += [(c, t, 2, "standard_exact", "mondo", None, None,
                          *(self.flag_of(c, t) or none))
                         for c, ts in sorted(self.standard_exact.items()) for t in sorted(ts)]
        if r.hpo_exact:
            std_rows += [(c, t, 3, "hpo_exact", "hpo", None, None, *none) for c, ts in
                         sorted(self.hpo_exact.items()) for t in sorted(ts)]
        if r.climb:
            for c, ts in sorted(self.climbed.items()):
                lev, ancs = self.climb_via.get(c, (None, []))
                for t in ts:
                    std_rows.append((c, t, 4, "climbed", "mondo", lev,
                                     " ".join(str(a) for a in ancs),
                                     *(self.flag_of(c, t, via=ancs) or none)))
        src = pd.DataFrame(src_rows, columns=["source_concept_id", "target_id", "step",
                                              "via", "axis"])
        std = pd.DataFrame(std_rows, columns=["standard_concept_id", "target_id", "step",
                                              "via", "axis", "climb_level",
                                              "climb_ancestor_ids", "flag_n_unrelated",
                                              "flag_level", "flag_review"])
        return src, std


def _as_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def compare_ladders(before: CodeLadder, after: CodeLadder) -> dict:
    """How the standard-keyed resolution changed between two ladders, per code: counts of
    codes `unchanged`, `retargeted` (resolved in both, to different targets or rungs),
    `lost` (resolved before, not after), `gained`. Counts of codes only; patient-weighted
    comparisons are the dashboard's, under the egress floor. Also returns the changed
    codes themselves (`changed`: {code: (before, after)}), which are vocabulary ids."""
    codes = (set(before.standard_exact) | set(before.hpo_exact) | set(before.climbed)
             | set(after.standard_exact) | set(after.hpo_exact) | set(after.climbed))
    out = {"unchanged": 0, "retargeted": 0, "lost": 0, "gained": 0, "changed": {}}
    for c in sorted(codes):
        a, b = before.resolve(None, c), after.resolve(None, c)
        key = ("unchanged" if a == b else "lost" if b is None else
               "gained" if a is None else "retargeted")
        out[key] += 1
        if key != "unchanged":
            out["changed"][c] = (a, b)
    return out
