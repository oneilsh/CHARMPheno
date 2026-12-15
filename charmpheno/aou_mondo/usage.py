"""Usage-dashboard assembly: from per-(term, source code) cells to the dashboard payload.

Ported from `charmpheno:main:analysis/cloud/mondo_usage_cloud.py` (commit 7f7883c): the
driver's pure helpers, unchanged except for imports (skeleton reduction, collision kinds,
rare flags, climb chains, `assemble_payload`, the safe summary). Its Spark tiers are
replaced by the ladder (`aou_mondo.ladder`) and one SQL statement (`aou_mondo.counting.COUNT_SQL`);
plan docs/superpowers/plans/2026-12-14-usage-dashboard-phase-1.md. Pure: no BigQuery, no
Spark.
"""
from __future__ import annotations

from aou_mondo.disclosure import (_MIN_CELL, IMPUTED, assert_cells_safe, cell_sums,  # noqa: F401
                                  publish_cell, rollup_cells, suppress_count, usage_state)


_ROOT_ID = "root"


def collision_map(pairs) -> dict[int, list[str]]:
    """``{standard_concept_id: sorted distinct mondo_ids}`` from (std_cid, mondo_id)
    pairs. A std concept mapped from >1 Mondo term is a cross-term collision (OMOP
    `Maps to` coarsening): patients on that concept are attributed to every such
    term."""
    out: dict[int, set] = {}
    for cid, mid in pairs:
        out.setdefault(int(cid), set()).add(str(mid))
    return {cid: sorted(mids) for cid, mids in out.items()}


def term_collision_siblings(
    term_std: dict[str, list[int]], std_to_mondos: dict[int, list[str]]
) -> dict[str, list[str]]:
    """For each term, the OTHER Mondo terms it shares any standard concept with
    (its collision siblings). ``term_std`` = {mondo_id: [std_cid, ...]}."""
    out: dict[str, list[str]] = {}
    for mid, cids in term_std.items():
        sib: set = set()
        for cid in cids:
            sib.update(std_to_mondos.get(int(cid), ()))
        sib.discard(mid)
        out[mid] = sorted(sib)
    return out


def classify_collision_kinds(pairs):
    """Split source_climb cross-term collisions by MECHANISM (code-centric).

    ``pairs`` are ``(origin_code, mondo_id, via)`` attribution triples with ``via`` in
    {``source_exact``, ``standard_exact``, ``climbed``}. A term collides when it shares an
    originating source code with another term; the mechanism is a property of the CODE:

      * ``shared_concept`` — the code reaches its several terms only through EXACT maps:
        one standard (SNOMED) concept is the mapping of >=2 Mondo terms (the OMOP
        ``Maps to`` coarsening) — the "these are genuinely the same concept" case, and the
        same phenomenon as standard-space collisions.
      * ``climb_tie`` — the code reaches its terms only through the CLIMB: it rolled up to
        >=2 equally-near mapped ancestors in Mondo's poly-hierarchy. Milder — a specific
        code sitting under two sibling branches (expected in a DAG).
      * ``mixed`` — both mechanisms contribute (e.g. exact to one term, climbed to another).

    Returns ``(siblings, term_kind, code_kind)``: ``siblings[mondo]`` = sorted colliding
    siblings (any mechanism — the "don't sum" set); ``code_kind[code]`` for each code that
    hits >=2 terms; ``term_kind[mondo]`` in {shared_concept, climb_tie, mixed} for each
    colliding term (mixed if its colliding codes disagree)."""
    from collections import defaultdict
    code_terms: dict[int, set] = defaultdict(set)
    code_vias: dict[int, set] = defaultdict(set)
    for c, m, v in pairs:
        code_terms[int(c)].add(str(m))
        code_vias[int(c)].add(str(v))
    code_kind: dict[int, str] = {}
    for c, terms in code_terms.items():
        if len(terms) < 2:
            continue
        vs = code_vias[c]
        code_kind[c] = ("climb_tie" if vs == {"climbed"}
                        else "shared_concept" if not (vs & {"climbed"})
                        else "mixed")
    sib: dict[str, set] = defaultdict(set)
    tk: dict[str, set] = defaultdict(set)
    for c, k in code_kind.items():
        terms = code_terms[c]
        for m in terms:
            sib[m] |= (terms - {m})
            tk[m].add(k)
    siblings = {m: sorted(s) for m, s in sib.items()}
    term_kind = {m: (ks.pop() if len(ks) == 1 else "mixed") for m, ks in
                 ({m: set(v) for m, v in tk.items()}).items()}
    return siblings, term_kind, code_kind


_RARE_SRC = {"gard_rare": "GARD", "orphanet_rare": "Orphanet", "nord_rare": "NORD",
             "doid_rare": "DOID", "ncit_rare": "NCIt", "inferred_rare": "inferred",
             "mondo_curated_rare": "Mondo"}


# Only the dedicated rare-disease registries are trusted to designate a term "rare".
# DOID's `rare_slim` subset (and NCIt's, and Mondo's own `inferred_rare`) is broadly
# over-inclusive — it sweeps in common cancers like prostate cancer — so a term is
# rare here iff it is listed by GARD, Orphanet, or NORD. The umbrella `rare` token is
# NOT trusted on its own for the same reason (it is the union of all subsets). See the
# dashboard README's rare-disease note.
_TRUSTED_RARE = {"GARD", "Orphanet", "NORD"}


def rare_from_nodes(nodes_df):
    """Per Mondo term: (is_rare, [source registries]) parsed directly from the Mondo
    `subsets` field (works regardless of count space, since it doesn't need the OMOP
    mapping). A term is rare iff a *trusted* rare-disease registry (`_TRUSTED_RARE`:
    GARD/Orphanet/NORD) lists it; the untrusted DOID/NCIt/inferred subsets and the
    umbrella `rare` token do not designate rarity on their own.
    Returns two ``{mondo_id: ...}`` dicts (only rare terms are populated)."""
    rare_of, src_of = {}, {}
    subs_col = nodes_df["subsets"] if "subsets" in nodes_df.columns else None
    if subs_col is None:
        return rare_of, src_of
    for mid, subs in zip(nodes_df["id"], subs_col.fillna("")):
        toks = set(str(subs).split("|"))
        srcs = sorted({_RARE_SRC[t] for t in _RARE_SRC if t in toks} & _TRUSTED_RARE)
        if srcs:
            rare_of[str(mid)] = True
            src_of[str(mid)] = srcs
    return rare_of, src_of


def term_rare_flags(mapping):
    """Per Mondo term: (is_rare, [source registries]) from the mapping's rare-subset
    columns (the mondo2omop port exposes `rare` + gard/nord/orphanet/inferred_rare).
    A term is rare iff a *trusted* rare-disease registry (`_TRUSTED_RARE`:
    GARD/Orphanet/NORD) lists it; the umbrella `rare` flag and the untrusted
    doid/ncit/inferred columns do not designate rarity on their own (they over-include
    common diseases — e.g. prostate cancer via DOID). Pure over a pandas-like frame
    (columns accessed by name); returns two ``{mondo_id: ...}`` dicts."""
    cols = [c for c in _RARE_SRC if c in getattr(mapping, "columns", [])]
    rare_of, src_of = {}, {}
    if not cols:
        return rare_of, src_of
    for mid, sub in mapping.groupby("mondo_id"):
        srcs = sorted({_RARE_SRC[c] for c in cols
                       if int(sub[c].max() or 0) == 1} & _TRUSTED_RARE)
        if srcs:
            rare_of[str(mid)] = True
            src_of[str(mid)] = srcs
    return rare_of, src_of


def nearest_mapped_parents(
    mapped_ids: set, parent_adj: dict[str, list[str]]
) -> dict[str, list[str]]:
    """For each mapped term, its nearest ANCESTOR terms that are themselves mapped
    (collapsing unmapped Mondo intermediates), over a child->parents adjacency. A
    term with no mapped ancestor gets ``[]`` (attaches to the synthetic root).

    "Nearest" = the first mapped node on every upward path; the search stops
    climbing a branch as soon as it hits a mapped ancestor, so we keep the closest
    mapped parents on each branch (the induced Hasse edges over mapped terms)."""
    out: dict[str, list[str]] = {}
    for node in mapped_ids:
        found: set = set()
        seen: set = set()
        stack = list(parent_adj.get(node, ()))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in mapped_ids:
                found.add(cur)          # nearest on this branch; don't climb past it
            else:
                stack.extend(parent_adj.get(cur, ()))
        out[node] = sorted(found)
    return out


def meaningful_skeleton(seed_ids, parent_adj):
    """Terms to KEEP so the ontology reads with its real branch structure: every attributed
    ('seed') term, plus every un-attributed ancestor that is a genuine BRANCH POINT (>= 2 of
    its children lead to a seed term). Linear pass-through ancestors (0 or 1 seed-bearing
    child) are dropped, so their children reattach to the nearest kept ancestor. ``parent_adj``
    is child -> [parents] over the full DAG. Pure."""
    seed = set(seed_ids)
    closure = set(seed); stack = list(seed)            # ancestor closure of the seed
    while stack:
        for p in parent_adj.get(stack.pop(), []):
            if p not in closure:
                closure.add(p); stack.append(p)
    child_adj = {}                                      # child edges within the closure
    for c in closure:
        for p in parent_adj.get(c, []):
            if p in closure:
                child_adj.setdefault(p, []).append(c)
    reaches = {}                                        # subtree contains a seed term? (memoized)
    def reaches_seed(x):
        if x in reaches: return reaches[x]
        reaches[x] = False                              # cycle guard (ontologies are acyclic)
        r = x in seed or any(reaches_seed(c) for c in child_adj.get(x, []))
        reaches[x] = r; return r
    for x in closure: reaches_seed(x)
    keep = set(seed)
    for x in closure:
        if x not in seed and sum(1 for c in child_adj.get(x, []) if reaches[c]) >= 2:
            keep.add(x)                                 # a real branch point
    return keep


# --- mapping provenance: the ladder step per (term, code) --------------------------------
# The attribution ladder's rungs, numbered as the dashboard shows them: (1) the source
# code is a Mondo same_as; (2) its Maps-to SNOMED concept is a mapped Mondo term; (3) that
# concept is an exact HPO xref; (4) it climbed SNOMED concept_ancestor to the nearest
# mapped Mondo term.
STEP_OF_VIA = {"source_exact": 1, "standard_exact": 2, "hpo_exact": 3, "climbed": 4}


VIA_OF_STEP = {v: k for k, v in STEP_OF_VIA.items()}


def build_climb_paths(pairs, ca_rows, isa_edges) -> dict:
    """``{(std_cid, mondo_id): (chain | None, ambiguous)}`` for every climbed pair.

    ``pairs``: ``(std_cid, mondo_id, anc_cid, dist)`` — the standard concept, the Mondo
    term it was reduced to, the mapped SNOMED ancestor carrying that term, and
    ``min_levels_of_separation`` between them. ``ca_rows``: ``(x, anc_cid, lev)``
    concept_ancestor rows from the climb closure to each target ancestor. ``isa_edges``:
    ``(child, parent)`` SNOMED ``Is a`` edges inside the closure. Structure only — no
    person data. Pure."""
    parents_of: dict = {}
    for c, p in isa_edges:
        parents_of.setdefault(int(c), []).append(int(p))
    lev_by_anc: dict = {}
    for x, anc, lev in ca_rows:
        lev_by_anc.setdefault(int(anc), {})[int(x)] = int(lev)
    out = {}
    for std, mid, anc, dist in pairs:
        out[(int(std), str(mid))] = shortest_climb_chain(
            int(std), int(anc), int(dist), parents_of, lev_by_anc.get(int(anc), {}))
    return out


def shortest_climb_chain(start: int, target: int, dist: int,
                         parents_of: "dict[int, list[int]]",
                         lev_to_target: "dict[int, int]") -> "tuple[list[int] | None, bool]":
    """One shortest SNOMED ``Is a`` chain from a climbed standard concept to the mapped
    ancestor it rolled up to, for the dashboard's mapping-path hover.

    ``dist`` is OMOP ``concept_ancestor.min_levels_of_separation`` (start -> target);
    ``lev_to_target[x]`` is the same quantity for x -> target (target itself is 0).
    Walking up ``Is a`` edges, a parent lies on SOME shortest chain iff its remaining
    distance is exactly one less, so at each hop we keep only those parents and take the
    lowest concept id (deterministic). ``ambiguous`` reports whether any hop had a choice
    (the hover then says "one of several equally short paths"). Returns ``(None, False)``
    when the edges don't realise the distance (vocabulary inconsistency). Pure."""
    chain, cur, ambiguous = [int(start)], int(start), False
    for remaining in range(int(dist), 0, -1):
        want = remaining - 1
        cands = sorted(p for p in parents_of.get(cur, [])
                       if (0 if p == target else lev_to_target.get(p, -1)) == want
                       and (want > 0 or p == target))
        if not cands:
            return None, False
        ambiguous = ambiguous or len(cands) > 1
        cur = cands[0]
        chain.append(cur)
    return (chain, ambiguous) if cur == target else (None, False)


def _depths(parents_of: dict[str, list[str]], root: str = _ROOT_ID) -> dict[str, int]:
    """Longest-path depth from ``root`` for each node (root=0). Memoized; robust to
    the Mondo DAG's multi-parenthood and (defensively) to cycles."""
    depth: dict[str, int] = {}

    def d(n: str, on_path: frozenset = frozenset()) -> int:
        if n in depth:
            return depth[n]
        ps = parents_of.get(n, [])
        if not ps or n in on_path:
            depth[n] = 0
            return 0
        depth[n] = 1 + max(d(p, on_path | {n}) for p in ps)
        return depth[n]

    for n in parents_of:
        d(n)
    return depth


def _used_path_set(parents_of: dict[str, list[str]], used: set) -> set:
    """Every node that is used OR a (transitive) ancestor of a used node, over the
    child->parents DAG. These are the "used skeleton": the used terms plus the
    branch points above them — the structural nodes that stay interesting even at a
    0 direct count (no roll-up, so an abstract ancestor may itself be coded 0 times
    while still sitting above real usage)."""
    on_path = set(used)
    stack = list(used)
    while stack:
        n = stack.pop()
        for parent in parents_of.get(n, ()):
            if parent not in on_path:
                on_path.add(parent)
                stack.append(parent)
    return on_path


def dag_structures(parents: dict) -> "tuple[dict, set]":
    """From a child->[parents] map, return ``(parent_adj, has_child)`` restricted to known
    ids: ``parent_adj`` drops parents not in the map; ``has_child`` is every id that is a
    parent of a known id. Pure. Shared by the Mondo and HPO axes for the DAG browse/roll-up."""
    known = set(parents)
    parent_adj = {c: [p for p in ps if p in known] for c, ps in parents.items()}
    has_child = {p for ps in parent_adj.values() for p in ps}
    return parent_adj, has_child


def build_safe_summary(results: list[dict]) -> str:
    """A copy-pasteable, disclosure-SAFE summary of one or more count-space runs.

    ``results`` is one dict per space: ``space``, ``stats`` (the payload stats block),
    ``survey`` (source_climb tier coverage, or empty), ``n_total/n_coded/n_on_mondo``
    (raw person counts), ``min_cell``, ``mondo_version``, ``generated_utc``, and
    optionally ``hpo_axis`` (used/reported HPO term counts + distinct persons on the
    HPO attribution, attached to the source_climb result when ``--with-hpo`` is on).

    SAFE by construction: it prints only term COUNTS (terms are not patients) and
    aggregate fractions, and every patient-derived figure is run through
    ``suppress_count`` (≤floor). It deliberately never includes the workbench/CDR id or
    any per-term patient number — so it can be pasted anywhere. Pure and time-free."""
    if not results:
        return "# Mondo EHR usage — no results\n"
    min_cell = results[0].get("min_cell", _MIN_CELL)
    mv = results[0].get("mondo_version", "?")
    gen = results[0].get("generated_utc", "?")
    L = ["# Mondo EHR usage — count-space comparison",
         "",
         f"- Mondo version: **{mv}**  ·  generated: {gen}",
         f"- Source: All of Us EHR (aggregated; counts of ≤{min_cell} suppressed as "
         f"`≤{min_cell}`, never shown exactly)",
         "- All figures below are term COUNTS (not patients) or ≤-suppressed person "
         "counts; nothing here is a per-term patient number or a CDR identifier.",
         "",
         "| count space | mapped terms | used | used % | reported (>{c}) | used-small (≤{c}) | collision-flagged | rare used |"
         .format(c=min_cell),
         "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for r in results:
        s = r["stats"]
        L.append("| `{sp}` | {mapped} | {used} | {pct:.1f}% | {rep} | {sm} | {col} | {rare} |".format(
            sp=r["space"], mapped=s["mapped_terms"], used=s["used_terms"],
            pct=100.0 * s.get("used_fraction", 0.0), rep=s["reported_terms"],
            sm=s["used_small_terms"], col=s["collision_terms"], rare=s.get("rare_used_terms", 0)))
    L += ["", "## Person coverage (≤-suppressed)", ""]
    for r in results:
        nc, nm = r.get("n_coded"), r.get("n_on_mondo")
        uncov = (int(nc) - int(nm)) if (nc is not None and nm is not None) else None
        upct = (f" ({100.0 * uncov / nc:.1f}%)" if uncov is not None and nc else "")
        L.append(f"- `{r['space']}` — total persons {suppress_count(r.get('n_total'), min_cell)}"
                 f" · coded {suppress_count(nc, min_cell)}"
                 f" · on any mapped Mondo term {suppress_count(nm, min_cell)}"
                 f" · **no mapped term {suppress_count(uncov, min_cell)}{upct}**")
    climb = next((r for r in results if r.get("survey")), None)
    if climb:
        sv = climb["survey"]
        L += ["", "## source_climb attribution survey", "",
              f"- persons resolved by tier (≤-suppressed; overlapping — a person can be "
              f"counted in several tiers via different conditions): source-exact "
              f"{suppress_count(sv.get('persons_source_exact'), min_cell)} · standard-exact "
              f"{suppress_count(sv.get('persons_standard_exact'), min_cell)} · climbed "
              f"{suppress_count(sv.get('persons_climbed'), min_cell)}",
              f"- persons reaching ≥1 term ONLY through climbed codes (≤-suppressed): "
              f"{(lambda v: v if isinstance(v, str) else suppress_count(v, min_cell))(sv.get('persons_rolled_up_only'))}",
              "- unmatched **source codes** by vocabulary (distinct code counts, not "
              "patients — the vocabularies the SNOMED climb can't reach): " +
              (", ".join(f"{v}={n}" for v, n in sorted(
                  sv.get("unmatched_codes_by_vocab", {}).items(),
                  key=lambda kv: -(kv[1] or 0))) or "(none)")]
        tk = sv.get("collision_terms_by_kind", {})
        ck = sv.get("collision_codes_by_kind", {})
        if tk or ck:
            L += ["", "### collision split (of the flagged terms)", "",
                  f"- flagged **terms** by mechanism: shared-concept {tk.get('shared_concept', 0)} "
                  f"(genuine Maps-to coarsening, = standard space) · climb-tie "
                  f"{tk.get('climb_tie', 0)} (rolled up to ≥2 nearest ancestors) · mixed "
                  f"{tk.get('mixed', 0)}",
                  f"- colliding **codes** by mechanism: shared-concept {ck.get('shared_concept', 0)} "
                  f"· climb-tie {ck.get('climb_tie', 0)} · mixed {ck.get('mixed', 0)}"]
            for title, key in [("climb-tie", "collision_examples_climb_tie"),
                               ("shared-concept", "collision_examples_shared_concept")]:
                exs = sv.get(key, [])
                if exs:
                    L += ["", f"Example {title} multi-maps (one source code → the Mondo "
                          "terms it lands on — judge whether the overlap makes sense):"]
                    L += [f"- `{e['code']}` → {', '.join(e['terms'])}" for e in exs]
        hp = sv.get("hpo") or {}
        if hp:
            def _cov(d):
                c, k = d.get("concepts", 0), d.get("with_hpo", 0)
                pct = f" ({100.0 * k / c:.0f}%)" if c else ""
                return (f"{k} of {c} concepts{pct} · person-mass "
                        f"{suppress_count(d.get('mass_hpo'), min_cell)} of "
                        f"{suppress_count(d.get('mass'), min_cell)}")
            L += ["", "### HPO phenotype-gap probe", "",
                  "How much EHR signal that Mondo can only CLIMB to a general term, or can't "
                  "map at all (DROP), has an EXACT HPO term instead. Concept counts are "
                  "identities; person-mass = sum over concepts of distinct persons "
                  "(≤-suppressed; not distinct persons), sizing the phenotype axis Mondo "
                  f"doesn't cover. HPO SNOMED-xref'd terms loaded: {hp.get('hpo_snomed_terms', 0)}.",
                  f"- **climbed** standard concepts recoverable by HPO: {_cov(hp.get('climb', {}))}",
                  f"- **dropped** standard concepts recoverable by HPO: {_cov(hp.get('drop', {}))}"]
            exs = hp.get("examples", [])
            if exs:
                L += ["", "Example climbed concepts HPO would place exactly (SNOMED code → HP "
                      "term → what it currently climbs to in Mondo):"]
                L += [f"- `SNOMED {e['snomed']}` → {e['hp_id']} {e['hp_label']}"
                      + (f"  (climbs to: {', '.join(e['climbs_to'])})" if e.get("climbs_to") else "")
                      for e in exs]
    hx = next((r["hpo_axis"] for r in results if r.get("hpo_axis")), None)
    if hx:
        L += ["", "## HPO axis (phenotypes)", "",
              f"- HPO terms used in the EHR: {hx.get('used_terms', 0)} "
              f"(reported >{min_cell}: {hx.get('reported_terms', 0)}) · persons "
              f"{suppress_count(hx.get('persons'), min_cell)}"]
    L.append("")
    return "\n".join(L)


def assemble_payload(*, meta: dict, term_rows: list[dict], min_cell: int = _MIN_CELL,
                     concepts: "dict | None" = None, catalog_cap: int = 400) -> dict:
    """Build the dashboard JSON. ``term_rows`` is one dict per mapped term:
    ``mondo_id, label, is_internal(bool), parents(list[mondo_id]), std_concepts
    (list[int]), n_persons(int raw), collision_siblings(list[mondo_id])`` and, in the
    source_climb space, ``source_codes``: the term's FULL list of catalogued codes, each
    with its published cell ``n`` (see `publish_cell`) and ladder ``step``.

    CELL MODE (rows carry cells): every patient figure is a sum of published cells (spec
    Revision 2) — ``count`` = Σ the term's cells (diagnoses), ``split`` = its step-1-3 /
    step-4 sums, ``roll`` = `rollup_cells` over the subtree; ``imputed`` counts the 10s in
    the term's own cells. No distinct-patient term total is published. The code list is
    published heavy-first, capped at ``catalog_cap`` (the sums cover the full list).
    LEGACY MODE (standard / source spaces, no cells): the term's distinct-patient total,
    masked to ``≤floor`` by `usage_state`.

    Pure and time-free (the driver stamps ``meta['generated_utc']``). Each node carries a
    ``state`` (unused / used_small / reported) and a display ``category``:
      * ``reported``    — a count with at least one exact cell (legacy: > floor)
      * ``used_small``  — every cell imputed (legacy: masked ≤ floor)
      * ``used_branch`` — 0 itself but an ANCESTOR of a used node (a structural branch point)
      * ``other``       — 0 and not above any used node
    `assert_cells_safe` re-checks the result as a post-condition."""
    cell_mode = any("n" in c for r in term_rows for c in (r.get("source_codes") or []))
    nodes: list[dict] = []
    parents_of: dict[str, list[str]] = {_ROOT_ID: []}
    state_of: dict[str, str] = {}
    counts = {"unused": 0, "used_small": 0, "reported": 0}
    n_internal_used = n_collision = n_imputed = 0
    collision_kind_counts = {"shared_concept": 0, "climb_tie": 0, "mixed": 0}
    cells_of = {r["mondo_id"]: list(r.get("source_codes") or []) for r in term_rows} \
        if cell_mode else None

    for r in term_rows:
        mid = r["mondo_id"]
        extra: dict = {}
        if cell_mode:
            sm = cell_sums(cells_of[mid])
            public = sm["all"]
            state = ("unused" if public == 0 else
                     "used_small" if sm["imputed"] == sm["n_cells"] else "reported")
            display = str(public)
            n_imputed += sm["imputed"]
            extra = {"cells": True, "imputed": sm["imputed"]}
            if public:
                extra["split"] = {"named": sm["named"], "climbed": sm["climbed"]}
        else:
            state, display, public = usage_state(r["n_persons"], min_cell)
        counts[state] += 1
        state_of[mid] = state
        parents = r["parents"] or [_ROOT_ID]
        parents_of[mid] = parents
        siblings = r.get("collision_siblings") or []
        # collision mechanism: source_climb sets it explicitly; other spaces' collisions
        # are all shared-concept (Maps-to coarsening), so default to that when flagged.
        ckind = r.get("collision_kind") or ("shared_concept" if siblings else "")
        if siblings:
            n_collision += 1
            if ckind in collision_kind_counts:
                collision_kind_counts[ckind] += 1
        if state != "unused" and r["is_internal"]:
            n_internal_used += 1
        codes_full = list(r.get("source_codes") or [])
        if cell_mode:   # heavy-first, so the cap keeps the high-volume codes
            codes_full.sort(key=lambda c: (-int(c["n"]), int(c.get("step") or 0),
                                           str(c.get("vocab")), str(c.get("code"))))
        nodes.append({
            "id": mid,
            "label": r["label"],
            "kind": "internal" if r["is_internal"] else "leaf",
            "parents": parents,
            "std_concepts": [int(c) for c in r["std_concepts"]],
            "state": state,
            "display": display,
            "count": public,                 # None only for a masked legacy total
            "collision": bool(siblings),
            "collision_siblings": siblings,
            "collision_kind": ckind,
            "rare": bool(r.get("rare")),
            "rare_src": list(r.get("rare_src") or []),
            # code multiplicity (exact COUNTS of source/target ids — not patient counts).
            "codes": list(r.get("codes") or []),
            "n_codes": int(r.get("n_codes") or len(r.get("codes") or [])),
            "codes_by_vocab": dict(r.get("codes_by_vocab") or {}),
            # source_climb catalog: the ORIGINATING source codes attributed to this term,
            # each with its step, mapping path and published cell. Empty for the exact-map
            # count spaces.
            "source_codes": codes_full[:catalog_cap] if cell_mode else codes_full,
            "n_source_codes": len(codes_full) if cell_mode
                              else int(r.get("n_source_codes") or len(codes_full)),
            **extra,
        })

    depth = _depths(parents_of)
    used = {mid for mid, st in state_of.items() if st != "unused"}
    on_used_path = _used_path_set(parents_of, used)
    cat_counts = {"reported": 0, "used_small": 0, "used_branch": 0, "other": 0}
    for nd in nodes:
        nd["depth"] = depth.get(nd["id"], 1)
        if nd["state"] == "reported":
            cat = "reported"
        elif nd["state"] == "used_small":
            cat = "used_small"
        elif nd["id"] in on_used_path:
            cat = "used_branch"
        else:
            cat = "other"
        nd["category"] = cat
        cat_counts[cat] += 1

    root_roll = None
    if cell_mode:   # subtree roll-ups, from published cells only
        roll = rollup_cells(cells_of, parents_of)
        for nd in nodes:
            if nd["id"] in roll:
                nd["roll"] = roll[nd["id"]]
        root_roll = roll.get(_ROOT_ID)

    n_terms = len(term_rows)
    n_used = counts["used_small"] + counts["reported"]
    stats = {
        "mapped_terms": n_terms,
        "used_terms": n_used,
        "used_small_terms": counts["used_small"],
        "reported_terms": counts["reported"],
        "imputed_cells": n_imputed,
        "unused_terms": counts["unused"],
        "used_branch_terms": cat_counts["used_branch"],
        "other_terms": cat_counts["other"],
        "used_fraction": (n_used / n_terms) if n_terms else 0.0,
        "internal_terms": sum(1 for r in term_rows if r["is_internal"]),
        "internal_used_terms": n_internal_used,
        "collision_terms": n_collision,
        "collision_terms_by_kind": collision_kind_counts,
        "rare_terms": sum(1 for r in term_rows if r.get("rare")),
        "rare_used_terms": sum(1 for r, nd in zip(term_rows, nodes)
                               if r.get("rare") and nd["state"] != "unused"),
        "total_codes": sum(nd["n_codes"] for nd in nodes),
        "multi_code_terms": sum(1 for nd in nodes if nd["n_codes"] > 1),
        "max_depth": max(depth.values()) if depth else 0,
    }
    root = {"id": _ROOT_ID, "label": "Mondo disease (mapped-term view)",
            "kind": "root", "parents": [], "std_concepts": [], "state": "root",
            "category": "root", "display": "", "count": None,
            "collision": False,
            "collision_siblings": [], "collision_kind": "", "rare": False, "rare_src": [],
            "codes": [], "n_codes": 0, "codes_by_vocab": {},
            "source_codes": [], "n_source_codes": 0, "depth": 0}
    if root_roll:
        root["roll"] = root_roll
    assert_cells_safe(nodes, cells_of, min_cell)     # post-condition
    out = {"meta": meta, "stats": stats, "nodes": [root] + nodes}
    if concepts:
        # identity table for every concept a catalog entry's ``std`` / ``path`` names:
        # {str(concept_id): [vocabulary_id, concept_code]} (identities only, no names).
        out["concepts"] = concepts
    return out


def format_summary(stats: dict, *, min_cell: int = _MIN_CELL) -> str:
    """Human-readable headline block (stderr). Term counts are exact; the one
    patient-derived line (persons-on-Mondo) is suppressed by the caller."""
    s = stats
    pct = 100.0 * s["used_fraction"]
    return "\n".join([
        "=" * 74,
        "WHOLE-MONDO EHR USAGE (exact map, no roll-up)",
        f"  mapped Mondo disease terms:        {s['mapped_terms']:>8}",
        f"  used (>=1 patient):                {s['used_terms']:>8}   {pct:5.1f}%",
        f"    of which used-small (≤{min_cell}):        {s['used_small_terms']:>8}   "
        f"(kept & flagged, exact count withheld)",
        f"    of which reported (>{min_cell}):          {s['reported_terms']:>8}",
        f"  unused mapped terms (0 patients):  {s['unused_terms']:>8}",
        f"    of which used-branch (0 count, above a used node): {s['used_branch_terms']:>8}",
        f"    of which other (rest of Mondo):  {s['other_terms']:>8}",
        f"  internal (non-leaf) terms:         {s['internal_terms']:>8}   "
        f"({s['internal_used_terms']} used) <- mid-level, un-rolled",
        f"  collision-flagged terms (shared concept): {s['collision_terms']:>8}",
        f"  rare-disease terms (GARD/Orphanet/NORD): {s.get('rare_terms', 0):>8}   "
        f"({s.get('rare_used_terms', 0)} used in the EHR)",
        f"  source/target codes mapped (total): {s.get('total_codes', 0):>8}   "
        f"({s.get('multi_code_terms', 0)} terms map >1 code)",
        f"  max mapped-term tree depth:        {s['max_depth']:>8}",
        "=" * 74,
    ])
