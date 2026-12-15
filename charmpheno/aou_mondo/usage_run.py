"""One usage run: a ladder, a counting backend and the vocabulary in; the dashboard payloads
out (Mondo axis and, with the HPO rung, the HPO axis), with the run's safe summary.

The flow of the CHARMPheno driver's `source_climb` space with `--with-hpo` and its
`assemble_axis` (`charmpheno:main:analysis/cloud/mondo_usage_cloud.py`, commit 7f7883c),
with its Spark tiers replaced by `aou_mondo.counting` and its ladder by `build_mapping`
(plan docs/superpowers/plans/2026-12-14-usage-dashboard-phase-1.md). The payload format is
the driver's 0122 format, so the page reads it unchanged.

Patient-derived values enter only as per-cell, per-concept and cohort-wide counts from the
backend. Cells leave only through `publish_cell` (in `counting.source_catalog`), the rest
only through `suppress_count`, and every payload is re-checked by `assert_cells_safe`
inside `assemble_payload`.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from aou_mondo import counting as K
from aou_mondo import review as R
from aou_mondo import usage as U
from aou_mondo.disclosure import EGRESS_FLOOR, suppress_count

CATALOG_CAP = 400       # per-term display cap on the source-code list (the driver's)

COUNT_RULE_MONDO = (
    "distinct persons attributed to the most specific mapped Mondo term reachable: "
    "source-exact (same_as), else standard-exact (condition_concept_id), else nearest mapped "
    "SNOMED ancestor via concept_ancestor (ties reduced to the most-specific Mondo term; "
    "orthogonal ties counted in each)")
COUNT_RULE_HPO = (
    "distinct persons whose condition's standard/source concept has an EXACT HPO xref term "
    "(the phenotype axis), attributed to that HP term over the HPO is_a DAG — disjoint from "
    "the Mondo climb")


@dataclass
class HpoAxis:
    """The HPO DAG and xrefs the HPO axis and probe need (from `aou_mondo.hpo`)."""
    labels: dict                        # hp_id -> label
    parents: dict                       # hp_id -> [parent hp_id]
    by_snomed: dict                     # SNOMED code -> (hp_id, label), first xref
    version: str | None = None


@dataclass
class UsageRun:
    results: list = field(default_factory=list)      # one per axis, Mondo first
    payloads: dict = field(default_factory=dict)     # file name -> payload
    node_tsvs: dict = field(default_factory=dict)    # file name -> DataFrame
    summary_md: str = ""
    log: list = field(default_factory=list)          # suppressed run-log lines
    equivalence: dict = field(default_factory=dict)  # figures comparable with exp 0120
    # the counted cells (patient-derived: in memory only, never written; review impact
    # is computed from their published values)
    cells: object = None


def run_usage(build, mondo, vocab, backend, *, hpo: HpoAxis | None = None,
              meta_base: dict, min_cell: int = EGRESS_FLOOR,
              generated_utc: str = "", sample_pct: int | None = None) -> UsageRun:
    """Count `build.ladder` over `backend` (a `BigQueryUsage`, or `DuckUsage` in tests)
    and assemble the payloads. `meta_base` goes into every payload's `meta` (cdr,
    versions, identity)."""
    ladder = build.ladder
    run = UsageRun()

    # --- counts -----------------------------------------------------------------------
    links = K.link_rows(ladder)
    run.log.append(f"[links] {len(links)} links: " + ", ".join(
        f"step {k} {v}" for k, v in sorted(Counter(links["step"].astype(int)).items())))
    encoded, target_of = K.encode_links(links)
    backend.load_links(encoded)
    counts = K.parse_counts(K.decode_targets(
        backend.run(K.count_sql(sample_pct), label="counts"), target_of))
    cells, hpo_std = counts["cells"], counts["hpo_std"]
    run.cells = cells
    by_axis, by_step = counts["persons_by_axis"], counts["persons_by_step"]
    n_total = int(backend.run(K.TOTAL_SQL, label="persons")["n"].iloc[0])
    n_coded = counts["persons_coded"]
    if sample_pct:
        run.log.append(f"[sample] about {int(sample_pct)}% of persons counted (trial run; "
                       "persons_total is the whole cohort)")

    # --- vocabulary identities and climb chains (structure only) ----------------------
    pairs = K.climb_path_pairs(ladder)
    ca_rows, isa = vocab.climb_structure(pairs)
    paths_of = U.build_climb_paths(pairs, ca_rows.itertuples(index=False, name=None),
                                   isa.itertuples(index=False, name=None))
    n_ok = sum(1 for ch, _ in paths_of.values() if ch)
    run.log.append(f"[paths] climbed (concept, term) pairs {len(paths_of)} · chain "
                   f"reconstructed {n_ok} · ambiguous "
                   f"{sum(1 for _, a in paths_of.values() if a)}")
    ids = set(cells["origin"].astype(int)) | {int(x) for x in cells["std"].dropna()}
    ids |= {c for ch, _ in paths_of.values() if ch for c in ch}
    ident = {int(c): (str(v), str(k)) for c, v, k in
             vocab.identities(ids).itertuples(index=False)}

    # --- Mondo-side structure -----------------------------------------------------------
    parent_adj = mondo.parent_adj
    has_child = {p for p, ch in mondo.child_adj.items() if ch}
    rare_of, rare_src_of = U.rare_from_nodes(mondo.nodes_df)
    srcu = build.source_xrefs.drop_duplicates()
    codes_of, codes_by_vocab_of = {}, {}
    for mid, sub in srcu.groupby("mondo_id"):
        codes_of[str(mid)] = [{"id": int(c), "vocab": str(v), "code": str(k)} for c, v, k in
                              zip(sub["concept_id"], sub["vocabulary_id"], sub["concept_code"])]
        codes_by_vocab_of[str(mid)] = {str(v): int(n) for v, n
                                       in sub["vocabulary_id"].value_counts().items()}
    term_match: dict = {}
    for m, c in zip(build.mapping["mondo_id"], build.mapping["standard_concept_id"]):
        term_match.setdefault(str(m), set()).add(int(c))

    # --- survey (Mondo axis) --------------------------------------------------------------
    unm = [c for c in counts["unmatched_sources"] if c is not None]
    unm_vocab = dict(zip(*[vocab.identities(unm)[c] for c in
                           ("concept_id", "vocabulary_id")])) if unm else {}
    unm_by_vocab = Counter(str(unm_vocab.get(int(c), "?")) for c in unm)
    if len(unm) < len(counts["unmatched_sources"]):
        unm_by_vocab["?"] += 1                      # rows with no source code
    survey = {
        "persons_source_exact": by_step.get(("mondo", 1), 0),
        "persons_standard_exact": by_step.get(("mondo", 2), 0),
        "persons_climbed": by_step.get(("mondo", 4), 0),
        "persons_rolled_up_only": (lambda n: n if (n == 0 or n > min_cell)
                                   else f"≤{min_cell}")(counts["persons_rolled_up_only"]),
        "unmatched_codes_by_vocab": dict(sorted(unm_by_vocab.items())),
        "hpo": _hpo_probe(hpo, vocab, ladder, counts["persons_by_std"], mondo.label_of),
    }

    def flag_of(std, term, step):
        if step == 2:
            return ladder.flag_of(std, term)
        return ladder.flag_of(std, term, via=ladder.climb_via.get(int(std), (None, []))[1])

    common = dict(meta_base=meta_base, min_cell=min_cell, generated_utc=generated_utc,
                  n_total=n_total, n_coded=n_coded, ident=ident)
    mondo_res = _assemble_axis(
        run, cells[cells["axis"] == "mondo"], axis="mondo", parent_adj=parent_adj,
        has_child=has_child, label_of=mondo.label_of, rare_of=rare_of,
        rare_src_of=rare_src_of, term_match=term_match, codes_of=codes_of,
        codes_by_vocab_of=codes_by_vocab_of, paths_of=paths_of, survey=survey,
        n_on=by_axis.get("mondo", 0), out_name="mondo_usage.json", flag_of=flag_of,
        term_flag=R.term_flags(build.flags) if build.flags is not None else {}, **common)
    run.results.append(mondo_res)

    if hpo is not None and ladder.rungs.hpo_exact:
        h_parent_adj, h_has_child = U.dag_structures(hpo.parents)
        h_match: dict = {}
        for t, c in zip(hpo_std["target"], hpo_std["k_std"]):
            h_match.setdefault(str(t), set()).add(int(c))
        hres = _assemble_axis(
            run, cells[cells["axis"] == "hpo"], axis="hpo", parent_adj=h_parent_adj,
            has_child=h_has_child, label_of=hpo.labels, rare_of={}, rare_src_of={},
            term_match=h_match, codes_of={}, codes_by_vocab_of={}, paths_of=None,
            survey={}, n_on=by_axis.get("hpo", 0), out_name="hpo_usage.json", **common)
        mondo_res["hpo_axis"] = {"used_terms": hres["stats"]["used_terms"],
                                 "reported_terms": hres["stats"]["reported_terms"],
                                 "persons": hres["n_on_mondo"]}
        run.results.append(hres)

    run.summary_md = U.build_safe_summary([r for r in run.results if r["space"] != "hpo"])
    mc = cells[cells["axis"] == "mondo"]
    shown = Counter(int(c["step"]) for nd in mondo_res["payload"]["nodes"]
                    for c in nd.get("source_codes") or [])
    run.equivalence = {
        "cdr": meta_base.get("cdr"),
        "mondo_mapped_terms": mondo_res["stats"]["mapped_terms"],
        "mondo_total_codes": mondo_res["stats"]["total_codes"],
        "mondo_used_terms": mondo_res["stats"]["used_terms"],
        "mondo_reported_terms": mondo_res["stats"]["reported_terms"],
        "catalog_entries_by_step": {str(k): int(v) for k, v in
                                    sorted(Counter(mc["step"].astype(int)).items())},
        "catalog_entries_by_step_in_payload": {str(k): v for k, v in sorted(shown.items())},
        "hpo_used_terms": (run.results[1]["stats"]["used_terms"]
                           if len(run.results) > 1 else None),
        "persons_climbed": public_survey(survey, min_cell)["persons_climbed"],
    }
    return run


def _assemble_axis(run, cells, *, axis, parent_adj, has_child, label_of, rare_of,
                   rare_src_of, term_match, codes_of, codes_by_vocab_of, paths_of, survey,
                   n_on, out_name, meta_base, min_cell, generated_utc, n_total, n_coded,
                   ident, flag_of=None, term_flag=None) -> dict:
    """The driver's `assemble_axis`, from this axis's cells."""
    is_mondo = axis == "mondo"
    source_codes_of, concept_ids = K.source_catalog(cells, ident, paths_of=paths_of,
                                                    min_cell=min_cell, flag_of=flag_of)
    concepts = {str(c): [ident.get(c, ("?", ""))[0], ident.get(c, ("?", ""))[1]]
                for c in sorted(concept_ids)}

    full_pairs = [(int(o), str(t), K_VIA[int(s)]) for o, t, s in
                  zip(cells["origin"], cells["target"], cells["step"])]
    siblings, collision_kind_of, code_kind = U.classify_collision_kinds(full_pairs)
    if is_mondo:
        code_disp = {int(r["id"]): f"{r['vocab']} {r['code']}"
                     for e in source_codes_of.values() for r in e["list"]}

        def examples(kind, n=8):
            out = []
            for c, k in code_kind.items():
                if k != kind:
                    continue
                terms = sorted({m for cc, m, _v in full_pairs if cc == c})
                out.append({"code": code_disp.get(c, str(c)),
                            "terms": [label_of.get(t, t) for t in terms][:6]})
                if len(out) >= n:
                    break
            return out
        survey = {**survey,
                  "collision_terms_by_kind": dict(Counter(collision_kind_of.values())),
                  "collision_codes_by_kind": dict(Counter(code_kind.values())),
                  "collision_examples_climb_tie": examples("climb_tie"),
                  "collision_examples_shared_concept": examples("shared_concept")}

    seed = set(term_match) | set(source_codes_of)
    keep = U.meaningful_skeleton(seed, parent_adj)
    parents = U.nearest_mapped_parents(keep, parent_adj)
    term_rows = []
    for mid in sorted(keep):
        cat = source_codes_of.get(mid) or {"list": [], "n": 0}
        codes = codes_of.get(mid, [])
        term_rows.append({
            "mondo_id": mid, "label": label_of.get(mid, mid),
            "is_internal": mid in has_child, "parents": parents.get(mid, []),
            "std_concepts": sorted(term_match.get(mid, ())), "codes": codes,
            "n_codes": len(codes), "codes_by_vocab": codes_by_vocab_of.get(mid, {}),
            "source_codes": cat["list"], "n_source_codes": cat["n"],
            "n_persons": 0,           # cell mode: counts come from the cells only
            "collision_siblings": siblings.get(mid, []),
            "collision_kind": collision_kind_of.get(mid, ""),
            "rare": rare_of.get(mid, False), "rare_src": rare_src_of.get(mid, []),
        })
    meta = {**meta_base, "min_cell": min_cell, "rollup": False,
            "count_space": "source_climb" if is_mondo else "hpo_exact",
            "count_rule": COUNT_RULE_MONDO if is_mondo else COUNT_RULE_HPO,
            "generated_utc": generated_utc}
    if survey:
        meta["survey"] = public_survey(survey, min_cell)
    payload = U.assemble_payload(meta=meta, term_rows=term_rows, min_cell=min_cell,
                                 concepts=concepts, catalog_cap=CATALOG_CAP)
    for nd in payload["nodes"]:
        f = (term_flag or {}).get(nd["id"])
        if f:
            nd["flag"] = dict(f)
    run.payloads[out_name] = payload
    run.node_tsvs[out_name[:-5] + "_nodes.tsv"] = _nodes_tsv(payload)
    _ont = "Mondo" if is_mondo else "HPO"
    run.log.append(f"=== axis: {axis} ===\n" + U.format_summary(payload["stats"],
                                                                min_cell=min_cell))
    run.log.append(f"[ladder] persons total {suppress_count(n_total, min_cell)} | coded "
                   f"{suppress_count(n_coded, min_cell)} | on any mapped {_ont} term "
                   f"{suppress_count(n_on, min_cell)}")
    return {"space": "source_climb" if is_mondo else "hpo", "payload": payload,
            "stats": payload["stats"], "survey": survey, "n_total": n_total,
            "n_coded": n_coded, "n_on_mondo": n_on, "min_cell": min_cell,
            "mondo_version": meta_base.get("mondo_version"),
            "generated_utc": generated_utc}


K_VIA = U.VIA_OF_STEP


def _floored(n, min_cell):
    return n if isinstance(n, str) or n == 0 or n > min_cell else f"≤{min_cell}"


def public_survey(survey: dict, min_cell: int = EGRESS_FLOOR) -> dict:
    """The survey as it goes into a payload: every cohort-wide person figure and HPO-probe
    person mass at or under the floor becomes `≤floor`. (The CHARMPheno driver put these
    in the payload raw and suppressed them only in the summary; on the CDR they are far
    above the floor, but the rule is not left to the data.) Counts of concepts and codes
    stay exact. The summary is built from the raw survey and suppresses on its own."""
    out = dict(survey)
    for k in ("persons_source_exact", "persons_standard_exact", "persons_climbed",
              "persons_rolled_up_only"):
        if k in out:
            out[k] = _floored(out[k], min_cell)
    if out.get("hpo"):
        hpo = dict(out["hpo"])
        for part in ("climb", "drop"):
            if part in hpo:
                hpo[part] = {k: (_floored(v, min_cell) if k.startswith("mass") else v)
                             for k, v in hpo[part].items()}
        out["hpo"] = hpo
    return out


def _nodes_tsv(payload) -> pd.DataFrame:
    rows = [{
        "mondo_id": nd["id"], "label": nd["label"], "kind": nd["kind"],
        "depth": nd["depth"], "state": nd["state"], "category": nd["category"],
        "n_patients": nd["display"], "collision": int(nd["collision"]),
        "collision_siblings": "|".join(nd["collision_siblings"]),
        "n_codes": nd["n_codes"],
        "codes_by_vocab": ";".join(f"{v}:{c}" for v, c in nd["codes_by_vocab"].items()),
        "codes": "|".join(f"{c['vocab']}:{c['code']}" for c in nd["codes"]),
        "n_source_codes": nd.get("n_source_codes", 0),
        "source_codes": "|".join(f"{c['vocab']}:{c['code']}:{c.get('step', '')}:"
                                 f"{c.get('n', '')}" for c in nd.get("source_codes", [])),
        "imputed_cells": nd.get("imputed", 0),
        "named": (nd.get("split") or {}).get("named", ""),
        "climbed": (nd.get("split") or {}).get("climbed", ""),
        "rollup": (nd.get("roll") or {}).get("all", ""),
        "rare": int(nd["rare"]), "rare_src": "|".join(nd["rare_src"]),
        "parents": "|".join(nd["parents"]),
    } for nd in payload["nodes"] if nd["kind"] != "root"]
    return pd.DataFrame(rows)


def _hpo_probe(hpo, vocab, ladder, persons_by_std, label_of) -> dict:
    """The driver's HPO phenotype-gap probe: of the standard concepts in use that Mondo
    reaches only by climbing (or not at all), how many have an exact HPO term. Concept
    counts, and a person MASS (sum of per-concept distinct persons) that the summary
    suppresses; the per-concept counts only rank the examples and are never emitted."""
    if hpo is None or not hpo.by_snomed:
        return {}
    sn = vocab.concepts(["SNOMED"])
    hp_of_cid = {int(c): (*hpo.by_snomed[str(k)], str(k)) for c, k in
                 zip(sn["concept_id"], sn["concept_code"]) if str(k) in hpo.by_snomed}
    direct = set(ladder.standard_exact)
    climb_set = set(ladder.climbed)
    agg = {"climb": {"concepts": 0, "with_hpo": 0, "mass": 0, "mass_hpo": 0},
           "drop": {"concepts": 0, "with_hpo": 0, "mass": 0, "mass_hpo": 0}}
    ex = []
    for cid, npv in zip(persons_by_std["std"], persons_by_std["np"]):
        cid, npv = int(cid), int(npv)
        if cid in direct:
            continue
        status = "climb" if cid in climb_set else "drop"
        a = agg[status]
        a["concepts"] += 1
        a["mass"] += npv
        if cid in hp_of_cid:
            a["with_hpo"] += 1
            a["mass_hpo"] += npv
            if status == "climb":
                hp_id, hp_label, code = hp_of_cid[cid]
                ex.append((npv, {"snomed": code, "hp_id": hp_id, "hp_label": hp_label,
                                 "climbs_to": [label_of.get(t, t) for t in
                                               ladder.climbed.get(cid, [])][:3]}))
    ex.sort(key=lambda t: -t[0])
    return {"hpo_snomed_terms": len(hpo.by_snomed), "climb": agg["climb"],
            "drop": agg["drop"], "examples": [e for _, e in ex[:8]]}
