"""Exp 0184: go/no-go for in-model gene tokens. Do carriers of rare damaging variants in
known disease genes concentrate among persons with the matching condition, in numbers
the topic model could pick up?

For a few positive-control genes, carriers come from cb_variant_to_person (BigQuery) over
the gene's variants in the 0182 VAT extract; condition sets come from condition_occurrence
over SNOMED descendants (a stand-in for the Mondo node). Every gene is crossed with every
condition: the matching cells are the positive controls, the others are negative controls.

Person ids stay in memory; the output is pooled counts, with every count < 20 printed as
"<20" and ratios printed only when all four cells of the 2x2 table are >= 20.
SNOMED concept names are printed to the run log for checking and are never committed.

Variant classes per gene (one primary row per variant: MANE, else canonical):
  lof   LOFTEE HC, no flags, AoU max subpopulation AF < 1e-3
  plp   every ClinVar RCV class P/LP, best review >= 1 star, AF < 1e-3
  merged = lof or plp (the proposed gene token); the domain rule would also require
  LOEUF < 0.6 for the lof part, reported as lof_constrained.
"""
import csv
import gzip
import os
import subprocess
import sys
from collections import defaultdict

from google.cloud import bigquery

FLOOR = 20
PLP = {"pathogenic", "likely pathogenic"}
GENES = ["PKD1", "PKD2", "BRCA1", "BRCA2", "LDLR", "TTN", "MYBPC3", "MYH7"]
# condition key -> SNOMED codes (standard concepts; descendants included). Keys are ours.
CONDITIONS = {
    "pkd": ["28770003"],
    "breast_ca": ["254837009"],
    "ovary_ca": ["363443007"],
    "fh": ["398036000"],
    "hyperchol": ["13644009"],
    "dcm": ["399020009"],
    "hcm": ["233873004"],
}
UNIONS = {"breast_or_ovary_ca": ["breast_ca", "ovary_ca"]}
PAIRS = {  # gene -> matching condition keys (the positive controls)
    "PKD1": ["pkd"], "PKD2": ["pkd"],
    "BRCA1": ["breast_or_ovary_ca"], "BRCA2": ["breast_or_ovary_ca"],
    "LDLR": ["fh", "hyperchol"], "TTN": ["dcm"],
    "MYBPC3": ["hcm"], "MYH7": ["hcm", "dcm"],
}


def m(n):
    return "<20" if n < FLOOR else f"{n:,}"


def fnum(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def gene_variants(extract, constraint):
    loeuf = {}
    with gzip.open(constraint, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["gene"] in GENES:
                loeuf[r["gene"]] = fnum(r["lof.oe_ci.upper"])
    best = {}
    with gzip.open(extract, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["gene_symbol"] not in GENES:
                continue
            rank = 2 if r["mane_select_name"] else (1 if r["is_canonical_transcript"] == "true" else 0)
            if r["vid"] not in best or rank > best[r["vid"]][0]:
                best[r["vid"]] = (rank, r)
    classes = defaultdict(lambda: defaultdict(set))   # gene -> class -> vids
    for vid, (_, r) in best.items():
        g = r["gene_symbol"]
        rare = fnum(r["gvs_max_af"], 0.0) < 1e-3
        comps = [c.strip() for c in r["clinvar_classification"].lower().split(",") if c.strip()]
        stars = [int(s) for s in r["clinvar_rcv_num_stars"].split(",") if s.strip().isdigit()]
        lof = r["LoF"] == "HC" and not r["LoF_flags"] and rare
        plp = bool(comps) and all(c in PLP for c in comps) and max(stars, default=0) >= 1 and rare
        if lof:
            classes[g]["lof"].add(vid)
        if plp:
            classes[g]["plp"].add(vid)
        if lof or plp:
            classes[g]["merged"].add(vid)
    return classes, loeuf


def run(client, sql, params, cap_gb, label, log):
    dry = client.query(sql, job_config=bigquery.QueryJobConfig(
        dry_run=True, use_query_cache=False, query_parameters=params))
    gb = dry.total_bytes_processed / 1e9
    print(f"- [{label}] dry-run {gb:,.2f} GB (cap {cap_gb} GB)", file=log, flush=True)
    if gb > cap_gb:
        raise SystemExit(f"FAILED: {label} dry-run {gb:.1f} GB exceeds the cap {cap_gb} GB")
    job = client.query(sql, job_config=bigquery.QueryJobConfig(
        query_parameters=params, maximum_bytes_billed=int(cap_gb * 1e9)))
    rows = list(job.result())
    print(f"- [{label}] billed {job.total_bytes_billed / 1e9:,.3f} GB, {len(rows):,} rows", file=log, flush=True)
    return rows


def main(extract, constraint, out_md, log_path):
    cap = float(os.environ.get("CAP_GB", "50"))
    proj, cdr = os.environ["GOOGLE_PROJECT"], os.environ["WORKSPACE_CDR"]
    log = open(log_path, "a")
    client = bigquery.Client(project=proj)
    classes, loeuf = gene_variants(extract, constraint)

    # WGS persons (the manifest; the cb_search_person flags are empty in v9).
    man = subprocess.run(["gsutil", "-u", proj, "cat", os.environ["WGS_CRAM_MANIFEST_PATH"]],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    wgs = {int(l.split(",")[0]) for l in man[1:] if l}

    ehr_rows = run(client, f"SELECT DISTINCT person_id FROM `{cdr}.condition_occurrence`",
                   [], cap, "persons with a condition", log)
    ehr = {r.person_id for r in ehr_rows}
    base = wgs & ehr

    codes = sorted({c for v in CONDITIONS.values() for c in v})
    seeds = run(client, f"""SELECT concept_code, concept_id, concept_name, standard_concept
        FROM `{cdr}.concept` WHERE vocabulary_id = 'SNOMED' AND concept_code IN UNNEST(@codes)""",
                [bigquery.ArrayQueryParameter("codes", "STRING", codes)], cap, "seed concepts", log)
    for r in seeds:   # names go to the workspace log only
        print(f"  seed {r.concept_code} -> {r.concept_id} standard={r.standard_concept} '{r.concept_name}'", file=log)
    missing = set(codes) - {r.concept_code for r in seeds}
    if missing:
        print(f"  WARNING seed codes not found: {sorted(missing)}", file=log)
    cond_rows = run(client, f"""
        WITH seeds AS (SELECT concept_code AS code, concept_id FROM `{cdr}.concept`
                       WHERE vocabulary_id = 'SNOMED' AND concept_code IN UNNEST(@codes)),
             d AS (SELECT s.code, ca.descendant_concept_id AS cid FROM seeds s
                   JOIN `{cdr}.concept_ancestor` ca ON ca.ancestor_concept_id = s.concept_id)
        SELECT DISTINCT d.code, co.person_id FROM `{cdr}.condition_occurrence` co
        JOIN d ON co.condition_concept_id = d.cid""",
                     [bigquery.ArrayQueryParameter("codes", "STRING", codes)], cap, "condition persons", log)
    by_code = defaultdict(set)
    for r in cond_rows:
        by_code[r.code].add(r.person_id)
    cond = {k: set().union(*(by_code[c] for c in v)) & base for k, v in CONDITIONS.items()}
    for k, parts in UNIONS.items():
        cond[k] = set().union(*(cond[p] for p in parts))

    vid2gene = {v: g for g, cl in classes.items() for v in cl["merged"]}
    car_rows = run(client, f"""SELECT vid, p.element AS person_id
        FROM `{cdr}.cb_variant_to_person`, UNNEST(person_ids.list) p
        WHERE vid IN UNNEST(@vids)""",
                   [bigquery.ArrayQueryParameter("vids", "STRING", sorted(vid2gene))], cap, "carriers", log)
    found = {r.vid for r in car_rows}
    carriers = defaultdict(lambda: defaultdict(set))   # gene -> class -> persons
    for r in car_rows:
        g = vid2gene[r.vid]
        for c in ("lof", "plp", "merged"):
            if r.vid in classes[g][c]:
                carriers[g][c].add(r.person_id)

    N = len(base)
    try:
        from scipy.stats import fisher_exact
    except ImportError:
        fisher_exact = None

    def cell(g, c, k):
        a = len(carriers[g][c] & base & cond[k])
        car = len(carriers[g][c] & base)
        n_k = len(cond[k])
        b, cc, d = car - a, n_k - a, N - car - n_k + a
        exp = car * n_k / N if N else 0.0
        if min(a, b, cc, d) < FLOOR:
            return a, car, n_k, None, None
        p = fisher_exact([[a, b], [cc, d]], alternative="greater")[1] if fisher_exact else None
        return a, car, n_k, a / exp, p

    with open(out_md, "w") as out:
        w = lambda s="": print(s, file=out)
        w("# 0184 summary: positive-control genes (pooled; counts < 20 shown as <20)\n")
        w(f"- WGS persons: {len(wgs):,}; with a condition_occurrence row: {N:,} (the denominator)")
        w(f"- variants queried: {len(vid2gene):,}; found in cb_variant_to_person: {len(found):,}")
        w("\n## persons per condition (WGS with EHR)\n")
        for k in cond:
            w(f"- {k}: {m(len(cond[k]))}")
        w("\n## variants and carriers per gene\n")
        w("| gene | LOEUF | lof variants | plp variants | merged variants | lof carriers | plp carriers | merged carriers |")
        w("|---|--:|--:|--:|--:|--:|--:|--:|")
        for g in GENES:
            cl, ca = classes[g], carriers[g]
            w(f"| {g} | {loeuf.get(g, float('nan')):.2f} | {len(cl['lof']):,} | {len(cl['plp']):,} | {len(cl['merged']):,} | "
              f"{m(len(ca['lof'] & base))} | {m(len(ca['plp'] & base))} | {m(len(ca['merged'] & base))} |")
        w("\n## positive controls: carriers with the matching condition\n")
        w("| gene | condition | class | carriers with condition | carriers | enrichment (obs/exp) | one-sided Fisher p |")
        w("|---|---|---|--:|--:|--:|--:|")
        for g, ks in PAIRS.items():
            for k in ks:
                for c in ("lof", "plp", "merged"):
                    a, car, n_k, enr, p = cell(g, c, k)
                    w(f"| {g} | {k} | {c} | {m(a)} | {m(car)} | {'' if enr is None else f'{enr:.2f}'} | "
                      f"{'' if p is None else f'{p:.1e}'} |")
        keys = list(CONDITIONS) + list(UNIONS)
        w("\n## merged class: enrichment for every gene x condition (blank where a cell is < 20)\n")
        w("| gene | " + " | ".join(keys) + " |")
        w("|---|" + "--:|" * len(keys))
        for g in GENES:
            vals = []
            for k in keys:
                enr = cell(g, "merged", k)[3]
                vals.append("" if enr is None else f"{enr:.2f}")
            w(f"| {g} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:5])
