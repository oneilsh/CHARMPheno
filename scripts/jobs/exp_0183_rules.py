"""Exp 0183: token-rule counts for a gene-level variant domain, from the 0182 VAT extract.

Inputs: 0182's lof_plp.tsv.gz (variant annotation, no persons) and the gnomAD v4.1
constraint table (analysis/cloud/reference/). Writes a pooled summary (counts of
variants and genes; expected tokens per person from allele frequencies) to stdout and a
per-gene table to argv[3] (workspace-internal: it carries AoU allele-frequency-derived
expected carrier counts per gene).

Per variant, one row is used: the MANE Select row, else the canonical row, else the first
row. LOFTEE is judged on that transcript.

Rules:
  lof_rare   LOFTEE LoF == HC, no LOFTEE flags, AoU max subpopulation AF < 1e-3
  plp        every ClinVar RCV class is pathogenic / likely pathogenic, and the best
             review status is >= 1 star; any AF

Expected tokens per person are sum_v 2 * gvs_all_af (the carrier probability of a rare
variant); gene-level counts per person are slightly lower when one person carries two
variants in a gene, which is rare at these frequencies.
"""
import csv
import gzip
import sys
from collections import defaultdict

WGS_PERSONS = 535_662   # distinct person_id in the v9 CRAM manifest (0182 background)
PLP = {"pathogenic", "likely pathogenic"}


def fnum(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load_constraint(path):
    """Symbol -> LOEUF. Symbols shared by several Ensembl genes take the lowest LOEUF
    (the most constrained reading); the count of such symbols is reported."""
    by_sym, collisions = {}, set()
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            v = fnum(r["lof.oe_ci.upper"])
            s = r["gene"]
            if s in by_sym:
                collisions.add(s)
                if v is not None and (by_sym[s] is None or v < by_sym[s]):
                    by_sym[s] = v
            else:
                by_sym[s] = v
    return by_sym, collisions


def primary_rows(path):
    """One row per vid: MANE Select, else canonical, else first seen."""
    best = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rank = 2 if r["mane_select_name"] else (1 if r["is_canonical_transcript"] == "true" else 0)
            cur = best.get(r["vid"])
            if cur is None or rank > cur[0]:
                best[r["vid"]] = (rank, r)
    return best


def loeuf_bin(v):
    if v is None:
        return "no constraint"
    return "<0.35" if v < 0.35 else ("0.35-0.6" if v < 0.6 else ">=0.6")


def carrier_bin(n):
    for cut, name in ((20, "<20"), (100, "20-100"), (1000, "100-1000")):
        if n < cut:
            return name
    return ">=1000"


def main(extract, constraint, gene_out):
    csv.field_size_limit(sys.maxsize)
    loeuf, collisions = load_constraint(constraint)
    rows = primary_rows(extract)
    var_counts = defaultdict(int)
    tokens = defaultdict(float)                 # expected tokens per person, by rule
    gene = defaultdict(lambda: {"lof_rare": 0.0, "plp": 0.0, "n_lof": 0, "n_plp": 0})
    unmatched = set()
    for vid, (_, r) in rows.items():
        sym = r["gene_symbol"]
        p = fnum(r["gvs_all_af"], 0.0)
        maxaf = fnum(r["gvs_max_af"], 0.0)
        comps = [c.strip() for c in r["clinvar_classification"].lower().split(",") if c.strip()]
        stars = [int(s) for s in r["clinvar_rcv_num_stars"].split(",") if s.strip().isdigit()]
        is_plp = bool(comps) and all(c in PLP for c in comps) and max(stars, default=0) >= 1
        is_lof = r["LoF"] == "HC" and not r["LoF_flags"] and maxaf < 1e-3
        if not sym or not (is_lof or is_plp):
            continue
        if sym not in loeuf:
            unmatched.add(sym)
        b = loeuf_bin(loeuf.get(sym))
        if is_lof:
            var_counts[("lof_rare", b)] += 1
            tokens[('lof_rare', b)] += 2 * p
            gene[sym]["lof_rare"] += 2 * p
            gene[sym]["n_lof"] += 1
        if is_plp:
            var_counts[("plp", "any")] += 1
            tokens[('plp', 'any')] += 2 * p
            gene[sym]["plp"] += 2 * p
            gene[sym]["n_plp"] += 1

    bins = ["<0.35", "0.35-0.6", ">=0.6", "no constraint"]
    g_lof = {b: {s for s, g in gene.items() if g["n_lof"] and loeuf_bin(loeuf.get(s)) == b} for b in bins}
    g_plp = {s for s, g in gene.items() if g["n_plp"]}
    print("# 0183 summary (variants and genes; expected tokens from allele frequencies; no person counts)\n")
    print(f"- variants considered (one primary row each): {len(rows):,}")
    print(f"- gene symbols not in the gnomAD table: {len(unmatched):,}; symbols with several Ensembl genes: {len(collisions):,}\n")
    print("## rare unflagged LOFTEE HC (max subpop AF < 1e-3), by gene LOEUF\n")
    print("| LOEUF | variants | genes | genes also with ClinVar P/LP | expected tokens per person |")
    print("|---|--:|--:|--:|--:|")
    for b in bins:
        print(f"| {b} | {var_counts[('lof_rare', b)]:,} | {len(g_lof[b]):,} | {len(g_lof[b] & g_plp):,} | {tokens[('lof_rare', b)]:.3f} |")
    print(f"\n## ClinVar P/LP (all classes P/LP, >= 1 star, any AF)\n")
    print(f"- variants {var_counts[('plp', 'any')]:,}; genes {len(g_plp):,}; expected tokens per person {tokens[('plp', 'any')]:.3f}")
    print("\n## genes by expected LoF carriers in the WGS cohort (2 * sum AF * persons)\n")
    print("| LOEUF | <20 | 20-100 | 100-1000 | >=1000 |")
    print("|---|--:|--:|--:|--:|")
    for b in bins:
        c = defaultdict(int)
        for s in g_lof[b]:
            c[carrier_bin(gene[s]["lof_rare"] * WGS_PERSONS)] += 1
        print(f"| {b} | " + " | ".join(f"{c[k]:,}" for k in ("<20", "20-100", "100-1000", ">=1000")) + " |")
    with gzip.open(gene_out, "wt", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["gene_symbol", "loeuf", "n_lof_rare", "exp_lof_carriers", "n_plp", "exp_plp_carriers"])
        for s in sorted(gene):
            g = gene[s]
            w.writerow([s, loeuf.get(s, ""), g["n_lof"], round(g["lof_rare"] * WGS_PERSONS, 1),
                        g["n_plp"], round(g["plp"] * WGS_PERSONS, 1)])


if __name__ == "__main__":
    main(*sys.argv[1:4])
