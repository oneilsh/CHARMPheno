"""Exp 0182 summary: pooled counts over the extracted VAT rows (variant annotation only).

Counts variants and genes, never persons, so the output is safe to paste and commit.
Usage: python3 exp_0182_summary.py lof_plp.tsv > summary.md
"""
import csv
import sys
from collections import Counter

PLP = {"pathogenic", "likely pathogenic"}


def af_bin(x: str) -> str:
    if x == "":
        return "missing"
    v = float(x)
    for cut, name in ((1e-4, "<1e-4"), (1e-3, "<1e-3"), (1e-2, "<1e-2"), (5e-2, "<0.05")):
        if v < cut:
            return name
    return ">=0.05"


def main(path: str) -> None:
    csv.field_size_limit(sys.maxsize)
    rows = 0
    vid_class: dict[str, set[str]] = {}
    vid_af: dict[str, str] = {}
    vid_canonical: set[str] = set()
    genes: dict[str, set[str]] = {"plp_strict": set(), "plp_mixed": set(), "lof_hc": set()}
    lof_filters = Counter()
    contigs: set[str] = set()
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows += 1
            vid = r["vid"]
            cls = vid_class.setdefault(vid, set())
            comps = [c.strip() for c in r["clinvar_classification"].lower().split(",") if c.strip()]
            if comps and any(c in PLP for c in comps):
                cls.add("plp_strict" if all(c in PLP for c in comps) else "plp_mixed")
            if r["LoF"] == "HC":
                cls.add("lof_hc")
                lof_filters[r["LoF_flags"] or "(none)"] += 1
            vid_af.setdefault(vid, r["gvs_max_af"])
            if r["is_canonical_transcript"] == "true" or r["mane_select_name"]:
                vid_canonical.add(vid)
            g = r["hgnc_id"] or r["gene_symbol"]
            if g:
                for c in cls:
                    genes[c].add(g)
            contigs.add(r["contig"])
    combos = Counter("+".join(sorted(c)) or "(none)" for c in vid_class.values())
    bins = Counter(af_bin(a) for a in vid_af.values())
    print("# 0182 summary (variants and genes; no person counts)\n")
    print(f"- (variant, transcript) rows kept: {rows:,}")
    print(f"- distinct variants: {len(vid_class):,}; with a canonical or MANE row: {len(vid_canonical):,}")
    print(f"- distinct contigs: {len(contigs)}")
    print("\n## variants by class (plp_strict: every ClinVar RCV class is P/LP; plp_mixed: P/LP among others)\n")
    for k, v in combos.most_common():
        print(f"- {k}: {v:,}")
    print("\n## distinct genes by class (HGNC id, else symbol)\n")
    for k, v in genes.items():
        print(f"- {k}: {len(v):,}")
    print(f"- union: {len(set().union(*genes.values())):,}")
    print("\n## variants by AoU maximum subpopulation AF (gvs_max_af)\n")
    for k in ("<1e-4", "<1e-3", "<1e-2", "<0.05", ">=0.05", "missing"):
        print(f"- {k}: {bins.get(k, 0):,}")
    print("\n## LOFTEE flags on HC rows (top 10)\n")
    for k, v in lof_filters.most_common(10):
        print(f"- {k}: {v:,}")


if __name__ == "__main__":
    main(sys.argv[1])
