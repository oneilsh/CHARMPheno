---
id: 183
slug: variant-token-rules
status: done
model_class: none   # data scouting: no fit
cdr: v9
source: 0182 extract (lof_plp.tsv.gz) + gnomAD v4.1 constraint (analysis/cloud/reference/)
lof_rule: LOFTEE HC on the MANE/canonical transcript, no LOFTEE flags, AoU max subpop AF < 1e-3
plp_rule: every ClinVar RCV class P/LP, best review status >= 1 star, any AF
constraint: gnomAD v4.1 LOEUF (lof.oe_ci.upper); bins < 0.35, 0.35-0.6, >= 0.6, none
script: scripts/jobs/exp_0183.sh
---

# 0183 — Token rules for a gene-level variant domain

**Status:** done. **Date:** 2026-12-18. **Follows:** [0182](0182-vat-lof-plp-extract.md).

## Why

0182 showed two things:

- Almost every candidate variant is ultra-rare, so tokens must be gene-level.
- LOFTEE HC reaches nearly every gene, so the loss-of-function tokens need a gene filter.

The filter should not use disease knowledge. A filter built from Monarch or ClinVar
genes would mostly let the model rediscover curated links, and could not surface
anything new.

The decided direction (maintainer, 2026-12-18):

- **Discovery tokens:** "rare, unflagged high-confidence loss of function in gene G",
  restricted to genes under LoF constraint (gnomAD LOEUF). Both come from sequence and
  population data, not from patients or disease labels.
- **Known tokens:** "ClinVar P/LP in gene G", as a separate token class. It also covers
  pathogenic missense, which LoF misses.
- **Curated sets are for evaluation, not filtering.**
  - Positive control: Monarch gene-to-disease links (keyed by Mondo ID). Do topics and
    Mondo nodes recover them?
  - Discovery: associations in constrained genes with no curated disease link.

This experiment counts what each rule keeps:

- variants and genes;
- genes per LOEUF bin, and their overlap with ClinVar P/LP genes;
- expected tokens per person: sum over variants of 2 × AoU AF;
- genes binned by expected carriers in the WGS cohort.

It is computed locally from the 0182 extract, with no BigQuery and no person-level
data. The per-person sizing from `cb_variant_to_person` comes after.

## Design

- **One row per variant:** MANE Select, else canonical, else the first row. LOFTEE is
  judged on that transcript.
- **gnomAD join:** by gene symbol. Symbols shared by several Ensembl genes (512 in the
  table) take the lowest LOEUF. Symbols missing from gnomAD are counted and land in
  "no constraint".
- **gnomAD reference:** reduced and committed with its provenance
  (`analysis/cloud/reference/README.md`), because the workbench VM may not reach
  public buckets.
- **Expected values:** expected tokens and carriers come from AoU allele frequencies.
  They are estimates, not counts. The per-gene table (`genes.tsv.gz`) stays in the
  workspace.

## Run log

- 2026-12-18 16:39 UTC, ad6726f0: failed with `KeyError: 'mane_select'`. The rules
  script used draft column names. The 0182 extract keeps the VAT's names
  (`is_canonical_transcript`, `mane_select_name`, `clinvar_rcv_num_stars`). Fixed; the
  test input is now built with 0182's own awk filter.

- 2026-12-18, 9d61ff01: done.

## Results

All counts are variants or genes. Expected values come from AoU allele frequencies
(2 × AF summed over variants), not from person counts.

- **Variants considered:** 1,186,543 (one primary row each).
- **gnomAD join:** 1,339 VAT gene symbols are not in the gnomAD table. They are probably
  older or alternate symbols, and they land in "no constraint". 6 symbols map to
  several Ensembl genes.

**Rare unflagged LOFTEE HC (max subpopulation AF < 1e-3), by gene LOEUF:**

| LOEUF | variants | genes | genes also with ClinVar P/LP | expected tokens per person |
|---|--:|--:|--:|--:|
| < 0.35 | 31,368 | 1,329 | 383 | 0.199 |
| 0.35–0.6 | 92,908 | 2,392 | 553 | 0.521 |
| ≥ 0.6 | 552,048 | 12,149 | 2,663 | 5.561 |
| no constraint | 31,345 | 1,260 | 221 | 0.379 |

**ClinVar P/LP** (all classes P/LP, ≥ 1 star, any AF): 53,998 variants in 4,048
genes, about 5.76 expected tokens per person.

**Genes by expected LoF carriers in the WGS cohort (535,662 persons):**

| LOEUF | < 20 | 20–100 | 100–1000 | ≥ 1000 |
|---|--:|--:|--:|--:|
| < 0.35 | 447 | 644 | 229 | 9 |
| 0.35–0.6 | 366 | 1,250 | 760 | 16 |
| ≥ 0.6 | 927 | 3,527 | 7,381 | 314 |
| no constraint | 350 | 408 | 473 | 29 |

## Interpretation

- **The discovery domain is very sparse.**
  - LOEUF < 0.6 gives 3,721 genes and about 0.72 expected tokens per person. Under a
    Poisson approximation, about half of WGS participants have no discovery token at all.
  - 2,908 of those genes expect at least 20 carriers among all WGS participants, fewer
    within the EHR corpus.
  - 2,785 of the 3,721 constrained genes have no ClinVar P/LP variant in this extract.
    That is the candidate discovery space, before Monarch is checked.
- **Most loss-of-function mass is in tolerant genes** (LOEUF ≥ 0.6: 5.6 tokens per
  person, 12,149 genes). The LOEUF filter removes it.
- **The ClinVar class is dominated by common variants.** 5.76 expected tokens per
  person cannot come from rare variants. It comes from a few common P/LP variants
  (HFE-like) and heterozygous carriers of recessive conditions. As tokens these say
  little, so the class needs an AF split (rare vs common), and later zygosity
  (biallelic for recessive genes).
- **At about 0.7 tokens per document, variant tokens would barely shape the topics.**
  They would be passengers: each gene's topic distribution would be close to the mean
  topic loading of its carriers. That amounts to a carrier-vs-topic association, so it
  is probably cleaner to run it directly, after the fit:
  - for each gene, compare carriers' topic loadings (or Mondo node scores) with
    non-carriers';
  - adjust for ancestry with the AoU PCs (`aux/pca`) and correct for multiple testing.

  This keeps ancestry and LD out of the topic fit and gives calibrated p-values.
  In-model tokens stay an option for a later experiment.
- **gnomAD join fix:** joining through HGNC ids (VAT `hgnc_id` → HGNC's Ensembl id →
  gnomAD `gene_id`) would recover most of the 1,339 unmatched symbols.
