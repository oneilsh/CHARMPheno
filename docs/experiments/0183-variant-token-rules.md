---
id: 183
slug: variant-token-rules
status: planned
model_class: none   # data scouting: no fit
cdr: v9
source: 0182 extract (lof_plp.tsv.gz) + gnomAD v4.1 constraint (analysis/cloud/reference/)
lof_rule: LOFTEE HC on the MANE/canonical transcript, no LOFTEE flags, AoU max subpop AF < 1e-3
plp_rule: every ClinVar RCV class P/LP, best review status >= 1 star, any AF
constraint: gnomAD v4.1 LOEUF (lof.oe_ci.upper); bins < 0.35, 0.35-0.6, >= 0.6, none
script: scripts/jobs/exp_0183.sh
---

# 0183 — Token rules for a gene-level variant domain

**Status:** planned. **Date:** 2026-12-18. **Follows:** [0182](0182-vat-lof-plp-extract.md).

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

## Results

Pending.
