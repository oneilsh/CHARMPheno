---
id: 182
slug: vat-lof-plp-extract
status: done
model_class: none   # data scouting: no fit
cdr: v9
source: gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/vat/vat_complete.bgz.tsv.gz
keep_plp: any ClinVar RCV class is pathogenic or likely pathogenic (any AF)
keep_lof: LOFTEE LoF == HC and gvs_max_af < 0.05
script: scripts/jobs/exp_0182.sh
---

# 0182 — Candidate variants for a gene-level variant domain (VAT extract)

**Status:** done. **Date:** 2026-12-18. **Follows:** the variant-data scouting of
2026-12-18 (chat; summarized under Background).

## Why

We are considering a variant domain for the topic model. Its tokens would be
gene-level: "this person has a rare damaging variant in gene G". That is option 3
from the scouting discussion:

- ClinVar pathogenic or likely pathogenic variants;
- plus rare LOFTEE high-confidence loss-of-function variants;
- collapsed to the gene.

Gene tokens can be checked against Monarch's gene-to-disease associations, which are
keyed by Mondo ID.

Common variants stay out, for two reasons:

- **Linkage disequilibrium.** Variants in one haplotype block co-occur almost
  perfectly, which would make coherent topics with no clinical meaning.
- **Ancestry.** Allele frequencies differ by ancestry, and ancestry correlates with
  EHR patterns.

Rare variants mostly avoid LD. The later topic check measures how close each topic's
top genes are on the genome against random gene sets, to see whether topics are
surfacing genomic regions.

This experiment is the first step. It makes one pass over the 175 GB variant
annotation table (VAT) and extracts the candidate rows, so that later steps can:

- choose the token rule (AF cut, ClinVar strictness, review stars);
- size the domain, using per-person counts from `cb_variant_to_person`, pooled only.

The extract has no person ids.

## Background (scouting, 2026-12-18)

- **WGS:** 535,662 distinct `person_id`s in the v9 CRAM manifest. The
  `cb_search_person` genomic flags (`has_whole_genome_variant`, `has_array_data`) are
  0 for everyone in this CDR, so they can't be used.
- **`cb_variant_to_person`:** `vid` → `person_ids`. It has 1.6B rows and is about
  20 TB, clustered on `vid`.
  - A one-variant lookup billed 0.01 GB.
  - `person_ids` is a Parquet-style list: `ARRAY_LENGTH(person_ids.list)`.
  - There is no zygosity.
  - It lists alt-allele carriers. Where the GRCh38 reference holds the minor allele,
    that is nearly everyone: `13-32355250-T-C` has 535,193 carriers. So tokens need
    an AF filter on the alt allele.
- **VAT:** one row per (variant, transcript), 114 columns. These include:
  - AoU (`gvs_*`) and gnomAD allele frequencies by subpopulation;
  - gene symbol, HGNC id, gene OMIM id, consequence;
  - canonical and MANE flags;
  - REVEL, SpliceAI, GERP;
  - ClinVar classification and review stars;
  - LOFTEE (`LoF`, `LoF_filter`, `LoF_flags`, `LoF_info`).

  In the first 2M rows, value formats are:
  - ClinVar classes are lowercase comma lists, e.g. "uncertain significance,pathogenic";
  - stars are a parallel comma list;
  - `is_canonical_transcript` is "true", "false" or empty;
  - `LoF` is HC, LC or empty.
- **Hail 0.2.138** is installed on the plain VM, but it can't read `gs://` there (no
  GCS connector). Genotype-level work, such as zygosity, needs a Dataproc cluster.

## Design

`scripts/jobs/exp_0182.sh` runs this pipeline:

1. `gsutil cat` (requester-pays) → `bgzip -dc` (or `gunzip`);
2. `grep` prefilter: lines containing "HC" or "pathogenic";
3. `exp_0182_extract.awk`: the real filter, by column name, keeping 20 columns.

The filter is a superset on purpose. It keeps ClinVar P/LP at any frequency (for
example HFE C282Y), and it keeps mixed ClinVar lists that include a P/LP class. The
summary separates:

- `plp_strict`: every RCV class is P/LP;
- `plp_mixed`;
- `lof_hc`.

`exp_0182_summary.py` writes pooled counts only:

- variants by class;
- distinct genes by class;
- variants by AF bin;
- LOFTEE flags.

These count variants and genes, never persons. The extract, `lof_plp.tsv.gz`, stays in
the workspace run dir.

## Run log

- 2026-12-18: launched on the plain workbench VM (same region as the bucket, so no
  transfer charge). Finished 16:04 UTC, rc 0; outputs copied to the run dir.

## Results

All counts are variants or genes, never persons.

- **Rows:** 3,428,040 (variant, transcript) rows kept.
- **Variants:** 1,186,543 distinct; 1,102,529 have a canonical or MANE row.
- **Contigs:** 24.

| variant class | variants |
|---|--:|
| LOFTEE HC only | 1,121,458 |
| LOFTEE HC and ClinVar P/LP (strict) | 37,145 |
| ClinVar P/LP (strict) only | 16,854 |
| ClinVar P/LP (mixed list) only | 9,007 |
| LOFTEE HC and ClinVar P/LP (mixed) | 2,079 |

| class | distinct genes (HGNC id) |
|---|--:|
| ClinVar P/LP strict | 7,261 |
| ClinVar P/LP mixed | 4,099 |
| LOFTEE HC | 20,892 |
| union | 21,768 |

| AoU maximum subpopulation AF | variants |
|---|--:|
| < 1e-4 | 1,109,845 |
| 1e-4 to 1e-3 | 63,931 |
| 1e-3 to 1e-2 | 10,619 |
| 1e-2 to 0.05 | 2,089 |
| ≥ 0.05 (P/LP kept at any AF) | 59 |

LOFTEE flags on HC rows (rows, not variants):
- none: 1,896,390
- NON_CAN_SPLICE: 672,830
- PHYLOCSF_WEAK: 355,366
- SINGLE_EXON: 18,599
- other: under 14k each

## Interpretation

- **Almost everything is ultra-rare.** 94% of variants have a maximum subpopulation AF
  below 1e-4, mostly singletons and doubletons. As variant-level tokens they would fall
  under `min_df`. Collapsing to the gene is necessary, not optional.
- **High-confidence LoF reaches 20,892 genes, nearly every protein-coding gene.** Most
  of those genes tolerate heterozygous loss of function. Gene tokens from LOFTEE HC
  alone would be mostly noise unless a gene filter is added, either:
  - genes with a disease association (Monarch gene-to-disease, keyed by Mondo ID), or
  - LoF-constrained genes (gnomAD LOEUF), which is not in the VAT.
- **ClinVar P/LP (strict) is about 54k variants in 7,261 genes.** That is a cleaner core,
  restricted to what ClinVar has seen.
- **LOFTEE flags.** NON_CAN_SPLICE and PHYLOCSF_WEAK are the common soft flags. The usual
  conservative rule keeps only unflagged HC.
- **Next: per-person token counts.** Those need carrier lookups. Rare variants are spread
  over the whole `vid` range, so a batched `cb_variant_to_person` lookup may prune poorly.
  Dry-run first, with a byte cap. The alternative is the exome MatrixTable with Hail on
  Dataproc, which also gives zygosity.
