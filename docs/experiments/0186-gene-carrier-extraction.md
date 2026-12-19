---
id: 186
slug: gene-carrier-extraction
status: done
model_class: none   # data extraction for the gene domain
cdr: v9
source: WGS exome split MT (Hail) + 0182 extract + gnomAD v4.1 constraint
variants: merged_all = (LOFTEE HC, unflagged) or (ClinVar P/LP, all classes, >= 1 star), AoU max subpop AF < 1e-3; merged_con (LoF part in LOEUF < 0.6 genes) flagged per variant
output: gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/merged_all  # patient-level; in-boundary only
script: scripts/jobs/exp_0186.sh
---

# 0186 — Extract gene-token carrier genotypes (Hail, exome MT)

**Status:** done. **Date:** 2026-12-18. **Follows:** [0185](0185-gene-carrier-cost-probe.md).

## Why

0184 was a go for in-model gene tokens. 0185 chose Hail on the exome split MT, about
4 h and about $10, over a $128 BigQuery scan. This experiment extracts the carrier
genotypes once, for the merged rule without the LOEUF filter. The constrained arm is a
subset, flagged per variant, so both 0184/0183 arms can be built from this one extract.

## Design

- **Variants:** 738,146 from the 0182 extract. One primary row per variant (MANE, else
  canonical), merged rule, AoU max subpopulation AF < 1e-3.
- **Read:** per contig, `hl.filter_intervals` on point intervals, then an exact allele
  match. Entries are kept where `GT` is non-reference.
- **Output (patient-level, staging bucket only, never the repo or `~`):**
  - `variants.tsv.gz`: vid, gene, HGNC id, lof / plp / con flags, LOEUF, AF;
  - `carriers/contig=<chrN>/`: Parquet with `vid`, `person_id`, `is_hom`, `GQ`, `FT`.

  GQ and FT are kept so genotype QC can be chosen later without rerunning.
- **Resumable:** a contig whose `_SUCCESS` exists is skipped.
- **Summary (pooled, < 20 masked):**
  - carrier genotypes, homozygous count, GQ < 20, FT not PASS;
  - for each arm: gene tokens per WGS participant (mean and histogram), and genes with
    ≥ 20 carriers.
- **Tested locally** with Hail 0.2.134 on a synthetic MT. It matched a direct Hail count
  (2,003 carrier genotypes, 930 homozygous), dropped common variants, skipped a variant
  absent from the MT, and skipped written contigs on rerun.

## Run log

- 2026-12-18, a47ad8bf: the first write failed, `404 The specified bucket does not exist`.
  The mount folder `dataproc-staging-bayesian-phenotyping-for-rare-disease-v9` is backed
  by the bucket `dataproc-staging-wb-astute-amaranth-4999`. The folder name is the
  workbench display name, not the bucket name. `OUT` now defaults to the real bucket.
  Nothing had been read or written.

- 2026-12-18 20:51 UTC, f0f1637d: started on the Hail cluster (8 × n2-standard-4).
  738,146 variants (con: 174,393). chr1 (74,471 variants) took 3,276 s. At that rate the
  whole run is about 9 h (about $22), about twice the 0185 estimate: writing every
  carrier genotype row costs more than 0185's count-only aggregate.
- 2026-12-19 06:09 UTC: DONE. All 24 contigs written (24 `contig=` folders in the bucket).
  Wall time 9 h 18 min (about $22). Per-contig time tracked variant count, about 44 s per
  1,000 variants.

## Results

Pooled; counts < 20 masked. Denominator: 535,662 WGS participants.

**Variants and genotypes**

| | count |
|---|--:|
| token variants | 738,146 |
| with ≥ 1 carrier | 733,933 (99.4%) |
| carrier genotypes | 3,691,723 |
| homozygous | 28,619 (0.78%) |
| GQ < 20 | 82,013 (2.2%) |
| FT set and not PASS | 3,061 (0.08%) |

**Gene tokens per participant (distinct genes)**

| | merged_all | merged_con |
|---|--:|--:|
| mean | 6.69 | 1.73 |
| 0 tokens | 869 | 98,591 |
| 1 | 5,276 | 164,712 |
| 2 | 16,332 | 139,006 |
| 3–5 | 165,325 | 128,120 |
| 6–10 | 305,125 | 5,077 |
| 11–20 | 42,532 | 63 |
| > 20 | 203 | 93 |
| genes with a carrier | 17,324 | 6,781 |
| genes with ≥ 20 carriers | 14,991 | 4,926 |

## Reading

- **Density matches the plan.** 0185 expected about 6.8 variant-level tokens per person;
  the extract gives 6.89 variant-level (3.69M / 535,662) and 6.69 distinct genes. The
  constrained arm gives 1.73. That is above the 0.72 0183 projected, because 0183's figure
  counted constrained LoF alone, and merged_con also carries every rare ClinVar P/LP.
  Nearly every participant (all but 869) has at least one merged_all token; 82% have one
  in the constrained arm.
- **Genotype QC is a small question.** GQ < 20 is 2.2% and failed FT is 0.08%. Dropping
  both changes density little; the corpus spec can just filter them.
- **Homozygous tokens are rare** (28,619 genotypes, under 0.8%), so a separate biallelic
  token would be thin at the gene level. It stays a later option.
- **Vocabulary is wide but supported.** 14,991 genes (merged_all) and 4,926 (merged_con)
  clear the 20-carrier floor, so most of the vocabulary can be reported without masking.
- **Outlier participants to check.** The merged_con tail is not monotone: 93 participants
  have > 20 constrained-gene tokens but only 63 have 11–20. With a 1.73 mean that tail
  looks like sample artefacts (contamination or a bad call set), not biology; merged_all
  has 203 participants above 20. The corpus build should check these against AoU sample
  QC flags, or cap tokens per participant, before fitting.

