---
id: 186
slug: gene-carrier-extraction
status: running
model_class: none   # data extraction for the gene domain
cdr: v9
source: WGS exome split MT (Hail) + 0182 extract + gnomAD v4.1 constraint
variants: merged_all = (LOFTEE HC, unflagged) or (ClinVar P/LP, all classes, >= 1 star), AoU max subpop AF < 1e-3; merged_con (LoF part in LOEUF < 0.6 genes) flagged per variant
output: gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/merged_all  # patient-level; in-boundary only
script: scripts/jobs/exp_0186.sh
---

# 0186 — Extract gene-token carrier genotypes (Hail, exome MT)

**Status:** running. **Date:** 2026-12-18. **Follows:** [0185](0185-gene-carrier-cost-probe.md).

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

## Results

Pending.
