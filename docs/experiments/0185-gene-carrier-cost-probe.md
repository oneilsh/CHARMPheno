---
id: 185
slug: gene-carrier-cost-probe
status: done
model_class: none   # cost probe; nothing is extracted
cdr: v9
token: merged gene token (0184); arms merged_all (no LOEUF filter) and merged_con (LoF part limited to LOEUF < 0.6)
script: scripts/jobs/exp_0185.sh   # HAIL=1 on a Dataproc cluster adds the MatrixTable probe
---

# 0185 — Cost of genome-wide gene-carrier pairs

**Status:** done. **Date:** 2026-12-18. **Follows:** [0184](0184-gene-token-positive-controls.md).

## Why

0184 was a go for in-model gene tokens. The corpus needs (person, gene) carrier pairs for
every gene, not just eight. There are two routes:

1. **BigQuery `cb_variant_to_person`.** 0184's 3,565 variants in 8 genes billed 8 GB.
   Genome-wide is about 700k variants, which could approach a full scan of the 20 TB
   `person_ids` column (over $100).
2. **Hail on the WGS exome split MatrixTable, on Dataproc.** This costs cluster time
   instead of bytes billed. It also gives genotypes, and so zygosity.

This probe prices route 1 from dry-runs, which bill nothing. 0184 billed exactly its
dry-run estimates, so the dry-runs are a reliable price. It also describes route 2's
input: rows, columns, partitions, fields and size on GCS.

## Design

- Variant lists come from the 0182 extract under the 0184 merged rule. There are two
  arms:
  - `merged_all`: no LOEUF filter;
  - `merged_con`: the LoF part only in genes with LOEUF < 0.6.
- The dry-runs run in chunks of 20,000 variants. A full-scan dry-run is the reference.
- With `HAIL=1`: `describe()`, row and column counts, partitions, and `gsutil du -s` of
  the exome split MT.

## Run log

- 2026-12-18, 5822ef4e, cluster master: the BigQuery part finished. The Hail part
  failed with `ModuleNotFoundError: No module named 'hail'`: this cluster's Python has no
  Hail.
- 2026-12-18: the maintainer prefers cluster hours (about $2.39/h for an 8-worker
  cluster) to a $128 scan. The probe gains a timed genotype pass over a spread sample of
  exome MT partitions (default 64), extrapolated to a full pass on the same cluster. It
  reads every genotype in those partitions, so it is an upper bound for an extraction
  that keeps only the token variants' rows. Rerun on a Hail cluster with `NO_BQ=1 HAIL=1`.

- 2026-12-18, 9cf2312c, Hail cluster (8 × n2-standard-4):
  - The `gsutil du -s` listing held the driver for about 40 minutes with no Spark tasks.
    It has been removed from the probe.
  - The exome split MT has 126,050 partitions, 51,471,563 rows, 535,662 columns and
    1.52 TB on GCS.
  - Entry fields: GT, GQ, AD, FT, PS, RGQ. Row fields include `variant_qc` and `info`
    (AC, AF, AN, `homozygote_count`).
  - The 64-partition full-genotype sample read 9.93B genotypes in 111 s, which
    extrapolates to about 60.6 h for a full pass. The recorded parallelism (2) was taken
    at startup, before dynamic allocation scaled up, so this number is unreliable.
  - A full pass is not the extraction's access pattern anyway.
- 2026-12-18: added `FILTERED=<fraction>`. It times an index-seeking read
  (`hl.filter_intervals` with point intervals, then an exact allele match) of a random
  fraction of the merged_all variants, and extrapolates by variant count. It also
  reports the share found in the exome MT and the executors registered. Tested locally
  with Hail 0.2.134 on a synthetic MT: it found 20 of 21 variants (the absent one
  correctly missed) and 279 carrier genotypes, matching a direct count.

- 2026-12-18, 726cf707, Hail cluster (8 executors at the end): `FILTERED=0.01` done in
  148 s.

## Results

| variant list | variants | genes | chunks of 20k | dry-run total | price |
|---|--:|--:|--:|--:|--:|
| merged_all | 738,146 | 17,354 | 37 | 757,926 GB | about $4,737 |
| merged_con | 174,393 | 6,797 | 9 | 184,360 GB | about $1,152 |
| full scan of `person_ids` (reference) | | | | 20,456 GB | about $128 |

**Each chunk is priced as a full scan** (about 20,480 GB per chunk). The table is
clustered on `vid`, but 20,000 variants from thousands of genes touch nearly every block,
so pruning is lost. Chunking multiplies the cost and saves nothing.

**Hail filtered read** (the extraction's access pattern):

| measure | value |
|---|--:|
| variants sampled (1% of merged_all) | 7,419 |
| found in the exome MT | 7,380 (99.5%) |
| carrier genotypes | 36,611 |
| time | 148 s |
| extrapolated, all 738,146 variants | about 4.1 h, about $9.79 at $2.39/h |

The extrapolation is linear in variant count. It is probably pessimistic: the fixed
startup cost is spread over 100× more work in a full run, and neighbouring variants
share partitions.

**Carrier density:** 36,611 carrier genotypes over 7,380 variants is about 5 per variant.
Scaled up, that is about 3.7M carrier genotypes, or about 6.8 variant-level tokens per WGS
participant under the merged_all rule (no LOEUF filter). This is consistent with 0183's
allele-frequency estimate.

## Decision

The extraction uses **Hail on the exome split MT** (about 4 h of cluster time, about $10)
instead of a full BigQuery scan (about $128):
- it is about 13× cheaper;
- it gives genotypes, so zygosity comes for free;
- 99.5% of the token variants are in the exome MT.

## Interpretation

- **The BigQuery route costs one full scan, about $128, if done in a single query.** That
  is a join against a variant-list table, written to a destination table in the
  workspace dataset.
- **The cost does not depend on how many variants are in the list.** So the scan should
  cover the whole 0182 extract (1,186,543 variants). Any later token rule, LOEUF arm or
  AF cut can then be applied to the stored (vid, person) pairs without another scan.
- **There is no zygosity on this route.**
- **The Hail route needs Hail on the cluster.** It would cost cluster hours instead of
  bytes billed, and would give zygosity. Its input size and wall time are still unknown.
