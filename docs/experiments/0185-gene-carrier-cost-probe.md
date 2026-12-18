---
id: 185
slug: gene-carrier-cost-probe
status: planned
model_class: none   # cost probe; nothing is extracted
cdr: v9
token: merged gene token (0184); arms merged_all (no LOEUF filter) and merged_con (LoF part limited to LOEUF < 0.6)
script: scripts/jobs/exp_0185.sh   # HAIL=1 on a Dataproc cluster adds the MatrixTable probe
---

# 0185 — Cost of genome-wide gene-carrier pairs

**Status:** planned. **Date:** 2026-12-18. **Follows:** [0184](0184-gene-token-positive-controls.md).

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

## Results

Pending.
