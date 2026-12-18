---
id: 184
slug: gene-token-positive-controls
status: planned
model_class: none   # go/no-go before any fit
cdr: v9
source: 0182 extract + cb_variant_to_person + condition_occurrence (SNOMED descendants)
token: merged gene token "rare damaging variant in G" = (LOFTEE HC, unflagged) or (ClinVar P/LP, all classes, >= 1 star); AoU max subpop AF < 1e-3
cost_guard: dry-run every query; abort above CAP_GB (default 50); maximum_bytes_billed = cap
script: scripts/jobs/exp_0184.sh
---

# 0184 — Gene tokens: go/no-go from positive-control genes

**Status:** planned. **Date:** 2026-12-18. **Follows:** [0183](0183-variant-token-rules.md).

## Why

The maintainer wants variant information as **tokens in the model**, not as a post-fit
association test.

0183's expected density is about 0.7 discovery tokens per person. That does not settle
whether in-model tokens can work. The gate routes a labelled person's tokens to that
person's Mondo node topics, so a gene's tokens accumulate in a node's topic when carriers
are enriched among the node's documents.

The question that decides it: for known gene-disease pairs, are there enough carriers
**with the condition** for a topic to learn the gene?

**Token rule (merged; maintainer, 2026-12-18).** One gene token, "rare damaging variant
in G". A variant counts if either:
- it is unflagged LOFTEE HC, or
- it is ClinVar P/LP (every class P/LP, at least 1 star),

and its AoU maximum subpopulation AF is below 1e-3 in both cases. Common ClinVar
variants are out.

In 0183 the LoF part also required gene LOEUF < 0.6. But most classic adult-onset disease
genes are not LoF-constrained (from the committed gnomAD table):

| gene | LOEUF |
|---|--:|
| PKD1 | 0.36 |
| TTN | 0.48 |
| MYH7 | 0.64 |
| PKD2 | 0.68 |
| BRCA2 | 0.80 |
| BRCA1 | 0.89 |
| MYBPC3 | 0.92 |
| LDLR | 1.09 |

Constraint measures selection on fitness, and these diseases barely affect it. So this
run reports the LoF part with and without the constraint filter. The ClinVar part brings
such genes back.

## Design

**Positive-control pairs** (heterozygous damaging variants cause the disease):

| gene | condition |
|---|---|
| PKD1, PKD2 | polycystic kidney disease |
| BRCA1, BRCA2 | breast or ovarian cancer |
| LDLR | familial hypercholesterolemia; hypercholesterolemia (broad) |
| TTN | dilated cardiomyopathy |
| MYBPC3 | hypertrophic cardiomyopathy |
| MYH7 | hypertrophic cardiomyopathy; dilated cardiomyopathy |

**Inputs:**
- **Conditions:** persons with a `condition_occurrence` on a descendant of a SNOMED code,
  given by code in the script. The resolved concept names go to the workspace run log
  only. This stands in for the Mondo node, because the 0181 bundle died with the
  cluster's HDFS.
- **Denominator:** WGS persons (from the CRAM manifest) with any `condition_occurrence`.
- **Carriers:** `cb_variant_to_person` over each gene's rare variants from the 0182
  extract. A carrier means a non-reference genotype; zygosity is not available.

**Analysis:**
- Every gene is crossed with every condition. The matching cells are the positive
  controls; the rest are negative controls.
- Each cell reports observed/expected enrichment and a one-sided Fisher test.

**Disclosure:**
- Counts below 20 print as `<20`.
- Ratios and p-values print only when all four cells of the 2×2 table are at least 20.
- Person ids stay in memory and are never written.

**Cost:** each query is dry-run first and aborts above `CAP_GB` (default 50 GB), which is
also set as `maximum_bytes_billed`. Expected spend is a few dollars at most.

## Decision criteria (fixed before the run)

Merged class, positive-control cells:

- **Go:** at least 3 positive-control pairs have
  - 20 or more carriers with the condition,
  - enrichment of at least 2,
  - one-sided Fisher p < 1e-3,

  and the negative-control cells that print have a median enrichment between 0.7 and
  1.4.
- **No-go:** no positive-control pair reaches 20 carriers with the condition. Gene tokens
  would be too sparse for topics to learn even the strongest known links in this cohort.
- **In between:** recorded as marginal; the maintainer decides. The options are:
  - drop the LOEUF filter;
  - add rare missense variants (REVEL);
  - wait for zygosity.

## Run log

## Results

Pending.
