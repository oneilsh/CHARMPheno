---
id: 184
slug: gene-token-positive-controls
status: done
model_class: none   # go/no-go before any fit
cdr: v9
source: 0182 extract + cb_variant_to_person + condition_occurrence (SNOMED descendants)
token: merged gene token "rare damaging variant in G" = (LOFTEE HC, unflagged) or (ClinVar P/LP, all classes, >= 1 star); AoU max subpop AF < 1e-3
cost_guard: dry-run every query; abort above CAP_GB (default 50); maximum_bytes_billed = cap
script: scripts/jobs/exp_0184.sh
---

# 0184 — Gene tokens: go/no-go from positive-control genes

**Status:** done. **Date:** 2026-12-18. **Follows:** [0183](0183-variant-token-rules.md).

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

- 2026-12-18 17:24 UTC, 45f5005d: done in under a minute. Billed, all under the cap:

  | query | billed |
  |---|--:|
  | persons with a condition | 1.40 GB |
  | seed concepts | 0.73 GB |
  | condition persons | 4.39 GB |
  | carriers (3,565 variants, all found in `cb_variant_to_person`) | 8.02 GB |
  | **total** | **about 14.5 GB (about $0.09)** |

  The clustered carrier lookup pruned well, even for variants scattered over eight genes.
- **The polycystic kidney seed was wrong.** SNOMED 28770003 resolved to the infantile
  (autosomal recessive) type, not the adult dominant disease that PKD1/PKD2 cause. That
  gave only 41 persons, so the PKD pairs test nothing. A fix would define the condition
  from ICD-10-CM Q61.2/Q61.3 through "Maps to". It is not needed for the decision.

## Results

Pooled counts; counts < 20 are masked.

- **Denominator:** WGS persons with any `condition_occurrence`: 376,944 of 535,662.
- **Persons per condition:**

  | condition | persons |
  |---|--:|
  | breast cancer | 13,877 |
  | ovarian cancer | 1,769 |
  | breast or ovarian cancer | 15,322 |
  | familial hypercholesterolemia | 1,802 |
  | hypercholesterolemia (broad) | 69,417 |
  | dilated cardiomyopathy | 3,703 |
  | hypertrophic cardiomyopathy | 1,941 |
  | polycystic kidney disease (wrong seed, see run log) | 41 |

**Positive controls, merged token:**

| gene | condition | carriers with condition | carriers | enrichment | one-sided Fisher p |
|---|---|--:|--:|--:|--:|
| BRCA1 | breast or ovarian cancer | 239 | 831 | 7.08 | 2.2e-129 |
| BRCA2 | breast or ovarian cancer | 290 | 1,438 | 4.96 | 3.8e-113 |
| LDLR | familial hypercholesterolemia | 87 | 742 | 24.53 | 1.1e-89 |
| LDLR | hypercholesterolemia (broad) | 301 | 742 | 2.20 | 9.5e-45 |
| TTN | dilated cardiomyopathy | 149 | 2,752 | 5.51 | 1.1e-61 |
| MYBPC3 | hypertrophic cardiomyopathy | 99 | 584 | 32.92 | 2.6e-115 |
| MYH7 | hypertrophic cardiomyopathy | 40 | 454 | 17.11 | 1.0e-35 |
| MYH7 | dilated cardiomyopathy | <20 | 454 | | |
| PKD1, PKD2 | polycystic kidney disease | <20 | 300 / 107 | (wrong seed) | |

**Negative controls (merged; off-target cells that print):** 11 cells, enrichment 0.82 to
1.21, median 1.02.

**LoF part alone:**
- These genes are enriched without the ClinVar part, including those that are not
  LoF-constrained:

  | gene | condition | enrichment, LoF only |
  |---|---|--:|
  | LDLR (LOEUF 1.09) | familial hypercholesterolemia | 47.75 |
  | MYBPC3 (LOEUF 0.92) | hypertrophic cardiomyopathy | 35.80 |
  | BRCA1 (LOEUF 0.89) | breast or ovarian cancer | 7.24 |
  | BRCA2 (LOEUF 0.80) | breast or ovarian cancer | 6.58 |
  | TTN (LOEUF 0.48) | dilated cardiomyopathy | 5.31 |

- For these adult-onset genes, the ClinVar part supplies most carriers. Examples:
  BRCA2 has 1,432 ClinVar carriers against 172 LoF carriers; LDLR has 731 against 92.

## Decision

**Go** against the pre-registered criteria:
- 6 positive-control pairs have 20 or more carriers with the condition, enrichment 2.2 to
  32.9, and p ≤ 1e-35.
- The negative-control median is 1.02, inside 0.7 to 1.4.

Gene tokens carry enough signal for topics to learn known links in this cohort.
Carriers with the condition are 40 to 300 per pair here. The training corpus is a subset
(about 276k training documents against 377k persons here), so per-pair counts will be
somewhat lower but mostly above 20.

## Findings that shape the token rule

1. **A LOEUF filter on the LoF part would drop most adult-onset disease genes.** BRCA1/2,
   LDLR and MYBPC3 all have LOEUF ≥ 0.6, yet their LoF carriers are 6 to 48 times
   enriched for the matching condition. Constraint tracks selection on fitness, not
   disease in an adult EHR cohort. The merged token keeps these genes through ClinVar,
   but for genes that ClinVar has not curated, the filter would hide exactly this kind of
   signal.
2. **Dropping the filter has a cost.** It brings back 0183's tolerant-gene LoF mass:
   about 5.6 tokens per person over 12,149 genes, most of it noise. This is a trade-off
   to test in a fit, not one to settle here.
