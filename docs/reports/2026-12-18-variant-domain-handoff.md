# Variant domain: state of play (handoff, 2026-12-18)

The working notes for adding a genetic-variant domain to the DAG-gated topic model.
Experiments 0182–0186 hold the details; this note is the map.

## Goal and decisions so far (maintainer)

**Goal.** Put variants **in the model** as tokens of a gene domain. A post-fit
carrier-vs-topic association test is out of scope.

**Token.** One gene-level token, "rare damaging variant in gene G". A variant counts if
its AoU maximum subpopulation AF is below 1e-3, and either:
- it is LOFTEE HC loss of function with no LOFTEE flags, or
- it is ClinVar P/LP (every RCV class P/LP, at least 1 star).

Common ClinVar variants are excluded.

**Gene filter.** Still open: two arms, to be compared in a fit.
- `merged_all`: no filter.
- `merged_con`: the LoF part only in genes with gnomAD v4.1 LOEUF < 0.6.

0184 showed why a constraint filter is costly. LoF in unconstrained adult-onset disease
genes is strongly enriched for the matching condition: LDLR 48×, MYBPC3 36×, BRCA1 7×.

**Curated sets are for evaluation, not filtering.**
- Positive control: Monarch gene-to-disease links, keyed by Mondo ID.
- Discovery: constrained genes with no curated link.

**Common variants stay out** because of LD blocks and ancestry structure. A later check
could test whether a topic's top genes cluster on the genome (cytoband or 1 Mb).

## Experiments

| exp | what | outcome |
|---|---|---|
| [0182](../experiments/0182-vat-lof-plp-extract.md) | one pass over the 175 GB VAT: ClinVar P/LP (any AF) + LOFTEE HC (AF < 0.05) | 1,186,543 variants; 94% have AF < 1e-4 |
| [0183](../experiments/0183-variant-token-rules.md) | token-rule counts with gnomAD LOEUF | constrained LoF: 3,721 genes, about 0.7 tokens per person; tolerant genes about 5.6 |
| [0184](../experiments/0184-gene-token-positive-controls.md) | go/no-go on positive-control genes × SNOMED conditions | **GO**: 6 pairs 2–33× enriched, p ≤ 1e-35; negative-control median 1.02 |
| [0185](../experiments/0185-gene-carrier-cost-probe.md) | cost of genome-wide carrier pairs | chunked BigQuery is a full scan per chunk; one scan about $128; Hail filtered read about 4 h / $10, so **Hail chosen** |
| [0186](../experiments/0186-gene-carrier-extraction.md) | Hail extraction of carrier genotypes (738,146 variants) | **done** 2026-12-19 (9 h 18 min, about $22): 3.69M carrier genotypes; 6.69 gene tokens per participant (merged_all), 1.73 (merged_con) |

## Where things are

**0186 output** (patient-level, in-boundary only):

`gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/merged_all/`
- `variants.tsv.gz`: vid, gene_symbol, hgnc_id, lof, plp, con, loeuf, gvs_max_af;
- `carriers/contig=chrN/`: Parquet with vid, person_id, is_hom, GQ, FT, non-reference
  genotypes only.

The run is resumable: rerunning `scripts/jobs/exp_0186.sh` skips contigs with `_SUCCESS`.
The run log is `$RUNS_DIR/0186-gene-carrier-extraction/run_log.md`, and the pooled summary
lands there at the end.

**Other locations:**
- 0182 extract: `$RUNS_DIR/0182-vat-lof-plp-extract/lof_plp.tsv.gz` (variant annotation,
  no persons).
- gnomAD reference (public, committed):
  `analysis/cloud/reference/gnomad_v4.1_constraint_lof.tsv.gz`.

## Facts about the v9 genomic data (learned the hard way)

**Buckets.**
- The mount folder `~/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9`
  is the bucket `gs://dataproc-staging-wb-astute-amaranth-4999`. Folder names are
  display names, so check with `mount | grep fuse`.
- `RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs`.

**WGS persons.**
- 535,662 in the CRAM manifest.
- The `cb_search_person` genomic flags are 0 for everyone; don't use them.
- 376,944 WGS persons have a `condition_occurrence` row.

**`cb_variant_to_person`.**
- About 20 TB, clustered on `vid`; `person_ids.list[].element`; no zygosity.
- A few genes' worth of `vid`s is cheap (0184: 8 GB).
- Genome-wide `IN` lists price every chunk as a full scan.

**VAT.**
- `gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/vat/vat_complete.bgz.tsv.gz`.
- One row per (variant, transcript).
- ClinVar classes are lowercase comma lists.
- `vid` looks like `13-32355250-T-C`, the same as `cb_variant_to_person`.

**Exome split MT.**
- 126,050 partitions, 51.5M rows, 535,662 columns, 1.52 TB.
- Entries: GT, GQ, AD, FT, PS, RGQ.
- 99.5% of the token variants are in it.

**Hail.**
- Needs a Hail-enabled cluster; the plain VM has no GCS connector.
- Dynamic allocation starts at 1 executor, so `defaultParallelism` at startup is
  misleading.
- Never `gsutil du` a MatrixTable: it held the driver about 40 minutes.

**Local Hail testing.** This session used a scratch Python 3.11 virtualenv with Hail
0.2.134. It works with the local Java 21, needs `PYSPARK_PYTHON` pinned to the virtualenv's
Python, and has no pyarrow. It caught two expression-source bugs before they reached the
cluster.

**SNOMED seeds.** 28770003 is the infantile (recessive) polycystic kidney type, not the
adult dominant form. Use ICD-10-CM Q61.2/Q61.3 if PKD controls are needed.

**Disclosure.** Counts < 20 are masked everywhere. The carrier Parquet stays in the
bucket.

## Next steps

1. **Done (2026-12-19):** 0186 recorded. Density matched (6.89 variant-level, 6.69
   genes per participant); 0.78% homozygous; 2.2% GQ < 20; 0.08% failed FT. Carry into
   the spec: drop GQ < 20 / failed-FT genotypes, and check the > 20-token participants
   against AoU sample QC (or cap tokens per participant).
2. **Gene-domain corpus change (spec, then plan).** Spec drafted 2026-12-19:
   [2026-12-19-gene-domain-corpus](../superpowers/specs/2026-12-19-gene-domain-corpus.md). A static domain: `(person_id, gene)`
   joined to the index, dated `index_date − 1` so it sits inside the lookback window.
   - Gene token ids are HGNC numbers.
   - People without WGS stay in: no gene tokens simply means no gene evidence in LDA.
   - The change is a new parameter on `assemble_multidomain_case_finding_corpus` in
     `charmpheno/charmpheno/omop/multi_domain.py`. That module is **source-hashed**, so
     it lands as an announced cache drop that re-pins the tripwires
     (`tests/scripts/test_case_finding_cache_mondo.py`), and the new loader's source
     hash must be folded into the keys.
   - The carrier Parquet's identity (path + rule) goes into the corpus key.
   - Decide how the gene domain's `min_df` / vocabulary is set: per-domain specs exist
     (`DomainVocabSpec`).
3. **Fit arms:** `merged_all` vs `merged_con`, on top of the 0181 configuration (the
   model of record).
4. **Evaluation:**
   - positive controls: do the known gene-to-Mondo links appear as top gene tokens of the
     right Mondo node topics? Use Monarch, plus the 0184 pairs;
   - the LD / genomic-clustering check on top genes;
   - candidate discoveries in constrained genes with no curated link.
5. **Later:** zygosity (biallelic tokens for recessive genes), rare missense (REVEL), and
   the PKD control with the right seed.

## Side threads from the same day (not this line of work)

- A colleague's synthetic-WGS challenge, costed in chat. Read-level data is about 200 TB
  of CRAM for 20 teams × 500 genomes; VCF level is about 1.5 TB. Governance (synthetic
  genomes as participant-derived data) is likely the bigger hurdle. Suggested: run it at
  the genotype level, or on one region at read level.
