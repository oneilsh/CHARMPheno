# A gene domain in the case-finding corpus

**Date:** 2026-12-19
**Status:** draft for review (maintainer). Plan:
[2026-12-19-gene-domain-plan](../plans/2026-12-19-gene-domain-plan.md).
**Follows:** experiments 0182–0186 and the handoff
[2026-12-18-variant-domain-handoff](../../reports/2026-12-18-variant-domain-handoff.md).
The model of record it extends is exp 0181.
**Touches:**
- `charmpheno/charmpheno/omop/multi_domain.py` (source-hashed: an announced cache drop);
- a new loader `charmpheno/charmpheno/omop/gene_tokens.py`, folded into the bundle key;
- the bundle key in `analysis/cloud/_case_finding_cache.py`;
- the drivers `dag_gated_fit.py` and `dag_gated_readout.py`, and the name resolution in
  the readout tools.

## Why

Exp 0184 showed that carrying a rare damaging variant in a gene goes with that gene's
disease in AoU EHR data. The enrichments were 5 to 33 times, with at least 40 carriers
with the condition in each pair. Exp 0186 extracted every carrier genotype for the
token rule: 3.69M genotypes, and 6.69 distinct genes per WGS participant.

The aim is to put those genes **into the topic model** as a fourth domain, next to
conditions, drugs and measurements. The gate then routes a labelled person's gene
tokens into that person's Mondo label topics. A label's topic can then show the genes
that go with it, alongside its conditions, drugs and measurements. That includes genes
with no curated link to the disease. Curated gene–disease sets are used **only for
evaluation**: as positive controls, and to tell known links from candidate new ones.
They are never used to filter tokens.

## Definitions

- **Gene token.** One token per (participant, gene): the participant carries at least
  one variant of the token rule in that gene, after genotype QC. It is counted once,
  whatever the number of variants or the zygosity.
- **Token rule** (from 0185/0186). A variant qualifies if both hold:
  - it is a LOFTEE high-confidence loss-of-function variant with no LOFTEE flags, or a
    ClinVar pathogenic / likely pathogenic variant (all classifications P/LP, at least
    one review star);
  - its AoU maximum subpopulation allele frequency is below 1e-3.
- **Arm.** `merged_all` uses every token variant. `merged_con` keeps the
  loss-of-function part only in genes with gnomAD v4.1 LOEUF < 0.6, and keeps all of
  the ClinVar part. Each variant carries a `con` flag in `variants.tsv.gz`.
- **Static domain.** A domain whose facts have no date: they are a property of the
  person. Germline genotype is the first. Its rows are `(person_id, token)`.
- **Gene id.** The numeric part of the HGNC id (`HGNC:1100` gives 1100). Vocabularies
  are per domain, so these numbers cannot collide with OMOP concept ids. HGNC ids are
  stable across symbol renames.

## Requirements

### R1. A generic static-domain seam in the assembler

`assemble_multidomain_case_finding_corpus` gains one parameter, `static_domains`. It is
a sequence of `(name, frame, DomainVocabSpec)`, where each frame has the columns
`(person_id, concept_id)`. The default is empty, so existing calls are unchanged in
behaviour.

For each static domain, the assembler:
1. joins the frame to the shared index (`person_id`, `index_date`, `source_cohort`) with
   an inner join, so only indexed people carry tokens;
2. sets `event_date = index_date − 1 day`, so every token falls inside
   `[index − lookback_days, index)`;
3. windows the result with `lookback_feature_frames`, like any other domain. It
   therefore gets the same document ids, the same salted person split, and a vocabulary
   fit on TRAIN and frozen for TEST.

Static domains come after `extra_domains`: domain `1 + len(extra_domains) + j` is static
domain `j`.

All gene-specific logic stays outside the hashed assembler. The seam knows nothing
about variants. This follows the `attested_provider` / `index_df` pattern. A later
static domain (a polygenic score bin, a variant class) then needs no second cache drop
of `multi_domain.py`.

### R2. Per-domain document-length floor

`to_bow_dataframe` applies `doc_spec.min_doc_length` **per domain**: each domain's bag
is filtered on its own length before the join. 0181 runs with `doc_min_length: 10`. A
gene bag of 6 tokens would be dropped silently, and the person would get an empty gene
vector. That would remove most of the gene domain.

`DomainVocabSpec` gains `min_doc_length: int | None = None`, where None means
"use the doc_spec's". `multidomain_bow` passes a doc_spec with that floor replaced
(`dataclasses.replace`) for a domain that sets it. The gene domain sets 0.

Existing domains keep None, so their bags are unchanged. The same per-domain behaviour
already applies to drug and measurement bags in 0181. That is pre-existing, and out of
scope here (see Open questions).

### R3. The gene loader: `charmpheno.omop.gene_tokens`

This is a new module and is source-hashed. It contains
`load_gene_tokens(spark, *, carriers_uri, arm, min_gq, max_genes_per_person) ->
(frame, receipt)`.

1. It reads `variants.tsv.gz` and `carriers/contig=*/` Parquet from `carriers_uri`.
2. It keeps the carrier genotypes that pass QC: `GQ >= min_gq` (default 20), and `FT`
   null or `PASS`.
3. It keeps variants for the arm: all of them for `merged_all`; for `merged_con`, the
   ones with `con` true (0186 already sets `con = plp or (lof and LOEUF < 0.6)`).
4. It maps each variant to its gene id. A variant with no HGNC id is dropped and counted
   in the receipt.
5. It takes distinct `(person_id, gene)` pairs.
6. **Outlier participants.** A participant with more than `max_genes_per_person`
   distinct genes in `merged_all` loses all their gene tokens. They stay in the corpus.
   0186 found a tail that is not plausible biology: 203 participants have more than 20
   genes in `merged_all`, and in `merged_con` more participants have over 20 genes than
   have 11–20. The default is 20. The receipt counts the participants removed. If the
   v9 WGS release publishes a flagged-sample list, that list is applied as well (finding
   it is plan step 0).
7. It returns `concept_id` (the gene id) as a long integer.

**Receipt** (pooled, counts below 20 masked): genotypes in and kept after QC, variants
with no HGNC id, participants removed as outliers, participants and genes in the frame.
The receipt goes into `bundle_meta.json`.

The loader runs on the driver's Spark session and reads only in-boundary GCS.
Executors run no new UDFs. The Parquet read and the joins are plain Spark SQL, so
`--py-files` needs nothing new. The plan confirms this.

### R4. The gene domain's vocabulary

The spec is `DomainVocabSpec(vocab_size=None, min_df=20, min_patient_count=20,
binary=True, min_doc_length=0)`.

- **No size cap.** The 0181 cap of 5,000 keeps the most frequent concepts. For genes,
  those are the least specific. 0186 found 14,991 genes (`merged_all`) and 4,926
  (`merged_con`) with at least 20 carriers among all WGS participants. A TRAIN-only
  count is somewhat lower.
- **Floor of 20 participants.** This is both the noise floor and the egress floor. Every
  gene in the vocabulary has at least 20 carriers in TRAIN.
- **Binary.** Each gene counts once per document. The frame is already distinct per
  person, so this is a guard.

### R5. Cache identity

The change is **one announced cache-drop commit**:
- the `multi_domain.py` edit (R1, R2) moves `multi_domain_src` for every multi-domain
  key, 0181's included;
- the tripwire suite (`tests/scripts/test_case_finding_cache_mondo.py`) is re-pinned in
  the same commit, and the commit message names the drop.

The gene identity is folded **only when a gene domain is requested**, as a `gene_domain`
payload with these fields:
- the arm;
- `carriers_uri`;
- the modification times of `variants.tsv.gz` and of each contig's `_SUCCESS`, read
  through the Hadoop FileSystem API, so that a re-extraction moves the key;
- `min_gq` and `max_genes_per_person`;
- the gene-domain `DomainVocabSpec`;
- the source hash of `gene_tokens.py`.

A bundle with no gene domain carries no gene fields.

After the drop, a `--bundle-only` rebuild of 0181's spec with no gene domain must
reproduce the corpus counts in 0181's `bundle_meta.json`: documents, per-domain
vocabulary sizes and label counts. This shows that R1 and R2 change nothing when they
are off.

### R6. Driver and manifest

`dag_gated_fit.py` reads these new manifest fields:

| field | values | default |
|---|---|---|
| `gene_domain` | `""`, `merged_all` or `merged_con` | `""` (off) |
| `gene_carriers_uri` | the 0186 output URI | (required when `gene_domain` is set) |
| `gene_min_gq` | | 20 |
| `gene_max_per_person` | | 20 |

When `gene_domain` is set, the driver:
- calls the loader inside the miss-only assemble function, so a cache hit pays for no
  Parquet read;
- passes the frame as `static_domains=[("gene", frame, spec)]`;
- appends `"gene"` to `_domain_names`.

There is no change to the estimator. The gene domain is one more feature column, and
`topic_concentration: inv_vocab` gives it η = 1 / V_gene. A person without WGS data has
an empty gene vector. LDA reads that as no evidence, not as evidence of absence. Drug
and measurement bags are already empty for some documents, so this is a tested path.

### R7. Readout and naming

The readout tools need gene names. Gene names (`gene_symbol`) come from
`variants.tsv.gz` keyed by HGNC number. HGNC symbols are public, so unlike SNOMED
concept names they may appear in committed reports, but only with counts that meet the
egress floor. Per-gene, per-node tables stay in the workspace. The plan lists the
readout entry points that resolve names per domain and adds the gene domain to each.

### R8. Architecture docs

- `docs/architecture/LABEL_RULES.md` gains a short section on static domains. They are
  undated person facts, dated at `index − 1`. They are never label sources. They have
  nothing to strip, because Mondo node ids are never in the gene vocabulary. The
  assembler asserts that.
- An ADR records the static-domain seam and the per-domain length floor.

## The experiments this enables

The 0181 config stays fixed, so the only change is the gene domain:

- **E1, `merged_con`** (about 1.7 genes per person, about 4.9k genes): the cheaper arm,
  with the highest prior of real signal per token. Fit first.
- **E2, `merged_all`** (about 6.7 genes per person, about 15k genes): the arm that can
  find signal in unconstrained genes. 0184 found the strongest loss-of-function
  enrichments in unconstrained genes: LDLR (LOEUF 1.09) and MYBPC3 (LOEUF 0.92).

**Acceptance:** the existing per-domain readouts stay within 0181's tolerances:
detection and new-diagnosis AUC, and NPMI of the condition, drug and measurement
domains. Adding a sparse domain should not degrade them.

**Evaluation of the gene side** (a readout, no new fit):

1. **Positive controls.** The 0184 pairs, mapped to Mondo labels, each in the topic of
   the right label:
   - BRCA1/2 with hereditary breast and ovarian cancer;
   - LDLR with familial hypercholesterolemia;
   - MYBPC3 and MYH7 with hypertrophic cardiomyopathy;
   - TTN with dilated cardiomyopathy.

   Measure: the gene's rank in that label topic's gene distribution, against a
   permutation baseline. Then measure recall of the Monarch gene–disease links for every
   label with at least one curated gene.
2. **Linkage-disequilibrium check.** A topic's top genes should not cluster on the
   genome more than chance. Measure the share of top-10 gene pairs within 5 Mb on the
   same chromosome, against random gene sets matched on carrier count. Positions come
   from `variants.tsv.gz`.
3. **Ancestry check.** A topic's top genes should not be dominated by variants from one
   AoU subpopulation. Measure the share of `gvs_max_subpop` among the topic's top
   variants, against the corpus share.
4. **Candidates.** Genes high in a label topic with no curated link for that label or
   its Mondo ancestors, listed with their carrier counts. The list stays in the
   workspace until the counts are checked against the floor.

## Non-goals

- Zygosity or biallelic tokens. 0186 found homozygous genotypes are 0.78% of carrier
  genotypes.
- Rare missense variants (REVEL) and common variants. Common variants would bring
  linkage-disequilibrium blocks and ancestry structure into the topics.
- Post-fit association tests outside the model.
- Gene tokens as labels, or curated filters on the token rule.

## Risks

- **Model size.** K is 3,056 in 0181. A 15k-gene vocabulary adds about K × 15k = 46M
  entries to λ, roughly as much as the three existing domains together. That affects
  driver collects and broadcasts. E1's vocabulary is a third of that size, which is
  another reason to fit E1 first. The plan checks driver memory against 0181's peak.
- **Sparse domain.** Only the gene tokens of labelled people reach node topics. A rare
  disease with few labelled carriers may show nothing. Then 0184's enrichments show
  only in the large labels. That is a finding, not a failure.
- **Index-population coverage.** Only people in the 0181 index who also have WGS data
  carry gene tokens. The plan reports that count in pooled form from the bundle receipt.

## Open questions

- **O1.** Fit E1 first and E2 only if E1 shows signal, or fit both? The suggestion is
  E1 first.
- **O2.** Is 20 the right per-person cap, and does v9 publish a flagged-sample list?
- **O3.** In 0181, drug and measurement bags with fewer than 10 tokens are dropped per
  domain (R2). Is that intended? Changing it is a separate cache drop and a separate
  experiment, not part of this spec.
- **O4.** Does the readout's existing domain-agnostic machinery (top-N per domain, NPMI)
  make sense for a binary domain where most documents are empty? NPMI over gene pairs
  is probably uninformative. The gene evaluation above replaces it for this domain.
