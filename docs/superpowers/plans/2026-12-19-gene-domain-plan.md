# Plan: a gene domain in the case-finding corpus

**Date:** 2026-12-19
**Status:** proposed.
**Spec:** [2026-12-19-gene-domain-corpus](../specs/2026-12-19-gene-domain-corpus.md). R1–R8
and E1/E2 below refer to it.
**Branch:** `claude/dismech-ribbon`.
**Input data:** the 0186 extract at
`gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/merged_all`. It is
patient-level and stays in-boundary.

## Order and commits

Work packages WP1–WP6 are local. Each one ends with its tests passing. WP2 and WP3
change hashed modules, so they land together in **one cache-drop commit**. Nothing goes
to the cluster before WP7.

| WP | what | commit |
|---|---|---|
| 0 | facts to check on the VM (HGNC format, flagged-sample list) | none (results go in the plan) |
| 1 | gene loader `charmpheno.omop.gene_tokens` + unit tests (**done**) | 1 |
| 2 | assembler: per-domain length floor + static-domain seam | 2 (**cache drop**) |
| 3 | bundle key: fold the gene identity + `gene_tokens` source; re-pin tripwires | 2 (**cache drop**) |
| 4 | fit driver: manifest fields, loader call in the miss-only assembler | 3 |
| 5 | readout naming: gene symbols, per-domain name keys | 4 |
| 6 | docs: LABEL_RULES section, ADR, AGENTS.md list of hashed modules | 5 |
| 7 | cluster: 0181 no-gene rebuild check, then E1 | experiment docs |
| 8 | gene evaluation readout | after E1 |

## WP0. Facts to check first (VM, no cluster)

A short command for the user. It reads only the 0186 outputs and public files:

1. **HGNC id format in `variants.tsv.gz`:**
   - Is it `HGNC:1100` or `1100`?
   - What share of variants have none?

   The loader accepts both forms. The share decides whether the gnomAD symbol join is
   needed as a fallback. 0183 had 1,339 VAT symbols that did not match gnomAD.
2. **Flagged-sample list.** Does the v9 short-read WGS release publish one? List the
   release's QC / auxiliary folder. Don't guess paths: list from the release root.
   - If there is a list, the loader takes an optional `flagged_samples_uri`.
   - If not, the 20-gene cap (spec R3.6) is the only outlier rule.
3. **Coverage of the index population.** This is not checkable before WP7. It is
   reported from the bundle receipt.

The answers are recorded in this plan before WP1 is merged.

**Answers (2026-12-19, VM). WP0 is done.**
- `hgnc_id` is the bare number (`14825`), with no `HGNC:` prefix. 2,249 of 738,146
  variants (0.3%) have none. They are dropped and counted, and no gnomAD symbol
  fallback is needed. The loader still accepts a prefixed form.
- Booleans are written `True` / `False`. Empty `loeuf` means no constraint value.
- The release root `v9/wgs/short_read/snpindel/` holds `acaf_threshold/`, `aux/`,
  `clinvar/`, `exome/`, `vat/` and `vds/`.
- **There is a flagged-sample list:** `aux/qc/flagged_samples.tsv`. It has 1,012 rows,
  with the same columns as `all_samples.tsv`: `s` (the research id, which is
  `person_id`), the predicted ancestry, the QC metrics, the `fail_*_residual` flags and
  `qc_metrics_filters`.
  - By predicted ancestry: afr 322, eur 293, amr 277, sas 60, eas 43, mid < 20.
  - Every row is a flagged sample, so the loader reads only `s`.
  - 1,012 is more than 0186's tail of 203 participants with more than 20 genes. Whether
    the tail is inside the list is measured in the receipt (the overlap count).
  - `aux/qc/all_samples.tsv` holds per-sample QC metrics and the outlier flags
    (`fail_snp_count_residual`, `fail_singleton_residual`, ...,
    `qc_metrics_filters`), keyed on `s` (the research id). `fail_singleton_residual` is
    the flag that matches 0186's tail: too many very rare variants.
  - `aux/relatedness/relatedness_flagged_samples.tsv` is not used. Relatives are a
    problem for association tests, not for topic-model tokens.
- **Decision for WP1:**
  - The release bucket is read with `gsutil -u` (requester pays). The Spark GCS
    connector on the fit cluster is not set up for requester pays. So WP7 first copies
    the list once into the staging bucket, next to the extract:
    `gsutil -u $GOOGLE_PROJECT cp .../aux/qc/flagged_samples.tsv
    gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/flagged_samples.tsv`.
    The manifest's `gene_flagged_samples_uri` points at the copy, and the loader takes
    it as `flagged_samples_uri`.
  - A flagged participant loses their gene tokens, and stays in the corpus.
  - The 20-gene cap stays as a backstop.
  - The receipt reports pooled counts: flagged participants, participants over the cap,
    and the overlap of the two. This shows whether the cap still matters once the
    flagged list is applied.
  - `flagged_samples_uri` and the file's modification time are folded into the key.

## WP1. Gene loader (`charmpheno/charmpheno/omop/gene_tokens.py`)

This is a new module. It is pure Spark SQL with no UDFs.

```
load_gene_tokens(spark, *, carriers_uri, arm, min_gq=20, max_genes_per_person=20,
                 flagged_samples_uri=None) -> (frame[person_id long, concept_id long], receipt dict)
gene_symbols(spark, *, carriers_uri) -> {hgnc_number: symbol}
carriers_identity(spark, *, carriers_uri) -> dict   # modification times (spec R5)
```

**Steps.** The loader implements spec R3, steps 1–7:
- **Variants.** Read `variants.tsv.gz` with the Spark CSV reader (tab separator, header,
  gzip). Booleans are written as `True` / `False`; parse them exactly.
- **Arm.** `merged_con` uses the `con` flag as written. 0186 already sets
  `con = plp or (lof and LOEUF < 0.6)`, so no second rule is coded.
- **HGNC.** Parse with `regexp_extract(hgnc_id, '(\\d+)$', 1)`. An empty result means no
  id.
- **Outlier cap.** Count distinct genes per person in `merged_all`, after QC, whichever
  arm is requested. Remove the people above the cap, then apply the arm. A person's
  removal therefore does not depend on the arm.

**Receipt.** Pooled counts, with anything below 20 written as `"<20"` using
`charmpheno.egress.EGRESS_FLOOR`.

**Tests** (`charmpheno/tests/test_gene_tokens.py`, local Spark, slow tier). Each test
writes a small synthetic Parquet + TSV under `tmp_path`:
- QC: `GQ < min_gq` and an `FT` of `LowGQ` are dropped. A null `FT` is kept.
- Arm: a loss-of-function variant in a gene with high LOEUF is in `merged_all` and not
  in `merged_con`. A ClinVar P/LP variant is in both.
- Two variants in one gene give one row.
- A person above the cap has no rows. A person at the cap keeps theirs.
- `HGNC:1100` and `1100` both give 1100. A missing id is dropped and counted.
- The receipt masks counts below 20.
- `carriers_identity` changes when a `_SUCCESS` file is rewritten.

Also: `make zip` includes the module, and `make test` stays inside its time budget.

## WP2. Assembler changes (`multi_domain.py`, hashed)

**Per-domain length floor (R2).**
- Add `DomainVocabSpec.min_doc_length: int | None = None`.
- In `multidomain_bow`, for each domain, set
  `ds = doc_spec if spec.min_doc_length is None else dataclasses.replace(doc_spec, min_doc_length=spec.min_doc_length)`
  and pass `ds` to `to_bow_dataframe`.
- `_frozen_vocab_spec` keeps `min_doc_length`. TEST is then filtered with the same floor
  as TRAIN.
- Check that every `DocSpec` class is a dataclass with a `min_doc_length` field. If one
  isn't, fail loudly when a domain asks for an override.

**Static-domain seam (R1).**
- Add the parameter `static_domains=()` to `assemble_multidomain_case_finding_corpus`.
  Each entry is `(name, frame, spec)`.
- After `index_df` exists, for each static frame:

  ```
  ev = frame.join(index_df.select("person_id", "index_date", "source_cohort", ...), "person_id")
            .withColumn("event_date", F.date_sub("index_date", 1))
  ```

  Then append `ev` to `domain_raws`, with the date column `event_date`, before
  `lookback_feature_frames`.
- The index's extra columns ride along the same way they do for the other domains. Use
  the same column list that `lookback_feature_label_events` expects, and don't drop it.
- Extend `vocab_specs` with the static domains' own specs. Domains 0..N−1 keep the
  shared spec built from `vocab_size` / `min_df` / `min_patient_count`.
- **Assert** after the BOW that no label node id is a key of a static domain's
  vocab_map (R8). Mondo ids are strings, so this should never fire. It guards a future
  SNOMED-labelled use.
- Document the seam in the docstring, on the `attested_provider` model.

**Tests** (`charmpheno/tests/test_multi_domain.py`, extending the existing file):
- **Length floor.** A domain with `min_doc_length=0` keeps a bag of 1 token while the
  doc_spec floor is 10. With None, the doc_spec floor still applies. TEST uses the same
  floor.
- **Static domain:**
  - tokens land in the right document;
  - they are inside the lookback window;
  - a person not in the index carries none;
  - a train person's tokens are never in TEST;
  - the vocabulary is fit on TRAIN only;
  - a document with no static tokens gets an empty vector of the domain's width.
- **No-op.** With `static_domains=()`, the bundle on the existing synthetic fixture
  matches the pre-change bundle exactly: same vocab_maps, same feature vectors, same
  labels. Capture the fixture output before the edit and compare after.

## WP3. Cache identity (`_case_finding_cache.py`, tripwires)

- `compute_bundle_cache_key(..., gene_domain=None)`. When the argument is not None, fold
  `payload["gene_domain"] = {arm, carriers_uri, carriers_identity, min_gq,
  max_genes_per_person, flagged_samples_uri, vocab_spec, gene_tokens_src}`. Fold nothing
  otherwise.
- `gene_tokens_src` is `_module_source_hash(gene_tokens)`. Add `gene_tokens` to the
  hashed-module list in AGENTS.md (WP6).
- It reaches the key through `_key_extra`, as `measurement_presence` does. It is not an
  assembler kwarg.
- Tripwires: run `tests/scripts/test_case_finding_cache_mondo.py`. The multi-domain pins
  move, because `multi_domain_src` changed. **Re-pin them in this commit**, and check
  that only the multi-domain / Mondo pins moved. The SNOMED single-domain pins must stay
  byte-identical, because they do not fold `multi_domain_src`.
- **New tripwire tests:**
  - a gene key differs from the same spec without genes;
  - `merged_all` and `merged_con` keys differ;
  - a changed `carriers_identity` moves the key.

**Commit message:** starts `CACHE DROP: multi_domain static domains + per-domain
length floor`. It names the moved keys (every multi-domain bundle, 0181's included) and
says the conversion sidecar is untouched.

## WP4. Fit driver (`dag_gated_fit.py`)

- **Manifest fields** (spec R6): `gene_domain`, `gene_carriers_uri`, `gene_min_gq`,
  `gene_max_per_person`, and optionally `gene_flagged_samples_uri`.
  - `multidomain_corpus_spec` copies them.
  - `_multidomain_params` adds `key_extra["gene_domain"]` only when `gene_domain` is set.
  - `carriers_identity` needs Spark. It is computed in the driver before keying, and
    costs one listing of 24 `_SUCCESS` files.
- **Assembly.** Inside `mondo_assemble_fn._assemble_mondo_native` (miss-only), call
  `load_gene_tokens`. Pass
  `static_domains=[("gene", frame, DomainVocabSpec(vocab_size=None, min_df=20,
  min_patient_count=20, binary=True, min_doc_length=0))]`. Write the receipt into the
  bundle meta under `gene_receipt`.
- **Domain names:**
  `args._domain_names = ["condition", *extra_domains, *(["gene"] if gene else [])]`.
  The manifest's `domain_names` carries it to every readout tool.
- **CLI flags** mirror the manifest fields for `make` runs.
- **Tests** (`tests/scripts/`):
  - the spec round-trips through the manifest;
  - with `gene_domain` unset, the key is byte-identical to a spec without the fields;
  - the miss-only assembler calls the loader once on a miss and never on a hit, using
    the `_assemble` / `_build_inputs` seams that exist.

## WP5. Readout naming

`resolve_vocab_names.py` writes one CSV keyed on feature id across all domains, and
`inspect_topics` looks names up in one flat dict. An HGNC number such as 1100 can equal
a small OMOP concept id, so a flat key could give a gene a drug's name.

- **The fix:** the CSV gains a `domain` column, and `inspect_topics` /
  `export_dag_gated` / `voi_tables` look names up by `(domain, feature_id)`.
  - A CSV without the column is read as before, keyed on feature id alone, so older run
    directories still work.
  - Gene names come from `gene_symbols()` reading `variants.tsv.gz`. The gene domain
    makes no BigQuery call.
- **Tests:** an old-format CSV reads unchanged. A gene id that equals a condition concept
  id gets its own name in each domain.
- **Out of scope:** the dashboard export (`build_dashboard_cloud.py`) reads `domain_id`
  from the OMOP concept table. It is not used for the gene experiments and stays
  untouched. Note this in its docstring.

## WP6. Docs

- **`docs/architecture/LABEL_RULES.md`:** a section on static domains (spec R8).
- **ADR:** "Static (undated, per-person) domains enter the corpus at index − 1 through
  an assembler seam; each domain may set its own length floor". It records why a seam
  rather than a gene-specific assembler path. Take the next ADR number in the index.
- **AGENTS.md:** add `charmpheno/omop/gene_tokens.py` to the source-hashed list.
- Run `make test`, then `make test-all`, before WP7 (AGENTS.md, testing).

## WP7. Cluster runs

The Hail cluster isn't needed. Use the usual 0181 cluster geometry: an n2-standard-8
master and 8+ n2-standard-4 workers.

1. **No-gene rebuild check** (new experiment, e.g. 0187):
   - Build the bundle only (`--bundle-only`) from 0181's manifest.
   - Compare documents, per-domain vocabulary sizes and label counts with 0181's
     `bundle_meta.json`.
   - They must match exactly. Any difference stops the work: R1 and R2 are meant to be
     no-ops when off.
2. **E1, `merged_con`** (e.g. 0188): 0181's manifest plus the gene fields.
   - **Bundle:** read `gene_receipt` and the gene vocabulary size. Record pooled counts
     in the experiment doc.
   - **Fit:** watch the driver's peak memory against 0181's. The spec's Risks section
     estimates λ_gene at about 15M entries for this arm.
   - **Readout:** 0181's acceptance measures (spec "Acceptance"), compared with 0181.
3. **E2, `merged_all`:** only after E1 is read (spec O1).

Every cluster command handed to the user carries the AGENTS.md preamble, and its logs go
to the run directory.

## WP8. Gene evaluation readout (after E1)

This is a new driver-owned tool, `analysis/cloud/gene_eval.py`. It reads a run's λ and
the bundle meta, with no refit. It implements the spec's four evaluation items.

1. **Positive controls.** For each 0184 pair, map the condition to its Mondo label with
   the vendored `aou_mondo`, find the label's node topic, and record the gene's rank
   among the topic's gene words. The baseline is the rank distribution of random genes
   matched on carrier count. Then do recall@k against Monarch gene–disease associations
   for every label with at least one.
   - The Monarch file is public. Download it at a pinned release into
     `analysis/cloud/reference/` if under 1 MB once reduced to the labels in the model;
     otherwise fetch it at run time.
2. **Linkage-disequilibrium check.** A gene's position is the median position of its
   token variants, from `vid`. Measure the share of top-10 gene pairs within 5 Mb on one
   chromosome, against matched random gene sets.
3. **Ancestry check.** The share of `gvs_max_subpop` among each topic's top genes'
   variants, from the 0182 extract (`lof_plp.tsv.gz`, joined on `vid`), against the
   corpus share.
4. **Candidates.** High-ranked genes with no Monarch link to the label or its Mondo
   ancestors, with carrier counts.

**Egress.** Per-node and per-gene output stays in the run directory. The experiment doc
gets pooled figures only:
- the number of controls recovered;
- the median rank against the baseline;
- the share of topics that fail the linkage or ancestry checks;
- the number of candidates with at least 20 labelled carriers.

## Done when

- WP1–WP6 are merged, with `make test-all` green and the tripwires re-pinned in the
  cache-drop commit.
- The 0187 rebuild check matches 0181 exactly.
- E1 is fit and read, with 0181's acceptance measures and the gene evaluation in its
  experiment doc.
- The handoff report's next steps are updated.

## Decisions needed before WP7

The spec's O1–O4 carry over. The ones that change this plan:
- **O1:** E1 first (assumed here).
- **O2:** the per-person cap, and whether a flagged-sample list exists. WP0 answers the
  second.
- **O4:** skip NPMI for the gene domain (assumed here; WP8 replaces it).
