# STATE

Checkpoint file (AGENTS.md, "End-of-milestone protocol"). Overwritten each milestone.
Last update: 2026-12-19.

## Active work: a gene domain in the case-finding corpus

- Spec: [docs/superpowers/specs/2026-12-19-gene-domain-corpus.md](docs/superpowers/specs/2026-12-19-gene-domain-corpus.md)
- Plan: [docs/superpowers/plans/2026-12-19-gene-domain-plan.md](docs/superpowers/plans/2026-12-19-gene-domain-plan.md)
  (WP0 and WP1 done; **WP2 + WP3 next**, one cache-drop commit)
- Background: [docs/reports/2026-12-18-variant-domain-handoff.md](docs/reports/2026-12-18-variant-domain-handoff.md),
  experiments 0182–0186 (0186 = the carrier extract, done).
- Branch: `claude/dismech-ribbon`.

## Decisions this round

- Gene tokens enter through a generic static-domain seam in `multi_domain.py`, dated
  index − 1. A gene-specific assembler path was rejected: each later static domain
  would need another cache drop.
- Each domain gets its own optional `min_doc_length`. The gene domain uses 0.
- Outlier participants lose their gene tokens but stay in the corpus. Two rules: the
  v9 flagged-sample list (1,012 rows), and a cap of 20 genes counted on merged_all.
- Relatedness flags are not used (they matter for association tests, not tokens).
- The flagged list is copied once into the staging bucket. The fit cluster's Spark
  can't read the requester-pays release bucket.
- E1 = merged_con first. NPMI is skipped for the gene domain.

## Traps found

- `min_doc_length` is applied **per domain** in `to_bow_dataframe`. Gene bags of about
  6 tokens would be dropped silently (spec R2). Drug and measurement bags are affected
  the same way today (spec O3, not addressed).
- The readout name CSV is keyed on feature id across all domains. HGNC numbers can
  collide with small OMOP ids (plan WP5).

## Modified this round

- `charmpheno/charmpheno/omop/gene_tokens.py` and `charmpheno/tests/test_gene_tokens.py`
  (WP1, ec013e3e; 8 tests pass).
- Spec, plan, the 0186 doc and the handoff report (docs only).
- Not touched yet: any source-hashed module. No cache key has moved.

## Known noise

- `make test` fails in this container (spark-vi's own environment has no pyspark).
  Use `PYTHONPATH=.:spark-vi:charmpheno poetry run pytest <path> -p no:randomly`.
- 6 failures in `charmpheno/tests/test_eval_metrics.py` predate this work.

## Exact next step

WP2 (plan): in `charmpheno/charmpheno/omop/multi_domain.py`:
- add `DomainVocabSpec.min_doc_length`, and the per-domain `dataclasses.replace` in
  `multidomain_bow`;
- add `static_domains=()` to `assemble_multidomain_case_finding_corpus`.

Capture the no-op fixture bundle **before** editing. Then WP3: fold `gene_domain` into
`compute_bundle_cache_key` and re-pin `tests/scripts/test_case_finding_cache_mondo.py`.
Both land in one commit titled "CACHE DROP: ...".
