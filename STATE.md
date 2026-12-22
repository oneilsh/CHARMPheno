# STATE

Last update: 2026-12-21. Branch: `claude/dismech-ribbon`.

## Active work

- Spec: [document eligibility and drop rule](docs/superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md); decision [ADR 0061](docs/decisions/0061-document-eligibility-on-total-tokens.md).
- Built and committed: `doc_floor_mode` (`per_domain` default | `total`) through the assembler, fit driver, readout and `run_experiment.py`; genes attach-only; the drop reads counting domains only.
- Experiments: [0188](docs/experiments/0188-gene-domain-merged-con.md) done (readouts confounded by a +12% document-set shift); [0189](docs/experiments/0189-total-floor-baseline.md) done: total floor is safe (+3.0% docs; detection, ranking and new diagnoses all up slightly; drug NPMI −0.015 read as a reference-corpus shift). [0190](docs/experiments/0190-gene-domain-total-floor.md) done: matched doc set; genes cost ~−0.002 new diagnoses / −0.007 detection, rescue 27 nodes, controls 12/13. **Decision: genes stay in the reference model** (descriptor + validation value).

## Decisions

- Eligibility on total counting-domain tokens, floor 10; genes never create documents (ADR 0061).
- Genes in the reference model (2026-12-22), knowingly accepting two narrowly missed criteria; config of record = 0190 (genes attach-only, `doc_floor_mode: total`).
- Gene descriptors leaving the workspace need an egress floor on gene weights (expected count ≥ 20 in the topic) and an evidence floor for display (0190 doc).
- Gene token semantics (zygosity, recessive-carrier drop via Monarch) deferred until 0190 shows whether background carving costs anything.
- Rejected: a frozen or shared gene background (per-disease genotype associations may live there).

## Traps

- **Cache drop at 004a42d8**: `_MONDO_NATIVE_KEY` `001258319f3fb2d8` → `4bd12ffcace25b34`; every multi-domain bundle rebuilds (expect `case-finding-cache MISS`).
- 0188's job check "NON-GENE BUNDLE: MATCHES 0181" compared ledger fields that count before the length floor and passed despite +12% documents. The new jobs use [scripts/jobs/paired_doc_set.py](scripts/jobs/paired_doc_set.py) (fit log `node set: N docs`, readout `(N persons)`); it runs at the very end of each job, after the readouts write `readout_log.md`, and prints `INCOMPLETE` (not a verdict) if a count is missing.
- 0190 refuses to start until 0189's `job_log.md` has `### DONE 0189` (it does).
- The receipts section of each job repeats the base run's lines under the new run's header (the grep reads the job's own `job_log.md`). Cosmetic.

## Cluster

Nothing running. 0190 is the newest run (`$RUNS_DIR/0190-gene-domain-total-floor`). Run dirs: `$RUNS_DIR/0189-total-floor-baseline`, `$RUNS_DIR/0190-gene-domain-total-floor` (0181 and 0189 are the bases).

## Exact next step

- spark-vi: upstream PR oneilsh/spark-vi#25 (`supportDomains`, the change eae65624 made in place here). After it merges: `python scripts/pull_spark_vi.py --public ../spark-vi --ref main` (also brings 0.2.0 and the STM covariance fix), check the tripwire suite is byte-identical, commit as "Vendor spark-vi main <sha>".
- Then: gene-descriptor display/egress floor (hide gene rows below ~20 gene evidence and on background topics) when descriptors head to an export; merge planning for `claude/dismech-ribbon`.
