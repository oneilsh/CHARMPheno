# STATE

Last update: 2026-12-21. Branch: `claude/dismech-ribbon`.

## Active work

- Spec: [document eligibility and drop rule](docs/superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md); decision [ADR 0061](docs/decisions/0061-document-eligibility-on-total-tokens.md).
- Built and committed: `doc_floor_mode` (`per_domain` default | `total`) through the assembler, fit driver, readout and `run_experiment.py`; genes attach-only; the drop reads counting domains only.
- Experiments: [0188](docs/experiments/0188-gene-domain-merged-con.md) done (readouts confounded by a +12% document-set shift); [0189](docs/experiments/0189-total-floor-baseline.md) done: total floor is safe (+3.0% docs; detection, ranking and new diagnoses all up slightly; drug NPMI −0.015 read as a reference-corpus shift). [0190](docs/experiments/0190-gene-domain-total-floor.md) (genes, paired with 0189) next.

## Decisions

- Eligibility on total counting-domain tokens, floor 10; genes never create documents (ADR 0061).
- Genes on/off is an evaluated deviation from the reference model, decided from 0190 vs 0189.
- Gene token semantics (zygosity, recessive-carrier drop via Monarch) deferred until 0190 shows whether background carving costs anything.
- Rejected: a frozen or shared gene background (per-disease genotype associations may live there).

## Traps

- **Cache drop at 004a42d8**: `_MONDO_NATIVE_KEY` `001258319f3fb2d8` → `4bd12ffcace25b34`; every multi-domain bundle rebuilds (expect `case-finding-cache MISS`).
- 0188's job check "NON-GENE BUNDLE: MATCHES 0181" compared ledger fields that count before the length floor and passed despite +12% documents. The new jobs use [scripts/jobs/paired_doc_set.py](scripts/jobs/paired_doc_set.py) (fit log `node set: N docs`, readout `(N persons)`); it runs at the very end of each job, after the readouts write `readout_log.md`, and prints `INCOMPLETE` (not a verdict) if a count is missing.
- 0190 refuses to start until 0189's `job_log.md` has `### DONE 0189` (it does).
- The receipts section of each job repeats the base run's lines under the new run's header (the grep reads the job's own `job_log.md`). Cosmetic.

## Cluster

0190 launched or about to be (`$RUNS_DIR/0190-gene-domain-total-floor/job_log.md`; fit progress in `fit_job_log.md`). Run dirs: `$RUNS_DIR/0189-total-floor-baseline`, `$RUNS_DIR/0190-gene-domain-total-floor` (0181 and 0189 are the bases).

## Exact next step

Launch 0190 (block in [0190](docs/experiments/0190-gene-domain-total-floor.md)) if not running; when it prints `### DONE 0190`, read its `job_log.md` and write results into the 0190 doc. It must print `DOCUMENT SET: MATCHES 0189`; `DIFFERS` means the readout is confounded, stop. Then decide: genes on/off, and whether `total` becomes the default floor mode.
