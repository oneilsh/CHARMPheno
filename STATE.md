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

1. **Exp 0191 (prior k = 20 documents' worth per row) is written but UNCOMMITTED**, waiting on the driver test suite (`tests/scripts`, `-m "not cluster"`, run in the background 2026-12-22). Files: `analysis/cloud/dag_gated_fit.py` (`per_doc_mean:k`, `mean_tokens_per_doc`, manifest `mean_tokens`), `tests/scripts/test_gate_schedule_args.py`, `docs/experiments/0191-per-doc-mean-prior-k20.md`, `scripts/jobs/exp_0191.sh`. Re-run `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud:scripts .venv/bin/python -m pytest tests/scripts -q -p no:randomly -m "not cluster" --continue-on-collection-errors` (JAVA_HOME=openjdk@17); only failures allowed: `test_stacked_readout`, `test_skip_reasons` (sklearn missing). Then commit, push, and give the maintainer the launch block in the 0191 doc.
2. **Row-meaning plan** [docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md](docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md) (spec approved): maintainer chose to compact first; ask subagent-driven vs inline, then execute. Tasks 1-2 in the sibling clone `../spark-vi` on `claude/row-meaning`; Task 3 stops for the maintainer's merge.
3. Later: n_bg 100 test (not requested; insight 0095 says width feeds the root head); merge planning for `claude/dismech-ribbon`.
