# STATE

Last update: 2026-12-21. Branch: `claude/dismech-ribbon`.

## Active work

- Spec: [document eligibility and drop rule](docs/superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md); decision [ADR 0061](docs/decisions/0061-document-eligibility-on-total-tokens.md).
- Built and committed: `doc_floor_mode` (`per_domain` default | `total`) through the assembler, fit driver, readout and `run_experiment.py`; genes attach-only; the drop reads counting domains only.
- Experiments: [0188](docs/experiments/0188-gene-domain-merged-con.md) done (readouts confounded by a +12% document-set shift); [0189](docs/experiments/0189-total-floor-baseline.md) (no genes, total floor) and [0190](docs/experiments/0190-gene-domain-total-floor.md) (genes, paired with 0189) planned.

## Decisions

- Eligibility on total counting-domain tokens, floor 10; genes never create documents (ADR 0061).
- Genes on/off is an evaluated deviation from the reference model, decided from 0190 vs 0189.
- Gene token semantics (zygosity, recessive-carrier drop via Monarch) deferred until 0190 shows whether background carving costs anything.
- Rejected: a frozen or shared gene background (per-disease genotype associations may live there).

## Traps

- **Cache drop at 004a42d8**: `_MONDO_NATIVE_KEY` `001258319f3fb2d8` → `4bd12ffcace25b34`; every multi-domain bundle rebuilds (expect `case-finding-cache MISS`).
- 0188's job check "NON-GENE BUNDLE: MATCHES 0181" compared ledger fields that count before the length floor and passed despite +12% documents. The new jobs use [scripts/jobs/paired_doc_set.py](scripts/jobs/paired_doc_set.py) (fit log `node set: N docs`, readout `(N persons)`); it runs at the very end of each job, after the readouts write `readout_log.md`, and prints `INCOMPLETE` (not a verdict) if a count is missing.
- 0190 refuses to start until 0189's `job_log.md` has `### DONE 0189`.

## Cluster

Nothing running. Run dirs: `$RUNS_DIR/0189-total-floor-baseline`, `$RUNS_DIR/0190-gene-domain-total-floor` (0181 and 0189 are the bases).

## Exact next step

Launch 0189 on the cluster:

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0189-total-floor-baseline"
L="$RUNS_DIR/0189-total-floor-baseline/job_log.md"
nohup bash scripts/jobs/exp_0189.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

When it prints `### DONE 0189`, launch 0190 the same way with `exp_0190.sh` and the `0190-gene-domain-total-floor` directory. If 0190 prints `DOCUMENT SET: DIFFERS FROM 0189`, stop: the readout is confounded (`INCOMPLETE` is not a verdict: a count is missing).
