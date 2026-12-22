# STATE

Last update: 2026-12-22. Branch: `claude/dismech-ribbon`.

## Active work

- Row-meaning plan [docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md](docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md) (spec [domain row meaning](docs/superpowers/specs/2026-12-22-domain-row-meaning-design.md)): Tasks 1-5 done. spark-vi PR #26 merged and vendored at e59befde; driver commits through 50eb285f (`--npmi-cross`, `row_meaning.py score|compare`, `inspect-topics` hides thin rows and non-credible words, `--show-all-words` for raw).
- **Next: [exp 0192](docs/experiments/0192-row-meaning-readout.md)**, a readout-only re-read of 0188-0191 ([job](scripts/jobs/exp_0192.sh)). Status `planned`; Results pending.
- [0191](docs/experiments/0191-per-doc-mean-prior-k20.md) done (results + insight 0110, 8a47b984): prior k = 20 starves half the node topics (2,879 -> 1,564 kept) but improves new-diagnosis AUC on the 650 shared nodes (median +0.0088, B wins 475/650).
- Earlier: 0188 confounded by a +12% document-set shift; 0189 total floor safe; 0190 genes cost ~0.002 new diagnoses, rescue 27 nodes, controls 12/13.

## Decisions

- Genes stay in the reference model; config of record = 0190 (genes attach-only, `doc_floor_mode: total`).
- Total floor is the default (ADR 0061); eligibility on total counting-domain tokens, floor 10.
- `inv_vocab` stays the reference prior pending 0193.
- Rejected: a frozen or shared gene background (per-disease genotype associations may live there).
- **OPEN, maintainer's call:** run exp 0193 at k = 1 to separate smoothing from fewer-features. Not approved; 0193 does not exist yet.

## Traps

- Cache drop at 004a42d8: `_MONDO_NATIVE_KEY` moved; multi-domain bundles rebuild (expect `case-finding-cache MISS`).
- Use `scripts/jobs/paired_doc_set.py` for document-set matching, not ledger fields (0188 lesson).
- Makefile `ID=` takes integers without a leading zero (octal).
- Gene descriptors leaving the workspace need an egress floor (expected count >= 20) and an evidence floor.
- 0191 has only 1,564 kept nodes: compare row-meaning shares, not counts.

## Cluster

Nothing running. Run dirs under `$RUNS_DIR`: 0188-gene-domain-merged-con, 0189-total-floor-baseline, 0190-gene-domain-total-floor, 0191-per-doc-mean-prior-k20.

## Exact next step

Maintainer launches 0192 on the cluster:

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0192-row-meaning-readout"
L="$RUNS_DIR/0192-row-meaning-readout/job_log.md"
nohup bash scripts/jobs/exp_0192.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

When `### DONE 0192`: write Results (pooled shares per run, the two compares) against the expectations in the doc.

Last pushed commit: parent 1aa05501 plus the final fix wave (this commit; see `git log -1`).

Good checkpoint to run `/compact` (or `/clear` if moving to a new task).
