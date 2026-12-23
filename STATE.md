# STATE

Last update: 2026-12-22. Branch: `claude/dismech-ribbon`.

## Experiment queue (run in this order)

| # | what | status | launch |
|---|---|---|---|
| [0192](docs/experiments/0192-row-meaning-readout.md) | row-meaning re-readout of 0188-0191 (no refit) | **running** (launched 2026-12-22) | doc's Run block |
| [0193](docs/experiments/0193-per-doc-mean-prior-k1.md) | refit 0190 with prior k = 1 (smoothing vs fewer features, after 0191) | planned, queued behind 0192 | doc's Run block |

Later candidates, not planned: n_bg 100; held-out replication of the row checks; WP8 confounding checks; merge planning for this branch.

Do not `git pull` on the cluster while 0192 runs: its steps read the checked-out code as they go.

## Active work

- Row-meaning plan [docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md](docs/superpowers/plans/2026-12-22-domain-row-meaning-plan.md) (spec [domain row meaning](docs/superpowers/specs/2026-12-22-domain-row-meaning-design.md)): done. spark-vi #26 (credible_words, cross_npmi) and #28 (thin = too little data vs no_credible = nothing over the corpus rate; issue #27) merged; vendored at spark-vi main bf0e43a (2f6dc650).
- [0191](docs/experiments/0191-per-doc-mean-prior-k20.md) done (insight 0110): k = 20 keeps 1,564 of 2,879 nodes but new-diagnosis AUC on the 650 shared nodes +0.0088 median (475/650).
- Earlier: 0189 total floor safe; 0190 genes cost ~0.002 new diagnoses, rescue 27 nodes, controls 12/13.

## Decisions

- Genes stay in the reference model; config of record = 0190 (genes attach-only, `doc_floor_mode: total`).
- Total floor is the default (ADR 0061).
- `inv_vocab` stays the reference prior until 0193 reads.
- `thin` lives in spark-vi (too little data); `no_credible` is its own state. The cross JSON key `thin_domains` keeps meaning "nothing shown" so 0192's files read the same.
- Rejected: a frozen or shared gene background.

## Traps

- `inspect-topics` hides unbacked words by default: scripts that parse its output need `--show-all-words` to compare with runs read before (exp_0193.sh does).
- `--digest` is a raw view (banner); workspace-only.
- Most gene word pairs fall under the joint-count floor: "uncoupled" is a lower bound.
- Use `scripts/jobs/paired_doc_set.py` for document-set matching (0188 lesson).
- Makefile `ID=` takes integers without a leading zero (octal).
- 0191 has only 1,564 kept nodes: row-meaning `compare` pairs on shared Mondo ids.

## Cluster

0192 running: `$RUNS_DIR/0192-row-meaning-readout/job_log.md` (per run: `<run>/npmi_cross_job_log.md`). 0188 runs first and is the end-to-end smoke test of `--npmi-cross`.

## Exact next step

When `### DONE 0192`: paste the job log; write 0192 Results (pooled shares per run, the two compares; count the k/13 controls by hand from `0190-gene-domain-total-floor/controls_0192.md`). Then launch 0193 from its doc.

Last pushed commit: see the commit that adds 0193 (after 2f6dc650).
