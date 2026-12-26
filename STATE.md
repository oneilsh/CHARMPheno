# STATE

Last update: 2026-12-25. Branch: `claude/dismech-ribbon`.

## Repository integrity review

- [Audit of the tree at `6d842173`](docs/reports/2026-12-25-repository-integrity-audit.md). Git records repeated misleading sign-off entries. The evidence examined does not establish malicious intent.
- Open scientific questions concern the subgroup denominators in 0191 / insight 0110 and the membership check behind 0190 and 0193. Read the audit before citing those claims. Verification requires the run artifacts inside the approved workspace.
- Only the audit report and this pointer changed during the review. The report records the synthetic checks and local unit-suite blockers.

## Experiment queue

| # | what | status |
|---|---|---|
| [0192](docs/experiments/0192-row-meaning-readout.md) | row-meaning re-readout of 0188-0191 | done; results written |
| [0193](docs/experiments/0193-per-doc-mean-prior-k1.md) | 0190 refit with prior k = 1 | done; results written: no gain, costs 236 nodes |

Nothing queued. Candidates (none approved; the maintainer picks):

- **Gate schedule (spec drafted, awaiting approval):** [per-block step clocks + background timing](docs/superpowers/specs/2026-12-25-gate-schedule-clocks-and-background-timing-design.md); simulator (minibatch, 3 seeds) first, then 1-2 refits vs 0190. Next after approval: writing-plans.
- **Readout head test (no refit):** re-read 0190 with a stronger per-node head penalty (`--readout-l2`, now 100) or a reduced feature set, to test whether 0191's new-diagnosis gain came from fewer features (insight 0110 update).
- n_bg 100; held-out replication of the row checks; WP8 confounding checks; merge planning for this branch.

## Active work / results this round

- Row-meaning work done: spark-vi #26 (credible_words, cross_npmi) and #28 (thin = too little data; no_credible; issue #27) merged, vendored at bf0e43a (2f6dc650). `row_meaning.py score|compare`, `dag_gated_readout --npmi-cross`, `inspect-topics` hides unbacked words (`--show-all-words` for raw).
- 0192: background gene rows 88% (0188) -> 39% (0190) uncoupled; clinical rows essentially never uncoupled; backed-view controls 7 shown, all correct, 11 thin (F8, BRCA1, LDLR-type-1 below the floor).
- 0191 (k = 20): 1,564 nodes, new diagnoses +0.0088 on survivors, measurement/drug rows +35/+31 pp thin. 0193 (k = 1): 2,643 nodes, new diagnoses -0.0005, condition/drug +10 pp thin.

## Decisions

- Genes stay in the reference model; config of record = 0190 (genes attach-only, `doc_floor_mode: total`).
- Topic-word prior: Perks prior `inv_vocab` stays ([ADR 0062](docs/decisions/0062-topic-word-prior-perks.md)); 0190/0193/0191 = the paper's prior-strength ablation. Corpus-centred / learned / proportional priors parked.
- `thin` lives in spark-vi; the cross JSON key `thin_domains` means "nothing shown".
- Rejected: a frozen or shared gene background; a stronger topic-word prior.

## Traps

- `inspect-topics` hides unbacked words by default: scripts parsing its output need `--show-all-words` to compare with older runs.
- `--digest` is a raw view (banner); workspace-only.
- "Uncoupled" is a lower bound (joint-count floor 20); "coupled" leans optimistic.
- Commands use `RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs` (works on cluster and workspace VM).
- Use `scripts/jobs/paired_doc_set.py` to compare cohort sizes. Its MATCHES verdict establishes equal counts only. Makefile `ID=` takes integers without a leading zero.
- A fresh cluster clones `main`: use the preamble; the bundle cache rebuilds (`case-finding-cache MISS`).

## Cluster

None running (maintainer on a workspace VM). Run dirs 0188-0193 under `$RUNS_DIR`.

## Exact next step

Ask the maintainer which candidate to run. If the readout head test: write exp 0194 as a readout-only re-read of 0190 (pattern: `docs/experiments/0159-gated-npmi-on-0153-0158.md`, job like `scripts/jobs/exp_0192.sh`) sweeping `--readout-l2` (e.g. 100 / 300 / 1000) with `--readout-stacked --readout-hierarchy mondo --readout-nodes analysis/cloud/label_sets/dismech_ribbon.tsv --prev-history`, each into its own tag, then `compare_incident_runs.py` against 0190 at l2 100.

Last pushed commit before the audit checkpoint: `6d842173`.
