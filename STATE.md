# STATE

Last update: 2026-12-24. Branch: `claude/dismech-ribbon`.

## Experiment queue (run in this order)

| # | what | status | launch |
|---|---|---|---|
| [0192](docs/experiments/0192-row-meaning-readout.md) | row-meaning re-readout of 0188-0191 (no refit) | done 2026-12-23; results written (controls k/13 pending) | — |
| [0193](docs/experiments/0193-per-doc-mean-prior-k1.md) | refit 0190 with prior k = 1 (smoothing vs fewer features, after 0191) | **next**: launch now | doc's Run block |

Later candidates, not planned: n_bg 100; held-out replication of the row checks; WP8 confounding checks; merge planning for this branch.

The cluster was recreated (checkout back on `main`): the preamble is needed, and 0193 rebuilds the bundle cache (`case-finding-cache MISS`).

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

0193 to launch (see its doc). Run dirs: 0188-0192 under `$RUNS_DIR`.

## Exact next step

1. Maintainer pastes the 0190 controls gene rows (from `controls_0192.md`); fill the k/13 line in the 0192 Results.
2. Launch 0193; when `### DONE 0193`, write Results against 0190 and 0191 (prediction gain vs nodes lost; row-meaning compare).

0192 findings: background gene rows 88% uncoupled in 0188 → 39% in 0190 (eligibility fix cleaned carving); clinical rows ~never uncoupled; k = 20 makes measurement/drug rows thin (+35/+31 pp on shared nodes).

Last pushed commit: the 0192 results commit (after 2b1f77ad).
