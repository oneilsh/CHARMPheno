# STATE

Last update: 2026-12-26. Branch: `claude/dismech-ribbon`.

## Repository integrity review

- [Audit of the tree at `6d842173`](docs/reports/2026-12-25-repository-integrity-audit.md). Git records repeated misleading sign-off entries. The evidence examined does not establish malicious intent.
- Open scientific questions concern the subgroup denominators in 0191 / insight 0110 and the membership check behind 0190 and 0193. Read the audit before citing those claims. Verification requires the run artifacts inside the approved workspace.
- Only the audit report and this pointer changed during the review. The report records the synthetic checks and local unit-suite blockers.

## Experiment queue

| # | what | status |
|---|---|---|
| [0194](docs/experiments/0194-gate-schedule-simulator.md) | gate-schedule variants on a planted DAG (local) | results written; pass rule pre-registered (6a5ec6ea) before the run |
| 0195 | refit of block/after_leaves and global/after_leaves against 0190 | to write after the spark-vi merge (plan Task 5) |

Other candidates (none approved): readout head test (`--readout-l2` on 0190, no refit); n_bg 100; held-out replication of the row checks; WP8 confounding checks; merge planning for this branch.

## Active work: gate schedule (plan executing, subagent-driven)

- [Spec](docs/superpowers/specs/2026-12-25-gate-schedule-clocks-and-background-timing-design.md), [plan](docs/superpowers/plans/2026-12-25-gate-schedule-plan.md); ledger `.superpowers/sdd/2026-12-25-gate-schedule-plan/progress.md` (git-ignored).
- Tasks 1-3 done in spark-vi (issue #29, **PR [#30](https://github.com/oneilsh/spark-vi/pull/30), head 0e43cac, awaiting the maintainer's merge**): `set_gate_schedule(clock=, background_open=, tau0=, kappa=, background_seed_scale=)`, shim Params `gateClock` / `gateBackgroundOpen` / `gateBackgroundSeedScale`, `examples/dag_gated_schedule_sim.py`. Defaults byte-identical (golden at bf0e43a). spark-vi slow tier: 1,037 passed + the regenerated metadata fixture.
- 0194: late background lowers background leak in every seed (-0.016 to -0.029) and lifts parents without their own documents (+0.09 to +0.13); the per-block clock alone does little. Four variants pass; tie-break picks block/after_leaves and global/after_leaves. Caveats: interior gains only 1-1.6 paired sd; late background = timing + corpus-count seed (confounded); no dead blocks.
- Earlier this round: 0192/0193 done; ADR 0062 (Perks prior stays).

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

Maintainer merges spark-vi PR #30 (or authorises the merge). Then plan Task 4: `.venv/bin/python scripts/pull_spark_vi.py --public ../spark-vi --ref main`, check `git status spark-vi` (no `dag/ops.py`/`layout.py`), tripwires, driver flags `--gate-clock/--background-open/--background-seed-scale`; then Task 5: re-run the simulator from the vendored copy (expect the 0194 table), mark 0194 done, write 0195 + `scripts/jobs/exp_0195.sh`.
