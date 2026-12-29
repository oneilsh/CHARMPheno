# STATE

Last update: 2026-12-26. Branch: `claude/dismech-ribbon`.

## Repository integrity review

- [Audit of the tree at `6d842173`](docs/reports/2026-12-25-repository-integrity-audit.md). Git records repeated misleading sign-off entries. The evidence examined does not establish malicious intent.
- Open scientific questions concern the subgroup denominators in 0191 / insight 0110 and the membership check behind 0190 and 0193. Read the audit before citing those claims. Verification requires the run artifacts inside the approved workspace.
- Only the audit report and this pointer changed during the review. The report records the synthetic checks and local unit-suite blockers.

## Experiment queue

| # | what | status |
|---|---|---|
| [0194](docs/experiments/0194-gate-schedule-simulator.md) | gate-schedule variants, toy planted DAG | done; refit decision resolved by 0195: no refit |
| [0195](docs/experiments/0195-realistic-gate-schedule-simulator.md) | timing × seed rule on a realistic simulated world (usage export + HF topics) | done: no variant beats `start` + `balanced` |
| [0196](docs/experiments/0196-background-corpus-seed.md) | background seeded with corpus counts at iteration 0 (maintainer's hypothesis) | done: leak −0.005 to −0.012 (10 of 11 pairs), capture −0.002 to −0.004; no win under the rule; adopt-or-not is the maintainer's call |
| [0197](docs/experiments/0197-background-corpus-init.md) | 0190 refit with `gate_background_init: corpus` (Perks prior kept); adopt as default if no worse (pre-registered) | done: misses criterion 4 by 0.0004 (stacked new-diagnosis median −0.0014); flat blocks −12, detection +0.004. **Adopted by maintainer override** (mirrors node seeding); 0197 = new config of record |
| [0198](docs/experiments/0198-mondo-rare-eval-set.md) | readout-only: 0190 and 0197 on the Mondo rare evaluation set (rare-tagged kept nodes, any depth; replaces the DisMech ribbon) | done: 306 nodes evaluable; stacked −0.0044, flat −0.0001; hierarchy read → insight 0112; **corpus kept** (R17 ties, cost on R19 only) |

Other candidates (none approved): readout head test (`--readout-l2` on 0190, no refit); n_bg 100; held-out replication of the row checks; WP8 confounding checks; merge planning for this branch; a modelling look at parents' shared-layer gap (insight 0111).

## Active work / results this round

- **Gate-schedule options** (spark-vi #29, **PR [#30](https://github.com/oneilsh/spark-vi/pull/30) merged 4ab1f06, issue #29 closed, vendored 41dfc62c**):
  - `clock`, `background_open` and `background_init` (`gateBackgroundInit`: the background seeded at iteration 0 with corpus counts, opt-in and off by default until a cluster run checks it; exp 0196); `background_seed_scale` was removed at the maintainer's request.
  - Defaults are byte-identical. The realistic simulator needs `background_open`.
  - Driver flags `--gate-clock`, `--gate-background-open`, `--gate-background-init` (front matter `gate_clock` / `gate_background_open` / `gate_background_init`), commit 22ffcd10; unset keeps the preset.
- **Realistic simulator** (`analysis/sim/`: world, fit, score, run; tests in `tests/sim`):
  - [spec](docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md), [plan](docs/superpowers/plans/2026-12-26-realistic-sim-plan.md). Built subagent-driven, with every task reviewed plus a final whole-branch review; rulings are in the experiment doc and the spec's calls.
  - It runs against the spark-vi clone branch until PR #30 is vendored.
  - Inputs are fetched into `data/cache/` (usage JSON via `git show origin/claude/mondo-usage-dashboard:...`).
- **0195 findings:**
  - `after_leaves` vs `start` is a tiny trade in all 6 settings, never a win.
  - `last` is worse (leak +0.054).
  - Seed rules trade parent capture for child specificity; intersection collapses interior specificity.
  - Warm 4 beats 1–2 on leak.
  - Parents capture 0.21–0.33 of their shared layer (mean); pooled, about 65% ends in children. An approximate oracle captures ~0.89, so optimisation vs identifiability is untested ([insight 0111](docs/insights/0111-parents-keep-a-third-of-their-shared-layer-and-no-schedule-or-seed-fixes-it-for-free.md)).

## Decisions

- Genes stay in the reference model; config of record = **0197** (0190 + `gate_background_init: corpus`; genes attach-only, `doc_floor_mode: total`).
- Topic-word prior: Perks prior `inv_vocab` stays ([ADR 0062](docs/decisions/0062-topic-word-prior-perks.md)); 0190/0193/0191 = the paper's prior-strength ablation. Corpus-centred / learned / proportional priors parked.
- `thin` lives in spark-vi; the cross JSON key `thin_domains` means "nothing shown".
- Rejected: a frozen or shared gene background; a stronger topic-word prior.
- Gate schedule stays `start` background + `balanced` seed, warm 4, global clock (0195). Rejected: `last` (worse leak), intersection and subtree seeds (cost the children's specificity), `background_seed_scale` (unneeded hyperparameter).

## Traps

- `inspect-topics` hides unbacked words by default: scripts parsing its output need `--show-all-words` to compare with older runs.
- `--digest` is a raw view (banner); workspace-only.
- "Uncoupled" is a lower bound (joint-count floor 20); "coupled" leans optimistic.
- Commands use `RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs` (works on cluster and workspace VM).
- Use `scripts/jobs/paired_doc_set.py` to compare cohort sizes. Its MATCHES verdict establishes equal counts only. Makefile `ID=` takes integers without a leading zero.
- A fresh cluster clones `main`: use the preamble; the bundle cache rebuilds (`case-finding-cache MISS`).

## Cluster

None running. Run dirs 0188-0193 and 0197 under `$RUNS_DIR`.

## Exact next step

Genetic-test value of information (paper spec R18), brainstorming with the maintainer (2026-12-29):
- Scope: the gene-test step only. Approach chosen: option 3: every gene-linked umbrella (kept node, >= 2 kept children), evaluated on patients diagnosed inside it; belief over members from the conditional heads P(child | umbrella); genes ranked by expected information gain; true carrier status revealed from whole-genome data; baselines: Mondo gene-list order, one population ranking per umbrella, random, hindsight best. Option 2 (auto-chosen umbrella) dropped for space.
- Every result must be read against the majority member (one child often dominates).
- Now: the qualifying-umbrella count on 0197, `PYTHONPATH=charmpheno python3 analysis/cloud/gene_umbrellas.py "$RUNS_DIR/0197-background-corpus-init"` (VM, no Spark). Then the design doc.
