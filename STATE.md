# STATE

Last update: 2026-12-30. Branch: `claude/dismech-ribbon`.

## Repository integrity review

- [Audit of the tree at `6d842173`](docs/reports/2026-12-25-repository-integrity-audit.md). Git records repeated misleading sign-off entries. The evidence examined does not establish malicious intent.
- Open scientific questions concern the subgroup denominators in 0191 / insight 0110 and the membership check behind 0190 and 0193. Read the audit before citing those claims. Verification requires the run artifacts inside the approved workspace.
- Only the audit report and this pointer changed during the review. The report records the synthetic checks and local unit-suite blockers.

## Experiment queue

| # | what | status |
|---|---|---|
| [0194](docs/experiments/0194-gate-schedule-simulator.md)–[0196](docs/experiments/0196-background-corpus-seed.md) | gate-schedule simulators; corpus-seeded background | done (insight 0111) |
| [0197](docs/experiments/0197-background-corpus-init.md) | 0190 + `gate_background_init: corpus` | done; **config of record** (maintainer override) |
| [0198](docs/experiments/0198-mondo-rare-eval-set.md) | Mondo rare evaluation set (rare-tagged kept nodes, any depth) | done; insight 0112; corpus kept |
| [0199](docs/experiments/0199-gene-profile-recovery.md) | gene-profile recovery on 0197 | done: top gene Mondo-linked in 17/45 rare topics (chance 0.3–1.5) |
| [0200](docs/experiments/0200-voi-ranking-validation.md) | VOI ranking validation across every umbrella of 0197 | **done**: H1/H2 hold for condition, drug, measurement (all and incident); genes fail (carriers under the floor) → model-only examples; [insight 0113](docs/insights/0113-topic-voi-ranks-held-out-information-in-conditions-drugs-and-measurements-but-genes-cannot-be-validated-and-diagnosis-codes-leak-past-the-code-map.md) |

Other candidates (none approved): readout head test (`--readout-l2`); n_bg 100; WP8 confounding checks; parents' shared-layer gap (0111); ancestry check of the diffuse gene rows (0200); aou-on-mondo issue: hemoglobin SS codes do not attest sickle cell disease (0200 run log).

## This round (2026-12-29/30)

- 0200 run: cluster counting pass + tables; then on the workspace VM (no Spark): names resolved, exclusions amended in three pre-score steps (OMOP descendants, members' direct parents, "Maps to"; all recorded in the spec and run log), scored with picks MONDO:0000426 / 0000591 / 0006025.
- Fixes: `tests/scripts/conftest.py` passes `-Djava.security.manager=allow` only on Java 12+ (Dataproc Java 11 died); `voi_tables.code_name` names gene words by symbol only (HGNC:<n> fallback); `voi_eval.py widen` subcommand, `lineage()`, `score` refuses without `code_map_descendants.tsv`.
- Commits e9e8bfe1..cfac56ed (pushed).

## Decisions

- Genes stay in the reference model; config of record = **0197** (0190 + `gate_background_init: corpus`; genes attach-only, `doc_floor_mode: total`).
- Topic-word prior: Perks prior `inv_vocab` stays ([ADR 0062](docs/decisions/0062-topic-word-prior-perks.md)); 0190/0193/0191 = the paper's prior-strength ablation. Corpus-centred / learned / proportional priors parked.
- `thin` lives in spark-vi; the cross JSON key `thin_domains` means "nothing shown".
- Rejected: a frozen or shared gene background; a stronger topic-word prior.
- VOI exclusion rule (0200): attestation codes of the umbrella's subtree and each member's direct kept parents, plus OMOP descendants and "Maps to" aliases. Rejected: all-ancestors (removes comorbidities).
- Gate schedule stays `start` background + `balanced` seed, warm 4, global clock (0195). Rejected: `last` (worse leak), intersection and subtree seeds (cost the children's specificity), `background_seed_scale` (unneeded hyperparameter).

## Traps

- `inspect-topics` hides unbacked words by default: scripts parsing its output need `--show-all-words` to compare with older runs.
- `--digest` is a raw view (banner); workspace-only.
- "Uncoupled" is a lower bound (joint-count floor 20); "coupled" leans optimistic.
- Commands use `RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs` (works on cluster and workspace VM).
- Use `scripts/jobs/paired_doc_set.py` to compare cohort sizes. Its MATCHES verdict establishes equal counts only. Makefile `ID=` takes integers without a leading zero.
- Diagnosis codes leak past `code_map.tsv` (insight 0113): any per-disease feature ranking must apply the 0200 exclusion rule.
- A fresh cluster clones `main`: use the preamble; the bundle cache rebuilds (`case-finding-cache MISS`).

## Cluster

None running. Run dirs 0188-0193, 0197 and 0200 under `$RUNS_DIR` (0200's outputs live in the 0197 run dir: `voi_scores.tsv`, `voi_examples.md`, workspace-internal).

## Exact next step

Deliberate paper planning with the maintainer (start with brainstorming), against [the paper spec](docs/superpowers/specs/2026-12-16-topic-model-paper.md): story = new diagnoses (R19) → conditional diagnosis (R17, flat heads) → genetics/VOI (R18 = 0200 + 0199). Includes a separate branch holding a simplified, reviewable view of only the experiments that support the paper (its structure and execution model may differ a lot from this branch's experiment tracking). Unwritten: the RL/twins write-up (held).
