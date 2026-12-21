# STATE

Last update: 2026-12-21. Branch: `claude/dismech-ribbon`.

## Active work

- Spec: [gene-domain corpus](docs/superpowers/specs/2026-12-19-gene-domain-corpus.md).
- Plan: [gene-domain plan](docs/superpowers/plans/2026-12-19-gene-domain-plan.md).
- WP2–WP6 edits are in the working tree; **not committed**. No push was attempted.

## Decisions and cache identity

- Static `(person_id, concept_id)` frames enter at index − 1. Gene bags override the per-domain minimum document length with 0.
- Gene identity includes arm, carrier URI and modification times, QC, flagged-list URI, vocabulary spec, and `gene_tokens.py` source.
- Native Mondo pin moved `0963b65ce30e2a8b` → `001258319f3fb2d8`; all three SNOMED pins stayed identical. Conversion sidecar is unchanged.
- Gene names use `(domain, feature_id)`; older two-column name CSVs remain readable.
- No `--py-files` change: `gene_tokens.py` uses Spark SQL without Python executor functions, and the charmpheno zip is present on fit submit paths.

## Traps and environment

- The Poetry virtualenv points to removed Homebrew Python 3.13.1; `make test` aborts before collecting tests.
- Local Spark cannot bind the Py4J socket in this sandbox (`Operation not permitted`). The pre-edit source was saved at `/private/tmp/charmpheno_multi_domain_pre_wp2.py`; fixture output could not be captured. Spark tests remain unverified.
- `.git` is read-only in this sandbox: `git add` fails creating `index.lock`. Requested commits cannot be made here.
- Untracked `.worktrees/` predated these edits; leave it alone.
- `charmpheno/tests/test_eval_metrics.py` has six baseline failures in the project environment (reported by maintainer). This environment instead skipped six cases.

## Verification

- Pure changed tests: 55 passed, 11 deselected (`test_case_finding_cache_mondo.py`, `test_resolve_vocab_names.py`, and `test_gate_schedule_args.py`, excluding slow cases).
- `test_multi_domain.py` unit tier: 1 passed, 8 deselected. Slow tier stopped at Spark fixture setup due blocked socket.
- Syntax compilation passed for changed Python source.

## Exact next step

1. In a writable Git and Spark-capable environment, capture the e1d93bd8 synthetic fixture output and compare it with this working tree; run `test_multi_domain.py -m ''` and `tests/scripts/test_case_finding_cache_mondo.py -m ''`.
2. Review the diff and split it into the four requested commits (WP2+WP3, WP4, WP5, WP6), each ending with the requested Co-Authored-By trailer. Do not push.
3. Run `make test` in a repaired Poetry environment; compare any `test_eval_metrics.py` failures by test id against the six known baseline failures.
