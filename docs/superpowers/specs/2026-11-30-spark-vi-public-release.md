# spark-vi as a public package: repository, packaging, documentation, examples

**Date:** 2026-11-30
**Status:** accepted 2026-11-30 (maintainer, decisions below); plan:
[2026-11-30-spark-vi-public-release-plan.md](../plans/2026-11-30-spark-vi-public-release-plan.md)
**Follows:** [reports/2026-11-24-spark-vi-split-scoping.md](../../reports/2026-11-24-spark-vi-split-scoping.md)
(WP1-7 done: ADRs 0054-0058). This spec covers what remains: WP8-10 and the publishing.
**Touches:** `spark-vi/` only (plus a pull script for the eventual flip). The paper
(statement of need, comparisons, disclosures) is out of scope for now (maintainer).

## Why

spark-vi is ready as code: one persistence style, no private pyspark API, crash-safe
saves, a BLAS cap, a Spark-free path for every model. What a public release still
lacks is a public home, packaging metadata to current standards, documentation a
newcomer can learn from, runnable examples on public data, CI, and the community
files JOSS reviews against. Its source also cites about 200 lines of CHARMPheno
design records (ADR numbers, `docs/...` paths, experiment and insight numbers) that
will not exist in the public repository.

## Decisions (maintainer, 2026-11-30)

- **D1. Development home.** *Flipped early, 2026-12-01 (maintainer):* JOSS's 2026
  guidance wants six months of public development history (issues, pull requests,
  releases) before submission, so `oneilsh/spark-vi` became the development home at
  the first public snapshot; CHARMPheno vendors it (`scripts/pull_spark_vi.py`). The
  original decision follows. Until the JOSS submission, spark-vi is developed in the
  monorepo at `CHARMPheno/spark-vi/`, and a publish script copies it to the public
  repository `oneilsh/spark-vi` as release snapshots. At submission the link is
  reversed: `oneilsh/spark-vi` becomes the only development home (normal issues and
  PRs), and CHARMPheno carries a vendored copy at a pinned release, refreshed by a
  pull script. CHARMPheno stays a separate repository of experiment code; it is not
  published as a package.
- **D2. History.** The public repository starts from one squashed commit. Each
  later release is one snapshot commit plus a `v0.x.y` tag.
- **D3. Documentation** is MkDocs Material with mkdocstrings (API reference from the
  docstrings, MathJax for math), published to GitHub Pages.
- **D4. Design notes.** The framework-relevant ADRs are ported into the public
  repository as numbered design notes (`docs/design/`). Source references to
  CHARMPheno records become references to those notes, or plain explanation. An
  experiment or insight reference becomes the finding itself, stated with its number
  ("measured: ~4x slower with ..."), and the longer story goes in a design note only
  where it explains a default.
- **D5. Data.** Nothing large is committed. Examples download their data on first use
  into a cache directory; CI runs the tutorials on tiny bundled subsets (under 1 MB,
  the repository's existing rule) or synthetic data.
- **D6. No R.** No R dependency in the package or CI. A comparison with R's `stm` is
  at most a one-off script under `benchmarks/`, with its result written into the docs.
- **D7. Simulator.** A small generic DAG-gated simulator lives under `examples/`, not
  in the package. CHARMPheno's OMOP simulator stays in CHARMPheno.
- **D8. Authorship.** Shawn T. O'Neil, sole author (LICENSE, `pyproject.toml`,
  `CITATION.cff`).

## Requirements

**R1. Publish script** (`spark-vi/scripts/publish.sh` or `.py`, run from the monorepo):
1. Copies an allowlist into a clean checkout of `oneilsh/spark-vi`: `spark_vi/`,
   `tests/`, `docs/`, `examples/`, `benchmarks/`, `.github/`, `pyproject.toml`,
   `README.md`, `LICENSE`, `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`,
   `CODE_OF_CONDUCT.md`, `mkdocs.yml`. It never copies `probes/`, `dist/`, caches or
   anything not on the allowlist.
2. Refuses to publish when the public repository has commits the script did not make
   (the snapshot would overwrite outside work), or the monorepo tree is dirty.
3. Fails on a leak check before committing: no CHARMPheno ADR numbers, `docs/` paths
   into CHARMPheno, experiment or insight numbers, or clinical identifiers (All of Us,
   OMOP, Mondo, CDR names, workspace paths) in the copied tree, beyond an explicit
   per-line allowlist.
4. Builds the wheel and runs the unit tier on the staged copy before committing.
5. Has a dry-run mode that shows the diff against the public repository's head.
6. Commits as one snapshot with the version in the message, and tags `v<version>`
   from `pyproject.toml`; pushing is a separate, explicit step.

**R2. Packaging.** Standard `[project]` metadata (PEP 621) in `pyproject.toml`
(name `spark-vi`, free on PyPI as of 2026-11-30); declared ranges are tested ranges:
Python 3.10-3.12 (3.13 if the supported pyspark versions allow it), pyspark `>=3.5`,
numpy, scipy, threadpoolctl; extras `formula` (formulaic), `docs`, `dev`. The flat
layout and `make zip` stay.

**R3. Public API.** Every public module has `__all__`. The public surface is
`spark_vi.core`, `spark_vi.models`, `spark_vi.mllib`, `spark_vi.dag` (the user-facing
node-set functions), `spark_vi.eval.topic`, `spark_vi.io`; anything else is
underscore-private or documented as internal. The docs' API reference renders the
public surface only.

**R4. Reference scrub** (D4). No source file, docstring or test cites a record that
does not exist in the public repository. The leak check (R1.3) enforces it.

**R5. CI** (GitHub Actions, in the public repository):
1. On every push and PR: the unit tier on a matrix of pyspark {3.5, latest} × Python
   {3.10, 3.12}, with Java set up; the wheel and zip build; the docs build in strict
   mode (broken links fail).
2. A small slow set per PR (the engine agreement tests, one fit per model) if it fits
   in about ten minutes; the full slow tier nightly or on demand.
3. The tutorials executed on their CI-sized data.

**R6. Documentation** (D3):
1. *Getting started:* install, a first LDA fit with `LocalRunner` and on Spark.
2. *Concepts:* the `VIModel` contract (`initialize_global`, `local_update`,
   `combine_stats`, `update_global`, ELBO), the shared SVI loop, the two engines and
   their agreement, minibatches and the step-size schedule, checkpoint and resume,
   `blas_threads`, MLlib stages and persistence.
3. *Writing your own model:* a worked small model through the contract, then a
   mixture model; how to test it (the engine agreement pattern).
4. *Model guides:* LDA, HDP, STM, DAG-gated LDA: generative story, parameters, MLlib
   usage, diagnostics. The DAG-gated guide cites the methods paper for the method.
5. *API reference* (mkdocstrings) and *design notes* (D4).
6. The model-generic derivations in CHARMPheno's `SPARK_VI_FRAMEWORK.md` and
   `TOPIC_STATE_MODELING.md` are ported where the guides need them.

**R7. Examples** (D5, D7), each a runnable script or notebook with a download-on-first-
use loader and a CI-sized variant:
1. LDA and HDP on a public text corpus (20 Newsgroups or NeurIPS abstracts).
2. STM on documents with covariates (choice open: arXiv abstracts with year and
   category, or another public corpus with document metadata).
3. DAG-gated LDA on PubMed abstracts labelled with MeSH (a fixed PMID list fetched
   from NCBI, the MeSH tree from NLM), and on the synthetic simulator as a recovery
   check.

**R8. Community files.** `CONTRIBUTING.md` (dev setup, test tiers, how a PR is handled
before and after D1's flip), `CODE_OF_CONDUCT.md` (Contributor Covenant), issue and PR
templates, `CITATION.cff`; a Zenodo integration so each GitHub release gets an archive
DOI.

**R9. Tests that belong to spark-vi.** The MLlib LDA parity test moves from
`charmpheno/tests/test_lda_compare.py` into spark-vi (its only external-implementation
check; two spark-vi docstrings already point at it).

## Settled after acceptance (maintainer, 2026-11-30)

- **STM example:** the corpus R's `stm` package uses (poliblog), with a one-time
  comparison against R's `stm` run offline under `benchmarks/` (D6 still holds: no R
  in the package or CI); revisit if it becomes a burden.
- **Python 3.13:** supported. pyspark 3.5 does not support 3.13, so the CI matrix
  pairs 3.13 with pyspark 4.x only; the declared range stays `>=3.10`.
- **First public release:** `0.2.0`, marking the breaking changes since the
  never-released `0.1.0`.

## Open

- Push access: pushing to `oneilsh/spark-vi` is refused (403) until the Claude GitHub
  App has access to the repository; until then the script stops at a local snapshot
  commit.
