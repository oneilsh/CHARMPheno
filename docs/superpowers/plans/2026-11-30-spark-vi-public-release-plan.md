# Plan: spark-vi as a public package

**Date:** 2026-11-30
**Spec:** [2026-11-30-spark-vi-public-release.md](../specs/2026-11-30-spark-vi-public-release.md)
(D1-D8, R1-R9).
**Branch:** `claude/dismech-ribbon` (the monorepo); public repository `oneilsh/spark-vi`.

Each package is one or a few commits with tests; the spark-vi unit tier runs on every
commit. Nothing is pushed to the public repository before P5 (the scrub) and the leak
check pass: the first public commit must not carry CHARMPheno references.

| P | what | spec | disposition |
|---|---|---|---|
| 1 | This spec and plan. | all | done |
| 2 | **Publish script**, dry-run first: allowlist copy into a checkout of `oneilsh/spark-vi`, refusal on outside commits or a dirty tree, the leak check (reporting only, until P5 makes it pass), wheel build and unit tier on the staged copy, snapshot commit and tag, push as a separate step. Tested against a scratch clone. | R1 | done (`scripts/publish_spark_vi.py` `stage` / `push`, exceptions in `scripts/publish_spark_vi_allow.txt`, tests `scripts/tests/test_publish_spark_vi.py`). Copies the files git tracks under `spark-vi/` within the allowlist (157 today); the snapshot's wheel builds and its unit tier passes on its own (13 s). Dry run against the empty public clone: 245 leak-check lines (176 ADR references, 32 CHARMPheno `docs/` paths, 23 experiment / insight numbers, the rest names and paths), the P5 work list. |
| 3 | **Packaging**: PEP 621 `[project]` metadata, extras (`formula`, `docs`, `dev`), tested Python and pyspark ranges; `make build` / `make zip` unchanged. | R2 | done: `[project]` metadata, version 0.2.0, `requires-python >=3.10`, extras; `make install` installs all extras. Python 3.13 + pyspark 4.3 + pandas 3 unit tier passes after one fix (pandas 3's `str` dtype in the saved STM covariate spec, now stored as `object`); full slow tier on that stack run separately. |
| 4 | **Public API**: `__all__` everywhere public; internal modules underscored or marked; a test that the documented surface imports and nothing else is exported. | R3 | done: the public API is the `__all__` of the public packages, pinned by `tests/test_public_api.py` (with `__version__` == pyproject); `OnlineSTM`, the DAG node-set functions, `DagLayout`, the seed helpers and four eval functions newly exported. Modules were not renamed (CHARMPheno imports them); non-exported submodules are internal by statement, in the docs (P7). |
| 5 | **Reference scrub and design notes**: port the framework ADRs (the VIModel contract, the two engines, persistence, private-API removal, BLAS cap, crash-safe saves, ...) as `docs/design/NNNN-*.md`; rewrite source citations; state experiment findings inline; leak check passes. | R4, D4 | done: 13 un-numbered notes `spark-vi/docs/design/<topic>.md` plus an index, from 28 ADRs (superseded ones folded into their successors, the code winning where an ADR was stale); ~250 source and test lines rewritten (citations to notes, experiment findings stated inline, spec / work-package / code-review labels removed); the leak check gained a pattern for those labels and passes on all 175 files with one exception entry. |
| 6 | **CI**: GitHub Actions workflows under `spark-vi/.github/` (copied by the script): unit matrix, build, docs strict build; slow set; nightly full tier. Validated with `act` or on the first push. | R5 | written (`tests.yml`: unit matrix py3.10/3.12 x pyspark 3.5, py3.12/3.13 x latest; a Spark smoke set of 12 files, ~2 min locally; wheel + sdist + zip and a clean-venv wheel import. `nightly.yml`: full tier at both ends of the range. `docs.yml`: `mkdocs build --strict`, Pages deploy from main). Replayed locally: py3.12 + pyspark 3.5.10 + pandas 3 unit tier 657 passed; build job's wheel installs and imports in an empty venv. Runs for real on the first push; Pages needs its source set to GitHub Actions. |
| 7 | **Docs skeleton**: `mkdocs.yml`, getting started, concepts, API reference; ported derivations. | R6.1-2, 5-6 | done: MkDocs Material + mkdocstrings, MathJax; home, getting started (includes `examples/quickstart_{local,spark}.py` verbatim, both run by `tests/test_examples.py`), five concept pages (model contract with the SVI derivation, engines, training loop, persistence, performance), four short model pages (full guides in P9), API reference for the public surface, the design notes, the changelog. `mkdocs build --strict` passes with no warnings. Follow-up: some docstrings are not Google-style and render oddly (an `arg: text` line becomes an admonition). |
| 8 | **Writing your own model** guide, with its worked models as tested code. | R6.3 | |
| 9 | **Examples and model guides**: LDA/HDP corpus loader + guide; STM corpus + guide; PubMed + MeSH loader, the generic simulator, the DAG-gated guide; CI-sized variants executed in CI. | R6.4, R7, D5-D7 | |
| 10 | **MLlib LDA parity test** moved into spark-vi. | R9 | done: `spark-vi/tests/test_lda_mllib_parity.py`, self-contained (own JS divergence), removed from `charmpheno/tests/test_lda_compare.py`. Passes at the recorded baseline (~0.21 nats, threshold 0.22) only with the original's data construction: repartitioning the input moved it to 0.23 and failed it, so the gate is sensitive to partitioning as well as to the math (recorded in its docstring). |
| 11 | **Community files**: CONTRIBUTING, code of conduct, templates, `CITATION.cff`, Zenodo. | R8 | |
| 12 | **First public release**: squashed first commit through the script, tag, GitHub release, docs on Pages. | D2 | |
| 13 | **At JOSS submission**: reverse the link (D1): public repository canonical, CHARMPheno's pull script and vendored copy. | D1 | |

Order: 2 then 3-5 (what the first public commit needs), 6-7, then 8-11 in any order,
12, and 13 at submission. P12 can come before P8-9 if an early public snapshot is
useful (docs then grow release by release).
