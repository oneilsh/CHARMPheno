# Domain Row Meaning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hide rows and words of a fitted multi-domain topic model that the data does not back, flag rows whose domain is uncoupled from the topic's other domains, and report both as a pooled model-quality score.

**Architecture:** Two domain-neutral measures go upstream into spark-vi's `eval.topic` (a pure-numpy data-backing rule on λ and η; a cross-domain NPMI counter that reuses the gated NPMI inverted index over concatenated vocabularies), then are re-vendored. CHARMPheno's drivers call them: the readout writes the cross-domain scores, a new `row_meaning.py` combines both into a per-run score and a paired comparison, and `inspect-topics` hides and flags.

**Tech Stack:** Python 3.12, numpy, scipy (`scipy.stats.beta.ppf`), PySpark 3.5, pytest.

**Spec:** [docs/superpowers/specs/2026-12-22-domain-row-meaning-design.md](../specs/2026-12-22-domain-row-meaning-design.md)

## Global Constraints

- **spark-vi is vendored: never edit `CHARMPheno/spark-vi/` in place.** Tasks 1–2 work in the sibling clone `/Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi` on branch `claude/row-meaning`; Task 3 opens the pull request, and after the maintainer merges it, re-vendors with `python scripts/pull_spark_vi.py --public ../spark-vi --ref main`.
- spark-vi code and docstrings stay domain-neutral: no clinical, gene, Mondo or CHARMPheno words.
- No hashed module changes (`charmpheno/charmpheno/omop/*`, `charmpheno/charmpheno/mondo/*`, `spark_vi/dag/ops.py`): no cache drop. The tripwire suite `tests/scripts/test_case_finding_cache_mondo.py` must still pass unchanged.
- Floors: `min_data` = 20 per WORD (expected tokens λ_kmw − η_m), `min_pair_count` = 20 and the reference-document `floor` = 20 for cross-domain NPMI. In CHARMPheno use `charmpheno.egress.EGRESS_FLOOR`; spark-vi takes them as parameters.
- Credible bound: Beta(λ_kmw, Λ_km − λ_kmw) quantile `q` = 0.05 must exceed the corpus rate p_mw = Σ_k(λ_kmw − η_m) / Σ_k Σ_w(λ_kmw − η_m).
- Uncoupled: row coupling under the all-documents reference ≤ 0.0 (named constant `UNCOUPLED_NPMI = 0.0`). With exactly two scorable domains the flag goes on the topic, not a row.
- All NPMI on the training split (`--npmi-split train`, the default). Within-domain NPMI is unchanged.
- η comes from `manifest["topic_concentration"]["eta"]` (one value per domain). A run without it is an error ("this run predates the saved prior; re-fit or pass --eta"), never a guess.
- Egress: per-topic JSON stays in the run directory; printed summaries and committed docs carry pooled counts, shares and medians only.
- Tests: local Spark needs `JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home`; run with `.venv/bin/python -m pytest` (poetry is broken here). spark-vi from its clone: `cd ../spark-vi && PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest <file> -p no:randomly -m ""`. CHARMPheno: `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud:scripts .venv/bin/python -m pytest <file> -p no:randomly -m ""`. Pre-existing environmental failures (`sklearn`/`threadpoolctl` missing: `test_stacked_readout`, `test_skip_reasons`, `test_blas_threads`) are not new failures.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A run whose manifest lacks η** (fits before 0175): `row_meaning.py` and `inspect-topics` must fail with the named error, not silently assume 1/V. (Task 4, Task 5 tests.)
2. **A single-domain run** (one `lambda`): the data-backing rule still works; cross-domain NPMI reports "single domain, nothing to couple" and the score omits the coupling lines without crashing. (Task 4 test.)
3. **A topic whose every row is thin, or a row with fewer than N shown words**: padding (−1) must never enter the inverted index or count as a word; the topic reads "all rows thin", not NaN-crash. (Task 2 test.)
4. **Domain offsets when concatenating vocabularies**: a word index from domain 2 must map back to domain 2, including when a middle domain has zero shown words for a topic. (Task 2 test.)
5. **Own-code exclusion with cross pairs**: the condition domain's own attesting codes are excluded before taking shown top-N, so a node's own code never forms a cross pair. (Task 4 test.)

---

### Task 1: Data-backing rule (spark-vi, upstream clone)

**Files:**
- Create: `../spark-vi/spark_vi/eval/topic/credible.py`
- Modify: `../spark-vi/spark_vi/eval/topic/__init__.py` (export), `../spark-vi/CHANGELOG.md` (Unreleased → Added)
- Test: `../spark-vi/tests/eval/test_credible.py`

**Interfaces:**
- Consumes: `spark_vi.eval.topic.sharpness.lambda_domains(lam)` (list of (K, V_m) arrays).
- Produces: `credible_words(lam, eta, *, q=0.05, min_data=20.0) -> list[RowBacking]`, one per domain, where `RowBacking` is a frozen dataclass with fields `shown: np.ndarray` (K, V_m) bool, `word_data: np.ndarray` (K, V_m) float (λ − η, floored at 0), `row_data: np.ndarray` (K,), `thin: np.ndarray` (K,) bool (no word shown), `corpus_rate: np.ndarray` (V_m,). `eta` is a scalar or one value per domain; `None` raises `ValueError`.

- [ ] **Step 1: Branch the clone.** `cd /Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi && git checkout main && git pull --ff-only && git checkout -b claude/row-meaning`

- [ ] **Step 2: Write the failing tests** in `tests/eval/test_credible.py`:

```python
import numpy as np
import pytest
from spark_vi.eval.topic.credible import credible_words

ETA = 0.01

def _lam(rows):
    return np.asarray(rows, dtype=float) + ETA

def test_thin_row_hidden_whole():
    # topic 0: 3 tokens on word 0 (below 20); topic 1: 400 tokens spread
    lam = _lam([[3, 0, 0, 0], [100, 100, 100, 100]])
    rb, = credible_words(lam, ETA)
    assert rb.thin[0] and not rb.shown[0].any()
    assert rb.row_data[0] == pytest.approx(3.0)

def test_word_floor_is_per_word_not_per_row():
    # row has 60 tokens, but word 1 holds only 5 of them
    lam = _lam([[55, 5, 0, 0], [10, 10, 300, 300]])
    rb, = credible_words(lam, ETA)
    assert rb.shown[0, 0] and not rb.shown[0, 1]

def test_sharp_word_with_enough_data_shown():
    # 2,500 tokens on word 0; corpus rate of word 0 is 2500/4500, the topic's ~1.0
    lam = _lam([[2500, 0, 0, 0], [500, 500, 500, 500]])
    assert credible_words(lam, ETA)[0].shown[0, 0]

def test_word_over_floor_but_at_corpus_rate_is_hidden():
    # every word has 100 tokens (over the floor) but sits exactly at its corpus rate
    lam = _lam([[100, 100, 100, 100], [100, 100, 100, 100]])
    rb, = credible_words(lam, ETA)
    assert not rb.shown.any()

def test_corpus_rate_from_lambda_and_per_domain_eta():
    lam = {0: _lam([[30, 10], [10, 30]]), 1: np.array([[21.5, 0.5], [0.5, 0.5]])}
    rb0, rb1 = credible_words(lam, [ETA, 0.5])
    assert rb0.corpus_rate == pytest.approx([0.5, 0.5])
    assert rb1.word_data[0, 0] == pytest.approx(21.0)

def test_missing_eta_raises():
    with pytest.raises(ValueError, match="eta"):
        credible_words(_lam([[30, 0]]), None)
```

- [ ] **Step 3: Run to verify failure.** `cd ../spark-vi && PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest tests/eval/test_credible.py -p no:randomly -q` → FAIL (`ModuleNotFoundError: spark_vi.eval.topic.credible`).

- [ ] **Step 4: Implement `credible_words`** in `spark_vi/eval/topic/credible.py`. Module docstring explains WHY: the row's variational posterior is Dirichlet(λ_km), so a word's weight is marginally Beta(λ_kmw, Λ_km − λ_kmw); "shown" = the topic over-represents the word against its corpus rate with posterior probability ≥ 1 − q, and the word carries ≥ `min_data` expected tokens. State the caveat: a mean-field posterior is narrower than the true one (overconfident), so the credible bound is lenient and `min_data` is the absolute backstop. Cite Blei & Lafferty 2009 ("Topic models", the Dirichlet posterior over topic-word rows) or Hoffman et al. 2013 for the variational Dirichlet. Vectorize over topics with `scipy.stats.beta.ppf(q, a, b)`; words with `word_data < min_data` skip the ppf (set False) to keep it cheap on large V.

- [ ] **Step 5: Run tests.** Same command → PASS. Also `tests/test_public_api.py` if `__all__` changed → PASS.

- [ ] **Step 6: Commit** in the clone: `git add spark_vi/eval/topic/credible.py spark_vi/eval/topic/__init__.py tests/eval/test_credible.py CHANGELOG.md && git commit -m "eval.topic.credible: rows and words the data backs (Dirichlet posterior lift + per-word floor)"`.

---

### Task 2: Cross-domain NPMI (spark-vi, upstream clone)

**Files:**
- Create: `../spark-vi/spark_vi/eval/topic/cross_npmi.py`
- Modify: `../spark-vi/spark_vi/eval/topic/gated_npmi.py` (only: `build_index` skips negative word ids), `../spark-vi/spark_vi/eval/topic/__init__.py`, `../spark-vi/CHANGELOG.md`
- Test: `../spark-vi/tests/eval/test_cross_npmi.py`

**Interfaces:**
- Consumes: `gated_npmi.build_index`, `new_acc`, `accumulate`, `finish_counts`, `coherence._npmi_pair`; `DagLayout` (`lay.closure`, `lay.block`).
- Produces:
  - `concat_tops(tops_by_domain: list[np.ndarray], sizes: list[int]) -> tuple[np.ndarray, np.ndarray]`: `tops_by_domain[m]` is (K, N) with −1 padding; returns `tops` (K, M·N) of global word ids (domain m offset by sum(sizes[:m]); padding stays −1) and `pos_domain` (M·N,) int, the domain of each position.
  - `doc_words(vectors: list, offsets: list[int]) -> np.ndarray`: a document's distinct global word ids from its per-domain sparse/dense vectors.
  - `cross_domain_npmi_counts(df, lay, tops_by_domain, *, feat_cols, sizes, n_bg, frontier_col="frontier") -> (gated, every)`: one Spark pass, same shape as `gated_npmi_counts` (`{topic: (n, dfc (M·N,), pairs (M·N, M·N))}`).
  - `cross_domain_npmi_local(docs, frontiers, lay, tops_by_domain, *, sizes, n_bg) -> (gated, every)`: the same counts without Spark (`docs` = list of per-domain vector lists).
  - `score_cross(gated, every, pos_domain, *, min_pair_count=20, floor=20) -> dict[int, dict]` per topic: `pairs` {(a, b): {"gated": float|nan, "all": float|nan, "n_gated": int, "n_all": int}} for a < b; `coupling_all` / `coupling_gated` {m: float|nan}; `whole_all` / `whole_gated` (mean of the topic's non-NaN pair scores); `scorable_domains` (domains with at least one non-NaN all-docs pair); `uncoupled_rows` (list of m with `coupling_all <= UNCOUPLED_NPMI` when `scorable_domains >= 3`); `topic_uncoupled` (bool: exactly two scorable domains and their pair score ≤ `UNCOUPLED_NPMI`). Only pairs whose two positions lie in DIFFERENT domains enter.
  - `UNCOUPLED_NPMI = 0.0`.

- [ ] **Step 1: Write the failing tests** in `tests/eval/test_cross_npmi.py` with a two-node toy `DagLayout` (reuse the fixture style of `tests/eval/test_gated_npmi.py`; read it first). Required tests (names and assertions):
  - `test_concat_tops_offsets_and_padding`: sizes [5, 3, 4], tops_by_domain with a −1 pad; assert global ids (domain 2 word 1 → 9), pads stay −1, `pos_domain` == [0]*N + [1]*N + [2]*N.
  - `test_padding_never_indexed`: `build_index` on tops containing −1 has no key −1.
  - `test_planted_coupling_positive_hitchhiker_uncoupled`: 200 synthetic docs; domain-0 word A and domain-1 word B co-occur in 60 docs (coupled); domain-2 word C appears in 60 docs drawn independently of A. With three domains, topic's `coupling_all[1] > 0.2`, `coupling_all[2] <= 0.05`, `2 in uncoupled_rows`, `1 not in uncoupled_rows`.
  - `test_pair_under_floor_reads_cant_tell`: a cross pair with joint count 19 → `pairs[(0,1)]["all"]` is NaN and domain 1's coupling NaN.
  - `test_two_scorable_domains_flags_topic_not_row`: only domains 0 and 1 scorable, uncoupled pair → `topic_uncoupled is True` and `uncoupled_rows == []`.
  - `test_within_domain_pairs_excluded`: a strongly co-occurring pair inside domain 0 does not move `whole_all`.
  - `test_spark_matches_local` (uses `spark` fixture; auto-marked slow): same toy corpus through both paths → identical counts.

- [ ] **Step 2: Run to verify failure.** `cd ../spark-vi && PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest tests/eval/test_cross_npmi.py -p no:randomly -q -m ""` → FAIL (module missing).

- [ ] **Step 3: Implement.** `build_index`: skip `w < 0`. `cross_npmi.py`: concatenate, count with the existing accumulator (it is position-indexed, so cross pairs are cells (i, j) with `pos_domain[i] != pos_domain[j]`), score with `_npmi_pair` exactly as `npmi_from_counts` does but restricted to cross-domain cells and split by domain pair. The Spark pass mirrors `gated_npmi_counts` (broadcast layout + index, executor-side accumulators, None-sentinel reduce, destroy broadcasts) but reads `feat_cols` and builds global words with `doc_words`. Module docstring: why cross-domain NPMI (domains of one topic should co-occur in the same documents beyond chance if they describe one pattern), why the all-documents reference decides "uncoupled" (inside the gate's documents a topic's defining words are near-universal, so a real cross-domain association reads ~0 there), and why two scorable domains flag the topic (both rows share one score). Cite Bouma 2009 (NPMI) and Mimno et al. 2011 / Lau et al. 2014 (coherence from document co-occurrence).

- [ ] **Step 4: Run tests.** Same command → PASS; plus `tests/eval/test_gated_npmi.py -m ""` → PASS (the `build_index` change is behaviour-preserving for non-negative ids).

- [ ] **Step 5: Commit** in the clone: `git commit -m "eval.topic.cross_npmi: cross-domain NPMI, row coupling and whole-topic score"` (with the test, `__init__`, CHANGELOG and the `build_index` change).

---

### Task 3: Upstream pull request and re-vendor

**Files:**
- Modify (by the pull script only): `spark-vi/**`, `spark-vi/VENDORED_FROM`

**Interfaces:**
- Consumes: Tasks 1–2 commits on `claude/row-meaning` in the clone.
- Produces: `spark_vi.eval.topic.credible` and `spark_vi.eval.topic.cross_npmi` importable from CHARMPheno's vendored copy.

- [ ] **Step 1: Full spark-vi eval tier in the clone.** `cd ../spark-vi && PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest tests/eval tests/test_public_api.py -p no:randomly -q -m ""` → PASS.
- [ ] **Step 2: Push and open the PR.** `git push -u origin claude/row-meaning`; `gh pr create -R oneilsh/spark-vi --base main --head claude/row-meaning` with a body that states what each function does, the defaults, and the tests (no CHARMPheno specifics; end with the Claude Code line).
- [ ] **Step 3: STOP for the maintainer's merge.** Merging to spark-vi `main` is an outward-facing action: ask the maintainer, do not merge unasked.
- [ ] **Step 4: Re-vendor after the merge.** `git -C ../spark-vi checkout main && git -C ../spark-vi pull --ff-only`; from CHARMPheno: `.venv/bin/python scripts/pull_spark_vi.py --public ../spark-vi --ref main`. Check `git status spark-vi` lists only the expected files (no `spark_vi/dag/ops.py`).
- [ ] **Step 5: Tripwires and unit tier.** `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud:scripts .venv/bin/python -m pytest tests/scripts/test_case_finding_cache_mondo.py -p no:randomly -q -m ""` → all PASS unchanged.
- [ ] **Step 6: Commit** `git add spark-vi && git commit -m "Vendor spark-vi main <sha7> (eval.topic credible + cross_npmi)"`.

---

### Task 4: Driver: cross-domain NPMI in the readout, and the row-meaning score

**Files:**
- Modify: `analysis/cloud/topic_npmi.py` (add `run_npmi_cross`), `analysis/cloud/dag_gated_readout.py` (flag `--npmi-cross`), `analysis/cloud/Makefile` (only if a target is needed; prefer `DGR_ARGS`)
- Create: `analysis/cloud/row_meaning.py`
- Test: `tests/scripts/test_row_meaning.py`, `tests/scripts/test_topic_npmi_cross.py`

**Interfaces:**
- Consumes: `credible_words`, `cross_domain_npmi_counts`, `concat_tops`, `score_cross` (Task 3); `gated_npmi.own_code_exclusions`; `charmpheno.egress.EGRESS_FLOOR`; `dag_gated_readout`'s existing `--npmi` setup (frontier-attached train frame, `_lams`, `model._layout()`, `_br["int2cid"]`).
- Produces:
  - `topic_npmi.run_npmi_cross(train_df, run_dir, *, lay, lams, eta, n_bg, int2cid, names, feat_cols, top_n=10, tag=None, exclude=None) -> list[dict]`: shown top-N per row from `credible_words` (after own-code exclusion on domain 0), one cross-domain pass, writes `npmi_cross[_<tag>].json` (per topic, workspace-internal) and `.md` (pooled), returns rows `{topic, kind, node, cid, depth, thin_domains, coupling_all, coupling_gated, whole_all, whole_gated, uncoupled_rows, topic_uncoupled}`.
  - `dag_gated_readout --npmi-cross`: runs `run_npmi_cross` on the training split (with `--npmi`, or alone), reading η from the manifest.
  - `row_meaning.eta_of(manifest) -> list[float]`: per-domain η or `ValueError` naming the missing `topic_concentration.eta`.
  - `row_meaning.score_run(run_dir, *, tag=None) -> dict`: pooled score from λ (npz) + η (manifest) + the cross JSON if present: per domain `rows_thin` / `rows` / share, `words_hidden_share` (of top-10 slots), `rows_uncoupled` / `rows_scorable` / share and `rows_cant_tell`, split node vs background; `median_whole_all` / `median_whole_gated` node vs background; `topics_uncoupled` count. Writes `row_meaning[_<tag>].json` and `.md` in the run directory.
  - CLI: `python analysis/cloud/row_meaning.py score <run_dir> [--tag T]` and `python analysis/cloud/row_meaning.py compare <run_a> <run_b> [--tag T]` (prints paired share deltas; node topics paired by Mondo id via `readout_dag.json` int2cid, background pooled).

- [ ] **Step 1: Write failing tests.**
  - `test_row_meaning.py::test_eta_missing_is_an_error`: manifest without `topic_concentration` → `ValueError` matching "topic_concentration".
  - `test_row_meaning.py::test_score_run_counts_thin_rows_and_hidden_words`: a temp run dir with `gated_pc_result.npz` (`lambda_0`, `lambda_1`), `manifest.json` (K, n_bg, domain_names, topic_concentration.eta), no cross JSON → known `rows_thin` per domain and `words_hidden_share`; coupling keys absent.
  - `test_row_meaning.py::test_single_domain_run`: npz with one `lambda` → score has data-backing lines, and `cross` reported as "single domain".
  - `test_row_meaning.py::test_compare_reports_share_deltas`: two temp runs → printed deltas of shares, not counts.
  - `test_topic_npmi_cross.py::test_own_codes_never_form_cross_pairs` (local path, no Spark: call the shown-top-N helper with an `exclude` map and assert the excluded condition index is absent from the domain-0 top words passed to `concat_tops`).
- [ ] **Step 2: Run to verify failure** (module/function missing).
- [ ] **Step 3: Implement** `row_meaning.py` and `run_npmi_cross`; wire `--npmi-cross` in `dag_gated_readout` next to the `--npmi` block (same frontier-attached training frame; `feat_cols = [f"features_{m}" ...]` for the run's domains; `exclude` from the same own-code map `--npmi` uses when available). Pooled markdown lists counts-of-topics and medians only.
- [ ] **Step 4: Run tests** (the two files, `-m ""`) → PASS; plus `tests/scripts/test_gate_schedule_args.py` and the tripwire suite → PASS.
- [ ] **Step 5: Commit** `git commit -m "Row meaning: cross-domain NPMI in the readout (--npmi-cross) and the pooled score (row_meaning.py)"`.

---

### Task 5: `inspect-topics` hides and flags

**Files:**
- Modify: `analysis/cloud/inspect_topics.py` (`top_words_ranked` / `topic_word_lines` and the CLI)
- Test: `tests/scripts/test_inspect_topics_row_meaning.py`

**Interfaces:**
- Consumes: `credible_words` (Task 3), `row_meaning.eta_of` (Task 4), `npmi_cross[_<tag>].json` (Task 4, optional).
- Produces: default display hides non-shown words and thin rows; `--show-all-words` restores the raw view; markers `_(row hidden: thin)_`, `(+n hidden)` after a row's words, ` · uncoupled` on a flagged row, ` · domains uncoupled` on a two-domain flagged topic header.

- [ ] **Step 1: Write failing tests:** `topic_word_lines` with a `shown` mask hides words and appends `(+2 hidden)`; a thin row renders `_(row hidden: thin)_`; with `show_all=True` the raw words return; an uncoupled row gets ` · uncoupled`; a manifest without η raises the Task 4 error unless `--show-all-words`.
- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement**: compute `credible_words` once per report from λ + η; pass the per-domain `shown`/`thin` into `topic_word_lines` (new keyword `backing=None`, `uncoupled=None`); `--show-all-words` skips both. Keep the existing `--grep`, `--digest` and census paths working (they call `topic_word_lines`).
- [ ] **Step 4: Run tests** → PASS; existing inspect tests (`tests/scripts/test_inspect_topics*.py`) → PASS.
- [ ] **Step 5: Commit** `git commit -m "inspect-topics: hide words and rows the data does not back; flag uncoupled rows (--show-all-words for the raw view)"`.

---

### Task 6: Experiment 0192 (re-read 0188–0191) and docs

**Files:**
- Create: `docs/experiments/0192-row-meaning-readout.md`, `scripts/jobs/exp_0192.sh`
- Modify: `STATE.md`

**Interfaces:**
- Consumes: `--npmi-cross` (Task 4), `row_meaning.py score|compare` (Task 4), `inspect-topics` (Task 5).
- Produces: a job that, for each of 0188, 0189, 0190 and (if done) 0191, runs `make -C analysis/cloud dag-gated-readout ID=<n> DGR_RUN_DIR=<run> DGR_ARGS="--npmi-cross --npmi-top 10 --npmi-min-pair-count 20 --acq-tag top10"`, then `row_meaning.py score <run> --tag top10`, then prints `row_meaning.py compare` for 0189→0190 and 0190→0191; logs to `$RUNS_DIR/0192-row-meaning-readout/job_log.md`; ends with `### DONE 0192`. Integer `ID=` values (no leading zero: the Makefile's printf reads it as octal).

- [ ] **Step 1:** Write the experiment doc (front matter `status: planned`, `model_class: readout`-style as earlier readout-only docs such as `0159-gated-npmi-on-0153-0158.md`; read it for the pattern) with rationale (spec link), expectations (0190 background gene rows mostly uncoupled or can't-tell; positive-control node rows coupled under all-documents; 0189 has no gene rows), the launch block with the cluster preamble, and "Results: pending".
- [ ] **Step 2:** Write `exp_0192.sh` (pattern: `scripts/jobs/exp_0189.sh`; `set -euo pipefail`; `RUNS_DIR` required; skip a run directory that does not exist with a WARN). `bash -n` it.
- [ ] **Step 3:** Update `STATE.md` (under ~60 lines): the plan done, 0192 next, its launch block.
- [ ] **Step 4:** Commit and push: `git commit -m "exp 0192: row-meaning re-readout of 0188-0191; STATE"`; `git push`.
