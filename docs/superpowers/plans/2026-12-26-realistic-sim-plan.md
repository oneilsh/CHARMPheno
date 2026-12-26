# Realistic Gate-Schedule Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CHARMPheno simulator whose structure comes from public sources: the AllOfUs-on-Mondo usage export and the Hugging Face LDA topics. Use it to compare background timing × open-time seed rule for the DAG-gated model, and run it.

**Architecture:** A package `analysis/sim/` with four modules:

- `world.py`: inputs, the sub-DAG, planted topics, the corpus with token sources;
- `fit.py`: runs one variant, including the intersection-seed subclass;
- `score.py`: token attribution and the scores;
- `run.py`: phases, paired statistics, verdicts and markdown tables.

Tests live in `tests/sim/` and use tiny hand-built worlds. Large inputs are fetched into `data/cache/` and never committed.

**Tech Stack:** Python 3.12, numpy, pandas (for parquet), spark-vi `DagGatedOnlineLDA` + `LocalRunner`, pytest.

**Spec:** [docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md](../specs/2026-12-26-realistic-gate-schedule-simulator-design.md). Read "Decisions made" and "Calls made after the builder check". Those calls are binding.

## Global Constraints

- **Run against the spark-vi clone until PR #30 is vendored:**
  `PYTHONPATH=.:/Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi:charmpheno`. The clone is on branch `claude/gate-schedule-options`.
  - **Never edit `CHARMPheno/spark-vi/` or the clone.**
  - The intersection seed is a subclass in `analysis/sim/fit.py`.
- Tests: `PYTHONPATH=.:/Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi:charmpheno .venv/bin/python -m pytest tests/sim -p no:randomly -q -m ""`. Poetry is broken here.
- **Inputs, fetched, not committed:**
  - `data/cache/mondo_usage.json`, from `git show origin/claude/mondo-usage-dashboard:mondo-usage-dashboard/mondo_usage.json`;
  - `data/cache/lda_beta_topk.parquet` (exists: topic_id, concept_id, concept_name, weight; 300 topics × 1,000 concepts);
  - `data/cache/lda_topic_metadata.parquet` (exists: usage_pct per topic).
- **Test fixtures** are tiny, hand-built and under 50 rows, in `tests/sim/data/` or inline. Never copy the real inputs into tests.
- **No circularity.** Nothing generated comes from CHARMPheno fits or the dashboard demo topics. The only exception is the spikiness check, which reads them and reports, and nothing more.
- **Fit settings:**
  - LocalRunner minibatch: `mini_batch_fraction=0.1`, `learning_rate_tau0=64`, `learning_rate_kappa=0.51`; warm 4 unless warm is the variable;
  - η = 1/V; α 0.5; tpn 1;
  - n_bg scaled to the world (about 20–40);
  - iterations = warm × (number of levels) + 60.
- **Per-fit budget:** about 2 minutes or less, using `LocalRunner(processes=0)`. Report wall times.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Truth bookkeeping.** Token sources must survive aggregation into bag-of-words counts. Keep per-document, per-word source counts, so attribution can be scored per source. (Task 1 test.)
2. **The node set.** The real prune and splice (`fit_node_set`) can drop or move planted nodes. Scores must use the kept nodes, with landed labels, and report what was dropped. (Task 1 test.)
3. **The intersection seed's mass** must equal the other rules' open-seed mass, so only shape differs. (Task 2 test.)
4. **Attribution uses the full production gate** (each document's allowed set at the end of the schedule), not ungated `infer_local`. (Task 3 test.)
5. **Paired statistics** are computed per seed and then summarised, and verdicts follow spec call 3 exactly. (Task 4 test.)

---

### Task 1: World and corpus (`analysis/sim/world.py`)

**Interfaces:**
- **Produces:**
  - `fetch_inputs(cache_dir="data/cache") -> None`: idempotent. Writes `mondo_usage.json` via `git show` if it is missing.
  - `load_sources(cache_dir) -> Sources`: the usage nodes (id, parents, count, depth, std_concepts), the HF β as (K_hf, V_hf) plus concept ids, and the HF usage shares.
  - `build_world(sources, *, seed, n_docs=30000, target_nodes=(200, 400), shared_share=0.30, multilabel_rate=0.15, unlabelled_share=0.5) -> World`:
    - chooses whole top-level branches with good concept coverage;
    - plants node topics per spec call 1;
    - generates documents with token sources per spec call 2;
    - runs `spark_vi.dag.nodeset.fit_node_set` with a threshold chosen to keep `target_nodes` (spec call 7).
  - `World` fields:
    - `docs`: a list of `GatedBOWDocument` with frontiers from the node set;
    - `lay`: a `DagLayout` with the given n_bg and tpn 1;
    - `V`, `vocab` (concept ids);
    - `truth`: per kept node, its specific, shared-layer and partly-shared concept sets and planted distribution; the background word distribution; per-document source counts `{doc_idx: {source_key: (indices, counts)}}`, where source_key is `("bg",)`, `("spec", node)`, `("shared", node)` or `("partial", set_id)`;
    - `ns`: the NodeSet;
    - `meta`: threshold, kept and dropped counts, height histogram, coverage share, the Dirichlet settings used.
- [ ] **Step 1:** Failing tests in `tests/sim/test_world.py` on a tiny hand-built `Sources`: about 8 nodes, 2 branches, one multi-parent node, a 3-topic HF β over about 40 concepts.
  - `test_token_sources_sum_to_document_counts`: per document, the summed source counts equal the bag-of-words counts.
  - `test_unlabelled_share_and_multilabel_rate`: within ±3 percentage points over 2,000 documents.
  - `test_node_topic_mass_split`: planted distributions follow the 60/30/10 split (a leaf: 90/0/10 or 100/0/0, as specified); the shared layer is absent for leaves.
  - `test_every_planted_node_concept_in_vocab`.
  - `test_kept_nodes_and_landed_labels`: frontiers come from `ns.frontier` of the landed labels, and dropped nodes are listed in `meta`.
  - `test_same_seed_same_world`: deterministic.
- [ ] **Step 2:** Run them and see them fail.
- [ ] **Step 3:** Implement. Module docstring: why each planted feature exists (cite the spec). The HF β is renormalised per topic.
- [ ] **Step 4:** Tests pass. Then build the real world once (seed 0) and print `meta`. Record the wall time, the kept nodes (200–400), the height histogram and the coverage share in the task report.
- [ ] **Step 5:** Commit.

### Task 2: Fit one variant (`analysis/sim/fit.py`)

**Interfaces:**
- **Consumes:** `World` (Task 1); the engine's `set_gate_schedule(warm, open_seed, init_seed, *, clock, background_open, tau0, kappa)` and `gated_init.leaves_first_seeds(docs, lay, V, *, mode, leaves, background)`.
- **Produces:**
  - `IntersectionSeedLDA(DagGatedOnlineLDA)`: overrides how newly opened **node** rows are seeded (spec call 5). Seed row = per-word minimum over the block's children of their normalised data rows (λ − η), renormalised, at the mean mass of the open node rows. The background and leaves keep their current seeds.
  - `run_variant(world, *, timing, seed_rule, clock="global", warm=4, seed, iters=None) -> FitResult`:
    - `timing` in {start, after_leaves, last};
    - `seed_rule` in {balanced, subtree, intersection};
    - `FitResult` carries the final `global_params`, the model and the wall time.
    - balanced and subtree use `leaves_first_seeds(mode=..., leaves=True, background=(timing != "start"))`.
    - intersection uses the same leaf seeds and background seed, with the subclass.
- [ ] **Step 1:** Failing tests in `tests/sim/test_fit.py`:
  - `test_intersection_seed_row_is_min_of_children`: a constructed λ with known child rows; the opened parent's row ∝ the elementwise min of the children's normalised (λ − η).
  - `test_intersection_seed_mass_matches_open_seed_mass`.
  - `test_single_child_parent_copies_child`.
  - `test_run_variant_small_world_runs`: all 3 × 3 combinations on a tiny world, a few iterations; finite results.
- [ ] **Step 2:** Run them and see them fail.
- [ ] **Step 3:** Implement. The override goes at the smallest seam available in the engine's `_gate_step` (read it). Docstring: why min-of-children, and the known weaknesses (spec).
- [ ] **Step 4:** Tests pass. Time one fit on the real seed-0 world for each seed rule (start timing). Must be within budget; if not, shrink the world (n_docs, V) and record why.
- [ ] **Step 5:** Commit.

### Task 3: Scores (`analysis/sim/score.py`)

**Interfaces:**
- **Consumes:** `World`, `FitResult`.
- **Produces:** `score(world, fit) -> dict` with:
  - `leak`;
  - `shared_capture` (mean over interior kept nodes), plus `shared_capture_by_height` and `shared_capture_own` / `_no_own`;
  - `spec_capture_leaf`, `spec_capture_interior`;
  - `soft_split` (the mean parent share for partly shared tokens, plus quartiles);
  - `js_by_height`, `js_mean`;
  - `starved` (data mass < 1) and `flat` (the production flat-block rule if a non-Spark function exists in spark-vi; otherwise omit it and say so).

  Attribution: for each document, run one CAVI pass over its **full-gate allowed set** with the final λ. Per word, split the counts by the responsibilities. Accumulate per (source, block) using the truth source counts. A planted node's own block is its kept engine block (via `ns`); a dropped node's tokens count toward its landed node.
- [ ] **Step 1:** Failing tests in `tests/sim/test_score.py`, on hand-built tiny cases where the right answer is known:
  - a λ that perfectly separates sources gives leak 0 and capture 1;
  - a λ where node blocks copy the background gives a high leak;
  - attribution respects the gate: a document cannot attribute to a block outside its allowed set;
  - JS is 0 for a block equal to its planted distribution.
- [ ] **Step 2:** Run them and see them fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests pass. Score one real fit from Task 2 and paste the dict in the report.
- [ ] **Step 5:** Commit.

### Task 4: Phases, verdicts, experiment (`analysis/sim/run.py`)

**Interfaces:**
- **Consumes:** Tasks 1–3.
- **Produces:**
  - `paired(results, baseline_key, variant_key, metric) -> (mean, sd, n)`, computed per seed.
  - `verdict(...)`, exactly per spec call 3.
  - `spikiness_check()`: HF vs dashboard demo topics, top-10 mass and entropy quantiles. Reads `dashboard/public/data/*/model.json` (read-only, reporting only).
  - CLI `python -m analysis.sim.run --phase {1,2,3} --seeds N --out docs/experiments/<doc>`. It runs the phase, writes the per-seed JSON to `data/runs/sim/` and appends the markdown tables. Phase 2 reads phase 1's verdicts to choose the timings still in contention (spec call 3).
- [ ] **Step 1:** Failing tests in `tests/sim/test_run.py`:
  - `paired` on constructed per-seed results;
  - `verdict` cases: win on leak with capture held; win on leak but capture worse by > 1 sd → no win; leaf drop → no win; starved up → no win;
  - the "in contention" selection, capped at 2.
- [ ] **Step 2:** Implement, so the tests pass. Commit.
- [ ] **Step 3: Experiment doc, before any phase runs.** Create `docs/experiments/0195-realistic-gate-schedule-simulator.md` (front matter `status: running`, `model_class: simulator`). It holds:
  - the why;
  - the world settings (from Task 1's meta);
  - the pass rule (spec call 3, verbatim);
  - the phase design.

  Commit and push **before** running phase 1. Note in the doc that 0195 was earlier reserved for a refit; the refit gets a later number.
- [ ] **Step 4: Run.**
  - Spikiness check.
  - Phase 1 (5 seeds), then phase 2 (5 seeds).
  - Phase 3 if the time budget allows: the leaders × multilabel {0, .15, .30} × warm {1, 2, 4} × shared_share {.15, .30, .45}. Trim to one axis at a time around the default if the full product is too slow: 3 seeds.
  - Append the results tables and verdicts. Commit and push after each phase.
- [ ] **Step 5:** Update `STATE.md` (pointer and next step) and commit.
