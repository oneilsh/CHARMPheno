# Gate Schedule (Per-Block Clocks, Background Timing) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two off-by-default options to the DAG-gated model's leaves-first schedule (a per-block step clock, and when the background block opens). Compare them on a minibatch simulator with a known answer, and set up refits against exp 0190 for the variants worth it.

**Architecture:**
- **spark-vi (upstream PR).**
  - `DagGatedOnlineLDA.set_gate_schedule` gains `clock` and `background_open`.
  - `update_global` blends λ row by row with each block's own step size when `clock="block"`.
  - The background block gets a schedule height, so it can be closed early and seeded with the corpus counts when it opens.
  - Documents with nothing open skip the local step.
  - The MLlib shim exposes both as Params.
  - A simulator example runs variants × seeds in minibatch mode.
- **CHARMPheno.** It re-vendors, threads the two flags through the fit driver and front matter, runs the simulator locally into an experiment doc, and writes the refit experiment(s) for the maintainer to launch.

**Tech Stack:** Python 3.12, numpy, PySpark 3.5, pytest.

**Spec:** [docs/superpowers/specs/2026-12-25-gate-schedule-clocks-and-background-timing-design.md](../specs/2026-12-25-gate-schedule-clocks-and-background-timing-design.md) (read its "Calls made after the builder check").

## Global Constraints

- **spark-vi is vendored: never edit `CHARMPheno/spark-vi/` in place.**
  - Tasks 1–3 work in the clone `/Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi` on branch `claude/gate-schedule-options`, after filing a spark-vi issue.
  - Task 4 re-vendors after the merge: `.venv/bin/python scripts/pull_spark_vi.py --public ../spark-vi --ref main`.
- **Merging the spark-vi PR needs the maintainer's go-ahead** (ask; they may authorise Claude to merge).
- spark-vi code, docstrings and the simulator stay domain-neutral: no clinical, gene, Mondo or CHARMPheno words.
- **Defaults reproduce today byte-identically.** `clock="global"` and `background_open="start"` must leave λ, α, `gate_iter` and `gate_open_at` exactly as now. `spark_vi/dag/ops.py` and `spark_vi/dag/layout.py` stay unchanged. No hashed CHARMPheno module changes. The tripwire suite `tests/scripts/test_case_finding_cache_mondo.py` must pass unchanged.
- **Clock semantics** (spec calls 2–3):
  - ρ_row = (τ₀ + (gate_iter − gate_open_at[row]) + 1)^(−κ) for open rows; closed rows stay frozen.
  - A block's first step after opening uses clock 0.
  - α keeps the global `learning_rate`.
- **Background timing** (spec call 4):
  - `"start"`: background height −1, as today.
  - `"after_leaves"`: background height 1, so it opens with the first interior level, and `_gate_H` is unchanged.
  - `"last"`: background height `H + 1`, and `_gate_H = H + 1`, so the full gate starts at `warm × (H + 1)`.
- **Background seed** (spec decisions): when the background opens late, its rows are seeded with the word counts of all training documents. Scale = the existing open-seed rule (the mean row mass of open node topics), times `background_seed_scale` (default 1.0).
- **Documents with no open topic** (spec call 5): no CAVI and zero statistics; no α-group contribution in that round. Runner corpus and minibatch counts are unchanged.
- **The simulator runs in minibatch mode** (spec call 1): `VIConfig(mini_batch_fraction=0.1, learning_rate_tau0=64, learning_rate_kappa=0.51)`, warm 4, at least 3 seeds per variant.
- Tests:
  - Local Spark needs `JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home`.
  - From the spark-vi clone: `PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest <file> -p no:randomly -q -m ""`.
  - From CHARMPheno: `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud:scripts .venv/bin/python -m pytest <file> -p no:randomly -q -m ""`.
- **Family bump (spec: off-by-default, simulator-only option) is deferred:** build it only if `clock="block"` passes the 0194 rule. That keeps this plan to the two options the refit could use.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Cluster commands handed to the maintainer start with the preamble `cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only`, and use `RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs`.

## Review Focus

1. **A labelled-background document (empty frontier) while the background is closed.** It must contribute exactly nothing: no NaN from CAVI on an empty set, and no α-group entry. (Task 1 test.)
2. **The per-block clock off-path and leaf rows.** With `clock="block"`, a fit where only iteration-0 blocks exist must equal the global-clock fit byte-for-byte (no empty minibatches). (Task 1 test.)
3. **Resume mid-schedule** with `clock="block"` and `background_open="last"`. `gate_open_at` rides `global_params`, so a resumed fit continues the same clocks and the background stays closed. (Task 1 test.)
4. **The background seed is all documents' counts, not zeros.** `gate_open_seed_counts` today leaves background rows zero ("open at iteration 0, need no seed"). (Task 1 test.)
5. **The MLlib shim persists and reloads the new Params, and they join the fit-identity params,** so a checkpoint fitted with one setting is not resumed under another. (Task 2 test.)

---

### Task 1: Gate options in the engine (spark-vi clone)

**Files:**
- Modify: `spark_vi/models/topic/dag_gated_lda.py` (`set_gate_schedule`, `_gate_level`/`_gate_open_mask` use, `local_update`, `_gated_alpha_update`, `_gate_step`, `update_global`)
- Modify: `spark_vi/models/topic/gated_init.py` (`gate_open_seed_counts`, `leaves_first_seeds`: background rows when requested)
- Test: `tests/test_gate_schedule.py` (extend; read it first: `_docs`, `_fit` helpers)

**Interfaces:**
- Produces:
  - `DagGatedOnlineLDA.set_gate_schedule(warm, open_seed=None, init_seed=None, *, clock="global", background_open="start", tau0=None, kappa=None, background_seed_scale=1.0)`. `clock="block"` requires `tau0` and `kappa`, else `ValueError`. `background_open` is in `{"start", "after_leaves", "last"}`, else `ValueError`. Non-default options with `warm <= 0` raise `ValueError`.
  - `gate_open_seed_counts(docs, lay, V, *, mode="subtree", background=False)` and `leaves_first_seeds(..., background=False)`. With `background=True`, the background rows hold the word counts of all documents.

- [ ] **Step 1: Issue and branch.** `cd /Users/oneilsh/Documents/projects/tislab/CHARM/spark-vi && git checkout main && git pull --ff-only && git checkout -b claude/gate-schedule-options`. Then `gh issue create -R oneilsh/spark-vi` titled "Gate schedule: per-block step clock and background timing (opt-in)", with the why from the spec in domain-neutral words.

- [ ] **Step 2: Write the failing tests** in `tests/test_gate_schedule.py`:
  - `test_defaults_are_byte_identical`: the same fit with `set_gate_schedule(warm)` and with `set_gate_schedule(warm, clock="global", background_open="start")`; assert `np.array_equal` on λ (every domain), α, `gate_open_at`.
  - `test_block_clock_matches_global_while_only_start_blocks_exist`: `warm` large enough that no block opens after iteration 0 within the iterations run; `clock="block"` vs `"global"`; λ equal.
  - `test_block_clock_gives_a_new_block_a_fresh_step`: after a block opens at t_open, the row update of that block equals `(1-ρ)·old + ρ·target` with `ρ = (tau0 + 1) ** -kappa`, while a leaf row uses `(tau0 + t + 1) ** -kappa` (check via a one-step `update_global` call on constructed `global_params`).
  - `test_background_closed_until_its_level`: with `background_open="last"`, background rows of λ are unchanged (frozen) for `t < warm * H`, open at `warm * H`, and `_gate_H == H + 1`. With `"after_leaves"`, open at `warm`.
  - `test_empty_open_set_document_contributes_nothing`: a corpus with labelled-background documents (empty frontier) and `background_open="last"`; `local_update` in round 0 returns statistics with zero rows for every topic from those documents and no NaN; α-group statistics exclude them.
  - `test_background_seeded_with_all_documents_when_it_opens_late`: at the opening step, the background rows ∝ the column sums of all documents' counts (normalised compare), times `background_seed_scale`.
  - `test_resume_keeps_clocks_and_closed_background`: fit N iterations, take `global_params`, continue M; equal to an N+M fit (same seed).
  - `test_invalid_options_raise`: `clock="block"` without tau0, an unknown `background_open`, options with `warm=0` → `ValueError`.

- [ ] **Step 3: Run to verify failure.** `PYTHONPATH=. ../CHARMPheno/.venv/bin/python -m pytest tests/test_gate_schedule.py -p no:randomly -q -m ""` → the new tests FAIL (unexpected keyword / assertion).

- [ ] **Step 4: Implement.**
  - **Background height:** set `_topic_height[:n_bg]` from `background_open`; `_gate_H` follows the Global Constraints.
  - **The open-set filter in `local_update` and `_gated_alpha_update`:** `allowed = allowed[open_mask[allowed]]` with `open_mask = self._gate_open_mask(gate_level)` when `gate_level is not None`. Skip the document when it is empty. `DagLayout.allowed_set` is unchanged.
  - **`_gate_step`:** treat background rows like node rows for freezing and seeding.
  - **The seed's mass reference:** keep `node_open` (the mean mass of open node rows), times `background_seed_scale` for background rows.
  - **`update_global`, block clock:** compute per-row ρ from `gate_iter` and `gate_open_at` (rows with `gate_open_at < 0` take ρ = 0, i.e. frozen, which `_gate_step` also enforces), and blend `(1-ρ_row)·lam + ρ_row·target` per domain. The global path is untouched.
  - **Docstrings** state the why: a late opener's step has already decayed; the background as the only always-open sink; the clock is the schedule's own state, so a resumed fit stays consistent.

- [ ] **Step 5: Run tests.** The file → PASS. Then `tests/test_dag_gated_without_spark.py tests/test_gated_alpha_policy.py tests/test_gated_row_sparse_stats.py tests/test_dag_gated_per_domain_eta.py -m ""` → PASS.

- [ ] **Step 6: Commit** in the clone: `git commit -m "DagGatedOnlineLDA: opt-in per-block step clock and background timing in the gate schedule (#<issue>)"`.

---

### Task 2: MLlib shim Params (spark-vi clone)

**Files:**
- Modify: `spark_vi/mllib/topic/dag_gated_lda.py` (Params near `gateWarm`, `_FIT_IDENTITY_PARAMS`, the persisted-params list, the `set_gate_schedule` call near line 1212, the seed builder near line 959)
- Test: `tests/test_mllib_dag_gated_lda.py` (extend)

**Interfaces:**
- Consumes: Task 1's `set_gate_schedule(..., clock, background_open, tau0, kappa, background_seed_scale)` and `leaves_first_seeds(..., background=...)`.
- Produces: Params `gateClock` (`"global"`), `gateBackgroundOpen` (`"start"`), `gateBackgroundSeedScale` (`1.0`), with getters and setters. They are passed through with `tau0 = learningOffset`, `kappa = learningDecay`, and `background=True` for the seed builder unless the background opens at the start.

- [ ] **Step 1: Write failing tests:**
  - `test_gate_clock_params_default_and_roundtrip`: defaults as above; set, save and load the estimator and model; values survive.
  - `test_gate_options_are_fit_identity`: the new names are in `_FIT_IDENTITY_PARAMS`.
  - `test_gate_options_reach_the_engine` (slow, `spark` fixture): a tiny fit with `gateClock="block"` and `gateBackgroundOpen="last"` runs, and the engine sees them (`_gate_H` is one more than the default fit's).
- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement** the Params with help text that states the why in one sentence each, and pass them through.
- [ ] **Step 4: Run tests** → PASS; plus `tests/test_gate_schedule.py -m ""`.
- [ ] **Step 5: Commit:** `git commit -m "DagGatedLDA (MLlib): gateClock, gateBackgroundOpen, gateBackgroundSeedScale"`.

---

### Task 3: Schedule simulator, PR (spark-vi clone)

**Files:**
- Create: `examples/dag_gated_schedule_sim.py`
- Test: `tests/test_examples_schedule_sim.py`
- Modify: `CHANGELOG.md` (Unreleased → Added)

**Interfaces:**
- Produces: `simulate(seed, *, n_docs=4000) -> (docs, dag, truth)` and `run_variant(docs, dag, truth, *, clock, background_open, seed, iters=120) -> dict`, returning `leaf_recovery`, `interior_recovery` (mean top-5 overlap with the planted words, by depth), `background_leak` (mean share of node-row mass on background words), `dead_blocks` (blocks whose data mass < 1). A `main()` prints a table of mean ± sd over seeds for the 2 × 3 variants, plus `family bump: not built` (spec: simulator-only option, deferred).

- [ ] **Step 1: Write the failing smoke test:** `test_schedule_sim_runs_small` calls `simulate(0, n_docs=400)` and `run_variant(..., clock="block", background_open="last", seed=0, iters=20)`; it asserts the four keys exist, the values are finite, and `0 <= background_leak <= 1`.
- [ ] **Step 2: Implement the simulator.** The planted DAG:
  - depth ≥ 3, at least 12 nodes, one node with two parents;
  - 5 signature words per node;
  - 30 background words drawn at Zipf-like rates (exponent 1.0);
  - 15% of documents labelled at two unrelated nodes;
  - 10% of documents unlabelled (background only);
  - 2 nodes near the node-set threshold;
  - 30% of labelled documents labelled only at interior nodes, spread over the middle
    levels. Their frontier has no leaf, so nothing is open for them until their level
    opens; they are what the background-timing variants act on;
  - at least one interior node with many documents of its own but children with few
    (the parent must hold its own words against the background).
  `run_variant` also reports `interior_recovery` split into nodes with and without
  their own labelled documents.
  Fit settings per the Global Constraints. `main()` runs 3 seeds per variant.
- [ ] **Step 3: Run the test** → PASS; run the full eval tier and the gate tests (`tests/test_gate_schedule.py tests/test_mllib_dag_gated_lda.py -m ""`) → PASS.
- [ ] **Step 4: Commit, push and open the PR** (`gh pr create -R oneilsh/spark-vi`; the body states the options, the defaults (byte-identical), the tests and the simulator; it ends with the Claude Code line). **STOP: ask the maintainer to merge, or for authorisation to merge.**

---

### Task 4: Re-vendor and driver flags (CHARMPheno)

**Files:**
- Modify (by the pull script): `spark-vi/**`, `spark-vi/VENDORED_FROM`
- Modify: `analysis/cloud/dag_gated_fit.py` (`_FLAG_TO_PARAM`, argparse, the manifest's gate block), `scripts/run_experiment.py` (front matter → flags, next to `gate_warm`)
- Test: `tests/scripts/test_gate_schedule_args.py` (extend)

**Interfaces:**
- Produces: front-matter keys `gate_clock` (`global|block`), `background_open` (`start|after_leaves|last`) and `background_seed_scale` (float). Driver flags `--gate-clock`, `--background-open` and `--background-seed-scale`, mapped to `gateClock`, `gateBackgroundOpen` and `gateBackgroundSeedScale`. All three are recorded in the manifest.

- [ ] **Step 1: Re-vendor** after the merge; `git status spark-vi` lists only the expected files (not `spark_vi/dag/ops.py` or `layout.py`). Run the tripwire suite → PASS unchanged.
- [ ] **Step 2: Write failing tests:**
  - `test_gate_options_front_matter_to_flags`: a front matter with the three keys yields the three flags with the values.
  - `test_gate_options_absent_means_defaults`: no keys → no flags, and the driver defaults to `global` / `start` / 1.0.
- [ ] **Step 3: Implement**, run the tests → PASS.
- [ ] **Step 4: Commit:** `git commit -m "Vendor spark-vi main <sha7> (gate schedule options); fit driver flags gate_clock, background_open, background_seed_scale"`.

---

### Task 5: Simulator experiment and refit setup (CHARMPheno)

**Files:**
- Create: `docs/experiments/0194-gate-schedule-simulator.md` (status done when run), `docs/experiments/0195-gate-schedule-refit.md` (status planned), `scripts/jobs/exp_0195.sh`
- Modify: `STATE.md`

**Interfaces:**
- Consumes: `spark-vi/examples/dag_gated_schedule_sim.py` (vendored), and Task 4's front-matter keys.

- [ ] **Step 1: Pre-register the pass rule** in 0194 before running: a variant goes to a refit if, over 3 seeds, it raises `interior_recovery` or lowers `background_leak` by more than 2 seed standard deviations of the baseline (`global`/`start`), without lowering `leaf_recovery` by more than 1 sd.
- [ ] **Step 2: Run the simulator** locally: `PYTHONPATH=spark-vi .venv/bin/python spark-vi/examples/dag_gated_schedule_sim.py`. Record the table and the verdict per variant in 0194.
- [ ] **Step 3: Write 0195** for the passing variants (at most two refits; if none pass, 0195 records "no refit" and the reason). Front matter: copied from 0190 with `id`, `slug`, `gate_clock`, `background_open`. Rationale; acceptance against 0190 per the spec's evaluation measures (kept nodes, census, block identity by depth, `row_meaning.py compare`, carving, readouts, `DOCUMENT SET: MATCHES 0190`). The job script is derived from `scripts/jobs/exp_0193.sh`, with inspect calls in the raw view and `--npmi-cross` kept. Integer `ID=`; `bash -n` passes. The launch block carries the preamble and `$HOME` `RUNS_DIR`.
- [ ] **Step 4:** `tests/scripts/test_gate_schedule_args.py` → PASS (the new front matter parses).
- [ ] **Step 5:** Update `STATE.md` (queue: 0195 next), commit and push: `git commit -m "exp 0194 simulator results; exp 0195 gate-schedule refit planned"`.
