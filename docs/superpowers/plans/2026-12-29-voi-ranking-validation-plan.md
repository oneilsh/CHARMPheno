# VOI Ranking Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test, on held-out patients across every qualifying umbrella of run 0197, whether the topic model's value-of-information ranking of facts matches the facts' real information about which member a patient has.

**Architecture:** A new driver-owned module `analysis/cloud/voi_eval.py` holds the pure parts:
umbrellas, the model VOI table, the empirical mutual information, scoring, and the pooled summary.
It also holds the executor-side row function. A new readout mode `dag_gated_readout.py
--voi-eval` runs one Spark pass. That pass counts fact presence per (umbrella, member, domain, fact)
on a seeded train sample and on the test split (all and incident), and writes the counts into the
run directory. Two VM subcommands follow:

- `voi_eval.py tables` builds the model-only tables, from which the maintainer picks worked examples.
- `voi_eval.py score` reads the test counts and reports.

**Tech Stack:** Python 3, numpy, PySpark (the readout's bundle and sidecar), existing `voi_tables`,
`framings`, `prevalence_check` and `hierarchy_read` helpers.

**Spec:** `docs/superpowers/specs/2026-12-29-voi-ranking-validation-design.md`

## Global Constraints

- Run 0197; Mondo 2026-06-02. Inputs from the run dir: `label_dag.json`, `manifest.json`,
  `gated_pc_result.npz`, `bundle_meta.json`, `code_map.tsv`, `readout_dag.json`,
  `conversion_sidecar.json`.
- Egress: per-umbrella and per-fact outputs are written only inside the run directory. The
  printed summary carries pooled figures and counts of umbrellas.
- No edits to source-hashed modules (AGENTS.md list). `voi_eval.py` is driver-owned. It runs code on
  executors, so it goes on the readout's `--py-files` (Makefile `dag-gated-readout`).
- ADR 0047: nothing array-shaped rides a task closure; umbrella structures go on a broadcast.
- Thresholds, fixed: candidate fact present in ≥ 20 and absent in ≥ 20 qualifying test patients
  of the umbrella; member kept with ≥ 20 qualifying test patients; (umbrella, domain) eligible
  with ≥ 2 kept members and ≥ 10 candidate facts; presence model L = 40, rho = 0.3; top-k for
  k = 5 and 10; majority-share bins ≤ 0.5, 0.5–0.8, > 0.8.
- Facts ranked within a domain (domains: condition 0, measurement 1, drug 2, gene 3).
- Train and test patients defined alike: label-year labels (the readout's `label` vector from
  `attach_heads_targets`, closure on the fitted node set), in exactly one kept member's subtree.
- Excluded facts: domain-0 attestation codes (`ctx.own_idx`) of the umbrella and every node in
  its kept subtree.

## Review Focus

- A patient in two members' subtrees is not qualifying for that umbrella (counted as set aside), even
  if a third member is also present: `row_keys` test covers two-member rows.
- An umbrella whose kept members fall below two after the member floor is ineligible in every
  domain: `test_member_floor_can_make_an_umbrella_ineligible`.
- A domain with no candidate facts gives no Spearman (nan) and is not eligible, without crashing:
  `test_score_pair_with_too_few_candidates_is_ineligible`.
- The incident count for an umbrella excludes patients with any prior attestation in its subtree,
  and only for that umbrella: `test_row_keys_incident_is_per_umbrella`.
- `score` refuses to run without `--examples` (the maintainer's pick) or an explicit
  `--no-examples`, so the pick cannot follow the results: `test_score_requires_examples_choice`.

---

### Task 1: Umbrellas, subtree profiles and the model VOI table

**Files:**
- Create: `analysis/cloud/voi_eval.py`
- Test: `tests/scripts/test_voi_eval.py`

**Interfaces:**
- Consumes:
  - `voi_tables.disease_profile(lam_dom, topics, evidence)`;
  - `background_profile(lam_dom, n_bg, evidence)`;
  - `presence_prob(beta_d, beta_bg, L=, rho=)`;
  - `eig_table(prior, P) -> (eig, post1)`.
- Produces:
  - `umbrella_members(node_set: dict) -> dict[int, list[int]]`: engine id of each kept node with
    ≥ 2 kept children → sorted engine ids of those children. Engine id = 1 + index in
    `node_set["nodes"]`.
  - `subtree(node_set: dict) -> dict[int, list[int]]`: engine id → sorted engine ids of the node
    and all its kept descendants.
  - `model_table(lam_dom, evidence, n_bg, blocks, members, prior_counts, exclude, *, L=40.0,
    rho=0.3) -> dict`, with keys `members` (used, in order), `prior` (list), `eig` (ndarray (V,),
    excluded entries set to -inf), and `favoured` (ndarray (V,) of member positions: the member
    whose posterior rises most when the fact is present).
    - `blocks`: {engine id: [topic indices]};
    - a member's profile mixes the topics of its whole subtree (from `subtree`);
    - `prior_counts`: {member: count}.
  - `exclusions(own_idx: dict, sub: list[int]) -> set[int]`.

- [ ] **Step 1: Write the failing tests** in `tests/scripts/test_voi_eval.py`:
  - `test_umbrellas_and_subtrees`: a node set with root-level A, children B, C, D of A, and E under
    B. Expect `umbrella_members == {1: [2, 3, 4]}` and `subtree[2] == [2, 5]`.
  - `test_model_table_ranks_the_contrasting_fact_first`: two members whose single topics put
    mass 0.5 on facts 0 and 1 respectively; background flat over 4 facts; prior counts {2: 50,
    3: 50}. Expect `argmax(eig)` in {0, 1}, eig[0] ≈ eig[1], `eig` of an excluded index `== -inf`,
    and `favoured[0] != favoured[1]`.
  - `test_member_profile_uses_the_subtree`: member B with no mass on fact 2 but its descendant E
    heavy on fact 2. Expect B's presence probability on fact 2 > C's.
- [ ] **Step 2:** Run `PYTHONPATH=.:spark-vi:charmpheno .venv/bin/python -m pytest
  tests/scripts/test_voi_eval.py -q -p no:randomly`. Expect: FAIL (module missing).
- [ ] **Step 3:** Implement the four functions in `analysis/cloud/voi_eval.py`, with a module
  docstring citing the spec and explaining why each piece has its shape: within-domain ranking,
  subtree profiles, the prior from training patients. Reuse `voi_tables` functions; do not
  modify `voi_tables.py`.
- [ ] **Step 4:** Run the tests. Expect PASS.
- [ ] **Step 5:** Commit `voi_eval.py: umbrellas, subtree profiles, model VOI table`.

### Task 2: Empirical information, scoring, eligibility, pooled summary

**Files:**
- Modify: `analysis/cloud/voi_eval.py`
- Test: `tests/scripts/test_voi_eval.py`

**Interfaces:**
- Consumes: Task 1; `hierarchy_read.spearman(x, y)`.
- Produces:
  - `empirical_mi(present: ndarray (M,), totals: ndarray (M,)) -> float`: bits, Miller–Madow
    corrected. It is MI = H(M) + H(F) − H(M, F), with each entropy the plug-in plus
    (K − 1) / (2N) nats (K = nonzero cells, N = patients), converted to bits, and floored at 0.
  - `score_pair(eig, test_present, test_totals, train_present, *, kmax=(5, 10)) -> dict`.
    - Inputs: `test_present` and `train_present` are ndarray (M, V) for the kept members, and
      `test_totals` is (M,).
    - Candidates: facts with `test_present.sum(0) >= 20` and `test_totals.sum() - present >= 20`,
      excluding eig == -inf.
    - Keys: `n_cand`, `eligible` (n_cand ≥ 10), `spearman`, and for each k: `model_k`,
      `random_k`, `freq_k` (top k by `train_present.sum(0)` among candidates), `oracle_k`
      (mean empirical MI of the top-k facts).
  - `kept_members(test_totals: dict[int, int]) -> list[int]` (≥ 20).
  - `nested_free(eligible: set[int], sub: dict) -> set[int]`: eligible umbrellas with no other
    eligible umbrella in their subtree.
  - `summary_lines(results: list[dict]) -> list[str]`.
    - Input: one dict per eligible (umbrella, domain), with keys `umbrella`, `domain`,
      `majority`, `rare`, `nested_free`, `population` ('all' or 'incident'), and the
      `score_pair` keys.
    - Output, per population and domain: n pairs; median Spearman and n > 0; n with model_5 >
      random_5 and model_5 > freq_5; median model_5 / oracle_5. On the nested-free pairs: H1
      (median Spearman > 0 and model_5 > random_5 in more than half) and H2 (model_5 > freq_5 in
      more than half), each printed as `holds` or `does not hold`. Then the same by majority bin
      and for rare-tagged umbrellas.

- [ ] **Step 1: Write the failing tests:**
  - `test_empirical_mi_is_zero_for_independence_and_positive_for_a_perfect_split` (present
    [50, 50] of totals [100, 100] gives ≈ 0, within 0.02; present [100, 0] of [100, 100] gives
    ≈ 1 bit, within 0.02);
  - `test_score_pair_beats_random_when_the_model_ranks_the_informative_fact_first` (3 candidate
    facts, one informative; eig puts it first; expect `model_5 >= random_5` and `spearman > 0`);
  - `test_score_pair_with_too_few_candidates_is_ineligible` (all facts under the floor; expect
    `eligible is False` and nan Spearman);
  - `test_member_floor_can_make_an_umbrella_ineligible` (`kept_members({2: 30, 3: 10})` gives
    `[2]`);
  - `test_nested_free_drops_an_umbrella_with_an_eligible_one_below`;
  - `test_summary_reports_h1_h2_on_nested_free_pairs`.
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3:** Implement. Spearman reuses `hierarchy_read.spearman`.
- [ ] **Step 4:** Run the tests. Expect PASS.
- [ ] **Step 5:** Commit `voi_eval.py: empirical information, scoring, pooled summary`.

### Task 3: The Spark counting pass (`--voi-eval`)

**Files:**
- Modify: `analysis/cloud/voi_eval.py` (row function and Spark driver function)
- Modify: `analysis/cloud/dag_gated_readout.py` (new mode, beside `--differential`)
- Modify: `analysis/cloud/Makefile` (`dag-gated-readout` `--py-files`: add `voi_eval.py`)
- Test: `tests/scripts/test_voi_eval.py`

**Interfaces:**
- Consumes:
  - `framings._test_prior_pairs(test_df, run_dir, sidecar_uri)`;
  - `prevalence_check.sidecar_nodes_to_readout(node_cids, int2cid, parent_adj)`, with `int2cid`
    the kept nodes' {engine id: Mondo cid} from `label_dag.json`;
  - `readout_dag.load_mondo_parent_adj`;
  - `dag_gated_fit.attach_heads_targets`.
- Produces:
  - `row_keys(label, feats, umb_index, prior) -> list[tuple]`:
    - `label`: the fit-width label vector;
    - `feats`: {domain: vocab indices present};
    - `umb_index`: {member engine id: [(umbrella, member position)]}, plus the umbrella member
      lists;
    - `prior`: a set of engine ids with a prior attestation in their subtree, or None for train.
    - Emits `(umbrella, member_pos, domain, vocab, incident)` for each fact of a qualifying row,
      and `(umbrella, member_pos, -1, -1, incident)` once per qualifying row (the member total).
    - A row qualifies for an umbrella when exactly one member's label is positive.
    - `incident` is 1 when `prior` is None or the umbrella is not in `prior`.
  - `count_presence(df, umbrellas, feat_cols, *, prior_col=None) -> dict[str, np.ndarray]`:
    arrays `umbrella, member_pos, domain, vocab, n_all, n_incident` (int32/int64), computed by
    `mapPartitions` over `row_keys` with the structures broadcast, then `reduceByKey`.
  - Readout flag `--voi-eval` with `--voi-eval-train-fraction` (default 0.25, seed 0) and the
    existing `--prev-sidecar-uri`. It writes `voi_eval_counts_train.npz` and
    `voi_eval_counts_test.npz` to the run dir, then returns before the transform.

- [ ] **Step 1: Write the failing tests:**
  - `test_row_keys_single_member_row_emits_facts_and_total`;
  - `test_row_keys_two_member_row_is_set_aside`;
  - `test_row_keys_incident_is_per_umbrella` (prior holds umbrella 1 but not umbrella 7; the row
    qualifies for both; expect incident 0 for 1 and 1 for 7).
  - A Spark test is marked slow (the `spark` fixture), `test_count_presence_matches_row_keys_on_a_tiny_frame`.
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3:** Implement `row_keys` and `count_presence` in `voi_eval.py`. Add the readout
  mode, modelled on the `--differential` branch:
  - load `label_dag.json`, the code map and the Mondo parent adjacency;
  - attach targets to `bundle.train_df.sample(False, frac, seed=0)` and to `bundle.test_df`;
  - for test, add an array column of prior engine ids per person from `_test_prior_pairs` and
    `sidecar_nodes_to_readout` (the same join-and-collect_set pattern as
    `framings._whole_history_prior`);
  - call `count_presence` for each split and write the npz files.
  - Add `voi_eval.py` to the Makefile's `--py-files`.
- [ ] **Step 4:** Run the unit tests. Expect PASS. The slow Spark test runs in CI or on the
  cluster; local Spark does not start on this machine.
- [ ] **Step 5:** Commit `voi_eval: --voi-eval counting pass (train sample + test, incident)`.

### Task 4: VM subcommands, worked examples, job and experiment doc

**Files:**
- Modify: `analysis/cloud/voi_eval.py` (CLI `main`)
- Create: `scripts/jobs/exp_0200.sh`, `docs/experiments/0200-voi-ranking-validation.md`
- Test: `tests/scripts/test_voi_eval.py`

**Interfaces:**
- Consumes: Tasks 1–3; `voi_tables.load_voi_context(run_dir, bundle_meta_path=..., own_codes_path=...)`
  for `lams`, `sh["evidence"]`, `n_bg`, `own_idx`, `block`, `code_name`;
  `eval_sets.mondo_tags` for rare tags.
- Produces:
  - `voi_eval.py tables RUN`.
    - Reads train counts and the test member totals only (`domain == -1` rows); never test fact
      counts.
    - Writes `voi_model_tables.tsv` in the run dir: umbrella, name, domain, rank, fact name, EIG,
      favoured member, for the top 15 per eligible-by-members (umbrella, domain).
    - Prints pooled counts: umbrellas, (umbrella, domain) pairs with ≥ 2 kept members, rare-tagged.
  - `voi_eval.py score RUN (--examples TSV | --no-examples)`.
    - Scores every (umbrella, domain) on both populations and prints `summary_lines`.
    - Writes `voi_scores.tsv` (per pair) and `voi_examples.md` in the run dir. The examples file
      holds, for each picked umbrella, the model's top 10 facts per domain with favoured member,
      EIG and empirical MI.
    - Gene rule: if no gene candidate clears the floor, the gene table is printed as "model-only,
      not validated".
  - `exp_0200.sh`:
    - builds the conversion sidecar;
    - runs the readout with `--voi-eval`;
    - runs `voi_eval.py tables`;
    - stops, and prints the line to run `score` after the pick.
  - `0200` doc: status planned, the run commands, and the pre-registered H1 and H2 copied from the
    spec.

- [ ] **Step 1: Write the failing tests:**
  - `test_tables_never_reads_test_fact_counts` (a test npz whose fact rows would raise if
    touched: monkeypatch the loader to fail on them);
  - `test_score_requires_examples_choice` (neither flag: SystemExit);
  - `test_score_end_to_end_on_a_synthetic_run` (synthetic run dir and npz files; the summary
    contains `H1` and `H2` lines; `voi_scores.tsv` written).
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3:** Implement the CLI, the job script (preamble-free: it runs on the cluster from
  the repo, like `exp_0198.sh`) and the experiment doc.
- [ ] **Step 4:** Run `pytest tests/scripts/test_voi_eval.py -q` and the driver unit tier
  (`pytest tests/scripts tests/sim -m "not slow and not cluster"`). Expect no new failures
  (baseline: the pre-existing scikit-learn failure and error).
- [ ] **Step 5:** Commit `Exp 0200 planned: VOI ranking validation (job, doc, VM subcommands)`.
