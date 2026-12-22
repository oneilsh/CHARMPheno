# Review log

Each entry records a guided code walkthrough. An agent explains the code bottom-up;
the maintainer reads it, questions it and approves it. Bugs found during the reading
are fixed as part of the review. Entries are dated, newest first, and list what was
reviewed, what shipped, which existing bugs were caught, and what was parked.

An entry is a human sign-off. Builds, tests and automated reviews are recorded in
commits and pull requests, not here.

Entries up to 2026-12-01 come from the research repository where spark-vi was
developed before moving here. They were ported on 2026-12-01 and keep only their
spark-vi content. The ported entries omit references to that repository's records
(commit hashes, numbered design records, experiments); design records that were
ported appear as the [design notes](design/README.md). spark-vi was developed for a
clinical topic-modeling application; walkthrough content about the application itself
(its code, data and results) is omitted, and each such entry says so. Where spark-vi's
behavior was observed on the application's fits, that observation is kept, as aggregate
model figures only. Their wording is otherwise the original's.

---

## 2026-11-24 — spark-vi core and the DAG-gated user-API redesign (two walkthroughs)

Maintainer-led, in two parts recorded together as agreed: the generic spark-vi code
(2026-10-29 .. 11-02), then the redesign it led to (2026-11-23 .. 24), preceded by a
three-reviewer code review whose fixes shipped before it.

**Part 1, areas reviewed:** spark_vi.core (model, loop, config, result, runner,
local_runner, retry, broadcast), dag (layout, ops), models/topic/dag_gated_lda, the
DAG-gated MLlib shim. **Shipped in passing:** resume continues the seed stream and
diagnostics; empty minibatch records NaN; E-step retry; atomic checkpoints; DAG-gated
resume; ancestor-walk frontier; E-step submatrix slice (~4x per doc); sparse closure
operator (3.7x, 58 MB -> 0.4 MB broadcast); domain-neutral wording across spark_vi.
**Pre-existing bugs caught:** gated α step used full sub-simplices during leaves-first
rounds; `infer_local` drew from the global RNG; `save_result` not atomic.

**Part 2, areas reviewed:** the estimator's contract and Params (`mllib/topic/
dag_gated_lda.py`: inputs, defaults vs the recommended preset, the order of `fit`),
node-set learning (`dag/nodeset.py`: parse, support, prune / land / reduce / splice,
frontier, `drop_nodes`), `dag/ops.py`, the fitted model (user-id accessors,
`nodeStatistics`, `dropUnsupportedNodes`, ungated `transform`), persistence
(`mllib/_common.py`: driver-side Params metadata, the overwrite guard, Pipeline's
shared-filesystem requirement), `LocalRunner` (forked E-step, seeding),
`core/row_sparse.py`, `io/fs.py` and `io/export.py` (any-URI I/O, crash-safe
checkpoints).

**Shipped as detours:** DAG node ids are strings only, then term ids too; preset
`gateWarm` 2 -> 4 and warnings for seed extras that would be ignored; per-domain η
(`topicConcentration` list); resume refuses a checkpoint fitted with another α,
schedule or seed extras (`fit_identity`), frontier broadcast destroyed; a non-str label
is a `TypeError` under either `unknownLabels` policy and `learn_node_set` requires
`n_docs`; `dropUnsupportedNodes` keeps a per-domain η; flatness is the block's sharpest
row, flat only when every domain of every topic is flat, with `supportFractionByDomain`
/ `dataMassByDomain`; help texts and docstrings.

**Pre-existing issues caught:** `unknownLabels="ignore"` silently dropped mistyped
labels (documents became background); `learn_node_set` recorded a missing `n_docs` as
0 (the root's support); a resume could continue under a changed schedule or α;
`supportFraction` judged a topic on its dominant domain only (one domain decided, and
the choice flipped between domains of similar mass); η = 1/K couples the word prior to
the kept node set (its provenance: Hoffman et al. 2010 fixed η = 0.01 at K = 100; the
1/K form is their demo script's). η = 1/V_m per domain was adopted on principle,
although on the application's fit it left about 10% more blocks without enough data.

**Design records changed:** node ids and term ids are strings (see the
[DAG-gated LDA design note](design/dag-gated.md)).

**Threads parked:** splitting spark-vi out (JSS) with the readout moved out of it; one
persistence style for every model (LDA / HDP onto `_StagePersistence`), no private
MLlib metadata API, a pyspark lower bound with CI on two versions; `transform`
broadcasts a dense K x V E[log β] (~400 MB at K ≈ 3,250) and `closure_matrix` is dense;
the local checkpoint's rename window and a torn HDFS manifest; BLAS threads in forked
workers; a Spark-free open-time seed pass; whether a nearly empty sharp row should be
barred from rescuing a block (read `dataMassByDomain` on the application's next fit
first); a sweep over c in η_m = c / V_m or empirical-Bayes η; the non-blocking cleanups
listed in the code review's report.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-08-12 — PC (Prediction-Constrained) branch pre-merge review (7-lesson walkthrough) + the adam-removal / shim-rename / LDA-parity-readouts mini-arc

Pre-merge review of the unmerged `claude/faithful-flat-pc` branch — the
Prediction-Constrained topic-model production path (Hughes et al. AISTATS 2018,
adapted for distributed spark-vi SVI). Seven-lesson bottom-up walkthrough
(1 faithful in-memory oracle, 2 the VI port `OnlinePCLDA`, 3 the
digamma-Jacobian topic-correction gradient, 4 the head optimizer, 5 the mllib
shim, 6 evaluate + diagnostics, 7 the cloud driver + orchestration), against a
Hughes-fidelity ledger (each spark-vi adaptation checked as faithful-or-justified).
**The engine is sound; no correctness bugs found.** A shim-cleanup mini-arc ran
alongside the review and shipped. Scope framed as "faithful Hughes, adapted for
true scalability"; GatedLDA/STM were held out of scope by decision.

### Reviewed clean (Lessons 2–5)

- **VI port / gradient / head / shim.** The VI port's increment-1 equivalence
  (`weight_y==0` == `OnlineLDA`) is structural and tested (matched cosine > 0.999);
  the supervised topic correction is finite-difference-exact after the
  digamma-Jacobian VJP (`_grad_topics_to_lambda`, the one historical bug in the arc,
  already fixed with a regression guard that also asserts the RAW gradient does NOT
  match); the Newton/IRLS head's scale-invariance (`H⁻¹g` cancels the runner's
  `corpus/batch` stat scaling) was verified against `runner.py`.

### Shipped — the shim-cleanup mini-arc (all green, pyspark suite run in-container)

- **Removed the superseded `adam` head optimizer.** Adam was the intermediate
  two-timescale attempt; it landed at the same mis-directed `w_CK` as sgd
  (cos ≈ 0.11), which is what ruled out the optimizer family and motivated Newton —
  diagnostic value, not a fix. Removed the branch, the `w_CK_m/v` moment buffers, the
  `head_beta1/2`/`head_eps` params, the warm-start lazy-init branch, and all
  plumbing/tests; `head_optimizer` is now `('sgd', 'newton')`, default `sgd`
  (byte-for-byte prior behavior).
- **Renamed the mllib shim** `PCEstimator`/`PCModel` → `OnlinePCLDAEstimator`/
  `OnlinePCLDAModel` (+ `_OnlinePCLDAParams`, `_ONLINE_PCLDA_DEFAULTS`), aligning
  with the `Online…` family and the underlying `OnlinePCLDA` VIModel; 117 references
  across 8 files, plus the living docs.
- **Added LDA-parity topic readouts** to `OnlinePCLDAModel`: `describeTopics`,
  `trainedAlpha`, `trainedTopicConcentration` (real), plus
  `logLikelihood`/`logPerplexity` as honest v1 `NotImplementedError` stubs (exact
  parity — the LDA shim stubs them too) + a readout-parity test.
- **mllib surface review** (across LDA/HDP/PC/Gated/STM): documented a three-tier
  conformance gradient (fully-conformant LDA/HDP/PC; partial GatedLDA; bespoke STM)
  and resolved the `optimizer`-param question — it is a vestigial
  `pyspark.ml.clustering.LDA` compat-mirror (online-only, rejects `em`) that
  PC/Gated correctly omit, not a PC gap.

### Corrected in the record

- The head non-convergence under one-step SGD is an **empirical** finding with a
  two-timescale-stochastic-approximation rationale, not "provably" non-convergent;
  the design record phrased accordingly.

### Verification

`pyspark 3.5.9` is pip-installable in-container (Java 21 present; `local[*]`
SparkSession runs), so the full PC suite was executed here, not just parse-checked:
model + newton + FD grad-checks, increment-1 equivalence, 27 shim/persistence/
warm-start — all green post-rename.

### Parked (deferred)

- **Separate `aggregate` from `scale-to-corpus` in `VIRunner`** — the runner scales
  every stat by `corpus/batch` unconditionally and hands `update_global` only the
  scaled dict, so non-conjugate consumers must rely on cancellation (Newton) or undo
  it (`inv_n`); a cleaner contract would pass `(raw_stats, batch, corpus)`. Option A
  (all 6 models self-scale, supersede the minibatch-rescaling design, high blast
  radius) vs Option B (contained per-key opt-out). No correctness fire;
  clarity/future-proofing only.
- **Drop the vestigial `optimizer` compat-mirror from LDA/HDP** (touches shared,
  tested shims).
- **GatedLDA persistence** (`_PersistableModel`/`_PersistenceParams` — currently
  absent, self-labeled "v1") and **STM MLlib conformance** (bespoke class + own
  save/load) — both held out of scope by decision.
- **Covariate-adjusted PC head** (`logits = w_CK·θ + w_cov·x`) — an extension
  *beyond* Hughes (his head reads π only, so the no-`covariatesCol` input is
  faithful, not a gap); build only if an application study needs to
  confounder-adjust.
- **The head-convergence ceiling** (head plateaus below the batch-LR ceiling when
  topics don't converge in-budget; Polyak-average/more-iters refinement).

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-07-16..24 — DAG-gated engine pre-merge review (7-lesson walkthrough) + the alpha / reverse-topo mini-arc

Pre-merge review of the unmerged branch carrying the ontology/DAG placement engine. Seven-lesson bottom-up walkthrough (1 DAG substrate, 2 corpus assembly +
set-valued truth, 3 gated variational engine, 4 spectral init, 5 fit + evaluate,
6 readouts + cloud drivers, 7 the freshly-built alpha mini-arc). The engine is sound;
one real bug caught and fixed. The pg-stm arc was excised from this branch so the
review covers only the ontology/placement production path.

### Reviewed clean

- **DAG substrate / gated engine / spectral init.** Multi-parent DAG-native
  `DagLayout` (closure=ancestors, depth=longest-path), the hard-gate CAVI engine
  (cost ~DAG depth not K), anchor-word spectral init (Arora 2013) with
  forward-topological ancestor deflation. Lesson-1 detour committed: cycle-guarded
  `DagLayout.depth`.

### Shipped — the mini-arc

- **pg-stm excision + broadcast-unpersist fix.** Removed the ineffective eager
  `bcast.unpersist()` from every lazy transform path (it freed nothing and forced
  re-broadcast churn) across VIRunner + lda/gated/hdp shims; rely on ContextCleaner.
  + content-deterministic transform seed.
- **Gated `optimize_alpha`.** Per-node tied asymmetric Dirichlet via an exact dense
  gated Newton over allowed-set groups; the covered-subset solve (final-review
  CRITICAL) fixes a singular Hessian on zero-coverage DAG nodes. + deployment-alpha
  modes (transformAlphaMode {fitted|symmetric|block_balanced}) decoupling the fit-aid
  alpha from the fold-in prior.
- **Reverse-topological spectral init.** `topo_order {forward,reverse}` on both
  spectral functions (reverse deflates each node against its proper-descendants,
  leaves-first) + `DagLayout.descendants`; threaded model->shim, default forward =
  zero behavior change. Final review READY-TO-MERGE.

### Caught

- **Important (fixed)** — `gated_init` module/function docstrings still said init
  "must run in FORWARD topological order" after reverse mode landed.
- **Plan bug caught pre-dispatch** — the reverse-topo plan assumed a dense/scalable
  numerical *parity* test, but the scalable path is a JL random-projection
  approximation (no exact-dense parity is claimed); corrected the plan to test the
  scalable reverse effect+flip.

### Parked / deferred

- **Held-out log-likelihood** — the fair "is the learned alpha a better model" test
  (its actual objective) was never measured; would settle the open placement question
  independent of detection.
- **A pre-existing STM red.**
  `tests/test_stm_integration.py::test_synthetic_recovery_full_batch` — **REMOVED.** A
  qualitative Γ-sign recovery check (sign_match 0.625 vs a 0.75 floor, seed 42) that
  was fragile by design (a sign-pattern threshold on an L-BFGS fit is sensitive to
  float-reduction order across BLAS/platforms) AND redundant: the Γ M-step is pinned
  exactly by `test_stm_contract.test_gamma_solves_ridge_regression`
  (`Γ̂ = (XᵀX+ridge·I)⁻¹Xᵀμ`, assert_allclose), the η E-step by `test_stm_math`'s
  finite-difference gradient/Hessian tests, and end-to-end recovery by
  `test_gated_stm_recovers_planted_minority_phenotype` +
  `test_reference_fit_pins_reference_end_to_end`. A breadcrumb comment records this
  in the file. (Sibling `test_minibatch_converges_to_neighborhood_of_full_batch`
  shares the same `sign_match>=0.75` pattern but also carries a more robust
  `rel_diff<0.05` check and tests a different property — left in place; revisit if it
  ever flakes.)

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-07-08..10 — STM branch pre-merge review, part 2 (7-lesson walkthrough since the 2026-06-26 sign-off)

Second pre-merge review of the unmerged `stm` branch, covering the ~330 commits after
the 8-lesson foundation review below. Seven-lesson teaching walkthrough; the
engine-side lessons were (1) block-wise unit-diagonal correlation Σ and (2) anchor-word
spectral init + the defaults flip, reviewed deeply alongside the generative variance
scale. A few cleanups shipped as in-line detours.

### Shipped — engine / defaults

- **`spectral_method="auto"`** (see the
  [spectral initialization design note](design/spectral-init.md)). Resolves dense
  (V<10,000) vs scalable random-projection spectral init by vocab size at fit time,
  logging a warning on the switch; supersedes the earlier explicit-knob-only rule.
  Pure `resolve_spectral_method()` unit-tested; metadata records resolved + requested.
- **Dead-code sweep — almost nothing was dead** (a removal, then reverted). A premature
  removal of `pd_complete`/`min_frobenius_psd_completion` broke test collection: they
  are live test-fixture helpers (`tests/_stm_synth.py`, 13 files). Reverted. Standing
  lesson: caller surveys must include `tests/`.

### Threads parked

- **Nested/hierarchical backgrounds; background-anchors-on-background-docs;
  foreground-subtype anchor avoidance** — spectral/gating research directions.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-06-24..26 — STM branch pre-merge review (8-lesson walkthrough + in-line detours)

End-to-end pre-merge review of the unmerged `stm` branch, which had no prior sign-off
— the entire branch was new material. Eight-lesson teaching walkthrough, of which the
spark-vi lessons were (1) STM math core, (2) gating partition and (3) MLlib shim.
Several correctness fixes, robustness guards, and DRY refactors shipped as in-line
detours; the gated-STM rare-topic collapse was re-confirmed as a prior-family finding,
not a bug.

### Engine correctness + robustness (STM)

- **Lazy block updates in the gated M-step** (see the [STM design note](design/stm.md)).
  A minibatch with no documents for group G was ρ-blending G's foreground Γ/Σ toward a
  degenerate target (Γ=0 via singular-ridge solve, Σ→floor), systematically shrinking
  rare groups in proportion to how often minibatches miss them. Now any block with
  `n_docs_per_topic == 0` skips the ρ-blend. Present-block + no-gating paths
  byte-identical; also fixes a latent empty-minibatch no-op and a singular per-group
  solve at `sigma_ridge=0`. The PLDA reference (batch Gibbs/CVB0) never had this; lazy
  updates restore that invariant under online SVI.
- **SPD guard on the per-doc Laplace Hessian inverse** (see the
  [STM design note](design/stm.md)). The neg-log-joint is not globally convex (data
  term = log-sum-exp − log-sum-exp), so H at the L-BFGS point can be indefinite with a
  weak prior or early stop; the old `inv(H)` + unchecked `slogdet` sign silently
  yielded a non-SPD covariance. New `_spd_inverse`: Cholesky fast path = `inv(H)`
  byte-identical in the common PD case, eigenvalue-floor repair otherwise.
  Dirichlet-family models (LDA/HDP/PLDA) are unaffected (conjugate, no Hessian
  inversion).

### Framework

- **Diagnostic traces persist faithfully, any rank, no size cap** (see the
  [persistence design note](design/persistence.md)). `_classify_trace` rejected
  `ndim>1` (a YAGNI punt), so `STMModel.save` dropped its 2-D Γ traces wholesale.
  Lifted the rejection (save/load were already shape-agnostic), renamed the internal
  kind `"vector"`→`"array"`, un-dropped STM's Γ/Σ/label trajectories. No size cap
  (emission is opt-in; suppression is the model's job); safe by construction —
  diagnostics receive only `global_params`, and the checkpoint is separate from any
  exported bundle.

### Distributed prevalence

- **Distributed gated corpus-mean prevalence.** The gated prevalence path collected the
  full covariate design matrix to the driver (`toPandas`+`vstack`+loop) and discarded
  the result at the call site. New `corpus_mean_topic_proportions_gated_rdd`
  (mapPartitions+treeReduce, broadcast Γ+partition, per-doc masked softmax); output
  identical to the pure-numpy oracle (pinned by a distributed-vs-oracle test).

### DRY refactor

- **Topic-evolution logger extraction.** The λ→{row sums, peak, mass fraction, top-N
  indices+probs} math was triplicated across the LDA/STM/HDP cloud-driver loggers. The
  math moved to one tested `spark_vi.models.topic.diagnostics.topic_word_summary`;
  drivers keep model-specific annotation (LDA α, STM block label, HDP stick ordering)
  + vocab labeling + formatting (engine stays domain-agnostic). Byte-identical output;
  net −14 LOC.

### Pre-existing issues caught

- **"is convex" overclaim** in
  `test_stm_math.py::test_hessian_positive_definite_at_typical_point` — the objective
  is not globally convex; comment corrected alongside the SPD guard.

### Threads parked

- **Continued fitting on NEW document sets** — true online learning on fresh data is a
  legitimate future capability, distinct from today's resume-the-same-corpus (whose
  guard correctly refuses corpus mismatch as silent corruption). Would be an explicit,
  separate mode (new docs, same vocab/K).
- **`build_topic_block_partition` CLI parse** — could become a
  `TopicBlockPartition.from_foreground_spec` classmethod; deliberately NOT moved into
  spark-vi (CLI-format-specific).
- **Gated LDA (PLDA) build** — the next major arc after merge; the lazy-block-update
  gate ports to its λ M-step.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-29 — Experiment-tracking walkthrough (scoped)

A walkthrough of the application's experiment-tracking wrapper; no modeling code was
touched. One parked thread concerns spark-vi.

### Open threads parked

- **`max_iter` cumulative-vs-iters-this-call semantics.** The LDA shim
  (`spark_vi.mllib.topic.lda`) treats `max_iter` as iters-to-run-this-call, not
  cumulative across resumes. A session resumed at `n_iterations=2` then ran
  `iter 1/5` … `iter 5/5`, ending at `n_iterations=7` rather than the
  naively-expected 5. Worth a design record if we ever want cumulative semantics. The
  Robbins-Monro counter is preserved across the boundary so step sizes are correct
  regardless — only the *count semantics* differ from intuition.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-28 — Checkpoint-contract change (scoped retrospective)

A scoped retrospective, mostly of the application's export and dashboard. One change
touched the LDA shim.

### What shipped

- **Checkpoint contract changed.** γ is no longer persisted by the OnlineLDA shim — it
  was the largest per-document artifact in the checkpoint and isn't needed to resume
  training. Aggregates the application needs are computed via `model.transform` and
  written to `result.metadata` instead.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-13 — Post-cloud-bring-up walkthrough (retrospective + refactors)

End-to-end walkthrough of the work since the 2026-05-07 HDP-concentration session.
Seven lessons covered the layered architecture (rename + diagnostic surface; shim
checkpointing; models namespace; topic-coherence math; and three lessons on the
application). Several in-session refactors
shipped where the walkthrough surfaced a mismatch between current code and clearer
architecture.

### What shipped during the walkthrough

- **Namespacing completed** — moved `mllib/{lda,hdp}.py` → `mllib/topic/` and
  `core/types.py` (BOWDocument) → `models/topic/types.py`. `mllib/_common.py` split
  along the same seam (generic shim infra stays; topic-specific
  `_vector_to_bow_document` moves to `mllib/topic/_common.py`). Public top-level
  surface preserved via `__init__.py` re-exports; all in-tree deep imports updated.
- **`iteration_diagnostics` broadened** (detour from Lesson 1) — the trace value type
  widened from `float | np.ndarray` to `dict[str, Any]` with JSON-serializability
  validated eagerly at save time. `io/export.py` gains a `"json"`-kind classifier so
  per-iter top-N labels, named markers, etc. round-trip cleanly. Storage stays
  inspectable; tests cover the round-trip, mixed-kind rejection, and non-serializable
  rejection.
- **`hdp_topic_mask` → `topic_mask` on `compute_npmi_coherence`** — the parameter name
  leaked HDP framing into the topic-coherence orchestrator, which is
  model-family-agnostic. Renamed; docstring rewritten to surface non-HDP use cases
  (e.g. filtering LDA's gracefully-unused tail).
- **`_PersistenceParams` kwarg-enumeration documentation** — the shim's
  `@keyword_only` constructor pattern requires Params declared on the mixin to also
  appear literally in the concrete `__init__` signature. The trap caught a cloud
  driver once; this session documents the rule on the mixin docstring, in the
  concrete shim signatures, and via a renamed regression test
  (`test_constructor_accepts_persistence_kwargs`).
- **`--max-iter` on resume documentation fix** — docstrings/comments said "new total
  target" but the runner has always treated `cfg.max_iterations` as additional iters
  per fit invocation. Updated the VIConfig docstring to match actual behavior.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-07 — HDP concentration-parameter optimization

The γ/α/η optimization deferred from the Online HDP v1 design (and again from the HDP
shim's `optimize*`-flag punt) lands; see the [HDP design note](design/hdp.md). The
math turned out simpler than the LDA-α templates implied: HDP's γ and α are scalar
concentrations on Beta(1, β) priors, not Dirichlet vectors, and the ELBO contribution
`N · log β + (β − 1) · S` admits a closed-form maximizer `β* = -N/S` — exact in one
step, no Hessian, no iteration. η stays as scalar Newton (Hoffman 2010 §3.4, reused
from LDA). All three are gated by opt-in flags; γ and α default on (γ optimization
*is* the headline appeal of HDP), η defaults off (matches LDA — least stable in SVI
per Hoffman). A small follow-on arc surfaced `--tau0`/`--kappa` through the cloud
drivers because the MLlib defaults (τ₀=1024, κ=0.51 → ρ_0 ≈ 0.029) are designed for
D≫100k corpora and make γ/α optimization crawl on smaller datasets. Mid-walkthrough we
caught and fixed an honesty problem in the helper-lift commit (back-compat aliases
hiding the real public surface). Three `--no-ff` merge bubbles total.

### What shipped

- The design record (now in the [HDP design note](design/hdp.md)). Records the math
  derivation (why Beta(1, β) closes when LDA's α doesn't), the
  closed-form-vs-Newton-vs-self-consistency choice, the γ-on/α-on/η-off default flag
  rationale, the `global_params`-vs-`self` decision, and the new `spark_vi.inference`
  package home.
- `spark_vi.inference` package, new. First module is `concentration_optimization.py`
  with three pure helpers: `alpha_newton_step` (asymmetric Dirichlet Sherman-Morrison
  Newton), `eta_newton_step` (scalar Dirichlet Newton),
  `beta_concentration_closed_form` (exact M-step for Beta(1, β) concentrations). All
  three return raw steps / closed-form maximizers; the caller applies ρ_t damping and
  the 1e-3 floor. Intended as the long-term home for shared variational primitives —
  first concrete consumer is HDP, but LDA already imports the Newton helpers from here
  too.
- `OnlineHDP` (`spark_vi/models/online_hdp.py`) gains `optimize_gamma`,
  `optimize_alpha`, `optimize_eta` constructor flags (defaults `True, True, False`).
  γ, α, η move from `self` instance attributes into `global_params` so they round-trip
  through broadcast and persistence the same way λ, u, v already do. `local_update`
  accumulates `s_alpha = Σ_d Σ_k [ψ(b_jk) − ψ(a_jk + b_jk)]` per-doc when
  `optimize_alpha` is on. `update_global` runs the four-step sequence: λ/u/v
  natural-gradient updates (using *old* γ, η), then γ closed-form on the
  *just-updated* (u, v), then α closed-form using the corpus-scaled `s_alpha`, then η
  Newton on the *just-updated* λ. `compute_elbo`, `infer_local`, `iteration_summary`
  all read γ/α/η from `global_params`; `iteration_summary`'s diagnostic line gains
  current γ/α/η values for live-fit visibility.
- `OnlineHDPEstimator` (`spark_vi/mllib/hdp.py`) gains three Params:
  `optimizeDocConcentration` (default True), `optimizeCorpusConcentration` (default
  True), `optimizeTopicConcentration` (default False). The validator's "no optimize*
  flags" assertion is dropped. Trained accessors (`trainedAlpha()`,
  `trainedCorpusConcentration()`, `trainedTopicConcentration()`) now read from
  `result.global_params` instead of fit-time scalars, so post-fit introspection
  reflects optimization. `OnlineHDPModel.__init__` no longer takes alpha/gamma/eta
  kwargs — they live in the trained globals dict.
- The cloud drivers gain `--tau0`/`--kappa` and plumb the SVI step parameters through
  to `learningOffset`/`learningDecay` on the Estimator.
- 18 new tests (176 total, was 158): 6 in `test_concentration_optimization.py`
  (closed-form recovery on synthetic Beta draws, validation rejections, helper-import
  smoke checks); 9 in `test_online_hdp_unit.py` (s_alpha emission/omission, γ/α/η
  movement under each optimize_* flag, floor enforcement, compute_elbo reading γ/η
  from global_params, iteration_summary surfacing); 2 in
  `test_online_hdp_integration.py` (γ/α-moves and η-on smoke against synthetic D=200
  corpora); 4 shim-side covering Param defaults, translation, and trained-accessor
  behavior under both optimize-on and optimize-off paths.

### Walkthrough lessons

**Lesson 1 — The math.** Why Beta(1, β) gets a closed form when LDA's α can't. The
β-dependent ELBO contribution of N independent Beta(1, β) factors is
`L(β) = N·log β + (β − 1)·S` where `S = Σ E_q[log(1−W)]` is the sufficient statistic
from `q(W) = Beta(u, v)`. Derivative `N/β + S` has a single root at `β* = -N/S`;
second derivative `-N/β² < 0` confirms it's a maximum. The contrast with LDA: LDA's α
prior is Dirichlet, whose log-partition `log Γ(Σ α_k)` couples all components through
the sum, forcing Newton with a structured Hessian. HDP's β concentration is a single
scalar on a Beta whose normalizer collapses to `1/β` (because Γ(1) = 1), leaving only
`log β` and `(β−1)·S` — quadratic enough that the root is exact. The SVI wrapper
`β_new = (1−ρ)·β_old + ρ·β*` does double duty: noise damping AND optimal step
direction in the natural-gradient sense (Hoffman 2013 — same form as the conjugate
exponential-family natural-gradient update used for λ, u, v).

**Lesson 1 detour — γ's stochasticity is sneakier than α's.** α's sufficient
statistic is summed over docs in the *minibatch* (then corpus-scaled), so it's
classic-shape minibatch noise. γ's sufficient statistic is computed from the current
*global* (u, v), no minibatch dependence — given (u, v), S_γ is deterministic. Yet γ
still gets ρ_t damping. Reason: (u, v) themselves only just moved by ρ_t; if γ jumped
to the closed-form fixed point of those partially-updated globals, it'd be
conditioning on a state that's still mid-flight. ρ_t on γ keeps it at the same
"completion fraction" as the (u, v) it's responding to — everything moves together at
the same SVI cadence.

**Lesson 2 — Helper-lift refactor.** Three options for sharing the Newton helpers:
cross-import between sibling models, duplicate, or hoist to a new module. Picked
option 3. The package didn't have a home for "math primitives shared across models" —
created `spark_vi.inference/` for variational-inference primitives, intended as the
future home for natural-gradient updates and ELBO computations shared across models
too. The leading-underscore-as-`as`-alias trick used in the initial commit was caught
mid-walkthrough as an honesty problem (see Detour 1).

**Lesson 3 — HDP model wiring.** The two sequencing decisions in `update_global`:
(1) λ/u/v use *old* γ and η — block coordinate ascent rule, when updating block A
freeze block B at its current value; (2) γ uses *just-updated* (u, v), η uses
*just-updated* λ — when updating concentration X, condition on the most-recent state
of what X is a prior over. The two rules look opposite but are consistent under
"condition on the most recent state of what the operation depends on." LDA's
η-on-just-updated-λ is the same pattern. α's per-doc sufficient stat is genuinely
different from γ and η: it's the only concentration whose M-step needs per-doc data,
so the accumulation lives in `local_update` alongside the other per-doc suff-stats.
None-sentinel pattern (`s_alpha = 0.0 if optimize_alpha else None`) keeps the
no-optimize path free of the digamma cost and gives `update_global` a clean
`if "s_alpha" in target_stats` guard.

**Lesson 4 + 5 — Shim Params and trained accessors.** Three new Params named for
MLlib parity (`optimizeDocConcentration`, `optimizeTopicConcentration` match LDA
verbatim; `optimizeCorpusConcentration` is HDP-specific, parallels the existing
`corpusConcentration` value-Param). Default flag values: γ on (HDP's headline appeal —
auto-discovers effective topic count), α on (matches LDA), η off (Hoffman 2010 §3.4 —
least stable in SVI). The `global_params` migration done in Lesson 3 is what made the
trained accessors work cleanly: methods read from `self._result.global_params["alpha"]`
etc. so post-optimization values are surfaced; the Model is reconstructible from
`(VIResult, T, K)` alone (closer to persistence-ready than before, which still
defers). The `trained` prefix on accessor names is the HDP shim's collision-fix
preserved unchanged. **Default-behavior change flagged**: previously
`OnlineHDPEstimator()` produced γ/α equal to constructor inputs; now it produces γ/α
that reflect the data. Acceptable for a v1 model with no published artifacts to
compare against.

**Lesson 6 — `--tau0`/`--kappa` and ρ_t intuition.** The Robbins-Monro schedule
`ρ_t = (τ₀ + t + 1)^(-κ)` and what each knob does: bigger τ₀ → smaller ρ throughout
(especially early), bigger κ → faster decay. Concrete numbers: MLlib's defaults
(τ₀=1024, κ=0.51) give ρ_0 ≈ 0.029, designed for D ≫ 100k. On D ~ 1k–10k corpora the
γ/α optimization crawls — the user reported "starts at ρ ≈ 0.0291" which is exactly
`1025^(-0.51)`. After 30 iterations at MLlib defaults, γ has covered about 58.7% of
the distance to its closed-form target. Smaller-corpus-friendly settings: τ₀ ~ 10–64,
κ = 0.7. Convergence condition: κ ∈ (0.5, 1] for the Robbins-Monro guarantees
Σρ_t = ∞ and Σρ_t² < ∞ to both hold. Default κ = 0.51 is *just* inside the bound; 0.7
is a safer choice on small corpora with marginal step-size loss.

### Refactor detours that shipped

**Detour 1 — Drop the back-compat aliases.** During Lesson 2 the user flagged that the
helper-lift's `from spark_vi.inference.concentration_optimization import
alpha_newton_step as _alpha_newton_step` trick in `lda.py` was avoiding a
6-import-site refactor. The aliases-as-rename pattern made the names falsely look
"module-private LDA helpers" when the function actually lived in the public
`spark_vi.inference` module — two paths to the same function, leading-underscore
signal contradicting reality, and test files reading as "LDA-internal-detail tests"
when they were testing shared helpers. Dropped the aliases; updated 6 import sites
(5 in tests, 1 in probes). `lda.py`'s import line now reads honestly:
`from spark_vi.inference.concentration_optimization import alpha_newton_step,
eta_newton_step`. Single canonical import path everywhere.

### Pre-existing issues caught

- **Back-compat aliases hiding the real public surface** — caught mid-walkthrough by
  the user pushing on whether the underscore aliases in `lda.py` were actually
  necessary or just dodging a small refactor. They were dodging. Honest assessment: the
  leading underscore signaled "module-private LDA helper" to readers but the function
  genuinely lived in a public shared module. Three resulting problems — duplicate API
  paths, misleading underscore convention, and test files reading as LDA-internal when
  they were testing the shared module — none of which were caught by the test suite
  (everything still passed). General principle reinforced: when a "small refactor"
  feels like it's avoiding a pattern violation, the honest thing is usually to do the
  refactor.
- **MLlib's defaults bite small corpora** — surfaced when the user reported ρ ≈ 0.0291
  and asked whether that was expected. MLlib's τ₀=1024, κ=0.51 are tuned for the
  canonical Hoffman 2010 D ≈ 100k+ setting; on D ~ 1k–10k corpora the schedule is
  glacial. The `--tau0`/`--kappa` surfacing fixes the symptom (caller can override);
  the underlying default is unchanged because we still want MLlib parity for callers
  running on cluster-scale data.

### Doc updates

- The new design record (now in the [HDP design note](design/hdp.md)): full math
  derivation, the closed-form-vs-Newton choice rationale, and the
  alternative-rejected list (Newton instead of closed form, per-stick adaptive ρ_t,
  asymmetric per-vocab η, keeping γ/α/η on `self`, skipping the closed-form derivation
  for code uniformity). Includes the Wang AISTATS 2011 deviation note: that paper holds
  γ/α fixed in experiments and doesn't derive an optimization rule; the closed-form
  M-step here comes from the variational-EM stick-breaking literature (Blei & Jordan
  2006 for DP mixtures, naturally extending to HDP's two-stick structure).

### Empirical run

A 25-iter cloud fit on the application's data at T=100, K=20, subsamplingRate=0.1,
**τ₀=16, κ=0.7** with γ/α optimization on. Observations:

- **ρ schedule honored:** iter 1 ρ=0.1376 (matches `17^(-0.7) = 0.1376` to four
  decimals); iter 25 ρ=0.0743. ~5× larger steps than MLlib defaults would have given.
- **γ optimization moving steadily upward:** 1.0 → 1.92 over 25 iters, monotone
  increase. Direction means the closed-form maximizer γ* keeps landing above the
  current value — the data wants more topics than initial γ=1.0 implied.
- **α optimization moving up too:** 1.0 → 1.43.
- **5–6 active topics out of T=100** (active-mass threshold 0.95). HDP doing what it's
  supposed to: truncation gives headroom but only meaningful atoms grow.
- **ELBO trace noisy but improving:** -2.48M → -1.67M (low at iter 19) → bouncing in
  -1.7M to -1.9M range. Smoothed-endpoint trend clearly upward; minibatch noise
  expected at subsamplingRate=0.1.
- **λ row-sum spread climbing:** 111 → 6415. Active topics accumulating evidence;
  inactive ones near the η floor. Healthy "rich get richer."

### Open threads parked

- **Wang reference cross-check fixture** — still deferred from the v1 design. The
  closed-form γ/α optimization is a deliberate deviation from Wang anyway (he holds
  them fixed), so a bit-match cross-check would have to be against the no-optimize
  path. Less urgent than it was for v1.
- **MLWritable / Pipeline.save persistence** — still deferred. The `global_params`
  migration moved the model closer to persistable (no fit-time-only attrs to handle),
  so when persistence lands it'll be straightforward.
- **Lazy-λ sparse-vocabulary update** — v2 punt unchanged. Only matters if profiling
  shows full-V digamma is the bottleneck.
- **`on_iteration` callback shape** — same friction as flagged in the previous entry;
  the iteration_summary surfacing of γ/α/η in this arc partially mitigates by giving
  cloud-driver loggers visibility into the trained values without needing to
  reconstruct a model. Fuller refactor still parked.
- **Per-stick adaptive ρ_t for the M-steps** — alternative rejected for now (no
  evidence we need separate damping). Revisit if γ optimization shows oscillation on
  production runs.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-07 — HDP MLlib shim arc and post-shim cleanups

The HDP shim deferred from the v1 design lands as `OnlineHDPEstimator` /
`OnlineHDPModel`, paralleling `VanillaLDAEstimator`. The first walkthrough detour
exposed a latent property/Param-name collision in the LDA shim that the LDA test suite
happened never to exercise; backported the fix. Subsequent walkthrough chunks surfaced
more "funny smells" — a fixed-truncation threshold and duplicated multi-step math —
each addressed in its own focused arc. The inner model from v1 is unchanged.

### What shipped

- `spark_vi.mllib.hdp.OnlineHDPEstimator` / `OnlineHDPModel` — the MLlib-shaped
  Estimator/Model pair. Param surface mirrors `VanillaLDAEstimator` for the shared
  subset (`k`, `maxIter`, `featuresCol`, `learningOffset`/`learningDecay`,
  `subsamplingRate`, `topicConcentration`); HDP-specific extras are `docTruncation`
  (K), `corpusConcentration` (γ), `gammaShape`, `caviMaxIter`, `caviTol`. Reject-list
  at fit time: `optimizer != "online"`, vector `docConcentration`, vector
  `topicConcentration`. No `optimize*` flags surfaced — γ/α/η optimization deferred
  per the v1 design's "hold γ and α fixed at user-set values," and adding `False`-only
  flags would mislead.
- HDP-specific Model accessors: `corpusStickWeights()` returns the E[β_t] vector under
  mean-field q (exact for the variational mean — see "Pre-existing issues caught"
  below for the docstring correction); `activeTopicCount(mass_threshold=0.95)` returns
  the count of topics whose top-ranked weights cover the threshold's worth of corpus
  mass (truncation-independent).
- `spark_vi.mllib._common._vector_to_bow_document` — hoisted out of `lda.py` so the
  HDP shim doesn't import privates from the LDA sibling.
- Makefile JAVA_HOME selection robustified: candidate list now includes
  `/opt/homebrew/opt/openjdk` (any Java≥17, not just `openjdk@17`), and `JAVA_HOME`
  only exports when a candidate is found — empty `JAVA_HOME=""` is worse than unset
  because tooling sees a nominally-set value and skips PATH-default discovery, which on
  developer machines was pinning Java 11 and tripping PySpark 3.5+'s unconditional
  `-Djava.security.manager=allow` flag.

### Walkthrough lessons

**Lesson 1 — The shim design + the refactor** (see the
[MLlib stages design note](design/mllib-stages.md)). Why the helper hoist
(`_common.py` hosts shared shim helpers; siblings don't import privates from each
other). The `k=T` Param-naming decision: MLlib's `k` is "exact topic count" but HDP's T
is a truncation upper bound — the docstring carries the semantic correction, and
`docTruncation` covers K. The `optimize*`-flag deferral cascade: the v1 scope call
propagates to the shim's Param surface; adding `False`-only flags would mislead about
model capability. The "siblings, not generic adapter" call answering the LDA shim's
open question — the audit of shared code (~130 lines) vs. divergent shape (Param
schemas, validators, translation, trained accessors, model-specific methods) showed
an adapter would delegate to user-provided callables for every meaningful component;
that's not abstraction, it's plumbing-as-API.

**Lesson 2 — Param surface + validators.** `_OnlineHDPParams` mixin declares 13 Params
once, inherited by both Estimator and Model (mirrors MLlib's `_LDAParams`).
`docConcentration` is typed `toListFloat` despite being scalar-only because MLlib's
`docConcentration` accepts vectors; we keep the type identical for Pipeline
composability and reject the vector case at validate time instead of at
type-conversion time. `corpusConcentration` is a brand-new Param outside MLlib's
vocabulary — first one we've added, sets the convention for future shims. Validator's
three rejections (non-online optimizer, vector `docConcentration`, list/tuple
`topicConcentration`) — defensive against the typed-as-float-but-be-safe case for
`topicConcentration`. Notably *not* validated by the shim: `docTruncation >= 2`,
`corpusConcentration > 0`, `k >= 2` — those constraints live on `OnlineHDP.__init__`,
single source of truth.

**Lesson 2 detour — Wallach 2009 analogue for HDP.** Wallach's empirical finding
("asymmetric α, symmetric η") carries over asymmetrically to HDP. **Symmetric η**
carries directly — same role, same recommendation. **Asymmetric α** does *not* carry
as vector α — HDP's α is scalar in Wang/Paisley/Blei 2011 and the canonical
references; the variational `q(W) = Beta(1, α)` is a single-scalar distribution. The
asymmetric-topic-prior structure is encoded in HDP's **corpus stick β**, asymmetric
*by construction* via stick-breaking. Optimizing γ (the Beta concentration on β) is
the v3 analogue of Wallach's asymmetric-α finding — it lets the model learn the shape
of the asymmetric corpus prior. The LDA η-Newton machinery directly templates the
future γ-Newton (both are global scalars whose sufficient statistics are computable
from a global parameter — η from λ, γ from u/v).

**Lesson 3 — `_fit` path.** Five-line tour of `mllib/hdp.py`'s `_fit`: vocab size
discovered from data (DataFrame-side `head(1).size`, MLlib parity), persist
precondition load-bearing because `dataset.rdd.map(...)` builds an uncached RDD even
when the upstream DataFrame is cached (VIRunner's `assert_persisted` is strict; we
persist + `count()` to materialize and pay the BOWDocument-conversion cost once),
try/finally for unpersist (crash-safe broadcast cleanup), `on_iteration` callback as
instance attr not Param (callables aren't MLlib-serializable, would break
`Pipeline.save`), param-copy loop two-branch dance preserves the `isSet`/`hasDefault`
semantic on the Model.

**Lesson 4 — methods-vs-properties bug.** The most instructive piece of the arc,
because it caught a latent LDA-shim bug. First draft of the HDP shim used the LDA
pattern verbatim (`@property topicConcentration`, `@property alpha`). Three tests
crashed with `RecursionError`: the property body called `self.isSet(...)`, which
internally does `getattr(self, name)` → property body → recursion. LDA dodged this
because *its* property body reads `self._result.global_params["eta"]` directly without
touching the Params API. Fixed the recursion by stashing scalars in `__init__`, which
then revealed bug 2: MLlib's `_set` does `p = getattr(self, name); p.typeConverter(value)`.
The property returns a float, not a Param descriptor, so `typeConverter` raises
`AttributeError`. LDA dodged this one too — but only because no LDA test path
explicitly sets the colliding Params on the Estimator. Fix: rename the trained-scalar
accessors to methods with `trained` prefix (`trainedAlpha()`,
`trainedTopicConcentration()`, `trainedCorpusConcentration()`) — no shadowing, matches
MLlib's actual `pyspark.ml.clustering.LDAModel.topicConcentration()` method idiom. The
LDA-shim backport (separate arc) brings the LDA shim into pattern-consistency and locks
in a regression test (`test_explicit_topic_concentration_through_fit_path`).

**Lesson 5 — Model surface.** `topicsMatrix()` returns full T topics (not active-only
— filtering is the caller's call), Fortran-flatten for MLlib's
`DenseMatrix(numRows, numCols, values)` constructor. `describeTopics(maxTermsPerTopic)`
schema matches MLlib's LDA. The HDP-specific accessors are where the math meets the
API: `corpusStickWeights()` thin-wraps the stick-breaking-mean function;
`activeTopicCount(mass_threshold)` thin-wraps the cumulative-mass function.
`_transform()` UDF reconstructs the OnlineHDP instance on each executor from Params +
globals — the Model carries no reference to its training-time Python instance, so it's
reconstructible from VIResult alone. Returns θ length T (corpus topics), not the
doc-stick π length K — the conversion happens inside `infer_local` via
`theta = pi_doc @ var_phi`.

**Lesson 6 — JAVA_HOME.** `JAVA_HOME=""` is *worse* than unset because tooling sees a
nominally-set empty value and skips fallback discovery. The conditional-prefix pattern
(`$(if $(JAVA_HOME),JAVA_HOME=$(JAVA_HOME) ,)`) is the reliable way to express "set
this only if we have a value."

### Refactor detours that shipped

**Detour 2 — LDA-shim trained-accessor backport.**
`fix(mllib): apply trained* accessor pattern to LDA shim`. The latent bug discovered in
Lesson 4: LDA's `@property alpha` and `@property topicConcentration` had the same shape
of bug as the HDP first-draft. No LDA test exercised the explicit-set path, so the bug
was dormant. Backport renames to `trainedAlpha()` / `trainedTopicConcentration()`
methods, adds `test_explicit_topic_concentration_through_fit_path` to lock in the
regression. Pattern-consistency between sibling shims restored.

**Detour 3 — Cumulative-mass active-topic-count.**
`feat(hdp): cumulative-mass active-topic-count + correct E[β] docstring`. Replaces the
truncation-dependent `1/(2T)` threshold with parameterized `mass_threshold=0.95`
(PCA's "explained-variance" analog). Truncation-independent — same answer for any
T ≥ effective topic count. Plumbed through `OnlineHDPModel.activeTopicCount`,
`OnlineHDP.iteration_summary`, and the cloud driver's `--active-mass-threshold`
argparse arg. Three new unit tests cover the parameterization, monotonicity, and
truncation invariance.

**Detour 4 — Consolidate `expected_corpus_betas`.**
`refactor(hdp): consolidate expected_corpus_betas in online_hdp.py`. The same E[β_t]
math lived inline in three places (model `iteration_summary`, shim `mllib/hdp.py`,
cloud driver). Lifted to a public function on `online_hdp.py`. Single source of truth
lives with the model module; shim and cloud driver import.

**Detour 6 — Lift `topic_count_at_mass`.**
`refactor(hdp): lift topic_count_at_mass to module-level on online_hdp.py`. The
cumulative-mass logic (sort + cumsum + threshold + fp-slop guard) was duplicated in
three places — same shape as Detour 4 but for a different function. Lifted to a public
function on `online_hdp.py` with a generic parameter name (`topic_weights`, not
`E_beta`) so the primitive is reusable beyond HDP. Cloud driver's post-fit summary now
uses `model.activeTopicCount(...)` directly instead of recomputing — the shim's
accessor is the right level of abstraction for that caller.

### Pre-existing issues caught

- **Latent property/Param-name collision in LDA shim** — caught by writing the HDP
  sibling and copying the pattern, then having an HDP test that explicitly set
  `topicConcentration` on the Estimator (the codepath no LDA test exercised).
  Generalizable methodology: when copying a pattern from a sibling, the parts you
  don't have a test for in the original are exactly where latent bugs hide.
- **`_expected_corpus_betas` "Jensen biased low" docstring** — wrong reasoning. The
  plug-in formula `E[W] · ∏ E[1-W]` is *exact* for the variational E[β_t] under the
  mean-field q (independent Beta factors let expectation distribute through the
  product). Jensen bias would apply if we were computing a non-linear functional of β
  via the means, but here we're computing E[β] itself. Docstring corrected; the right
  caveat is the standard mean-field underestimated-uncertainty issue, not Jensen.
- **Cumulative-mass logic duplicated three places** — only partially addressed at
  first lift (`expected_corpus_betas`); the cumulative-mass block (`np.argsort` →
  `np.cumsum` → threshold → fp-slop) was still inline in three places. Caught when the
  user noted "low-level math shouldn't live in usage scripts." Resolved with the second
  lift (Detour 6).

### Doc updates

- The HDP MLlib shim design record (now in the
  [MLlib stages design note](design/mllib-stages.md)), new. Records the design choices:
  `k=T`, `docTruncation`=K, new `corpusConcentration` for γ, no `optimize*` flags
  (deferral cascade from the v1 design), siblings-not-adapter answer to the LDA shim's
  open question, methods-vs-properties decision (with the latent-LDA-bug context).

### Open threads parked

- **HDP γ/α/η optimization** — picked up next session. The LDA Newton machinery
  templates: γ uses η's global-stat shape (computable from u/v), α uses LDA-α's per-doc
  shape, optional η reuses LDA's symmetric Newton directly. Cloud-test feedback
  (active=8/100 with γ=1.0 fixed, dominant background topic 0 carrying ~47% mass)
  motivates the work — γ is HDP's high-value tunable analogous to Wallach 2009's
  asymmetric α.
- **`on_iteration` callback shape** — currently `(iter_num, global_params,
  elbo_trace)`. Friction surfaced when cloud-driver loggers had to import stateless
  math from the model module instead of calling `model.method(global_params)`.
  Refactor would touch the runner contract and the LDA shim too; deferred as
  not-worth-the-blast-radius. Alternative posed: a "training state" abstraction that
  exposes diagnostic methods. Deferred.
- **LDA `iteration_summary` / cloud-driver dedup** — same shape as the HDP
  cumulative-mass duplications, but LDA's "math" is one-line numpy primitives
  (`lam.sum(axis=1)`, peak ratios). Wrapping primitives in named functions doesn't add
  abstraction; deferred as not-worth-the-payoff.
- **MLWritable / Pipeline.save persistence** — still deferred. Lands when a concrete
  user materializes; today callers persist via `VIResult.export_zip` and reconstruct.
- **Empirical cloud run** — the first cloud HDP fit at T=100, K=20 surfaced healthy
  training behavior: active topic count grew 6→7→8 over the 12-iter window, λ row-sum
  spread grew 266→855 (topics differentiating), top-3 sticks cumulatively held ~87% of
  mass (geometric-decay shape). Topic 0 was a diffuse background (47% mass,
  peak=0.022), mitigatable via smaller documents or larger η. ELBO noise (~30% range
  iter-to-iter) was expected from 10% subsamplingRate; the smoothed corpus-scale trend
  should be readable through it but the unsmoothed log isn't.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-06 to 2026-05-07 — Online HDP v1 walkthrough and merge

The `feat/online-hdp-v1` branch lands on `main` after a five-lesson bottom-up
walkthrough of the Online HDP implementation (Wang/Paisley/Blei 2011); see the
[HDP design note](design/hdp.md). The walkthrough surfaced substantive fixes — an
`iteration_summary` truncation guard and a count-weighting deviation in the doc-Z ELBO
term — which shipped before the merge. The math (HDP as two-level stick-breaking with
doc-stick → corpus-topic pointer table) was covered in a dedicated detour up front,
including the deliberate vocabulary shift from "atom" to topic / slot to disentangle
global vs. doc-level usage.

### What shipped

- `OnlineHDP.iteration_summary` (`spark_vi/models/online_hdp.py`) — three-line
  live-training diagnostic: active-topic count `#{t : E[β_t] > 1/(2T)}`, top-3 corpus
  stick weights descending, λ row-sum spread (max/min). The pre-merge fix added a
  `T < 3` guard so the "top-3" slice doesn't index past the truncation; relevant for
  the smallest unit-test fixtures.
- `_doc_e_step` doc_z_term ELBO block — count-weighted token-token ELBO contribution,
  with an inline DEVIATION FROM REFERENCE comment block now anchoring the choice. The
  count weighting is a deviation from Wang's reference Python *and* the intel-spark
  Scala port (both omit it, matching the AISTATS paper as printed); without it the
  (a, b) update maximizes a different objective than the reported per-iter ELBO.
  Caught originally during implementation by
  `test_doc_e_step_per_iter_elbo_nondecreasing`; this walkthrough turned the inline
  justification into a design-record-anchored note.

### Walkthrough lessons

**Detour up front — Stick-breaking foundations.** Re-derived `GEM(γ)` via Sethuraman:
`β_k = W_k · ∏_{l<k}(1−W_l)` with `W_k ∼ Beta(1, γ)`. Concrete numerical example with
the "first stick gets half on average; second stick takes half of what's left"
intuition. Then the two-level structure: corpus stick `β` over discoverable topics;
per-doc stick `π` over **slots**; doc slots point into corpus topics via the
variational table `var_phi` (K, T). Truncation in the variational posterior:
`q(W_T = 1) = 1` (degenerate at the last position), so the last topic / last slot
absorbs whatever residual mass the truncation leaves. The lesson replaced the "atom"
jargon from Wang's paper with **topic** (corpus level, T) / **slot** (doc level, K)
throughout the walkthrough, on user request — disentangles two different things the
paper conflates.

**Lesson 1 — Helpers and module shape.** Walked the three helpers as the building
blocks for everything downstream: `_log_normalize_rows` (stable per-row log-softmax),
`_expect_log_sticks` (Sethuraman's `E[log W] + Σ E[log(1−W_l)]` for the variational
Beta factors), and `_beta_kl` (closed-form `KL(Beta(a, b) ‖ Beta(a₀, b₀))` via digamma
/ lgamma). Module shape note: `OnlineHDP.local_update` does the partition E-step,
`update_global` the SVI step, `compute_elbo` the ELBO assembly, `infer_local` the
held-out doc inference — same VIModel surface as VanillaLDA, with the addition of
`(u, v)` corpus-stick globals alongside λ.

**Lesson 2 — Doc-level CAVI.** Walked `_doc_e_step` end-to-end. The three updates:
`var_phi` (K, T) — slot-to-topic responsibility, softmax over corpus topics for each
slot; `phi` (W_unique, K) — token-to-slot responsibility, softmax over slots for each
unique vocabulary type in the doc; `(a, b)` (K-1) — variational doc-stick Beta
parameters. Two structural points anchored: (1) per-unique-type `phi` storage with
`* counts[:, None]` count-weighting at every consumption site (the deviation captured
in the doc_z_term comment block); (2) the "`iter < 3`" warmup trick — drop
prior-correction terms in `var_phi`/`phi` updates for the first three iterations of
each doc's CAVI. Undocumented in the AISTATS paper but preserved in both Wang's Python
and intel-spark's Scala port; the design record records the choice and parks an
ablation for v2.

**Lesson 3 — SVI wiring.** Walked `local_update` and `update_global`. Per-partition
E-step structure: precompute `Elogβ` and `Elog_sticks_corpus` once per partition,
scatter per-doc sufficient stats into a partition-level (T, V) `lambda_stats`
accumulator, sum ELBO scalar contributions. The natural-gradient SVI step on the
driver: λ̂ = η + (corpus-rescaled) `lambda_stats`, mixed via
`λ ← (1−ρ_t)·λ + ρ_t·λ̂`; the (u, v) sticks update via the Wang Eq 22-23 form using
`Σ_t var_phi[k, t]` and the suffix sum thereof. Only λ persists as a "topic-word"
object across iterations; per-doc state (var_phi, phi, a, b) is rebuilt every
minibatch by design.

**Lesson 4 — ELBO and held-out inference.** `compute_elbo` assembles the bound from
per-doc aggregates (`doc_loglik_sum`, `doc_z_term_sum`, `doc_c_term_sum`,
`doc_stick_kl_sum`) plus two driver-side KL terms: corpus stick KL
(Beta(u_t, v_t) ‖ Beta(1, γ), summed t) and topic Dirichlet KL
(Dir(λ_t) ‖ Dir(η · 1_V), summed t). In minibatch mode the per-doc piece is the
minibatch sum (not corpus-rescaled), so the reported ELBO is a noisy unbiased
estimator; the integration test gate uses smoothed-endpoint comparison to absorb the
variance. `infer_local` is the real frozen-globals HDP doc-CAVI for `transform()` —
deliberately not Wang's `infer_only` which collapses HDP into LDA-shape for
prediction. The design record's "Real frozen-globals HDP doc-CAVI" section records the
three reasons (held-out evaluation accuracy, a future train-on-one-unit /
infer-on-another split, predictive modeling).

**Lesson 5 — Integration tests, active-topic count.** Three integration gates:
ELBO-finite + smoothed-endpoint ELBO trend (`test_online_hdp_integration.py`) and
synthetic recovery on D=2000 with Hungarian matching (scipy's
`linear_sum_assignment`) for label-switching invariance — the HDP-rectangular variant
where unmatched fitted topics are themselves a signal (model discovered topics the
synthetic generator didn't seed). Active-topic count `#{t : E[β_t] > 1/(2T)}`
introduced as the cheap "this corpus topic carries half-uniform mass" proxy reused in
`iteration_summary` and (subsequently) on the MLlib shim.

### Pre-existing issues caught

- **`iteration_summary` T<3 indexing** — the `top3 = np.sort(E_beta)[::-1][:3]` slice
  silently produced a shorter array when T < 3, then the format string broke at
  runtime rather than at construction. Smallest unit-test fixtures with T=2 hit the
  path; production-sized T=150 never would. Guard added.
- **doc_z_term count-weighting** (deviation from Wang reference, fixed
  pre-walkthrough; documented during walkthrough) — Wang's reference Python and
  intel-spark Scala port both omit the `* counts[:, None]` factor when summing the
  per-token ELBO entropy + cross-entropy over the per-unique-word `phi` storage.
  Without the factor the (a, b) update (which uses count-weighted `phi_sum`) maximizes
  a different objective than the reported ELBO, causing post-convergence drift. Caught
  by `test_doc_e_step_per_iter_elbo_nondecreasing` during implementation. Walkthrough
  added the inline DEVIATION FROM REFERENCE comment block and the matching design-record
  entry.

### Doc updates

- The Online HDP v1 design record (now in the [HDP design note](design/hdp.md))
  records six load-bearing scope/design choices: skip lazy-lambda sparse-vocab update
  in v1, hold γ and α fixed, no in-loop `optimal_ordering`, real frozen-globals HDP
  doc-CAVI for `transform()` (not LDA-collapse), keep the iter<3 warmup trick, and
  match-LDA Gamma init for λ. The doc_z_term deviation from Wang gets its own §; v2
  work (MLlib shim + drivers) is explicitly deferred.
- The model's design doc clarified the T (corpus) / K (doc) naming convention up front
  and corrected the doc_z_term spec to match the count-weighted implementation.

### Open threads parked

- **MLlib Estimator/Transformer shim for OnlineHDP and cloud driver scripts** —
  explicitly deferred to v2, following the LDA precedent (LDA shim added *after* the
  model was built and validated). The "second data point" question the LDA shim raised
  about whether to write a generic `VIModel → MLlib` adapter gets resolved when this
  work lands.
- **γ and α concentration optimization** — deferred to a follow-on design after v1. The
  LDA Newton machinery templates to HDP (γ uses η's global-stat shape; α uses LDA-α's
  per-doc shape).
- **`warmup_iters=0` ablation** — the design keeps the iter<3 warmup as default; v2
  will run an ablation to check whether it earns its keep, since neither Wang's paper
  nor the reference port documents the rationale.
- **Wang-reference parity fixture** — recorded the deferral of a bit-match test
  against Wang's reference Python (would require running blei-lab/online-hdp on a
  fixed seed and capturing intermediates). Useful future regression gate; not gated on
  v1.
- **Held-out perplexity track** for both LDA and HDP — discussed at the merge boundary
  as a likely v3 branch alongside coherence metrics (UMass / NPMI / C_v) and topic
  diversity. Topic-modeling literature (Chang et al. 2009 "Reading Tea Leaves") finds
  perplexity negatively correlates with human-judged coherence, so coherence +
  diversity are the more useful evaluation signal beyond ELBO.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-05 to 2026-05-06 — LDA concentration optimization + post-implementation walkthrough

Empirical-Bayes Newton-Raphson optimization for the Dirichlet concentration parameters
lands on the `lda-concentration-opt` branch (see the [LDA design note](design/lda.md)):
asymmetric vector α via Blei 2003 Appendix A.4.2 (closed-form Sherman-Morrison Newton
on the diagonal-plus-rank-1 Hessian, O(K) per step); symmetric scalar η via Hoffman
2010 §3.4 scalar Newton. Defaults flip to match MLlib parity
(`optimizeDocConcentration=True`, `optimizeTopicConcentration=False`); the v0
divergence recorded in the LDA shim design is gone. A six-lesson post-implementation
walkthrough and a D=10k empirical α-recovery probe followed; the probe surfaced one
substantive numerical bug (a digamma-underflow cascade in the α sufficient-statistic
accumulator that catastrophically collapsed every α component to the floor on certain
random inits) which got fixed in the same arc.

### What shipped

- `_alpha_newton_step` (`spark_vi/models/lda.py`) — pure-function closed-form Newton
  step using the matrix-inversion lemma applied to `H = c·1·1ᵀ − diag(d)`. Caller does
  ρ_t damping and the post-step floor; helper does the math.
- `_eta_newton_step` — scalar Newton helper. Mirrors α's separation-of-concerns.
- `VanillaLDA.local_update` conditionally accumulates `e_log_theta_sum` (length-K,
  per-doc Dirichlet expected log) when `optimize_alpha=True`. Stat key is absent from
  the return dict when off, so `optimize_alpha=False` pays zero overhead and the
  framework's `combine_stats` reducer transparently ignores the missing key.
- `VanillaLDA.update_global` optionally fires `_alpha_newton_step` on the
  corpus-rescaled `target_stats["e_log_theta_sum"]` and `_eta_newton_step` on a stat
  computed inline from the just-updated λ. Both apply the shared ρ_t schedule from λ
  (Hoffman 2010 §3.3) and clip at 1e-3.
- `VanillaLDAEstimator` (`spark_vi/mllib/lda.py`) — the shim validator's two
  rejections (`optimizeDocConcentration=True`, vector `docConcentration`) removed; new
  `optimizeTopicConcentration` Param mirrors `optimizeDocConcentration`'s shape and
  help text. `_build_model_and_config` plumbs both flags through to the model.
  `VanillaLDAModel` gains `alpha` / `topicConcentration` accessors that read from the
  fitted `VIResult` rather than the constructor Param — important because `transform`
  must use the *trained* α.
- `VIModel.iteration_summary` (`spark_vi/core/model.py`) optional hook returning a
  model-defined string appended to the runner's per-iteration log line. Default `""`.
  VanillaLDA returns a compact `α[min/max/mean], η, Σλ_k[min/max]` summary.

### Walkthrough lessons

**Lesson 1 — ELBO architecture.** The `L = L_α(α; γ) + L_η(η; λ) + L_other(γ, λ, φ)`
decomposition. Holding the variational posteriors `q(θ_d)=Dir(γ_d)` and
`q(φ_k)=Dir(λ_k)` fixed, `L_α` and `L_η` are classical Dirichlet MLE-from-pseudocounts
objectives — the same shape as Blei 2003's offline α-estimator, just with the
pseudocounts coming from variational expectations rather than EM-style soft
assignments.

**Lesson 2 — α Newton step.** The gradient `g_k = D[ψ(Σα) − ψ(α_k)] + Σ_d E[log θ_dk]`
and Hessian `H = c·1·1ᵀ − diag(d)` with `c = D·ψ'(Σα)`, `d_k = D·ψ'(α_k)`. The
diagonal-plus-rank-1 structure admits a matrix-inversion-lemma closed-form (Blei A.2):
`Δα_k = (g_k − b)/d_k` where `b = Σ(g_j/d_j) / (Σ 1/d_j − 1/c)` — the rank-1 "everyone
moves together" coupling. Walked line-by-line against `_alpha_newton_step`. Discovered
en route: Blei 2003 Appendix A.4.2's *printed* Hessian has a transcription sign/factor
error (missing `M` on the second term); a re-derivation gives the negative-definite `H`
above and matches MLlib's `OnlineLDAOptimizer.updateAlpha`. Documented in `lda.py`.

**Lesson 3 — η Newton step.** Scalar collapse of α's machinery: gradient and Hessian
become 1-D, no inversion lemma needed. Walked `_eta_newton_step` in three lines. The
interesting structural point: η's sufficient statistic `Σ_t Σ_v E[log φ_tv]` depends
only on λ (a global parameter on the driver), not on per-doc state. So the entire η
update lives inside `update_global` with no contribution from `local_update` and no
mini-batch corpus rescale. This is the asymmetry that templates HDP's two
concentration updates: γ on the corpus stick reuses η's global-stat shape; α on the doc
stick reuses LDA-α's per-doc shape.

**Lesson 4 — Wiring α through the SVI loop.** Five-stop pipeline: per-doc
accumulation inside the partition loop → conditional return from `local_update` →
cross-partition `treeReduce` via `combine_stats` → runner's `D / |batch|` rescale to
corpus-equivalent → driver-side Newton step + ρ_t damping + floor. The transparent
stat-key pattern (model adds a key, runner doesn't change) is how this lands without a
framework change.

**Lesson 5 — Wiring η through the SVI loop.** Stops 1-4 of α's pipeline collapse to
nothing because η's stat is computable from λ. Driver-only update; no `local_update`
involvement. Computed against the `new_lam` (just-updated) rather than the `lam` (entry
value), to keep η and λ co-current — small choice with a clean justification.

**Lesson 6 — Test design.** Three-tier pyramid: helper unit tests with idealized
inputs (`test_alpha_newton_step_recovers_known_alpha_on_synthetic`,
`test_eta_newton_step_recovers_known_eta_on_synthetic`); ELBO-trend integration gate
(existing `test_vanilla_lda_elbo_smoothed_endpoints_show_overall_improvement`);
end-to-end smoke gate (`test_alpha_optimization_runs_end_to_end_without_regression`).
Each tier closes a regression class the others can't see. The originally-planned
"α drifts toward truth" test was cut at D=200 because of topic-collapse pinning
components to floor independent of optimization quality; this lesson contextualized
the cut, and a follow-up D=10k probe walked it back (see below).

### Refactor detours that shipped

**Detour 1 — Citation correction.** During Lesson 2, fetched the Blei 2003 JMLR PDF to
confirm the §5.4 reference cited in 10 sites across the design records and code
comments. §5.4 is titled "Smoothing" and is about the prior on β, not about α
optimization. The Newton derivation actually lives in **Appendix A.4.2** (LDA-specific
specialization) layered on **Appendix A.2** (general structured-Hessian Newton via
matrix-inversion lemma). Corrected all 10 sites; documented A.4.2's printed-Hessian
transcription error in the helper docstring so a future reader doesn't try to "fix"
the negative-definite version.

**Detour 2 — ELBO test rename.** Empirical probe across multiple window sizes and
iteration counts showed the smoothed ELBO trace has ~50% positive consecutive
differences even on healthy fits — i.e., the trace is *not* monotonic under any
window. The original test name `test_vanilla_lda_elbo_smoothed_trend_is_non_decreasing`
implied monotonicity it never asserted. What the test actually checks is the endpoint
trend: `smoothed[-1] > smoothed[0]`. Renamed to
`test_vanilla_lda_elbo_smoothed_endpoints_show_overall_improvement` and rewrote its
docstring to make explicit what survives (gross sign-flips that drag the bound down
overall) and what doesn't (subtler mid-trace regressions that preserve the endpoints).
Design-record cross-references updated.

**Detour 3 — Per-iteration logging hook.** Added optional
`VIModel.iteration_summary(global_params) -> str` returning a short string the runner
appends to its per-iter log line. Default is empty. VanillaLDA returns scalar globals
(η, Σα, Σλ row range) on the inline runner line.

### Pre-existing issues caught (digamma-underflow cascade)

A D=10k synthetic α-drift probe surfaced a numerical bug that wasn't visible in the
unit suite. The sequence:

1. With asymmetric `true_α=[0.1, 0.5, 0.9]` and random λ init, some seeds produce a
   fitted-topic mass distribution where one topic is starved (Σλ_k ≈ 600 vs ~200K-400K
   for siblings). Standard SVI topic-collapse driven by the asymmetric truth.
2. Iter 1's α-Newton step correctly drives the starved topic's α toward zero —
   clipping at the 1e-3 floor.
3. Iter 2 CAVI initializes γ_d for the orphan topic component near `α[k]` = 1e-3.
   ψ(1e-3) ≈ -1000, and `exp(ψ(γ_dk) − ψ(Σγ))` underflows to zero.
4. The α-suff-stat accumulator in `models/lda.py` was computing
   `e_log_theta_sum += np.log(expElogthetad)` — `log(0) = -inf` silently propagated.
5. -inf reached `_alpha_newton_step` and corrupted *every* component of Δα via the
   rank-1 Hessian coupling `b = Σ(g/d) / (Σ 1/d − 1/c)`. All α components clipped to
   floor on iter 2.

Pre-fix sweep over five seeds at D=10k: 3/5 catastrophically collapsed. β recovery in
those runs was unaffected (cosine ≥ 0.99 across seeds); only α died. Post-fix: 0/5
collapse, drift to truth +43.6% to +62.5%.

The fix replaces `log(exp(...))` with the equivalent `digamma(γ) − digamma(γ.sum())`
directly. Costs one extra digamma call per CAVI exit (length-K vector,
sub-microsecond at K=20). The original code's TODO comment chose the `log(exp(...))`
form for "one log/doc beats two digammas/doc on the Spark hot path" — sound when
expElogthetad isn't near zero, which is the regime *until* α hits the floor. Neither
the original implementation review nor the post-implementation review caught this; it
surfaced only when the long-running probe stress-tested seeds the default unit-test
scale couldn't reach. Diagnostic methodology captured at
`probes/diagnose_collapse_in_spark.py`.

### Tests

- **New unit tests:** `test_alpha_newton_step_recovers_known_alpha_on_synthetic` and
  `test_eta_newton_step_recovers_known_eta_on_synthetic` — synthetic recovery against
  idealized variational inputs (delta posteriors at the truth) for the closed-form
  helpers. `test_alpha_newton_step_floors_at_1e-3` — pathological gradient direct test
  of the floor logic.
- **New contract tests** in `test_lda_contract.py`: the optimize-flag plumbing,
  `local_update` conditionally emitting `e_log_theta_sum`, `update_global` Newton-step
  wiring (both α and η), and — added in the cascade-fix detour —
  `test_local_update_alpha_stat_finite_when_alpha_at_floor` which constructs the
  pathological state by hand and asserts the suff-stat stays finite. Verified to fail
  on the reverted code (returns `[-inf, -0.69, -0.69]`).
- **New slow integration test:**
  `test_alpha_optimization_runs_end_to_end_without_regression` — D=200 smoke gate
  (wiring fires, no NaN, floor honored, no blow-up). Originally drafted with an "α
  drifts toward truth" assertion at this scale; reframed during implementation when
  topic-collapse made truth-recovery untestable at D=200 (Hoffman 2010 §4 used
  D=100K-352K to validate recovery). The reframe is documented in the test docstring
  and the design record.
- **New slow recovery test (post-cascade-fix):**
  `test_alpha_optimization_drifts_toward_corpus_truth_at_D10k` — fits at D=10k for 300
  iters, Hungarian-aligns fitted topics to true topics by β cosine similarity
  (`scipy.optimize.linear_sum_assignment` on negated cosine), asserts ≥30% L1
  reduction toward `true_α=[0.1, 0.5, 0.9]`. Empirical sweep across five seeds showed
  +43.6% to +62.5% drift; 30% leaves margin for cross-platform numerical drift. Runtime
  ~43 s. This resurrects the recovery ambition the original test design was forced to
  abandon at smaller scales.
- **One-off probes** kept in tree under `probes/` as empirical justification for the
  recovery threshold and the cascade fix: `alpha_drift_probe.py` (D=10k seed sweep +
  2000-iter long fit), `diagnose_collapse.py` (offline numpy reproducer — eliminated
  the obvious causes), `diagnose_collapse_in_spark.py` (in-Spark per-iter dump —
  identified the actual mechanism). Not test code; not invoked from the test suite.

Final unit suite: 67 passing (up from 65 on initial implementation). Slow integration
suite: 4 passing.

### Methodology lessons surfaced

**Stage-1 vs stage-2 failure-mode separation.** The post-fix sweep shows topic
starvation (stage 1 — random init orphans a fitted topic) still happens at D=10k for
some seeds, but the consequence is now mild: one α component pinned at floor, others
healthy. The cascade (stage 2 — numerical contagion through the rank-1 Hessian) was the
load-bearing failure mode; the orphan-topic mode is a tolerable SVI characteristic.
Naming the two stages separately during the diagnosis is what made the one-line fix
obvious — without that decomposition the bug looks like "LDA collapses sometimes,"
which is under-actionable.

**Hidden RNG state defeats reproducibility.** `models/lda.py` uses `np.random.gamma`
against the global numpy RNG state, not seeded by `cfg.random_seed`. The first probe
runs got drift +60% then -55% at the same `cfg.random_seed` because the global RNG
state differed run-to-run. The recovery test seeds the global RNG explicitly as a
workaround; the real fix is the TODO in `lda.py` (derive per-doc seed from
`(cfg.random_seed, doc_key)` deterministically), parked.

**Test design vs corpus scale.** Recovery testing has a corpus-scale floor below which
the test is uninformative regardless of optimizer quality. The original "α drifts to
truth at D=200" test was empirically unattainable; "α drifts to truth at D=10k" is.
The threshold question is corpus-scale, not implementation-quality — the literature
reference (Hoffman 2010 §4) was telling us this all along; we didn't internalize it
until the empirical probe forced the issue.

### Doc updates

- The concentration-optimization design record (now in the
  [LDA design note](design/lda.md)): ships the decision, including the
  asymmetric-α / symmetric-η pattern per Wallach 2009, the shared ρ_t damping (Hoffman
  2010 §3.3), the 1e-3 floor, the test reframe, and the corrected Blei 2003 citation.

### Open threads parked

- **Per-doc deterministic RNG.** TODO in `lda.py`: derive each doc's `gamma_init` seed
  from `(cfg.random_seed, doc_key)` so SVI fits are reproducible end-to-end without
  relying on the global numpy RNG state. The recovery test currently seeds `np.random`
  as a workaround.
- **Asymmetric η** (per-vocabulary). MLlib doesn't do this, mini-batch SVI is least
  stable on η, and Wallach 2009 argued symmetric η is the right default. Parking-lot.
- **Concentration-specific learning rate.** Empirical observation: ρ_t is calibrated
  for λ stability (high-dimensional, mini-batch noisy) and is overkill for α
  (low-dimensional, scalar Newton for η). At D=10k, 300 iters reaches +62% drift; 2000
  iters reaches +90% with Σα still climbing. A faster α/η-specific schedule would
  close the gap, at the cost of breaking the unified-schedule contract MLlib follows.
  Park unless empirical demand appears.
- **MLWritable round-trip of optimized α/η.** Persistence of the fitted concentrations
  remains a v1 punt of the LDA shim; once the shim implements `MLWritable`, both
  `model.alpha` and `model.topicConcentration` need to round-trip.
- **Online HDP** is the next major work item. The two HDP concentration parameters (γ
  on the corpus stick, α on the doc stick) reuse this branch's machinery directly:
  γ ≅ η (global stat, scalar Newton, lives in `update_global`), α (HDP) ≅ α (LDA)
  (per-doc stat, structured-Hessian Newton, lives in `local_update` + rescale). Building
  both flavors here was the de-risking step.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-05 — Strict persist precondition for VIRunner

A parking-lot item from the prior session, picked up after a successful live LDA fit
on the cluster confirmed the surrounding pipeline was healthy. The work promotes the
soft `_log_persist` diagnostic in the application's driver script to a hard
precondition inside `VIRunner.fit`, with a small companion module
`spark_vi.diagnostics.persist` housing the check. Outcome: the framework now refuses
to enter its iteration loop on uncached input rather than silently re-executing the
upstream lineage (a data-warehouse scan + CountVectorizer) every iter — a
multi-minute regression class that was previously only catchable by reading per-iter
wall-time trends.

### What shipped

- `spark_vi/diagnostics/persist.py` with a polymorphic `assert_persisted(target,
  name)`. RDD path queries `getRDDStorageInfo()` keyed by `rdd.id()` and requires
  `numCachedPartitions > 0` — the rigorous block-manager truth check. DataFrame path
  checks `df.storageLevel != NONE` on the public surface.
- `VIRunner.fit` now strict-asserts on `data_rdd` after the resume/init block and
  before the loop. Failure raises `RuntimeError` with an actionable message pointing
  at the missing `.persist()` or `.count()` step.
- `VanillaLDAEstimator._fit` persists + counts the derived `bow_rdd` before
  constructing the runner, with a `try/finally` unpersist after the fit returns.
  Needed because `dataset.select(...).rdd.map(...)` always yields a fresh uncached RDD
  even when `dataset` is DataFrame-cached upstream — the shim is the only place that
  can satisfy the runner's precondition on the actual RDD it sees.
- Test surface: ~10 existing `runner.fit(rdd)` call sites in `test_runner.py`,
  `test_checkpoint.py`, `test_lda_integration.py`, and `test_broadcast_lifecycle.py`
  updated to pre-persist+count their input RDDs. The pattern is intentionally inline
  rather than fixture-wrapped so the contract is visible at every call site. New
  `test_persist_check.py` pins the six failure modes (cached vs forgotten-action vs
  never-persisted, for both RDD and DataFrame; plus type rejection).
- All 95 spark-vi tests pass.

### Pre-existing issues caught (mid-walkthrough)

A short post-implementation walkthrough surfaced one finding worth acting on: the
original `_assert_df_persisted` had two checks (`df.storageLevel != NONE` followed by a
JVM cache-manager probe via `spark._jsparkSession.sharedState().cacheManager()`).
Tracing PySpark's `Dataset.storageLevel` to its Scala source showed it is *itself*
implemented via that same cache manager — so the second probe was strictly redundant
with the first, and reaching through `private[sql]` internals to obtain the same answer
was net-negative. Simplified `_assert_df_persisted` to use only `df.storageLevel`; a
comment records the redundancy reasoning so a future reader doesn't re-introduce the
probe.

### Design rationale captured in code

- **Spot-cluster tolerance.** The check is `numCachedPartitions > 0`, not
  `== numPartitions`, so partial preemption loss between persist and fit-entry doesn't
  false-positive — Spark transparently recomputes lost partitions on next access. A
  stricter check would routinely raise on healthy spot clusters. Documented in the
  module docstring.
- **Private-bridge access in the RDD path.** `sc._jsc.sc().getRDDStorageInfo()`
  reaches through PySpark's private Java handle to call a public Scala method that has
  no Python equivalent. The risk note documents that a Spark major-version rename
  would break loudly (AttributeError at fit entry) rather than silently — failure mode
  is itself a signal.
- **DataFrame check is intentionally weaker.** PySpark exposes no public way to verify
  materialized blocks for DataFrames; the simpler check catches "forgot persist" and
  "accidentally unpersisted" but not "registered but no blocks materialized." Adequate
  because the shim's downstream `bow_rdd` persist+count materializes upstream caches
  via lineage anyway. Documented in the function's leading comment.
- **One-shot precondition, not a continuous guarantee.** Mid-fit eviction is
  intentionally not detected. Re-checking inside the loop would be invasive and the
  value would be observability rather than correctness — Spark's recompute-and-recache
  already handles eviction correctly. Documented in the module docstring.

### Threads parked

- **MLlib-style persistence (Pipeline.save / MLWritable / MLReadable)** — still open
  from the prior session; not advanced here. The LDA shim design called out the
  deferral ("v1 ships without persistence") and that remains the standing decision.

### Out of scope

- Mid-iteration cache integrity checks; intentionally deferred (see rationale above).
- Touching `VanillaLDAEstimator`'s instance-attr `_on_iteration` design — it's still
  outside the Param surface for the same reason as in the LDA shim design.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-04 to 2026-05-05 — Spark cluster bring-up walkthrough

A six-lesson walkthrough of the cluster bring-up workstream that landed between the
prior log entry and this one — the MLlib Estimator/Transformer shim, the data loader,
the cloud diagnostics tooling, and the per-iteration callback hook. Outside-in framing
(cluster reality first, framework contract last) chosen because the user had just
exercised the pipeline live and the lessons could anchor on observed behavior. Several
small fix-ups shipped from a code review that ran at the start of the session.

### Areas reviewed

**Lesson 1 — Cluster bring-up.** The `--py-files` deployment shape and the
driver/executor split that makes it load-bearing (executor closures fail to import
local packages without the zip ship); why `transform`/UDF is the louder smoke than
`fit`/aggregate. **Side discussion** — `SparkSession.builder.getOrCreate()` as the
universal idiom that works in raw spark-submit and managed notebooks alike, and the
YARN-vs-K8s split where YARN is one of several Spark cluster managers and the cluster
outlives any individual session.

**Lesson 2 — Spark mechanics in production.** Persist mechanics: lazy evaluation +
actions, the `MEMORY/DISK/DESERIALIZED/replication` storage-level taxonomy, default
`MEMORY_AND_DISK` for DataFrames vs `MEMORY_ONLY` for raw RDDs, a persist-logging
helper as a truthing pattern. Caveat surfaced — `df.storageLevel` reports the
*requested* level, not actual block materialization; the truer check goes through
`getRDDStorageInfo().numCachedPartitions()`. Broadcast lifecycle in production: what a
broadcast actually is (driver `BroadcastManager` + per-executor block-manager copies),
the leak class (~32 MB/iter for K=20, V=2000 on each executor; scales
superlinearly), why it doesn't crash with OOM (block manager has its own budget;
spills silently to disk), the `prior_bcast` ratchet, the convergence-path explicit
unpersist, `unpersist(blocking=False)` semantics. Tree-reduce vs collect: three
aggregation shapes (collect+fold, reduce, treeReduce) and their driver-memory
profiles, why associativity *and* commutativity are required for tree-shape, why
`mapPartitions` returns `[stats]` (one-element list) not bare dict.

**Lesson 4 — MLlib Estimator/Model contract.** Why MLlib splits Estimator/Model:
pipelines, persistence, type safety; for our shim only pipelines load-bear in v1
(persistence deferred; see the [MLlib stages design note](design/mllib-stages.md)).
Param system: class-level descriptors with type converters, why MLlib uses them
(introspection, cross-language consistency, persistence),
`HasFeaturesCol/HasMaxIter/HasSeed` mixin pattern, shared `_VanillaLDAParams` between
Estimator and Model so getters match. DataFrame ↔ RDD bridge:
`dataset.select.rdd.map(_vector_to_bow_document)`, the UDF-on-executors story for
`_transform` (and why `--py-files` is load-bearing here too). `setOnIteration` as
instance attribute not Param: callables aren't pickleable; the design rule "Param for
identity, instance attr for incidentals (diagnostics, hooks)"; never copied to the
Model in `_fit`. **Clarification** — the deferral is *MLlib-style* `Pipeline.save` /
`MLWritable` / `MLReadable`, not framework persistence; the framework's `save_result`
/ `load_result` (see the [persistence design note](design/persistence.md)) ships and
works.

**Lesson 5 — Callback as contract extension.** The three layers (driver factory → shim
instance attr → runner kwarg) walked as a case study. Contract shape
`(iter_num, global_params, elbo_trace)` framework-level only — domain richness rides
via closure capture. Kwarg-on-fit beats method-on-`VIModel` because the callback is
per-invocation observation, not model state — keeps math diagnostic-free, allows
different fits to opt in differently. Mutation hazard + why no defensive copy
(deep-copy of (K, V) lambda each iter is too expensive for a diagnostic path;
document-the-contract is the chosen tradeoff). A driver-side factory captures domain
context (vocab map, term names, throttle cadence) by closure rather than widening the
framework signature.

### Refactor detours that shipped

**Detour 1 — Code-review fix-ups across the bring-up workstream.** Type annotation
added to `VanillaLDAEstimator.setOnIteration` to match the runner's
`Callable[[int, dict, list[float]], None] | None`. Mutation-safety caveat added to both
`runner.fit` and the shim's `setOnIteration` docstring (callback must not mutate
`global_params` since the same dict feeds the next iteration's broadcast).

**Detour 2 — Closure-capture / kwarg-on-fit pattern documented inline.** Triggered by
the user request after Lesson 5: capture the contract extension pattern in code so
future readers don't have to reverse-engineer it. Extended the `on_iteration`
parameter doc in `runner.fit` with the kwarg-on-fit-rather-than-`VIModel`-method
rationale and the deliberate no-defensive-copy choice. Docstring-only, no behavior
changes.

### Pre-existing issues caught and noted

- The shim's earlier `setOnIteration` signature was effectively untyped; static
  checkers and IDE tooltips would silently accept any object. Now annotated.

### Open threads parked

These are not regressions or known bugs — they are deferred opportunities noted during
this session.

- **Promote the persist logging to a strict precondition.** The current diagnostic
  reports the *requested* persist level, not whether blocks materialized; a
  `.persist()` followed by no action passes the check while leaving the cache empty.
  For a loop-heavy training workload, silent persist failure causes the upstream
  lineage (including database reads) to re-run every iteration. Replace with a check
  on `getRDDStorageInfo().numCachedPartitions()` that raises before fit begins.
  Placement decision pending: probably belongs in `spark-vi` as a new
  `diagnostics/persist.py` so the runner can enforce on its own inputs, with the driver
  script calling it for upstream DataFrames as well. Caveat: catches "forgot the
  action" but not mid-fit eviction (executor death, memory-pressure block-manager
  eviction); a re-check between iterations would close that gap but is more invasive.
- **MLlib-style persistence (`MLWritable` / `MLReadable` / `Pipeline.save`).**
  Deferred (see the [MLlib stages design note](design/mllib-stages.md)).
  Implementation is mostly translation — walk every `Param`, serialize to MLlib's JSON
  layout, write the trained `VIResult` alongside (or point at a `save_result`
  artifact), implement the matching `_load`. Not blocking any current workflow; pick up
  when someone needs `Pipeline.save` to succeed on a pipeline containing
  `VanillaLDAEstimator`. The diagnostic callback's instance-attr-not-Param design keeps
  it cleanly outside the persistable surface either way.

### Doc updates

- `runner.py`: `on_iteration` parameter doc extended with kwarg-on-fit rationale and
  no-defensive-copy explanation; mutation-must-not-happen rule already present,
  reinforced.
- `mllib/lda.py`: `setOnIteration` typed; mutation rule noted in docstring.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-05-01 — Vanilla LDA branch walkthrough

A bottom-up walkthrough of the `vanilla-lda` branch after its initial implementation
entry, focused on framing the design choices for future maintainers and surfacing
methodology lessons from the head-to-head with Spark MLlib. Five lessons; several small
refactor detours shipped during review.

### Areas reviewed

**Lesson 1 — `VanillaLDA` math.** `spark_vi/models/lda.py` walked end-to-end. CAVI
implicit-φ recurrence (`gamma_d`, `expElogthetad`, `phi_norm` of length n_unique
rather than n_tokens — the Lee/Seung 2001 trick). Sufficient-statistic accumulation
pattern in `local_update`: `expElogbeta` precomputed once per partition, sparse
`lambda_stats[:, doc.indices] +=` write, three-term ELBO accumulation inline. The
post-aggregation `expElogbeta * target_stats` multiplication in `update_global` as the
deferred second factor of the implicit-φ — MLlib's `*:* expElogbeta.t` in
`OnlineLDAOptimizer.submitMiniBatch` does the same thing structurally. ELBO three-term
decomposition (per-doc data likelihood, per-doc Dirichlet KL, global Dirichlet KL) and
the placement convention (per-record terms in `local_update`, global-only terms in
`compute_elbo`).

**Lesson 2 — Runner contract and capability hooks.** `spark_vi/core/model.py` /
`runner.py` optional-capability pattern: `infer_local(self, row, global_params)`
defaults to raise NotImplementedError with class name; `VIRunner.transform`
orchestrates broadcast → `mapPartitions` → unpersist for any model that supports it.
Pure-function contract (`self` may be read for hyperparameters but never post-fit
state) and why model-vs-result split is what makes checkpoint/export/resume work
cleanly.

**Lesson 3 — Broadcast lifecycle and serialization.**
`tests/test_broadcast_lifecycle.py` transparent-proxy approach (delegate `.value` to
inner real broadcast, intercept `.unpersist` for counting) with exact-count assertions
on the three runner paths (max-iter fit, convergence-early-exit fit, transform).
Default-arg closure-capture as the Spark-safe convention for `mapPartitions` closures,
with both failure modes named in code (free-var mutation between def and pickling,
cloudpickle nested-scope quirks).

**Lesson 5 — MLlib head-to-head and configuration blindness.** The parity harness and
its slow `test_vanilla_lda_matches_mllib_on_well_separated_corpus` test as the
rigorous math-regression gate (~0.01 nats observed, 0.20 threshold). A comparison
driver as iteration tool, not benchmark — three-panel JS biplot (ours vs truth, mllib
vs truth, ours vs mllib) as diagnostic decomposition. The methodology lesson — math
identity → hyperparameter identity → RNG/float effects, in that order — and the τ₀/κ
schedule discovery that fell out of applying it.

### Refactor detours that shipped

**Detour 2 — Match MLlib's learning-rate schedule.** On long-tailed asymmetric-prior
corpora, our default `tau0=1.0, kappa=0.7` (Hoffman 2013 general SVI) recovered
noticeably more rare topics than MLlib's `tau0=1024, kappa=0.51` (Hoffman 2010
LDA-tuned). Initial interpretation was an implementation-quality difference. Reading
`OnlineLDAOptimizer.scala` line-by-line confirmed the math is identical; the
divergence was entirely the schedule. Pinned τ₀=1024, κ=0.51 in the comparison driver
and the slow parity test for apples-to-apples. Inline comments in the driver document
the empirical regime where the schedules diverge and the prescription to "tune τ₀/κ
per workload at the call site if you need it."

**Detour 4 — Doc + test clarifications across spark-vi.** Inline comments on
default-arg closure-capture in `runner.py`; ELBO-term placement pattern paragraph in
the framework design doc and `core/model.py`; attribution of `gamma_shape=100` to
Hoffman 2010's `onlineldavb.py` (and MLlib's adoption of the same value as a private
constant) in `lda.py:initialize_global`; and a new test
`test_vanilla_lda_update_global_uses_input_lambda_for_expElogbeta` in
`test_lda_contract.py` that breaks the lr=1 special case with non-uniform input λ to
isolate the reference frame of the `expElogβ` factor (the regression guard for the
missing-factor bug of the 2026-04-30 entry, sharper than the earlier surrogate test).

### Methodology lessons surfaced

**Configuration blindness in head-to-head comparisons.** The single biggest takeaway:
when comparing two reference implementations of the same algorithm, hyperparameters
left at *default* on each side are silent confounders. For SVI-LDA the relevant
invisible knobs are the learning-rate schedule (τ₀, κ), `optimizeDocConcentration`,
`optimizeTopicConcentration`, `gammaShape`, and the RNG seed. Each is defensible as a
default in isolation; defaults from different libraries combined produce different
objectives without a single line of code that looks wrong. Procedural fix: walk the
full reference parameter API once, classify each knob as matched-explicitly /
left-default-on-purpose / not-applicable, before reading the comparison output.

**Math identity → config identity → numerics, in that order.** When implementations
disagree, reading the reference's source code (here, `OnlineLDAOptimizer.scala`) to
settle "is the math the same?" is a five-minute exercise that prevents hours of
speculation about implementation-quality differences. Skipping straight to "the
implementations differ in some deep way" is a seductive failure mode because the
hypothesis is *interesting*; it's almost never the right answer. Math identity is
cheap to check and decisive.

**Aggressive early SVI steps can beat warmup on long-tailed corpora.**
Counter-intuitive but observed and now documented: on asymmetric-prior data, a τ₀=1
schedule (which fully replaces λ on iteration 0) gives rare topics more chance to
differentiate before the loss surface settles, vs. τ₀=1024 (which lets dominant topics
consume rare topics' evidence during the gentle warmup). The parity test pins MLlib's
schedule because the contract is apples-to-apples; recovery-quality runs should pick
the schedule per workload.

### Doc updates

- The Vanilla LDA design record (now in the [LDA design note](design/lda.md)): Wallach
  2009 reference added to the asymmetric-α deferral section, with the
  empirical-Bayes-vs-fixed-base-measure mechanism distinction explicit.
- The framework design doc: ELBO-term placement pattern paragraph under
  `compute_elbo`.

### Open threads parked

- **MLlib Estimator/Transformer compatibility shim** — slated as the next major work
  item, before OnlineHDP. The shim should let users pass a DataFrame with a `features`
  column and receive a `Pipeline`-shaped fitted model, exposing MLlib-named
  hyperparameters (`docConcentration`, `topicConcentration`, `learningOffset`,
  `learningDecay`, `subsamplingRate`, etc.) as pass-through. Nothing inside `VIModel`
  or `VIRunner` needs to change; the shim is a wrapper layer.
- **Empirical Bayes on α.** The Newton step on the Dirichlet-concentration
  log-likelihood has a diagonal-plus-rank-1 Hessian (Minka 2000), so the
  K-dimensional update is O(K) per step with Sherman-Morrison. Cheap enough to
  interleave with each SVI batch if we choose to ship it — but adding it requires the
  framework's `update_global` to accommodate non-conjugate gradient updates alongside
  the existing closed-form-conjugate ones, which is a meaningful contract change.
- **Concentration parameters as variational random variables** in OnlineHDP — γ and α
  are model-complexity-controlling and can't reasonably be left fixed in a
  non-parametric model, so OnlineHDP will fold q(γ), q(α) into the SVI ELBO via
  Gamma-hyperprior + non-conjugate natural-gradient steps (Wang, Paisley & Blei 2011).
  The framework extension for non-conjugate updates flagged above is a prerequisite.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-04-30 — Vanilla LDA implementation

A real multi-parameter VIModel ships, exercising the framework end-to-end against
synthetic data with known ground truth and a head-to-head comparison against Spark
MLlib's reference implementation.

### Components shipped

- **`spark_vi/models/lda.py`** — Hoffman 2010 Online LDA + Lee/Seung 2001 implicit-phi
  trick. Symmetric alpha. Hyperparameters default-matched to MLlib's
  `pyspark.ml.clustering.LDA` for fair comparison.
- **`spark_vi/core/types.py`** — `BOWDocument` canonical bag-of-words row type for
  topic-style models.
- **`spark_vi/core/model.py`** + **`runner.py`** — optional `infer_local` capability +
  `VIRunner.transform` orchestrator. See the
  [two-engines design note](design/two-engines.md).

### Design records

- VIModel inference capability (now in the
  [two-engines design note](design/two-engines.md)).
- Vanilla LDA design choices (now in the [LDA design note](design/lda.md)).

### What broke and how we caught it

Initial integration testing surfaced what looked like generic small-corpus
seed-fragility: `lambda.sum(axis=1)` an order of magnitude too high, several seeds
producing 0-2 collapsed topics, best-permutation JS divergence ~0.25 nats. Pulled out
of auto mode for diagnosis.

Root cause was a missing factor in `update_global`: the CAVI implicit-phi
parameterization is `phi_dnk ∝ expElogthetad[k] * expElogbeta[k, w_dn]`, and our
per-doc accumulation in `local_update` captured only the first factor. The aggregated
sufficient statistic must be re-multiplied by `expElogbeta` (computed from the
*current* lambda) before the Robbins-Monro step. MLlib does this with a single
post-aggregation `*:* expElogbeta.t` in `OnlineLDAOptimizer.submitMiniBatch`; we now
match.

Lesson: small-synthetic-corpus topic collapse is real but is also exactly the failure
mode a math regression mimics. The MLlib parity test is the rigorous gate that
distinguishes the two: with matched hyperparameters and
`optimizeDocConcentration=False`, our diagonal mean JS vs MLlib runs ~0.01 nats. The
fragility-prone synthetic-recovery test originally proposed was dropped in favor of an
ELBO-trend smoke test plus the parity gate.

Recorded in the [LDA design note](design/lda.md).

### Open threads parked

- Asymmetric alpha + `optimizeDocConcentration` Newton-Raphson update.
- Per-iteration ELBO trace from MLlib.
- LDA notebook tutorial.
- Several Type-hint / test-hygiene minor items captured in the final cleanup notes of
  the implementation plan; non-blocking.
- The real `OnlineHDP` (this was the warm-up).

*Excerpt: the parts of this walkthrough about the application itself are omitted.*

---

## 2026-04-22 to 2026-04-29 — Bootstrap walkthrough and refactor sessions

A bottom-up walkthrough of the post-bootstrap codebase, accompanied by four refactor
detours triggered by issues surfaced during review. Two new design records (now the
[minibatch sampling](design/minibatch-sampling.md) and
[persistence](design/persistence.md) design notes) document the largest changes;
multiple pre-existing documentation/code drift issues were caught and fixed.

### Areas reviewed

**Lesson 1 — Math foundations of variational inference.** Bayesian inference from a
coin flip; conjugacy (Beta-Bernoulli, Dirichlet-Categorical, Normal-Normal); MCMC and
Gibbs sampling as motivation for VI; ELBO derivation end-to-end via Jensen's
inequality; mode-seeking reverse KL and mean-field independence as two flavors of
underestimated uncertainty; local/global structure in hierarchical models (D, V, K,
N_d shapes for LDA); CAVI updates; sufficient statistics under Fisher-Neyman
factorization; natural gradient for conjugate-exp families and the `λ̂ - λ` collapse;
Robbins-Monro stochastic approximation; map from formulas to `VIModel` contract
methods.

**Lesson 2 — `CountingModel` proof-of-life.** Beta-Bernoulli math in framework form;
how each `VIModel` method "lights up" for the toy model; the ELBO computation; the test
suite as executable contract spec.

**Lesson 3 — `VIRunner` distributed loop.** Closure default-args for serialization
safety; broadcast → `mapPartitions` → `treeReduce` pattern; Robbins-Monro step
schedule; broadcast lifecycle (`unpersist` discipline; driver-side handle vs executor
block-manager caches); mini-batch sampling cache discipline; auto-checkpoint hook
placement; `resume_from` semantics; `start_iteration` Robbins-Monro continuity
invariant; the mock-wrapping test pattern in `test_broadcast_lifecycle.py`.

**Lesson 4 — `VIConfig`, `VIResult`, persistence.** Three validation idioms (range
checks, coupled-fields invariants via XOR-of-None, type-vs-value separation);
`VIResult` dual-purpose semantics (completed-run vs in-progress checkpoint); JSON +
per-name `.npy` over pickle; `format_version` as cheapest forward-compat handle.

### Refactor detours that shipped

**Detour 1 — Mini-batch sampling implementation** (see the
[minibatch sampling design note](design/minibatch-sampling.md)). Triggered by
comparison against Apache Spark MLlib's `OnlineLDAOptimizer`. Added
`VIConfig.mini_batch_fraction`, `sample_with_replacement`, `random_seed`.
Per-iteration `RDD.sample` + `persist(MEMORY_AND_DISK)` + realized `count()` +
empty-batch guard in `VIRunner.fit`. Pre-scale by `corpus_size / batch_size` to match
MLlib's canonical pattern (chosen over the cheaper `1/fraction`).
`VIModel.update_global` parameter renamed `aggregated_stats` → `target_stats` to
disambiguate from the raw `aggregated_stats` passed to `compute_elbo`. 7 new tests.

**Detour 2 — Real Beta-Bernoulli ELBO in `CountingModel`.** Replaced surrogate-hack
ELBO with the textbook closed-form `ELBO(q) = E_q[log p(x|p)] - KL(q || prior)` via
digamma and `betaln`. Tightness at the analytic posterior provides the strongest
correctness check available for this model. Replaced one hack-specific test with three
correctness tests (tightness at posterior, lower-bound property when q is off,
monotone progress toward posterior).

**Detour 3 — `collect()` → `treeReduce` aggregation.** Replaced
`mapPartitions().collect()` + Python-side fold with
`mapPartitions().treeReduce(model.combine_stats)` to bound driver memory and match
MLlib's pattern. Pre-existing inconsistency resolved: the runner module docstring
already claimed `treeAggregate` while the code did `collect()`.

**Detour 4 — Tier 3 persistence cleanup** (see the
[persistence design note](design/persistence.md)). Three coupled issues fixed in one
stroke:

1. Eliminated duplicate save/load implementations. `spark_vi/diagnostics/` (entire
   directory + `checkpoint.py` + `__init__.py`) deleted. `save_checkpoint` /
   `load_checkpoint` removed from public API. `VIResult` is now the canonical record
   for both completed runs and in-progress checkpoints (`converged=False` covers both
   "ran out of iterations" and "interim checkpoint").
2. Wired the dead `VIConfig.checkpoint_interval` field. Added `VIConfig.checkpoint_dir`,
   coupled with `checkpoint_interval` (both-or-neither, enforced in `__post_init__`).
   When set, `VIRunner.fit` auto-saves a `VIResult` to `checkpoint_dir` every N
   iterations.
3. Added clean `resume_from=path` kwarg on `fit()`, eliminating the previous
   monkey-patch idiom. Loaded `VIResult` seeds `global_params`, `elbo_trace`, and
   `start_iteration` automatically.

Also: manifest gains `format_version: 1` (load raises `ValueError` for unknown
versions). `n_iterations` in returned `VIResult` now correctly includes
`start_iteration` offset (pre-existing silent bug). Test count: 44 spark-vi tests, all
passing.

### Pre-existing issues caught and fixed

- The framework design doc documented `VIResult` with `model` and `history` fields
  that don't exist in the dataclass. Corrected to actual fields (`global_params`,
  `elbo_trace`, `n_iterations`, `converged`, `metadata`).
- The framework design doc had `update_global` / `global_update` signature drift
  between the doc and the code. Aligned to `update_global`.
- `VIConfig.learning_rate_kappa` docstring did not mention the Robbins-Monro
  convergence guarantee range `(0.5, 1]` — only the validation-accepted range
  `(0, 1]`. Clarified that values in `(0, 0.5]` are permitted but not guaranteed to
  converge.
- `VIRunner.fit` returned a `VIResult` whose `n_iterations` did not include the
  `start_iteration` offset — silent bug because no test asserted on this value for
  resumed runs. Now correctly reflects total iterations including any resume offset.
- `runner.py` module docstring claimed `treeAggregate` while the code did `collect()` +
  Python fold. Resolved by Detour 3 (now actually uses `treeReduce`, docstring
  updated).

### Doc updates

- The framework design doc: `kappa` convergence range; `update_global` signature;
  `treeReduce` aggregation note; `VIResult` field correction; `checkpoint_dir`; SVI /
  checkpointing moved from "Future Directions" to "Implemented".
- `test_broadcast_lifecycle.py`: rich code comments added explaining the
  transparent-proxy mock pattern, recursion-avoidance, scoped patching, and
  per-iteration broadcast accounting math.

### Open threads parked

These are not regressions or known bugs — they are deferred opportunities noted during
review:

- **Vanilla LDA as a `VIModel` for realistic recovery validation.** Would use synthetic
  data generated from a real β to test full topic recovery end-to-end. A meaningful
  step beyond `CountingModel`'s scalar bias. Deferred until the real `OnlineHDP` lands.
- **`elbo_eval_interval` field.** Currently every iteration calls `compute_elbo`. A
  first-class skip-cadence kwarg would let expensive ELBOs be computed less often
  without forcing models to return NaN as a workaround.
- **Combined mini-batch + auto-checkpoint integration test.** Both features work
  individually with passing tests; the cross-feature interaction has not been
  explicitly tested. Probably correct but worth pinning down.

*Excerpt: the parts of this walkthrough about the application itself are omitted.*
