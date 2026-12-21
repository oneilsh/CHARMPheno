# AGENTS.md

Orientation for LLM-based coding agents working on CHARMPheno, and the
**overview of record** for the repo's conventions. Humans can read it too; it is
not a user-facing README. It is loaded into every session via `CLAUDE.md`
(`@AGENTS.md`), so the top sections are the fast on-ramp and the rest is
pointer-heavy for as-needed lookup.

---

## Start here

CHARMPheno is interpretable computational phenotyping over All of Us OMOP EHR:
gated LDA / prediction-constrained (PC) topic models fit with Bayesian
variational inference, distributed on Spark/Dataproc. Three layers:

- `spark-vi/` — the domain-agnostic VI framework (`VIModel`, `VIRunner`,
  `OnlineHDP`). Never imports `charmpheno`.
  **Vendored since 2026-12-01:** spark-vi is developed in the open at
  github.com/oneilsh/spark-vi (issues, pull requests, releases; JOSS counts that
  public record). `spark-vi/` here is a copy pinned to one public commit
  (`spark-vi/VENDORED_FROM`), refreshed with `scripts/pull_spark_vi.py`. **Do not edit
  `spark-vi/` in place:** change it upstream on a `claude/...` branch with a pull
  request, then pull. A pull that changes `spark_vi/dag/ops.py` is a cache drop.
- `charmpheno/` — the clinical specialization (OMOP semantics, concept vocab,
  export, metrics). May depend on `spark-vi`; the reverse is forbidden.
  **Vendored since 2026-12-15:** `charmpheno/aou_mondo/` is the Mondo -> OMOP mapping
  from github.com/oneilsh/aou-on-mondo, pinned to one commit
  (`charmpheno/aou_mondo/VENDORED_FROM`), refreshed with `scripts/pull_aou_mondo.py`. It
  ships inside `charmpheno.zip`. **Do not edit it in place:** change it in aou-on-mondo
  and pull. The DAG-gated labels key their caches on its identity tuple and commit, so
  a pull that changes either is a cache drop (plan
  `docs/superpowers/plans/2026-12-15-aou-mondo-labels-plan.md`).
- `analysis/cloud/` — the runnable Dataproc drivers (fit, readout, diagnostics)
  and their `Makefile`.

**Where the active line of work lives — read this before reading code.** The
current experiment, its design, and its results are the newest entries in:

- `docs/experiments/NNNN-*.md` — the experiment log (what was run, why, results).
- `docs/superpowers/specs/` and `docs/superpowers/plans/` — the normative spec
  and build plan for in-flight work.
- `docs/reports/` — analyses and scouting notes feeding decisions.

Orient from those, then the code. The active development branch is named in
**Cluster practices** below.

## Operational invariants you can break *silently*

These are the mistakes that don't fail loudly — they corrupt caches, leak data,
or ship wrong numbers. Read before editing anything under `charmpheno/omop/` or
the label-DAG / assembler modules.

### The cache-key landmine (source-hashed modules)

**Bundle, corpus, and covariate** cache keys fold in the **source hash of whole
modules** (`cohort_defs_version()` over `cohorts.py` and `corpus_code_version()`
over the loaders/tokens/BOW prep, folded into all three keys in
`_case_finding_cache.py` / `_corpus_cache.py` / `_covariates_cache.py`;
`_module_source_hash` over the assembler and label-DAG modules). Editing one
**silently invalidates every bundle/corpus/covariate cache key, or poisons a
cache under a byte-identical key** — a wrong-results hazard, not merely a rebuild
cost. Several of those keys also carry **byte-pinned tripwire hashes** in
`tests/scripts/test_case_finding_cache_mondo.py` (45 tests).

**NOT everything is invalidated (mechanism-verified, do not overstate):** the
**conversion sidecar** is keyed *independently* — `conversion_sidecar_key`
(`conversion_sidecar.py`) folds only its own module source + `(cdr,
person_mod, DAG identity, code_map)`, deliberately **not** `cohort_defs_version`
— so an assembler/cohorts edit does NOT orphan it (its docstring: "a bundle-key
move does not orphan the sidecar"). Editing `conversion_sidecar.py` itself DOES
move the sidecar key (last: WP11 of the DAG-gated user-API plan, 2026-11-02;
the sidecar also moves when `MONDO_NATIVE_VERSION` is bumped, through its
code-map identity). The raw Mondo ontology download
(keyed by `mondo_version`) likewise survives. So a source-hashed edit rebuilds
the bundle/corpus/covariates but leaves the expensive sidecar a HIT.

**Treat as source-hashed / do-not-edit-casually:**
`charmpheno/charmpheno/omop/{cohorts,multi_domain,case_finding_assembly,condition_dag,bigquery,measurement_tokens,topic_prep,gene_tokens}.py`;
`charmpheno/charmpheno/mondo/{native_dag,omop_mapping,ontology,bundle_assembly}.py`;
`spark-vi/spark_vi/dag/ops.py` (folds into the Mondo keys). Since spec 2026-10-30 the
bundle carries the whole label DAG and per-document attested node ids, so the node
set, the engine layout (`spark_vi/dag/layout.py`, no longer folded) and the dense
readout targets are not bundle inputs. The **authoritative check** is that tripwire
suite passing byte-identical.

**A module that shapes the corpus must be folded in.** If you add one (a new
loader, a new tokenizer), fold its source hash into the keys in the same commit;
otherwise an edit there serves a stale bundle under an unchanged key. The last
gap of this kind (`bigquery` / `measurement_tokens` / `topic_prep`) was closed
with ADR 0051 step 3.

**Cost, in practice:** caches live on HDFS and clusters are recreated near-daily,
so a key move costs little beyond the rebuild a fresh cluster pays anyway. The
discipline that matters is correctness: re-pin the tripwires in the same commit,
and after a refactor-only hashed edit check that a `--bundle-only` rebuild
reproduces the corpus counts in the previous run's `bundle_meta.json`.

- **Driver-owned files are free to edit:** `analysis/cloud/{dag_gated_fit,
  dag_gated_readout,framings,differential,doc_key,readout_dag,prevalence_check,topic_npmi,
  inspect_topics}.py`,
  `scripts/run_experiment.py`, the `Makefile`, tests. Prefer solving at a driver
  **seam** (the `attested_provider` / injection-parameter pattern) over editing
  a hashed module.
- Editing a hashed module is a **deliberate, announced, full cache-drop** in ONE
  commit that re-pins the tripwire hashes and names the drop. Never incidental.
- **`--py-files` rule:** any module whose functions run executor-side (UDFs,
  `mapPartitions`) must be on `--py-files` in **every** submit path that can
  trigger it, or executors hit `ModuleNotFoundError`.
- **ADR 0047 closure doctrine:** nothing array-shaped rides a task closure;
  `treeAggregate` zeros are None-sentinel. Study `charmpheno/charmpheno/readout/spark.py`'s
  `SparkStatsFn` before touching the distributed paths.

### Egress floor (All of Us)

Aggregate outputs respect the disclosure floor: **any cell < 20 is not
disclosable** (one constant, `charmpheno.egress.EGRESS_FLOOR`). Per-node / per-cell tables stay workspace-internal; committed
reports and log banners carry pooled figures and counts-of-nodes only. **Never
commit patient-level data** to the tree under any circumstances (see Data and
repo hygiene).

## Cluster practices

Cluster runs happen on the user's Dataproc cluster, checked out at
`~/repos/CHARMPheno`. Two facts govern every cluster command:

1. **A fresh cluster clones on `main`.** A bare `make …` there runs stale code or
   fails "No rule to make target", and a plain `git pull origin <branch>` from
   `main` fails on divergent branches. So **every command handed to the user for
   the cluster MUST carry this preamble** (it creates a tracking branch on a
   fresh clone and fast-forwards an existing one):

   ```bash
   cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
   ```

   Then the real command on the next line(s), e.g.:

   ```bash
   cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
   make -C analysis/cloud inspect-topics ID=163 RESOLVE_NAMES=1 INSPECT_ARGS="--profile-census --own-codes"
   ```

   - The active development branch is currently **`claude/dismech-ribbon`**.
     Update the name here when it changes.
   - `git pull --ff-only` fast-forwards or refuses — never merges or destroys
     local state. The cluster is a pure runner; a refusal means something
     unexpected, so surface it rather than papering over with `reset --hard`.
   - This applies ONLY to commands the user runs on the cluster. Commands run in
     the session's own working copy do not need it.

   - **Nothing durable goes in `~` or `/tmp` on the cluster** — both are wiped
     with every cluster restart. Logs, `nohup` output, and any file a human
     will read later go in the RUN DIR under the workspace `runs/` disk (which
     survives restarts). The fit driver tees to `<run>/driver_log.md` and the
     re-readout to `<run>/readout_log.md` by themselves; a shell wrapper's own
     output should be redirected there too (e.g. `> "$RUN"/sweep_log.md`).

2. **Caches on HDFS are cluster-local and ephemeral.** Bundle, corpus, and
   sidecar caches default to `hdfs://…`, which dies with the cluster — a fresh
   cluster has empty HDFS and must rebuild. Expensive artifacts (the sidecar,
   the bundle) therefore rebuild per cluster unless pointed at a **persistent,
   in-boundary GCS bucket** (`DGR_SIDECAR_URI` / `DGR_CACHE_URI`).
   Do not guess bucket names — the Makefile defaults may be stale; ask the user
   for the current in-boundary staging bucket before writing to GCS.
   Right-size the master for the driver-collect wall of record runs, not just
   the smoke: **n2-standard-8 master (32 GB) and 8+ non-preemptible n2-standard-4
   workers** (handoff 2026-08-31). The default n2-standard-2 master (8 GB, ~2 GB
   free after the cluster's own services) OOM-kills every bundle rebuild (exit
   137) at any driver-heap setting — seen 2026-09-04 and again 2026-10-05.

## Read these before suggesting architectural changes

The architectural vision lives in [`docs/architecture/`](docs/architecture/):
- `TOPIC_STATE_MODELING.md` — research design for phenotype discovery.
- `SPARK_VI_FRAMEWORK.md` — framework design (VIRunner, VIModel contract).
- `RISKS_AND_MITIGATIONS.md` — known risks, constraints, deployment notes.
- `LABEL_RULES.md` — what a case-finding row is and what it may see (index,
  windows, split, strip, gate, incident evaluation, egress floor).

External references for the Online HDP port:
- Wang, Paisley & Blei 2011, "Online Variational Inference for the
  Hierarchical Dirichlet Process" (AISTATS) — primary algorithmic reference.
- Teh, Jordan, Beal & Blei 2006, "Hierarchical Dirichlet Processes" (JASA) —
  the underlying nonparametric model.
- Hoffman, Blei, Wang & Paisley 2013, "Stochastic Variational Inference"
  (JMLR) — general SVI framework these models live in.
- Spark MLlib `OnlineLDAOptimizer` — the distribute-the-E-step pattern to
  emulate.
- intel-spark TopicModeling, https://github.com/intel-spark/TopicModeling —
  existing Scala port of Wang/Paisley/Blei 2011 to Spark; consult for layout
  and reference outputs, but its `chunk.collect()` driver-side E-step is the
  anti-pattern we explicitly diverge from.

## Wording: name things precisely

This project uses many vocabularies, and loose words make it hard to follow, for
readers and for the maintainer. This applies to docs, reports, comments, commit
messages and chat:

- **Don't write "own code(s)", "a term's own ...", or "owns".** Name the relation:
  "a code in the Mondo label's cross-references (`same_as`)", "the ICD-10-CM code
  that Mondo lists for this label".
- **Don't write a bare "term".** Say which kind:
  - "Mondo label" for a Mondo disease class used as a label;
  - "HPO phenotype" for an HPO class;
  - "OHDSI standard concept" for an OMOP standard concept;
  - "source code" for the code as recorded (usually ICD-10-CM).
- **Say which vocabulary a code is from** (ICD-10-CM, SNOMED, HPO), and whether it is
  a source code or an OHDSI standard concept.
- **Don't invent shorthand.** If a short name is needed, define it once where it is
  first used.

## Rendering: agent chat output is plain text

Agent responses render as plain text in this user's IDE. **LaTeX does not
render** — do not write `$\lambda$`, `$\sum_k$`, `\begin{equation}`, etc. in
chat. Use plain Greek letters (λ, γ, α, θ, β) and ASCII math (`E[log β]`,
`sum_k`, `phi_dnk`) instead. Markdown, code fences, and clickable
`[text](path)` links DO render and should be used. (LaTeX inside
`docs/architecture/*.md` files is fine — it renders when those files are
viewed in a Markdown previewer.)

## Understanding is a first-class deliverable

**Codebase organization** and math-heavy code are both expected to be legible.

- Top-level README and this file name the major boundaries. Each package and
  top-level subpackage carries a short README or `__init__.py` docstring
  answering: what lives here, what depends on it, what it depends on.
- ADRs in `docs/decisions/` record the *why* of significant organizational
  choices. New decisions get new ADRs; later refactors supersede earlier ADRs
  by name.
- **Refactors are expected.** As the project evolves, module boundaries and
  interfaces will change. Refactors are recorded in ADRs, not treated as
  exceptional events.
- Docstrings for non-obvious math explain *why* the formula takes its shape,
  not just what it computes. Derivations link to anchored sections in
  `docs/architecture/` rather than being duplicated.
- `notebooks/tutorials/NN_<concept>.ipynb` builds intuition for concepts a
  reader has to understand to maintain the code. Output-stripped on commit.
- Before implementing a non-obvious math function, write the docstring's
  "why" first. If it can't be explained, the implementation pauses until
  it can.

## Project layout and boundaries

- `spark-vi/` is a pure-Python, domain-agnostic framework.
  - Public API: `spark_vi.core.{VIModel, VIRunner, LocalRunner, VIConfig, VIResult}`
    (two engines, one model contract: ADR 0051).
  - Ships generic topic models (`spark_vi.models.topic`: LDA, HDP, STM,
    DAG-gated LDA), their MLlib shims, label-DAG node-set learning
    (`spark_vi.dag`) and topic evaluation (`spark_vi.eval.topic`). The per-node
    readout moved to charmpheno (ADR 0054), ahead of publishing spark-vi on its own
    (`docs/reports/2026-11-24-spark-vi-split-scoping.md`).
  - **Must never import `charmpheno`** or clinical / OMOP / BigQuery code.
- `charmpheno/` is the clinical specialization.
  - Owns the per-node readout (`charmpheno.readout`: heads over any feature column,
    Spark and local backends, the `DagHeads` MLlib stages in `readout.mllib`) and
    the exact ranking metrics (`charmpheno.evaluate.metrics`), ADR 0054.
  - Wraps `spark_vi.models.OnlineHDP` with OMOP semantics, concept vocab,
    downstream export, recovery-vs-ground-truth metrics.
  - May depend on `spark-vi`; the reverse is forbidden.
- `analysis/` holds runnable end-to-end scripts (thin). `analysis/cloud/` is the
  Dataproc drivers + `Makefile`; `scripts/run_experiment.py` is the fit entry.
- `notebooks/` holds thin drivers that import from `analysis/` or packages.
  Algorithms never live in notebook cells.

## Packaging invariants

- Both packages must stay **pure-Python, flat-layout** so `make zip` produces
  a `--py-files`-compatible archive for Spark executors.
- No C extensions. No build-time code generation. No conditional imports
  requiring non-standard dependencies at import time.
- Dual delivery: `make build` (wheel + sdist) AND `make zip` (flat archive).
  Both targets must stay green on every commit touching the packages.

## Data and repo hygiene

- `data/` is globally gitignored. Committed sample data lives only under
  `tests/*/data/` and is capped at ~50 rows per file.
- `.pre-commit-config.yaml` enforces: nbstripout, max-file-size (1 MB),
  no `.parquet` / `.csv` / `.feather` / `.arrow` / `.npz` files outside
  `tests/*/data/` or `docs/`. Run `make precommit-install` once per clone
  to install the hooks and the nbstripout git clean filter (so notebook
  outputs strip at `git add` time, not at commit time).
- Work with clinical data only in its approved environment; do not check
  patient-level data into the working tree under any circumstances. Aggregate
  outputs respect the egress floor (Operational invariants).

## The `docs/` map

Every non-obvious choice or observation leaves a durable, numbered artifact in
`docs/` — the discipline is spelled out in
[`docs/META_process.md`](docs/META_process.md). The systems, and their indexes:

- [`docs/decisions/`](docs/decisions/) — **ADRs**: forward-looking architectural
  *decisions* (why X over Y). ~200 words each; supersession named, never
  overwritten. Index + skeleton in its README.
- [`docs/insights/`](docs/insights/) — **Insights**: backward-looking empirical
  *observations* from runs (failure modes, which diagnostics discriminate,
  hypotheses that did/didn't survive). Name the setting that produced each.
  Index + format in its README.
- [`docs/experiments/`](docs/experiments/) — **Experiment log**: one dated,
  numbered doc per experiment (front matter + run log + results). Status
  lifecycle and index in its README.
- [`docs/superpowers/`](docs/superpowers/) — **Specs & plans**: `specs/` hold
  the normative design (definitions, requirements) for a body of work; `plans/`
  hold the work-package build plan that implements a spec. The
  audit → spec → plan → experiment → report flow is described in its README.
- [`docs/reports/`](docs/reports/) — analyses, scouting notes, and audits that
  feed decisions but are not themselves experiments (dated, not numbered).
- [`docs/architecture/`](docs/architecture/) — the living architectural vision
  (above). If a change contradicts these, update the section in the same commit
  or write an ADR recording the departure. Never silently diverge.
- [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md) — the audit trail of **human sign-off**:
  one dated entry (newest first) per walkthrough in which an agent walks the
  maintainer through the code and the maintainer approves it (`docs/META_process.md`
  §4). **An agent never adds an entry on its own** — not after building, testing,
  self-reviewing or running review sub-agents; those records belong in the experiment
  doc, a report, or the commit message. Write an entry only during or at the end of a
  maintainer-led walkthrough: areas reviewed, what shipped as in-line detours,
  pre-existing issues caught, threads parked. Impersonal and project-scoped.
  **A walkthrough of spark-vi code is logged upstream**, in spark-vi's own
  `docs/review-log.md` (via a pull request there), not here; a session covering both
  repositories gets an entry in each, each for its own code.

## Testing expectations

Three tiers, selected by marker. Run from the repo root (the root poetry env has
pyspark and scikit-learn; the package-local envs may not):

| tier | command | what | wall |
|---|---|---|---|
| unit | `make test` | everything not `slow`/`cluster`: pure numpy/Python | seconds |
| integration | `make test-all` | + `@pytest.mark.slow`: local Spark, simulator fits, agreement tests | ~2 h (spark-vi ~1.5 h, of which `test_gated_lda.py` ~35 min; drivers ~12 min; charmpheno ~3 min) |
| cluster | `make test-cluster` | `@pytest.mark.cluster`, needs Dataproc | manual |

One suite directly: `PYTHONPATH=.:spark-vi:charmpheno poetry run pytest <path> -p no:randomly`
(add `-m ""` to include its slow cases).

**What is slow.** Any test that requests the `spark` fixture is marked `slow`
automatically (a `pytest_collection_modifyitems` hook in each conftest that defines
the fixture), so a new Spark test never lands in the unit tier by accident. A
pure-numpy test that takes more than ~0.3 s (a recovery fit, a simulator sweep)
gets `@pytest.mark.slow` explicitly. The unit tier's budget is ~10 s per package;
if it grows past that, find the new slow test (`--durations=20`) and mark it.

**When to run what.**
- **Every edit loop:** `make test`, or the one unit file you are changing. Cheap
  enough to run constantly.
- **Before every commit:** `make test`, plus the slow tests of the files the change
  touches (`pytest <file> -m ""`). A change to `spark_vi.core`
  or a model's `local_update`/`update_global` also runs that package's slow tier
  (`make -C spark-vi test-all` equivalent: `pytest spark-vi/tests -m "not cluster"`),
  because the Spark-vs-local agreement tests and the full-batch gate
  (`test_vi_runner_full_batch_matches_local_variational_em`) live there. Run it in the
  background with a long timeout; it outlives a 30-minute tool limit. A change to
  `charmpheno.readout` / `charmpheno.evaluate.metrics` runs charmpheno's slow tier
  (`pytest charmpheno/tests -m "not cluster"`), where the readout's Spark-vs-local
  agreement tests now live.
- **Before handing a cluster command to the user, and at the end of a multi-commit
  piece of work:** `make test-all`. A cluster run costs hours; a local Spark
  failure caught first costs minutes.
- **After editing a hashed module:** the tripwire suite
  (`tests/scripts/test_case_finding_cache_mondo.py`) must pass byte-identical, in
  the same commit.

Some driver-suite failures are pre-existing/environmental (e.g. `charmpheno.omop`
import errors inside PySpark UDF workers) — baseline with `git stash` first; the
obligation is no NEW failures (compare by test id).

## When you finish a change

Before declaring work complete:
- Tests pass at the tier the change needs (Testing expectations, above).
- Relevant `docs/architecture/*.md` section updated if the change was
  architectural, or an ADR records the exception. A run that surfaced something
  gets an experiment/insight/report entry.
- Docstrings for new math functions explain *why*, not just *what*.
- No data files, secrets, or large binaries staged; no patient-level data;
  aggregate outputs within the egress floor.

## End-of-milestone protocol (context hygiene)

Context fills fast in this repo (long docs, big diffs, cluster logs), and the
maintainer often steps away between rounds with idle compaction off. Make
checkpoints routine, never a surprise.

**When:** after a significant unit of work: a work package done, a test suite
green, a cluster run recorded, a spec or plan written, or before a pause.

1. **Rewrite `STATE.md`** (repo root). Overwrite it; don't append. Keep it
   **under ~60 lines**. It is a pointer file, not a second record. Durable content
   belongs in its usual home: decisions in the plan or an ADR, findings in the
   experiment doc, the long map in a `docs/reports/` handoff. `STATE.md` holds:
   - the active spec / plan / experiment (links), and which work package is next;
   - decisions made this round, and approaches rejected, one line each with why;
   - edge cases or traps found (one line each, pointing to where they're written up);
   - files modified this round, and the last pushed commit;
   - anything running on the cluster: its run directory and how to check it;
   - **the exact next step**: the command or first edit, so a fresh session can
     start from `STATE.md` alone.
2. **Commit and push `STATE.md`** with the work, so it survives the container.
3. **End the response with:** "Good checkpoint to run `/compact` (or `/clear` if
   moving to a new task)." After a `/clear`, the next session starts by reading
   `STATE.md`.

To save context between checkpoints:
- grep, or read line ranges, rather than whole files;
- don't re-read a file you just wrote;
- ask the maintainer for the tail of a log, not the whole log.
