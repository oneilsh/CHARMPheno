# spark-vi: A PySpark Framework for Distributed Variational Inference

## Table of Contents

- [Executive Summary](#executive-summary)
- [Background & Motivation](#background--motivation)
  - [The Distributed VI Pattern](#the-distributed-vi-pattern)
  - [Why a Framework](#why-a-framework)
  - [Design Philosophy](#design-philosophy)
- [Framework Architecture](#framework-architecture)
  - [Core Computational Pattern](#core-computational-pattern)
  - [The VIModel Base Class](#the-vimodel-base-class)
  - [Data Contract: User-Facing vs. Internal](#data-contract-user-facing-vs-internal)
  - [The VIRunner](#the-virunner)
  - [The LocalRunner (in-memory engine)](#the-localrunner-in-memory-engine)
  - [The readout (`charmpheno.readout`, formerly `spark_vi.readout`)](#the-readout-charmphenoreadout-formerly-spark_vireadout)
  - [VIConfig](#viconfig)
  - [VIResult and Model Export](#viresult-and-model-export)
- [Notebook Diagnostics and Output](#notebook-diagnostics-and-output)
  - [Live Training Display](#live-training-display)
  - [Batch Mode](#batch-mode)
  - [Model-Level Display](#model-level-display)
- [Pre-Built Models](#pre-built-models)
  - [Online HDP (Topic Model)](#online-hdp-topic-model)
  - [Sparse OU Estimator (Continuous-Time Dynamics)](#sparse-ou-estimator-continuous-time-dynamics)
  - [Third Model (TBD)](#third-model-tbd)
- [Data Sources: BigQuery](#data-sources-bigquery)
- [Project Structure](#project-structure)
- [Tooling and Development](#tooling-and-development)
- [Design Decisions](#design-decisions)
- [Future Directions](#future-directions)
- [References](#references)

---

## Executive Summary

**spark-vi** is a PySpark-native framework for distributed variational inference on
large datasets. Model authors subclass a simple base class and implement the
model-specific math — local variational updates, sufficient statistics, and global
parameter updates. The framework handles all Spark orchestration, training loop
management, convergence diagnostics, and notebook-first visualization.

The framework ships with pre-built models for clinical data analysis — an Online
Hierarchical Dirichlet Process for phenotype discovery and a Sparse
Ornstein-Uhlenbeck estimator for continuous-time dynamics — but the abstractions are
general-purpose and accommodate any model that fits the distributed VI pattern.

```mermaid
graph LR
    A(["User DataFrame<br/>long format"]) --> B(["Model.prepare_data<br/>reshape & validate"])
    B --> C(["VIRunner.fit<br/>distributed VI loop"])
    C --> D(["VIResult"])
    D --> E(["Notebook Display<br/>_repr_html_"])
    D --> F(["Model Export<br/>JSON + .npy"])
    D --> G(["Downstream Use<br/>transform / simulate / forecast"])

    style A fill:#e8d4f0,stroke:#7b2d8e,stroke-width:2px
    style B fill:#fff3cd,stroke:#d4a017,stroke-width:2px
    style C fill:#fff3cd,stroke:#d4a017,stroke-width:2px
    style D fill:#d4edda,stroke:#28a745,stroke-width:2px
    style E fill:#cce5ff,stroke:#0069d9,stroke-width:2px
    style F fill:#cce5ff,stroke:#0069d9,stroke-width:2px
    style G fill:#cce5ff,stroke:#0069d9,stroke-width:2px
```

**Key properties:**

- **Simple contract.** Three methods define a model. Everything else is duck-typed.
- **PySpark-native.** NumPy/SciPy on workers, Spark for orchestration. No JVM code,
  no special cluster permissions.
- **Notebook-first.** Live training diagnostics, rich HTML display for fitted models,
  matplotlib plotting. Explicit batch mode for submitted jobs.
- **Privacy-friendly export.** Fitted models contain only population-level parameters
  (no patient data) and serialize to human-inspectable JSON + NumPy arrays.

---

## Background & Motivation

### The Distributed VI Pattern

Variational inference for Bayesian models with conditionally conjugate or
gradient-amenable structure decomposes into a natural distributed pattern:

```mermaid
graph LR
    subgraph CLUSTER ["Spark Cluster"]
        direction LR
        G(["Global<br/>Parameters"]) -->|broadcast| W1(["Worker 1<br/>local step"])
        G -->|broadcast| W2(["Worker 2<br/>local step"])
        G -->|broadcast| WN(["Worker N<br/>local step"])
        W1 -->|summary stats| AG(["Aggregate<br/>global step"])
        W2 -->|summary stats| AG
        WN -->|summary stats| AG
        AG -->|iterate| G
    end

    AG -->|converged| EX(["Export"])
    EX --> MH(["Model Hosting<br/>Service"])
    EX --> PH(["On-Device<br/>Inference"])

    style G fill:#fff3cd,stroke:#d4a017,stroke-width:2px
    style AG fill:#fff3cd,stroke:#d4a017,stroke-width:2px
    style W1 fill:#e8d4f0,stroke:#7b2d8e,stroke-width:1px
    style W2 fill:#e8d4f0,stroke:#7b2d8e,stroke-width:1px
    style WN fill:#e8d4f0,stroke:#7b2d8e,stroke-width:1px
    style EX fill:#d4edda,stroke:#28a745,stroke-width:2px
    style MH fill:#cce5ff,stroke:#0069d9,stroke-width:2px
    style PH fill:#cce5ff,stroke:#0069d9,stroke-width:2px
```

Each iteration:

1. **Broadcast** global variational parameters to all workers
2. **Local update** — each worker runs variational E-step on its data partition,
   conditioned on global parameters, producing sufficient statistics
3. **Aggregate** — sufficient statistics are summed across workers via `treeAggregate`
4. **Global update** — driver updates global variational parameters from aggregated
   statistics

This is Spark MLlib's pattern for Online LDA (Hoffman et al., 2010), and it
generalizes far beyond topic models. Any model where:

- The local variational update depends only on local data + global parameters
- The information needed from local updates can be summarized as additive sufficient
  statistics

...fits this pattern. This includes most models in the exponential family with
conjugate priors, and extends to non-conjugate models via gradient-based updates
(where "sufficient statistics" become gradient contributions).

### Why a Framework

The two-stage clinical modeling pipeline described in this project's
[research design](TOPIC_STATE_MODELING.md) — Online HDP for phenotype discovery, Sparse OU
for continuous-time dynamics — both follow this exact pattern. The realization that
two very different models (discrete bag-of-words vs. continuous time series, closed-form
vs. gradient-based) share the same computational skeleton motivates a general framework.

The viability of this pattern at scale is already demonstrated by existing
implementations: Spark MLlib's `OnlineLDAOptimizer` uses exactly this
broadcast→mapPartitions→treeAggregate loop for LDA topic modeling, and the
intel-spark TopicModeling project implements Online HDP in Scala using the same
distribution strategy. Our contribution is not inventing the pattern, but
recognizing its generality and providing a framework that makes it accessible for
arbitrary Bayesian models in pure PySpark.

Rather than implementing each model's Spark orchestration from scratch, we factor out
the common infrastructure:

| Concern | Framework handles | Model author handles |
|---|---|---|
| Spark broadcast/aggregate | Yes | No |
| Partition data management | Yes | No |
| Training loop & convergence | Yes | No |
| Learning rate scheduling | Yes | No |
| Notebook diagnostics | Yes | No |
| Model export/serialization | Yes | No |
| Local variational updates | No | Yes |
| Global parameter updates | No | Yes |
| Sufficient statistics shape | No | Yes |
| Model-specific methods | No | Yes |

### Design Philosophy

**PyTorch-style duck typing.** The framework defines a minimal required contract (three
methods). Everything beyond that — `transform`, `simulate`, `forecast`,
`interaction_graph`, custom plotting — is just methods on your class. If it exists,
call it. No registration, no capabilities dict.

**Notebook-first, batch-capable.** The primary interface is Jupyter/Databricks
notebooks with live diagnostics. Batch mode is explicitly opted into, not auto-detected.

**PySpark-native.** Runs anywhere you can submit a PySpark job. NumPy and SciPy on
workers. No custom JVM code, no special cluster permissions.

**YAGNI.** The base class contract is deliberately minimal. We start with three models
and let real usage reveal what abstractions are needed, rather than designing a
sophisticated type hierarchy up front.

---

## Framework Architecture

### Core Computational Pattern

Each training iteration executes:

$$
\lambda^{(t+1)} = (1 - \rho_t)\,\lambda^{(t)} + \rho_t\;\hat{\lambda}\!\left(\sum_{p=1}^{P} s_p\right)
$$

where $\lambda^{(t)}$ are global variational parameters at iteration $t$,
$\rho_t$ is the learning rate, $s_p$ are sufficient statistics from partition $p$,
and $\hat{\lambda}$ is the natural gradient update. The summation over partitions is
computed via `treeAggregate`.

### The VIModel Base Class

Model authors subclass `VIModel` and implement:

**Required methods:**

- **`data_schema() -> dict`** — Declares the internal data format. Column names and
  types the framework will provide to `local_update`.

- **`initialize_global(data_summary: dict) -> dict[str, np.ndarray]`** — Called once
  before training. `data_summary` contains lightweight metadata computed in a pre-pass
  (vocabulary size, feature dimensions, observation count, etc.). Returns initial
  global variational parameters as a dict of NumPy arrays.

- **`local_update(partition_data, global_params) -> dict[str, np.ndarray]`** — Called
  on each worker partition each iteration. Receives a chunk of data and the current
  broadcast global parameters. Returns sufficient statistics as a dict of NumPy arrays.
  Whatever happens inside — one pass, iterative loop, local optimization — is the model
  author's business.

- **`update_global(global_params, target_stats, learning_rate) -> dict[str, np.ndarray]`** —
  Called on the driver after aggregation. Receives the current global parameters, the
  pre-scaled target sufficient statistics, and the Robbins-Monro learning rate.
  Returns updated global parameters. The `target_stats` dict is the natural-gradient
  target — a model should compute `lambda_hat = prior_natural_params + target_stats`
  and interpolate against `global_params` via `learning_rate`. When the runner is in
  mini-batch mode it has multiplied the raw aggregated stats by `corpus_size /
  batch_size` so this same arithmetic produces an unbiased corpus-equivalent estimate;
  in full-batch mode `target_stats` equals the raw aggregated stats. Models do not
  need to know which mode is active.

**Optional methods:**

- **`compute_elbo(global_params, aggregated_stats) -> float`** — If overridden, the
  framework records this each iteration for ELBO-based convergence monitoring. The
  `aggregated_stats` here are the *raw* aggregated sufficient statistics (not pre-scaled
  to a corpus-level target), suitable for ELBO terms representing observed evidence.
  Default returns NaN, which callers treat as "ELBO not available."

  **ELBO-term placement pattern.** When an ELBO term depends on per-record local
  state (γ_d, per-doc normalizers, sample-level expectations) that is already in scope
  inside `local_update`, accumulate the term *there* as a scalar entry in the returned
  suff-stats dict; the runner sums it across partitions via `combine_stats` and
  `compute_elbo` just reads the scalar back out. Re-deriving such a term inside
  `compute_elbo` would force you to either re-run the local E-step or stash per-record
  state into a corpus-sized array. `compute_elbo` is the right home only for terms that
  depend on `global_params` alone (typically global Dirichlet/Gaussian KL terms), which
  are cheap to evaluate once on the driver. See `OnlineLDA` for a worked example.

- **`combine_stats(stats_a, stats_b) -> dict[str, np.ndarray]`** — Override if
  sufficient statistics don't aggregate by elementwise addition. Default: sum all
  arrays in the dict.

- **`prepare_data(df, **kwargs) -> DataFrame`** — For pre-built models, reshapes a
  user-friendly long-format DataFrame into the internal format. Custom model authors
  can skip this and provide data in internal format directly.

- `infer_local(row, global_params)` (optional) — per-row variational
  posterior under fixed global params. Models with local latent variables
  (LDA, HDP) override this; models without (CountingModel) leave it
  unimplemented. Default raises `NotImplementedError`. Must be a pure
  function of `(row, global_params)`. See [ADR 0007](../decisions/0007-vimodel-inference-capability.md).

**Example — Online HDP implementation sketch:**

Live signature lives in [`spark-vi/spark_vi/models/topic/online_hdp.py`](../../spark-vi/spark_vi/models/topic/online_hdp.py); refer there for the actual ctor and full method signatures.

```python
class OnlineHDP(VIModel):
    def __init__(
        self,
        T: int,                  # corpus-level truncation (paper's K)
        K: int,                  # doc-level truncation (paper's T)
        vocab_size: int,
        *,
        alpha: float = 1.0,      # doc-stick concentration (paper's α0)
        gamma: float = 1.0,      # corpus-stick concentration
        eta: float = 0.01,       # topic-Dirichlet concentration
        # plus init / CAVI knobs — see the live signature.
    ):
        ...

    def initialize_global(self, data_summary):
        # Returns {"lambda": (T,V), "u": (T-1,), "v": (T-1,)}.
        ...

    def local_update(self, partition_data, global_params):
        # Per-doc CAVI: phi (Wt,K), var_phi (K,T), a/b (K-1,)
        # Returns lambda_stats, var_phi_sum_stats, doc-ELBO scalars.
        ...

    def update_global(self, global_params, target_stats, learning_rate):
        # Natural-gradient SVI on (λ, u, v).
        ...

    def infer_local(self, row, global_params):
        # Frozen-globals doc-CAVI; returns θ for downstream Stage-2.
        ...
```

### Data Contract: User-Facing vs. Internal

The data pipeline has two layers:

```mermaid
graph LR
    A(["User DataFrame<br/>(long format)"]) -->|"model.prepare_data(df, doc_col=..., word_col=...)"| B(["Internal DataFrame<br/>(matches data_schema)"])
    B -->|"framework partitions & converts"| C(["Partition arrays<br/>(NumPy on workers)"])

    style A fill:#e8d4f0,stroke:#7b2d8e,stroke-width:2px
    style B fill:#fff3cd,stroke:#d4a017,stroke-width:2px
    style C fill:#d4edda,stroke:#28a745,stroke-width:2px
```

**User-facing (pre-built models):** Long-format DataFrames. Users pass column names
as keyword arguments. The model's `prepare_data` handles reshaping.

```python
# HDP: one row per (visit, diagnosis_code)
runner.fit(visits_df, doc_col="visit_id", word_col="icd_code")

# OU: one row per (patient, timepoint, measurement)
runner.fit(trajectories_df, entity_col="patient_id",
           timestamp_col="date", value_cols=["topic_1", "topic_2"])
```

**Internal (framework level):** The DataFrame produced by `prepare_data` matches the
model's `data_schema()`. The framework handles partitioning and conversion to NumPy
arrays on workers.

**Custom models:** Authors can skip `prepare_data` and provide data already in
internal format.

### The VIRunner

The main user-facing object. Owns the training loop and all Spark mechanics.

```python
runner = VIRunner(spark, model, config=VIConfig())
result = runner.fit(df, **data_kwargs)
```

**What `fit` does each iteration:**

1. If `mini_batch_fraction` is set, sample a fresh mini-batch from the input RDD
   (with replacement by default; per-iteration seed derived from `random_seed`).
   Cache the batch and call `count()` to obtain `batch_size`. If empty, leave the
   parameters unchanged and record the iteration with a NaN ELBO. Otherwise compute `stats_scale = corpus_size / batch_size`.
   Otherwise (full-batch mode) `batch = full_rdd` and `stats_scale = 1.0`.
2. Broadcast `global_params` to all workers
3. `mapPartitions` $\rightarrow$ `model.local_update` $\rightarrow$ collect
   sufficient stats
4. `treeAggregate` with `model.combine_stats` (default: elementwise sum). Implemented
   in PySpark via `RDD.treeReduce(model.combine_stats)` — equivalent to `treeAggregate`
   for our associative + commutative combiner, with a slightly simpler API.
   Steps 2–4 and the batch count run under `spark_vi.core.retry.retry_spark_action`:
   a job aborted by a preemption wave is re-run with a fresh broadcast (the sample
   is a pure function of the seed, so the batch is the same); schema errors, a
   stopped SparkContext and a full-disk node cascade fail fast.
5. Pre-scale aggregated stats by `stats_scale` to form `target_stats`; the raw
   aggregated stats are also retained for ELBO computation.
6. `model.update_global(global_params, target_stats, learning_rate)` on driver: `learning_rate` is
   the Robbins–Monro ρ_t = (τ0 + t + 1)^-κ in mini-batch mode and **1** in full-batch
   mode (batch variational EM: a decaying step toward a deterministic target freezes
   the parameters short of the fixed point)
7. `model.compute_elbo(global_params, aggregated_stats)` for diagnostics; log
   metrics (parameter deltas, ELBO if available, wall time)
8. Push metrics to notebook display (or logger in batch mode)
9. Check convergence, stop early if threshold met

Beyond `fit`, `VIRunner` also exposes `transform(rdd, global_params)` —
a one-pass per-row inference orchestrator. It broadcasts the trained
global params and maps `model.infer_local` over the RDD; the broadcast lives as
long as the returned (lazy) RDD and is reclaimed by Spark's ContextCleaner. Models that don't implement `infer_local`
produce a clear NotImplementedError when the resulting RDD is collected.

### The LocalRunner (in-memory engine)

`LocalRunner(model, config, chunk_size=None, processes=1)` runs the same `VIModel` without
Spark, over a Python sequence of rows held in memory (ADR 0051 §2): a corpus that
fits in one large machine's memory needs no cluster. Steps 5–9 above, and all
bookkeeping (resume, checkpoint, diagnostics, the `on_iteration` hook, the
full-batch early stop), are one function, `spark_vi.core.loop.run_svi_loop`, which
both runners call; each runner supplies only its E-step (steps 1–4). The local
E-step draws the minibatch the way `RDD.sample` does — each row independently,
`Poisson(fraction)` copies with replacement (the default) or kept with probability
`fraction` without — from the same per-iteration seed stream, then calls
`local_update` on chunks of at most `chunk_size` rows (the local analogue of
partitions) merged by `combine_stats`. Model-held schedules ride `global_params`
(e.g. the DAG gate's `gate_iter`), so they advance identically.

Fidelity: a full-batch local fit equals the Spark fit up to summation order; a
minibatch fit is the Spark fit in distribution (NumPy's stream draws different
batches than Spark's per-partition samplers). One `@pytest.mark.slow` test,
`tests/test_local_runner_agreement.py`, checks both on the DAG-gated LDA with the
leaves-first schedule. `LocalRunner.transform(rows, global_params)` maps
`infer_local` eagerly and returns a list.

**Processes.** `processes > 1` (0 = one per CPU) runs the chunks' `local_update` in
worker processes, the local analogue of executors. The pool is forked once per E-step,
right after the iteration's `broadcast_params`, so the model, the shipped parameters and
the corpus are shared copy-on-write; only each chunk's statistics are pickled back, and
they are merged in chunk order, so for a content-seeded model (`random_seed` set) a fit
is bit-identical to `processes=1` at the same `chunk_size` (`chunk_size=None` with N
processes = N even chunks). Each worker seeds `np.random` with a per-chunk seed the
parent draws from its own `np.random`, so an unseeded model (`random_seed=None`) is
reproducible given the global NumPy state but differs from the serial fit. Forking is
Linux-only (checked by platform); elsewhere it runs serially. Forks are serialized by a
module lock (two runners in two threads do not share the fork state). Why it pays: at the whole-Mondo scale (K ≈ 3,000,
V ≈ 11,600) one core does the gated E-step at ~2–5 ms per document, so a Spark iteration
over a 22k-document mini-batch is mostly overhead (shipping the topic matrix, scheduling,
merging). `DagGatedLDAEstimator(engine="local", localProcesses=N)` uses it: the node set
and the seed passes run on Spark, the documents are collected to the driver once, and the
SVI loop runs here (exp 0170).

### The readout (`charmpheno.readout`, formerly `spark_vi.readout`)

*Moved out of spark-vi into charmpheno by ADR 0054 (2026-11-24), with the `DagHeads`
stages (`charmpheno.readout.mllib`) and the metrics (`charmpheno.evaluate.metrics`). It
still builds on spark-vi (the node set, the persistence helpers, broadcast and retry);
described here because it is the framework's main consumer.*

After a fit, case-finding reads each label-DAG node off a frozen per-row feature
vector (topic proportions θ, raw-code presence, any representation) with an
independent L2 logistic head, fit on the rows the node's mask observes. On frozen
features the C heads are independent convex problems that share every data pass,
so `fit_heads` solves them together with one batched L-BFGS (`solver.py`) whose
stats seam returns all C heads' (loss, gradient) from ONE pass, optionally
restricted to the heads still line-searching (`node_mask`). The fit standardizes
each head on its own observed rows (folded back to raw coordinates afterwards, so
scoring needs no scaler), gives single-class nodes the constant fallback, and can
checkpoint and resume a multi-hour solve.

A pass runs on either backend, over the same numpy kernels (`kernels.py`):
`SparkReadoutData` makes it a `treeAggregate` over the scored DataFrame;
`LocalReadoutData` holds the split once in memory (built from numpy arrays, or
collected from a DataFrame with the executors packing and top-m truncating each
row) and loops over it. The two agree up to summation order
(`tests/test_readout_local.py`). The readout imports nothing from `models`: its
inputs are a vector column, `label`/`labelMask` arrays and, for the closure
product (`stacked.py`), a `{child: [parents]}` DAG.

**Evaluation without a collect** (ADR 0051 step 4). The scored test split stays
where it lives as score blocks (`score_blocks`: one block per partition of float32
probabilities with uint8 labels and masks, plus any per-row arrays a caller attaches,
such as the closure product or a prior-evidence matrix). `readout/evaluate.py` turns
blocks into the readout's results: ranking, per-node precision@recall /
recall@FDR, pooled detection (rows pooled onto units such as persons by max),
the marginal (unmasked) ranking, calibration by node group, and ROC/PR curves for a
node sample. The metrics are exact and come from `charmpheno.evaluate.metrics`: a column's
tally (distinct scores with positive and negative counts) determines AUC (ties at
half credit), AP, precision@recall, recall@FDR, top-k screening and the curves,
and tallies merge, so each partition tallies its column pieces, the shuffle merges
them by node, and each node's metrics are computed where its tally lands. The driver
receives one small record per node. The same functions run on an in-memory list of
blocks (the local backend), and scikit-learn is the tests' oracle, not a dependency.

**Output modes:**

- `VIRunner(spark, model, output="notebook")` — **default.** Live-updating display
  in Jupyter/Databricks.
- `VIRunner(spark, model, output="batch")` — metrics go to Python `logging` at
  INFO level.

### VIConfig

Minimal training hyperparameters with sensible defaults:

```python
@dataclass(frozen=True)
class VIConfig:
    max_iterations: int = 100
    learning_rate_tau0: float = 1.0
    learning_rate_kappa: float = 0.7
    convergence_tol: float = 1e-4
    checkpoint_interval: int | None = None
    checkpoint_dir: Path | str | None = None
    mini_batch_fraction: float | None = None     # None → full-batch
    sample_with_replacement: bool = True
    random_seed: int | None = None
    blas_threads: int | None = 1                 # None → leave the BLAS alone
```

**`blas_threads`** caps the BLAS thread pools to this many threads per E-step
worker (a Spark task, a LocalRunner process) while it runs `local_update`
(`spark_vi.core.threads`, via `threadpoolctl`), and restores them afterwards, so
the driver's M-step keeps the BLAS's own setting. The per-document operations are
too small to gain from threads, and workers sharing a machine only contend: about
4x slower with all cores per worker on 4-vCPU Dataproc workers (ADR 0057).

**Auto-checkpoint fields** (`checkpoint_interval`, `checkpoint_dir`) trigger
`VIRunner.fit` to save a `VIResult` to `checkpoint_dir` every
`checkpoint_interval` iterations, overwriting the previous checkpoint (last
one is the only one needed for resume). The two fields are coupled: setting
one without the other raises `ValueError` at construction. The on-disk format
is the same `manifest.json` + params-directory layout used for `save_result`, so
auto-checkpoints can be loaded directly via `load_result` or fed into
`VIRunner.fit(rdd, resume_from=path)` to continue training: the Robbins–Monro
counter, the minibatch seed stream and the diagnostic traces all continue, so
checkpoint + resume is the uninterrupted fit (given `random_seed`). Each save
writes a fresh params directory and then replaces the manifest that names it, so
a process killed mid-save leaves the previous checkpoint intact. See ADR 0006 and
ADR 0058.

**Mini-batch fields** (`mini_batch_fraction`, `sample_with_replacement`, `random_seed`)
adopt the MLlib `OnlineLDAOptimizer` `subsamplingRate` pattern. With
`mini_batch_fraction=f`, each iteration samples `RDD.sample(withReplacement=…,
fraction=f, seed=…)` from the input. The runner discovers `corpus_size` once
via `data_rdd.count()` at fit start; per-iteration `batch_size` comes from
`batch.count()` (the batch RDD is cached between count and `mapPartitions` to
avoid recomputing the sample). The natural-gradient target seen by
`update_global` is pre-scaled by `corpus_size / batch_size`, matching MLlib's
exact convention. With `mini_batch_fraction=None` (the default), the runner
processes the full RDD every iteration and `stats_scale = 1.0`. See
`docs/decisions/0005-mini-batch-sampling.md` for the design rationale.

The default learning rate follows the Robbins-Monro schedule:

$$
\rho_t = (\tau_0 + t)^{-\kappa}
$$

with $t \in \{1, 2, \ldots\}$ (Hoffman et al., 2013). The implementation indexes
iterations from 0, so it equivalently computes $\rho_t = (\tau_0 + t + 1)^{-\kappa}$
with $t \in \{0, 1, \ldots\}$; both forms produce the same sequence of step sizes.
For $\kappa \in (0.5, 1]$ the schedule satisfies $\sum_t \rho_t = \infty$ and
$\sum_t \rho_t^2 < \infty$, guaranteeing convergence of the stochastic natural
gradient. `VIConfig` accepts the wider range $\kappa \in (0, 1]$ for
experimentation; values in $(0, 0.5]$ violate the Robbins-Monro condition and
are not guaranteed to converge.

### VIResult and Model Export

`fit` returns a `VIResult`:

```python
@dataclass(frozen=True)
class VIResult:
    global_params: dict[str, np.ndarray]  # fitted variational parameters
    elbo_trace: list[float]               # per-iteration ELBO values
    n_iterations: int                     # iterations completed (incl. resume)
    converged: bool                       # True iff convergence criterion met
    metadata: dict[str, Any]              # model class, timestamps, git sha, ...
```

`VIResult` is the canonical record of training-run state — the same dataclass round-trips
for both completed runs and in-progress checkpoints written during a fit. `converged=True`
indicates a finished, converged run; `converged=False` covers both runs that exhausted
`max_iterations` without converging and interim checkpoints. See ADR 0006 for the
unification rationale.

**Export format:** A directory containing:
- `manifest.json` — `format_version`, `elbo_trace`, `n_iterations`, `converged`,
  `metadata`, `param_names`, `params_dir`
- `params_<n_iterations>_<random>/*.npy` — one file per entry in `global_params`
  (array-valued traces under its `traces/`)

Every save, local or remote, writes the arrays into a fresh params directory, then
replaces the manifest naming it (`params_dir`), then removes the superseded directory:
overwriting in place could leave a manifest over mixed iterations after a crash, HDFS
truncates a file it overwrites (code review B1, 2026-11-13), and renaming hundreds of MB
is a copy on an object store or a FUSE-mounted bucket. The manifest is replaced through
a temp file and an atomic rename locally and on HDFS (`FileContext.rename` with
OVERWRITE), and overwritten directly on an object store, where one object is
all-or-nothing (ADR 0058). Directories in the older local layout (`params/`, no
`params_dir`) still load.

Human-inspectable, no pickle. No patient data — only population-level distributional
parameters. The `format_version` field provides a migration handle: `load_result` raises
`ValueError` for unknown versions.

```python
from spark_vi.io.export import save_result, load_result

save_result(result, "path/to/model")
loaded = load_result("path/to/model")  # returns a VIResult
```

Loaded `VIResult`s can be passed straight to `VIRunner.fit(rdd, resume_from=path)`
to continue training, or consumed downstream by analysis code that operates on
NumPy arrays directly without Spark.

**MLlib persistence of the stages (spec 2026-10-30 R13 Level 2; ADR 0055).** The
topic models (`OnlineLDAModel`, `OnlineHDPModel`, `DagGatedLDAModel`), the DAG-gated
stages (`DagGatedFeaturizer[Model]`, `DagGatedLDAEstimator`) and charmpheno's
`DagHeadsEstimator` / `DagHeadsModel` are `MLWritable` / `MLReadable`, so
`Pipeline([...]).fit(df).save(uri)` and `PipelineModel.load(uri)` work as for a built-in
stage. Where a save may go: a single stage saves / loads on any path, a driver-local
one included, because its Params metadata is written and read from the driver
(`write_params_metadata`); `Pipeline.save` / `PipelineModel.load` are MLlib's own and
write / read the pipeline's metadata with a Spark job, on the executors, so on a
multi-node cluster a pipeline needs a shared filesystem (HDFS, GCS), not a driver-local
path (code review C2, 2026-11-13). Each stage's directory holds MLlib's standard Params
metadata (`metadata/`, MLlib's layout and JSON document, written by our own
`params_metadata_json` rather than pyspark's private writer, ADR 0055; written LAST so an object-store reader
never finds it before the data it names) plus the stage's own data files, written through
`spark_vi.io.fs` (the shared writer is `spark_vi.mllib._common._StagePersistence`; the
path is qualified once, MLlib's rule, so a bare path lands on `fs.defaultFS` for both):

| stage | data files beside `metadata/` |
|---|---|
| `DagGatedLDAEstimator`, `DagGatedFeaturizer` | none (Params only; the DAG and the other structured Params are JSON strings, so str / int ids survive) |
| `OnlineLDAModel`, `OnlineHDPModel`, `DagGatedLDAModel` | `result/`: the VIResult in the format above (the fit checkpoints' format; the DAG-gated node set rides its metadata); shared writer `_ResultStagePersistence` |
| `OnlineSTMModel` (ADR 0056) | `result/` as above; for a formula model also `covariate_spec.json`: the formula and the schema-frame it was fitted on, from which `load` rebuilds the formulaic ModelSpec (no pickle) |
| `DagHeadsModel` (charmpheno, ADR 0054) | `readout_heads_model.npz` (the heads), `node_set.json` |
| `DagHeadsEstimator` | `topicModel/` (a `DagGatedLDAModel` directory) when one is held via `setTopicModel` |
| `DagGatedFeaturizerModel` | `data/vocabularies.json`: the vocabularies |

`save` refuses an existing path; `write().overwrite().save` replaces it. A fit checkpoint
(`saveDir`) is a bare VIResult, not a saved stage: `load` refuses it, and
`DagGatedLDAModel(load_result(dir))` (likewise `OnlineLDAModel` / `OnlineHDPModel` /
`OnlineSTMModel`) wraps it, Params at their defaults. No backward compatibility for
saved model layouts (ADR 0055, 0056): an LDA / HDP model saved before ADR 0055 is such
a bare VIResult too, and the pre-ADR 0056 `STMModel` layout does not load. The STM
stages take their covariates from DataFrame columns (a pre-built vector column with
its names, or a formula over the columns) and `OnlineSTMModel.transform` appends each
document's gated mode θ (ADR 0056).

---

## Notebook Diagnostics and Output

### Live Training Display

During `fit()` in notebook mode, the runner shows a live-updating display:

- Current iteration and elapsed time
- Convergence metric (parameter change magnitude)
- ELBO value if the model computes it
- A simple line plot that updates in-place (via `IPython.display` or `ipywidgets`)

### Batch Mode

Same information goes to Python `logging` at INFO level. User opts in explicitly:

```python
runner = VIRunner(spark, model, output="batch")
```

### Model-Level Display

Pre-built models implement `_repr_html_()` for rich notebook rendering (following the
Pandas convention):

- A fitted **HDP** displays a topic summary table (top words per topic, topic weights)
- A fitted **OU** displays the interaction matrix and key eigenvalues

Plain `__repr__` gives a text summary for batch/terminal use.

Plotting methods (`plot_topics()`, `plot_interaction_matrix()`, `plot_convergence()`)
use matplotlib and are just regular methods on the model — no framework involvement.

---

## Pre-Built Models

### Online HDP (Topic Model)

Nonparametric Bayesian topic model using the Hierarchical Dirichlet Process
(Teh et al., 2006) with online variational inference (Wang et al., 2011).

| Aspect | Detail |
|---|---|
| **Data format** | Long-format: `(doc_id, word, [timestamp])` |
| **Latent structure** | Discrete topic assignments, per-document topic proportions, corpus-level topic-word distributions |
| **Sufficient stats** | Word-topic count matrices, stick-breaking counts |
| **Global params** | Topic-word distributions $\lambda$, stick parameters $(a, b)$ |

**User-facing methods:**

- `prepare_data(df, doc_col, word_col, timestamp_col=None)` — reshape long format
- `transform(df)` — infer per-document topic proportions
- `simulate(n_docs, avg_length)` — generate synthetic documents
- `print_topics(n_words, vocabulary)` — readable topic summaries
- `plot_topics(n_words)` — visual topic display

**Clinical use case:** Discover phenotypes from diagnosis codes. Each topic is a
cluster of co-occurring codes representing a clinical pattern.

### Sparse OU Estimator (Continuous-Time Dynamics)

$L_1$-penalized maximum likelihood estimation of a multivariate Ornstein-Uhlenbeck
process (Gaiffas & Matulewicz, 2019):

$$
d\mathbf{x}(t) = A\bigl(\mathbf{x}(t) - \boldsymbol{\mu}\bigr)\,dt + \Sigma^{1/2}\,d\mathbf{W}(t)
$$

where $A$ is the drift (interaction) matrix with $L_1$ penalty for sparsity,
$\boldsymbol{\mu}$ is the mean-reversion target, and $\Sigma$ is the diffusion matrix.

| Aspect | Detail |
|---|---|
| **Data format** | Long-format: `(entity_id, timestamp, value_1, value_2, ...)` |
| **Latent structure** | Drift matrix $A$, diffusion $\Sigma$, mean-reversion target $\boldsymbol{\mu}$ |
| **Sufficient stats** | Gradient contributions for $A$, $\boldsymbol{\mu}$, $\Sigma$ accumulated over entity trajectories |
| **Global params** | $A$ (sparse), $\boldsymbol{\mu}$, $\Sigma$ |

**User-facing methods:**

- `prepare_data(df, entity_col, timestamp_col, value_cols)` — reshape long format
- `transform(df)` — smoothed state estimates
- `forecast(state, horizon)` — predicted trajectory with uncertainty
- `simulate(n_entities, n_timepoints)` — generate synthetic trajectories
- `interaction_graph()` — NetworkX or adjacency representation of $A$

**Implementation note:** When the input is topic proportions (which live on the
simplex), an isometric log-ratio (ILR) transform maps them to unconstrained
$\mathbb{R}^{K-1}$ space before OU modeling. The `prepare_data` step handles this
transparently, and results are mapped back to the simplex for interpretation.

**Clinical use case:** Model causal dynamics between phenotypes discovered by the HDP.
The sparse $A$ matrix reveals which phenotypes drive or inhibit other phenotypes,
with timescales from eigenanalysis.

### `OnlineLDA`

Hoffman 2010 Online LDA with the Lee/Seung 2001 implicit-phi trick. Mini-
batch SVI, default hyperparameters aligned with `pyspark.ml.clustering.LDA`
for fair head-to-head comparison. See [ADR 0008](../decisions/0008-vanilla-lda-design.md)
for design choices and the [LDA design spec](../superpowers/specs/2026-04-30-vanilla-lda-design.md)
for the full algorithmic detail.

Consumes `RDD[BOWDocument]`. Provides `infer_local` for per-document theta
inference; combinable with `VIRunner.transform` to score new documents
under trained global params.

### `DagGatedLDAEstimator`: defaults and the recommended preset

The MLlib shim over the DAG-gated LDA engine (`spark_vi.mllib.topic.dag_gated_lda`,
ADR 0050; user API spec 2026-10-30). The user gives a label DAG (`setDag`), a
labels column (`labelsCol`, the nodes each document attests, in the user's own
ids) and one vector column per domain (`featuresCol` or `featuresCols`, optionally
with `vocabularies`); `DagGatedFeaturizer` builds these from array or long tables.
`fit` learns the node set (`minDocsPerNode`), gives each kept node `gateTpn` topics
beside `gateNBg` shared background topics, and restricts each document's E-step to
its nodes' blocks and their ancestors'. Every plain Param has MLlib's `setX` /
`getX`, and each Param's help text states its default.

**Defaults are MLlib's** where a Param has an analogue on
`pyspark.ml.clustering.LDA`: `maxIter` 20, `learningOffset` 1024, `learningDecay`
0.51, `subsamplingRate` 0.05, `docConcentration` and `topicConcentration` unset
(1/K). The one exception is `optimizeDocConcentration`, False here (MLlib: True),
because learned alpha starves deep blocks on deep DAGs (table below). The gate Params default to the simplest
working layout: `gateNBg` 10 (with `gateTpn` 0 the model is plain LDA at MLlib's
k = 10), `gateTpn` 1, `gateWarm` 0 (every block open from the first iteration),
`minDocsPerNode` 1, `unknownLabels` 'error'.

**The recommended preset** is the working configuration for a deep DAG on a large
corpus: `RECOMMENDED_PARAMS`, built with
`DagGatedLDAEstimator.recommended(dag=..., labelsCol=..., **overrides)`:

| Param | default | preset | why |
|---|---|---|---|
| `gateNBg` | 10 | 200 | a wide shared background absorbs the words common to all documents, so node blocks learn what distinguishes theirs |
| `gateTpn` | 1 | 1 | |
| `maxIter` | 20 | 60 | |
| `learningOffset` | 1024 | 64 | the topics move within tens of mini-batch iterations, not hundreds |
| `learningDecay` | 0.51 | 0.51 | |
| `subsamplingRate` | 0.05 | 0.1 | |
| `docConcentration` | 1/K | [0.5] | 1/K is tiny when K is in the thousands |
| `optimizeDocConcentration` | False | False | (MLlib: True) learned alpha collapses towards 1/K; a document's words then go to the ancestor and background blocks and deep blocks stay empty |
| `gammaShape`, `caviMaxIter`, `caviTol` | 100, 100, 1e-3 | same | |
| `gateWarm` | 0 | 2 | leaves-first: each height level trains 2 iterations before the next opens |
| `gateOpenSeed` | True | True | a block opens seeded from the term counts of the documents it admits |
| `gateSeedMode` | 'balanced' | 'balanced' | each child subtree weighs equally in a parent's seed |
| `gateSeedLeaves` | False | True | leaf blocks start from their own documents' term counts |

Not in the preset: `minDocsPerNode` (scale it to the corpus; a block needs enough
documents to estimate a topic, ~100 on large corpora), `seed`, and the column / DAG
Params. Which consuming-package configuration the preset reproduces is recorded on
that package's driver side, not here.

`resumeFrom` resumes only a checkpoint whose node set (kept nodes, kept DAG,
`gateNBg` / `gateTpn`) equals the one learned from the data given; otherwise `fit`
refuses before training, naming the nodes added / removed. `describeNodes()` gains a
`terms` column (the top terms' ids from `vocabularies`, `"<featureColumn>:<term>"`
when there are several feature columns; null without vocabularies).

### `DagGatedLDAModel`: node statistics and dropping unsupported nodes

A long fit can leave some node blocks flat at the η prior: blocks the open-time and
leaf seeds started but the data never renews, which SVI decays back to η (exps 0169 /
0171; spec 2026-10-30 R14). As with the other topic models, whose topic statistics
are reported and nothing is removed, acting on that is the user's call:

- **Reporting (always available).** `model.nodeStatistics(flatThreshold=0.5)` is a
  DataFrame, one row per kept node: `node` (typed as in `describeNodes`), `depth`
  (longest path from the root, top level 1), `support` (`nodeSupport()`),
  `supportFraction`, `mass` (the block's λ mass), `massToParent` (over its heaviest
  kept parent's; null at the top level) and `flat` (`supportFraction >
  flatThreshold`). `supportFraction` is
  `spark_vi.eval.topic.sharpness.support_fraction`: the effective support exp(H(β))
  of the topic's row in its dominant domain (the one holding most of its λ mass) over
  that domain's vocabulary, about 0 = sharp and 1 = flat (a topic that receives no
  words keeps λ = η, uniform); with `gateTpn > 1` the minimum over the block. The
  model is unchanged.
- **Dropping (explicit).** `model.dropUnsupportedNodes(maxSupportFraction=0.5)`
  returns a NEW model without the flat nodes, through
  `spark_vi.dag.nodeset.drop_nodes`, which means what pruning means at fit time: a
  dropped node's labels land on its nearest kept ancestors (nowhere when none), its
  kept children re-attach to their nearest kept ancestors and the kept DAG is
  re-reduced (from the reachability of the ORIGINAL kept DAG, so no path is lost),
  pruned / spliced labels that landed on it land further up, and the engine ids are
  renumbered by the fit's rule. The kept set need not stay closed upward (a flat node
  may have healthy children). Every K-sized array (λ per domain, α, the gate's
  `gate_open_at`, the α trace) keeps the background topics, then the surviving
  blocks in the new engine order, each row exactly as fitted; scalars (η,
  `gate_iter`) are kept. No refit and no re-splice. `unsupportedNodes()` -> `{node:
  [landing nodes]}` (empty on a model never cleaned) is persisted with the node set
  (`NodeSet.unsupported`); `transform`, `describe*`, `nodeStatistics`, MLlib
  save / load and `DagHeadsEstimator.setTopicModel` all read the cleaned node set, so
  a dropped node has no block, no gate and no readout head.

### Third Model (TBD)

Chosen during implementation based on which dimension of the abstraction feels
underexercised after the HDP and OU. Candidates:

- **Bayesian Gaussian Mixture** — simplest possible VI model, good for tutorials and
  documentation. Tests the abstraction with minimal model complexity.
- **Probabilistic PCA / Factor Analysis** — continuous latent factors, different
  sufficient statistics structure from both HDP and OU.
- **Hierarchical Poisson Factorization** — count data with a different likelihood
  family. Relevant for clinical event count data.

---

## Project Structure

The layout as of ADR 0051 step 5 (step 6 renames the drivers and model class; see the
ADR).

```
spark_vi/
├── core/
│   ├── model.py            # VIModel base class
│   ├── loop.py             # run_svi_loop: the iteration loop both runners share
│   ├── runner.py           # VIRunner: the Spark E-step (sample, broadcast, treeReduce)
│   ├── local_runner.py     # LocalRunner: the in-memory E-step (ADR 0051)
│   ├── config.py           # VIConfig
│   ├── result.py           # VIResult
│   ├── broadcast.py        # destroy_broadcast (ADR 0047 lifecycle)
│   ├── retry.py            # retry_spark_action: idempotent actions across preemption
│   └── row_sparse.py       # RowSparseStats: touched-rows-only partition statistics
├── dag/                    # generic label-DAG mechanics (ADR 0051)
│   ├── layout.py           # DagLayout (topic blocks over a DAG, the gate), frontier_from_coded
│   │                       #   (internal: import from spark_vi.dag.layout; ADR 0052)
│   ├── nodeset.py          # fit-time node-set learning: parse a user DAG, support, prune,
│   │                       #   land, reduce, splice; user ids <-> engine ids (ADR 0052);
│   │                       #   drop_nodes: post-fit removal of unsupported nodes (R14)
│   └── ops.py              # closure, descendants, depth, transitive reduction, closure matrix
├── models/topic/           # LDA, HDP, STM, DAG-gated LDA; flat spectral init (STM);
│                           #   gate seeds
├── eval/topic/             # coherence, gated NPMI (gated_npmi.py), concentration,
│                           #   topic sharpness (sharpness.py: support fraction),
│                           #   held-out predictive likelihood (heldout.py)
├── mllib/topic/            # Estimator/Model shims: LDA, HDP, STM, DagGatedLDA, and the
│                           #   DagGatedFeaturizer prep stage (featurizer.py)
├── inference/              # concentration (α/η) optimization
├── io/fs.py                # any-URI file I/O (local paths plain Python, else Hadoop FS)
├── io/export.py            # save_result / load_result
└── diagnostics/persist.py  # the cached-input precondition
```

The readout and the metrics live in charmpheno since ADR 0054:

```
charmpheno/charmpheno/
├── readout/                # per-node heads over ANY feature column
│   ├── kernels.py          # pure-numpy moments / stats / lean-eval kernels
│   ├── solver.py           # batched multi-head L-BFGS (solve_batched_lr)
│   ├── heads.py            # fit_heads: the backend-agnostic fit, checkpoints, heads npz
│   ├── spark.py            # SparkReadoutData: a pass = one treeAggregate
│   ├── local.py            # LocalReadoutData: a pass = numpy over rows held once
│   ├── labels.py           # NodeLabeler: per-node targets / masks from user labels
│   ├── stacked.py          # closure product over a label DAG
│   ├── evaluate.py         # the readout's metrics from score blocks (no collect)
│   └── mllib.py            # DagHeadsEstimator/Model: the heads as a stage, so
│                           #   Pipeline([DagGatedLDA, DagHeads]) is the case-finding model
└── evaluate/
    ├── metrics/            # exact AUC / AP / P@R / R@FDR / top-k / curves / ECE from
    │                       #   mergeable score tallies (core; spark / local; report)
    ├── concentration_recovery.py, seed_panel.py   # simulator studies (STM / LDA)
```

---

## Tooling and Development

**Dependency management:** `uv` for fast, reproducible dependency resolution.
`pyproject.toml` as the single source of truth for package metadata, dependencies,
and build configuration.

**Dependencies (v1):**

| Category | Packages |
|---|---|
| Runtime | `pyspark`, `numpy`, `scipy`, `matplotlib` |
| Optional | `ipywidgets` (notebook display), `networkx` (OU graph export) |
| Dev | `pytest`, `ruff` |

**Makefile targets:**

| Target | Command |
|---|---|
| `make install` | `uv sync` — set up local dev environment |
| `make test` | Run pytest suite |
| `make lint` | `ruff check` + `ruff format --check` |
| `make build` | Build distributable package |
| `make clean` | Remove build artifacts |

**Testing strategy:**

- **Unit tests** for base class contract (mock models returning known sufficient stats)
- **Integration tests** per model with small synthetic data (PySpark local mode)
- **Synthetic data generators** in `tests/synthetic/` double as validation tools

**Target:** PyPI-publishable package.

---

## Design Decisions

### Flat base class over hierarchical model graph

We considered three abstraction strategies:

1. **Single base class, flat contract** — one `VIModel` with three methods
2. **Hierarchical model graph** — models declare a DAG of latent variable groups,
   framework traverses the graph coordinating updates
3. **Single base class with composable mixins** — flat contract plus opt-in mixins
   (`TemporalMixin`, `HierarchicalStatsMixin`, etc.)

**Chose (1)** for v1. Approach (2) is elegant but risks over-engineering before we
have enough models to know what the right graph structure is. Approach (3) is a
natural evolution path if the flat contract proves limiting. Both are noted as future
directions.

### PyTorch-style duck typing over capabilities registration

Models expose whatever methods make sense (`transform`, `simulate`, `forecast`,
custom plotting, etc.) as regular Python methods. No registration, no capabilities
dict. If a method exists, call it. If it doesn't, `AttributeError`. This matches
how PyTorch `nn.Module` subclasses work in practice — users add `generate()`,
`encode()`, etc. as needed.

### Explicit batch mode over auto-detection

`VIRunner(spark, model, output="batch")` rather than auto-detecting the environment.
Explicit is better than implicit.

### Simple local update contract

`local_update(partition_data, global_params) -> sufficient_stats` — one call, one
return. If the local step needs internal iteration, that's the model author's concern.
The framework doesn't manage local convergence, iteration budgets, or local ELBO
contributions. This keeps the contract minimal and the framework simple.

### Additive sufficient statistics as default

Most VI models produce additive sufficient statistics. The default `combine_stats`
sums arrays elementwise via `treeAggregate`. Models with non-additive aggregation
override `combine_stats`.

A model whose partitions touch only some rows of a large statistic can ship it
row-sparse: `spark_vi.core.row_sparse.RowSparseStats` stores just the touched rows
(full width), supports the runners' scalar scaling (`v * s`, `s * v`), and
`add_row_sparse` sums it with another partial, turning dense once a union covers half
the rows, so the driver holds at most one dense array. The gated LDA does this for
`lambda_stats` (a partition touches the background block and its documents' closure
blocks only); its `combine_stats` and `update_global` handle the type, and the values
are bit-identical to the dense accumulation. Other models keep dense partials.

### Long-format DataFrames as user convention

Pre-built models accept long-format DataFrames with column name kwargs. This is the
most natural format for tabular clinical data regardless of source system (one row
per visit-diagnosis, one row per patient-timepoint-measurement) and requires no
user-side reshaping. The model's `prepare_data` handles conversion to internal format.

### JSON + NumPy export over pickle

Fitted models serialize to a directory of `config.json` + `params/*.npy`. No pickle
(security concerns, version fragility). Human-inspectable. Contains only
population-level parameters — no patient data.

---

## Future Directions

These are ideas surfaced during design that are explicitly **out of scope for v1** but
worth pursuing:

### Bayesian Latent-Class Phenotype Estimation Models

The framework is well-suited to Bayesian latent-class phenotype-estimation models in
the style of Hubbard et al. (2021, *Estimating Patient Phenotypes and Outcome-Exposure
Associations in the Presence of Missing Data in Electronic Health Records*), where a
pre-specified phenotype (e.g., pediatric type 2 diabetes) is estimated from noisy and
informatively-missing EHR indicators. This class of models is structurally lighter
than the HDP: the per-patient E-step is a closed-form Bayes-rule calculation over a
small finite latent space (not an iterative coordinate-ascent loop), the global state
is a handful of class-prevalence and per-class emission parameters (kilobytes rather
than megabytes), and the M-step is a closed-form conjugate update on the aggregated
sufficient statistics. Such models would run comfortably in spark-vi with no
architectural changes and would give the framework a concrete second-model-family
demonstration complementary to the HDP — an unsupervised-discovery model and a
pre-specified-phenotype-estimation model sharing the same infrastructure. Extensions
to model MNAR missingness (with dependence on the unobserved indicator value) fit
naturally via data augmentation, which remains compatible with the
broadcast→aggregate→update pattern.

### Autodiff on Workers

Allow JAX or PyTorch on workers for automatic differentiation of the local ELBO. This
would open up models where closed-form local updates don't exist — the model author
defines the local ELBO as a differentiable function, and the framework computes
gradients automatically. Falls back to NumPy when autodiff libraries aren't available.

### Rich Local Update Contract

The framework could manage local convergence: iteration budgets per partition, local
ELBO contribution tracking, adaptive local computation. This would help models with
expensive local steps (e.g., amortized inference with neural networks) but adds
complexity to the contract.

### Hierarchical Model Graph (Approach B)

Models declare a DAG of latent variable groups, each with its own local/global split.
The framework traverses the graph, coordinating updates — essentially plate notation
mapped to computation. Could enable automatic scheduling of coordinate ascent for
complex models.

### Composable Mixins (Approach C)

Opt-in mixin classes that add structured behavior to the flat base class:
`TemporalMixin` for time-indexed observations, `HierarchicalStatsMixin` for
tree-structured aggregation, `NaturalGradientMixin` for natural parameter updates.
Framework recognizes mixins and adjusts orchestration accordingly.

### Effect-handler-style mode switching (Approach D)

A reframing of Approach B inspired by Edward2 / Pyro / NumPyro. Instead of
declaring a DAG of latent-variable groups, the model author writes a single
`generative(...)` method that calls into typed RV primitives, and the framework
switches execution modes via a context-manager-style tracer:

- `simulate` mode: draw from the prior, return samples.
- `infer_local` mode: condition on observations, return per-row posterior.
- `local_update` mode (only viable with autodiff on workers): accumulate
  gradient contributions to the variational ELBO.
- `log_joint` mode: return a scalar for diagnostics or external samplers.

The win over today's contract is that the four model-specific methods stop being
independently written and tested, and instead derive from one canonical
description. The cost is a meaningful framework rewrite plus a hard dependency
on autodiff (JAX or PyTorch) for the gradient path. Worth keeping in mind as the
modern PPL idiom — Pyro's poutine, NumPyro's effect handlers, and Edward2's
`ed.trace` all converged on this shape for a reason — but the current
hand-coded-update contract is the right call until the autodiff-on-workers
direction is taken.

### Stochastic Variational Inference

**Implemented as of ADR 0005.** `VIConfig.mini_batch_fraction` subsamples the input
RDD each iteration, with the runner pre-scaling aggregated stats by
`corpus_size / batch_size` to form an unbiased natural-gradient target. Enables
stochastic VI (Hoffman et al., 2013) for datasets too large for full-pass
iterations. The Robbins-Monro decay schedule is principled in this regime; for
full-batch models (`mini_batch_fraction=None`), step sizes still decay and
eventually stall — see RISKS_AND_MITIGATIONS.md for the mitigation.

### ELBO Evaluation Scheduling and Checkpointing

**Checkpointing implemented as of ADR 0006.** `VIConfig.checkpoint_interval` paired
with `VIConfig.checkpoint_dir` causes `VIRunner.fit` to auto-save a `VIResult` every
N iterations to a directory, overwriting the previous checkpoint.
`VIRunner.fit(rdd, resume_from=path)` loads a saved checkpoint and continues training
with the Robbins-Monro counter preserved across the boundary. The format is the same
`manifest.json` + params-directory layout used for `save_result`.

Configurable `elbo_eval_interval` (ELBO computation may be expensive and needn't run
every iteration) is still future work — currently every iteration computes ELBO. For
models where ELBO is expensive, return NaN from `compute_elbo` to skip the cost while
still hitting the convergence-check call site.

### Differential Privacy

The `treeAggregate` step — summing sufficient statistics across partitions — is the
natural injection point for differentially private noise. Adding calibrated Gaussian
or Laplace noise to aggregated statistics before the global update would provide
formal DP guarantees. The framework's structure is naturally compatible; the research
challenge is calibrating noise per model family to maintain utility. Generative models
(HDP, OU) are particularly well-suited since their outputs are population-level
distributions, not individual records.

### On-Device Inference

Trained models are compact (a 100-topic HDP over ~70k codes is ~30-60MB; an OU drift
matrix for 100 topics is trivially small) and inference is lightweight matrix algebra.
This opens the possibility of shipping trained models directly to patient devices —
phones, tablets, browsers — where inference runs locally against the patient's own
data without transmitting it externally. The population-level model arrives on-device;
the sensitive patient data never leaves. Implementation would require a lightweight
inference runtime (Swift/Kotlin native, WASM/JS for web, or a minimal C library),
but the math is simple enough that no ML framework is needed on-device.

### Interoperability with Clinical Data Standards

The framework trains on whatever vocabulary the data uses (e.g., ICD-10, SNOMED CT,
local codes). At inference time, a thin vocabulary mapping layer could translate
incoming records from different coding systems to the model's vocabulary. For
standard terminologies, static mapping tables (such as those maintained by OMOP)
would suffice. Unmappable codes can be gracefully skipped — inference from a partial
set of codes is still useful. This is fundamentally easier than full data
harmonization because inference tolerates missing codes in a way that training
pipeline construction does not.

### Federated Learning Across Sites

The framework's computational pattern — local sufficient statistics aggregated into
global updates — maps directly to a federated learning setting. "Local" currently means
"Spark partition," but nothing requires partitions to be co-located. If multiple
organizations each compute sufficient statistics on their own data, those statistics
can be summed and used for the global update, producing a result mathematically
identical to training on the combined data. This is federated averaging applied to
variational inference rather than SGD, and is arguably better suited to federation:
sufficient statistics are additive and interpretable (not opaque weight deltas), no
patient data crosses organizational boundaries (stats are population-level aggregates
by construction), and the convergence theory for stochastic natural gradient VI already
covers the non-IID case where each "minibatch" comes from a different data distribution
— the core difficulty that makes federated SGD fragile. The practical question is
communication overhead (how many rounds of stat exchange are needed), but for models
like the HDP with large per-site datasets, even a few rounds should suffice.
Federated nonparametric topic modeling for multi-site clinical data would be a
meaningful research contribution in its own right.

## Data Sources: BigQuery

OMOP-shaped clinical data often lives in BigQuery, and several restricted-data
environments expose CDR datasets as read-only BQ projects. The
[spark-bigquery-connector](https://github.com/GoogleCloudDataproc/spark-bigquery-connector)
(pre-installed on Dataproc) exposes BQ tables as Spark DataFrames with
properties that fit the framework's distributed pattern well. This section
documents the affordances that matter for `spark-vi` workloads; the connector
itself has broader capabilities (the Query API path, BQ-side aggregations,
materialized views) that we don't currently exercise but could.

### The Storage Read API path

When you call `spark.read.format("bigquery").option("table", ...).load()`, the
connector talks to BigQuery's **Storage Read API** — a separate gRPC service
designed for high-throughput parallel reads. Unlike running a SQL query and
reading the result, the Storage Read path bypasses the BQ query engine
entirely and streams table data directly.

The connector requests a read session; BigQuery returns N parallel "streams,"
each a cursor over a disjoint shard of the table. The connector creates one
Spark partition per stream, so executors read in parallel without any driver
involvement after session creation. **Spark's natural partitioning of a BQ
read is decided by BigQuery, not by Spark configuration** — partition count
reflects the table's storage layout, which is usually the right choice.

For VI workloads this means: a BQ-sourced DataFrame already has good
parallelism by the time it lands in Spark. No `repartition()` needed before
`mapPartitions`-style work.

### Read-side billing routing (`parentProject`)

A common pattern in restricted-data environments separates **where the data
lives** (a data project the user has read access to) from **who pays for the
read** (a billing project the user owns). The connector supports this via two
options:

- `option("table", "<dataset>.<table>")` — points at the data. Read access
  required on the data project.
- `option("parentProject", "<billing-project>")` — the project that owns the
  read job. `bigquery.jobs.create` permission required here; this is where
  the read costs are billed.

Without `parentProject`, the connector tries to create the job in the data
project, which typically fails with a permissions error in restricted-data
setups. With it set, job creation moves to a project the caller controls.

### Predicate pushdown

When you apply `.where(...)` to a BQ-backed DataFrame, the connector tries
to fold the predicate into the Storage Read session so BigQuery never streams
filtered-out rows. **Pushdown coverage is a subset of Spark expressions** and
varies across connector versions. Reliably supported:

- Equality / inequality vs. literals (`col = 0`, `col != 0`, `col < 100`)
- `IS NULL` / `IS NOT NULL`
- `IN (...)` for small literal lists
- `AND` of supported predicates

Often *not* pushed down (older versions especially):

- Arithmetic / function calls (`MOD(col, k) == 0`, `LENGTH(col)`)
- Comparisons between two columns
- Complex nested expressions

This affects sampler design. A `MOD(person_id, M) == 0` whole-patient sampler
may or may not push down depending on the connector version — when it
doesn't, BQ streams every row and Spark drops them post-read. Functionally
correct, but the I/O savings of "sample at the source" are lost. For
critical paths, prefer predicates the connector definitely pushes (e.g., a
hashed `STRING` column with an `IN (...)` allowlist) when the cost of
streaming-then-dropping is high.

**Verifying pushdown.** The connector logs the filter string it sends to the
Storage Read API at INFO level when creating the read session. If the
log4j level on `com.google.cloud.spark.bigquery` is set to INFO, those lines
surface at session creation. Worth doing once when a sampling run feels
slower than expected.

### Partitioning and clustering awareness

BigQuery tables can be **time-partitioned** (one physical partition per day
or per integer range) and **clustered** (rows within a partition sorted by
up to four columns). Both are properties of the table, set by the data
provider; the connector and Storage Read API honor them automatically.

For OMOP-shaped data this matters because:

- `condition_occurrence` and other event tables are commonly partitioned by
  the relevant date column (`condition_start_date`, etc.). Filters on the
  partitioning column prune entire partitions before any rows are read.
- Clustering on `person_id` (when present) means whole-patient access
  patterns are I/O-cheap — adjacent rows in storage belong to the same
  patient.

Two practical implications for sampler design:

1. A date-range filter is essentially free relative to a full-table scan if
   the partition column is the date you're filtering on. Time-windowed
   training cohorts cost what they actually use.
2. Whole-patient samplers benefit from clustered storage — even though
   `MOD(person_id, M)` may not push down as a filter, the resulting reads
   on a person-clustered table are still I/O-coherent because retained
   patients' rows sit together.

Inspecting partitioning/clustering for a given table:
```sql
SELECT * FROM <dataset>.INFORMATION_SCHEMA.TABLES
 WHERE table_name = '<table>'
```
returns the partitioning expression and clustering columns. Worth checking
when designing a new loader or sampling strategy.

### What we don't currently use

The connector and BQ together also support patterns we haven't pulled into
`spark-vi` yet but that may be worth considering for future loaders:

- **BQ-side aggregations as pre-compute.** Reducing 10⁹ event rows to 10⁷
  per-(person, concept) counts via a SQL pre-aggregation, then reading the
  smaller table into Spark, can be cheaper than reading raw events and
  aggregating Spark-side. Trade-off: BQ slot consumption vs. Spark cluster
  time.
- **Materialized views** for stable derived tables (vocabulary lookups,
  concept hierarchies) — the connector reads them like ordinary tables but
  BQ keeps them refreshed. Useful when the same join is needed across many
  jobs.
- **`INFORMATION_SCHEMA.JOBS`** as a metadata source. Past jobs' billed
  bytes, slot-ms, and duration are queryable; potentially useful for cost
  attribution if `spark-vi` ever needs to surface per-fit BQ cost back to
  the user.

These are flagged as "worth knowing about" rather than load-bearing for the
current loader.

## Macrovisit pre-processing

A prerequisite for meaningful federation is that the document unit is comparable
across sites. Clinical encounter definitions vary significantly across institutions
(see the N3C macrovisit work by Pfaff et al., 2023, which merges heterogeneous
micro-encounters into standardized composite visits). A federated deployment would
need either a shared macrovisit construction step at each site, or sufficient
robustness to document-level variation — an open question worth investigating.

### Phenotype-Profile-Driven Capabilities

Several capabilities become possible once interpretable per-patient phenotype
profiles are available as a first-class output. These are noted here as
forward-looking directions for the framework and the models built on it.

- **Phenotype-based patient similarity.** Per-patient phenotype profiles
  are dense, interpretable vector representations and admit principled
  similarity comparisons (cosine on the appropriate transform of the
  profile is well-defined; see [TOPIC_STATE_MODELING.md](TOPIC_STATE_MODELING.md)).
  Privacy-preserving variants — federated nearest-neighbor protocols,
  homomorphic encryption applied to similarity computation, and
  differentially-private profile release — are all compatible with the
  profile representation. Phenotype profiles are more
  protective against identity disclosure than raw clinical records but
  can still convey sensitive attribute information.

- **Trajectory simulation.** Coupling phenotype profiles with a dynamic
  model (such as the OU stage discussed in
  [TOPIC_STATE_MODELING.md](TOPIC_STATE_MODELING.md)) enables
  posterior-predictive simulation of plausible patient trajectories over
  time, supporting aggregate risk exploration and what-if analysis at the
  individual-patient level.

- **Phenotype-conditioned outcome modeling.** Once phenotype profiles are
  available, they form a natural feature substrate for downstream outcome
  models, with the interpretability and uncertainty quantification of the
  phenotyping stage carrying over to the outcome stage.

- **Structured summaries for clinical review.** An interpretable phenotype
  profile is a compact, clinically-readable summary of a patient's history
  that can support the review of complex multimorbid records.

- **Cross-references to technical extensions.** Several longer-horizon
  technical directions are captured in
  [TOPIC_STATE_MODELING.md](TOPIC_STATE_MODELING.md) under Open Questions
  & Future Work, including distance-dependent / autoregressive HDP for
  continuous-time topic dynamics, nested HDP for hierarchical cohort
  pooling, Fisher embeddings as model-aware patient signatures, and OU
  dynamics with nonlinear drift.

---

## Prior Art

The distributed VI pattern (broadcast globals → local updates → aggregate sufficient
statistics → global update) is not novel to this framework. What spark-vi contributes
is a **reusable PySpark implementation** of this pattern with a minimal, flexible model
contract — not the pattern itself.

### Existing frameworks

**AMIDST** (Masegosa et al., 2019) is the most direct prior art: a Java framework for
scalable VI on Bayesian networks with Flink/Spark backends. AMIDST demonstrated the
pattern at scale (billion-parameter models on 16-node clusters) for GMMs, HMMs, Kalman
filters, factor analysis, and LDA. Key differences from spark-vi:

| Dimension | AMIDST | spark-vi |
|---|---|---|
| Model definition | Compose from ~6 built-in distribution types | Arbitrary code in 3-method contract |
| Nonparametric models (HDP) | Not supported | Core pre-built model |
| Non-VI models (penalized MLE) | Not supported | Supported (OU estimator) |
| Maintenance | Dormant since 2018; creator moved to other research | Active |
| Language/ecosystem | Java | Python/PySpark/NumPy |

AMIDST's restriction to directed graphical models with VMP-compatible distributions is
the fundamental architectural difference. spark-vi's duck-typed contract allows any
model where local computation produces additive sufficient statistics — including
models like the sparse OU estimator that use penalized maximum likelihood rather than
variational inference. AMIDST cannot host such models without core modifications.

**Pyro/NumPyro** support SVI and can distribute via Horovod or JAX `pmap`, but target
GPU-centric workflows. They assume data fits in memory (or is handled by PyTorch
DataLoaders), not that data lives in a distributed data lake processed as Spark
partitions. For organizations where data is already in Spark (e.g., clinical data
warehouses on Databricks/Synapse), requiring a separate GPU pipeline is a significant
adoption barrier.

**Edward / Edward2** (Tran et al., 2016/2018) are TensorFlow-based PPLs. Edward1
was a full framework with plug-and-play inference classes (`ed.KLqp`, `ed.HMC`,
`ed.MAP`, `ed.GANInference`, ...) and a "q-is-also-a-model" variational family
abstraction. Edward2 is a much thinner library — `RandomVariable` primitives plus
`ed.trace` for effect-handler-style program transformation, with TF/JAX/NumPy
backends; inference loops are user-written. Both diverge from spark-vi on the
same axes as Pyro: single-host, autodiff-driven (so no natural-gradient
exploitation on conjugate families like the HDP), and RV-graph-shaped (awkward
for nonparametric truncations and for non-VI models like the sparse OU). The
philosophical alignment is actually closer with Edward2 than with Edward1: both
spark-vi and Ed2 are "bring your own algorithm" tools that punt the inference
loop to the user, just at different points in the framework-vs-data-scale plane.

**ForneyLab** (Akbayrak et al., 2022) embeds stochastic VI into an automated
message-passing framework in Julia — more automated than spark-vi (model authors
specify factor graphs, not update equations) but single-machine only.

**Stan, PyMC, Turing.jl** implement ADVI (black-box VI without natural gradients) and
are single-machine. They do not exploit conjugate structure or distribute computation.

### Positioning

The strongest case for spark-vi is not "a better AMIDST" but rather: the clinical
modeling pipeline (HDP → OU) requires a framework flexible enough to host both
nonparametric variational inference and penalized MLE for continuous-time processes,
and no existing framework — active or dormant — accommodates both.

---

## References

- Akbayrak, S., Şenöz, İ., Sarı, A., & de Vries, B. (2022). Probabilistic Programming
  with Stochastic Variational Message Passing. *International Journal of Approximate
  Reasoning*, 148, 235-252.
- Blei, D. M., & Lafferty, J. D. (2006). Dynamic Topic Models. *ICML*.
- Gaiffas, S., & Matulewicz, G. (2019). Sparse inference of the drift of a
  high-dimensional Ornstein-Uhlenbeck process. *Journal of Multivariate Analysis*, 169.
- Hoffman, M. D., Blei, D. M., & Bach, F. R. (2010). Online Learning for Latent
  Dirichlet Allocation. *NeurIPS*.
- Hoffman, M. D., Blei, D. M., Wang, C., & Paisley, J. (2013). Stochastic Variational
  Inference. *JMLR*, 14.
- Masegosa, A. R., et al. (2019). AMIDST: A Java Toolbox for Scalable Probabilistic
  Machine Learning. *Knowledge-Based Systems*, 163, 595-597.
- Masegosa, A. R., et al. (2017). Scaling up Bayesian Variational Inference Using
  Distributed Computing Clusters. *International Journal of Approximate Reasoning*, 88.
- Masegosa, A. R. & Gómez-Olmedo, M. (2025). Toward Variational Structural Learning
  of Bayesian Networks. *IEEE Access*, 13, 26130-26141.
- Tran, D., Kucukelbir, A., Dieng, A. B., Rudolph, M., Liang, D., & Blei, D. M.
  (2016). Edward: A library for probabilistic modeling, inference, and
  criticism. *arXiv:1610.09787*.
- Tran, D., Hoffman, M. D., Moore, D., Suter, C., Vasudevan, S., & Radul, A.
  (2018). Simple, Distributed, and Accelerated Probabilistic Programming.
  *NeurIPS*.
- Teh, Y. W., Jordan, M. I., Beal, M. J., & Blei, D. M. (2006). Hierarchical
  Dirichlet Processes. *JASA*, 101(476).
- Wang, C., Paisley, J., & Blei, D. M. (2011). Online Variational Inference for the
  Hierarchical Dirichlet Process. *AISTATS*.
