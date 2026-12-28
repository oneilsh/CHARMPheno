# Changelog

All notable changes to spark-vi. The project follows [semantic versioning](https://semver.org/):
while the version is 0.x, a minor release may change the public API, and every such
change is listed here.

## [Unreleased]

### Changed
- The recommended preset (`RECOMMENDED_PARAMS`, `DagGatedLDAEstimator.recommended`)
  now sets `gateBackgroundInit="corpus"`: the background starts at the corpus average,
  as every node block starts from the documents it serves. The Param's own default
  stays `"random"`. A fit built from the preset therefore differs from one built
  before; pass `gateBackgroundInit="random"` to reproduce it. A checkpoint written
  before the Param existed resumes only with `"random"` (its fit identity says so).

### Added
- `spark_vi.eval.topic.cross_npmi`: cross-domain NPMI for a multi-domain model. Each
  topic's per-domain top words are counted in one pass (`cross_domain_npmi_counts`,
  Spark; `cross_domain_npmi_local`) and only pairs of words from different domains are
  scored (`score_cross`): per domain pair, per domain (coupling), and for the whole
  topic, against the gated and the all-documents reference. `gated_npmi.build_index`
  now skips negative (padding) word ids.
- `spark_vi.eval.topic.credible_words(lam, eta, q=0.05, min_data=20)`: which words of a
  topic-word row the data backs, per vocabulary domain. A word is shown when it has
  at least `min_data` expected tokens and the lower `q` quantile of its marginal
  Beta weight in the row exceeds its corpus rate. Each row is exactly one of `thin`
  (no word has `min_data` expected tokens: too little data), `no_credible` (enough
  data, but no word over its corpus rate: the row mirrors the corpus), or shown
  (#27). `min_data` must be positive.
- `DagGatedLDAModel.nodeStatistics` and `dropUnsupportedNodes` take
  `supportDomains` (domain indices, default None = all): the domains whose
  support fraction decides whether a node's block is flat. A domain that only
  attaches to nodes can let one memorized token read as sharp; leaving it out stops
  it keeping a block the other domains show flat. The per-domain columns still
  report every domain.
- Gate-schedule options for `DagGatedOnlineLDA.set_gate_schedule` (#29), all opt-in:
  `clock="block"` (with `tau0`, `kappa`) runs each block's step on its own clock,
  started when the block opens, rho = (tau0 + (gate_iter - open_at) + 1)^-kappa, so a
  late opener does not start on an already-decayed step (full batch, rho = 1, is
  unchanged; alpha stays on the runner's step); `background_open="after_leaves"` /
  `"last"` opens the background block with height 1 / one round after the top node
  level, seeded from all documents' counts
  (`gate_open_seed_counts(..., background=True)`, `leaves_first_seeds(...,
  background=True)`) at the open node rows' mean mass.
  `background_init="corpus"` (experimental; with `background_open="start"` and an
  `init_seed` from `leaves_first_seeds(..., background_init=True)`) starts the
  background rows at all documents' counts, at the seeded leaf rows' mean mass with
  the usual per-entry jitter, so a leaf cannot claim the common words before the
  background learns them (shim Param `gateBackgroundInit`).
  A document with no open topic in a round sits it out (no CAVI, zero statistics, no
  alpha group). The MLlib shim's `DagGatedLDA` gains `gateClock`,
  `gateBackgroundOpen` and `gateBackgroundInit` (fit-identity Params, passed
  through with `tau0 = learningOffset`, `kappa = learningDecay`). The defaults
  (`clock="global"`, `background_open="start"`) are byte-identical to
  before, with one exception, for `n_bg=0`: documents with no allowed topic (an empty
  frontier, or interior-only documents in a warm round) are skipped: `n_docs` no
  longer counts them, the theta-KL term and, with `optimize_alpha`, alpha go from NaN
  to finite, and the per-token log-likelihood artefact is gone. With `n_bg=0` a late
  `background_open` is a no-op. The shim validates the new Params before reading the
  data, warns when one is set but ignored, seeds a late background from all
  documents' counts (`gated_init.all_documents_counts`) when the open-time seed comes
  from a `gateSeedProfile` alone, and resumes a checkpoint written before these
  Params under their defaults. `examples/dag_gated_schedule_sim.py`
  compares the 2 x 3 variants over seeds on a planted DAG (depth 3, a multi-parent
  node, Zipf background words, two-node and unlabelled documents, nodes near the
  node-set threshold, interior-only documents).

## [0.2.0] - 2026-12-14

The first release from this repository (github.com/oneilsh/spark-vi).

### Breaking
- No backward compatibility for saved models. `OnlineLDAModel.load` /
  `OnlineHDPModel.load` read only the new layout (`metadata/` + `result/`); a model
  saved by an earlier version, and a `saveDir` checkpoint, are bare VIResult
  directories: wrap one with `OnlineLDAModel(load_result(dir))` (Params at their
  defaults). A model saved now does not load in earlier versions.
- STM is an MLlib Estimator / Model pair (docs/design/stm-covariates.md): `StreamingSTM` and `STMModel` are
  replaced by `OnlineSTMEstimator` and `OnlineSTMModel` (also exported from
  `spark_vi.mllib`). The constructor keywords and `fit`'s keywords become camelCase
  Params (`K` -> `k`, `features_col` -> `featuresCol`, `covariates_col` ->
  `covariatesCol`, `covariate_names` -> `covariateNames`, `covariate_formula` ->
  `covariateFormula`, `random_seed` -> `seed`, `max_iter` -> `maxIter`,
  `subsampling_rate` -> `subsamplingRate`, `tau0` -> `learningOffset`, `kappa` ->
  `learningDecay`, `topic_blocks` -> `topicBlocks`, `doc_group_col` -> `docGroupCol`,
  and likewise every hardening and spectral-init option; `resume_from` ->
  `resumeFrom`, `on_iteration` -> `setOnIteration`); defaults unchanged. The formula
  reads the input DataFrame's columns; the separate `covariate_df` / `join_key` and
  `_resolve_model_spec_from_pandas` are gone. The fitted model is `model.result`
  (a VIResult) plus Params. Saved layout: `metadata/` + `result/` (+
  `covariate_spec.json`); the old layout (`manifest.json` + `model_spec.pkl` +
  `covariate_names.json` at the top) does not load.

- A saved VIResult (and so a checkpoint, and a model's `result/`) keeps its arrays in
  a fresh `params_<n_iterations>_<random>/` directory named by the manifest's
  `params_dir`, locally as well as remotely; code that read `<dir>/params/*.npy`
  directly should use `load_result` (docs/design/persistence.md). Directories in the old local layout
  still load.

### Removed
- `spark_vi.mllib._common._PersistableModel` (internal; replaced by
  `_ResultStagePersistence`).
- The per-node supervised readout (`spark_vi.readout`, `spark_vi.mllib.readout`'s
  `DagHeadsEstimator` / `DagHeadsModel`) and the exact ranking metrics
  (`spark_vi.eval.metrics`) left the package; they belong to the application that
  uses them. Models saved through MLlib persistence with those classes do not load.
- The simulator-study helpers (`spark_vi.eval.topic.seed_panel`, the recovery parts of
  `concentration_recovery`).

### Added
- `OnlineSTMEstimator(spectralAnchorFloor=...)`: which terms may anchor the spectral
  init, on either path: `marginal` (as frequent as the average term; the dense
  default) or `docFreq` (in at least `spectralMinDocFreq` documents; the scalable
  default, and R's rule at 1). `auto` (default) keeps each path's rule. The fit
  records the floor it used. `scalable_spectral_init_beta(marginal_floor=...)` passes
  the scalable path's mean-marginal option through (#8).
- `OnlineSTMEstimator(gammaPrior=..., referenceTopicIndex=...)` and `OnlineSTM(gamma_prior=...,
  gamma_prior_max_iter=..., reference_index=...)` (#9).
- `OnlineSTMEstimator(spectralScale=...)` / `OnlineSTM(spectral_scale=...)`: start the
  variational topics at the spectral initialization scaled to the corpus (about
  tokens / K pseudo-counts per topic) instead of 100, so the first E-step reads the
  initialization as it is. Unset keeps the previous start (#3).
- `spectral_init_beta(min_doc_freq=...)`: an opt-in document-frequency floor for
  anchor words on the dense path, instead of the mean-frequency floor (#3).
- `OnlineHDPEstimator(caviWarmupExit=...)` exposes `OnlineHDP`'s `cavi_warmup_exit`
  (the reference implementation's stopping rule), default False (#2).
- `OnlineLDAModel` and `OnlineHDPModel` implement `logLikelihood` and `logPerplexity`
  (they raised `NotImplementedError`): the model's variational bound on the scored
  documents with the global parameters fixed, and its negative per token, as in
  MLlib's LDA.
- `OnlineSTMModel.transform`: each document's topic proportions (the gated mode of its
  logistic-normal posterior) from its words and covariates; rows with a null
  covariate get a null, an unseen categorical level fails the job. Also
  `describeTopics`, `topicCorrelation`, `topicBlockPartition`, `encodeCovariates`.
- A formula model saves its covariate spec as JSON (the formula and the schema-frame
  it was fitted on) and rebuilds it on load; no pickle in any saved model.
- The public API is what the public packages export in `__all__`
  (`spark_vi.core`, `.models`, `.models.topic`, `.mllib`, `.dag`, `.eval.topic`,
  `.io`, `.diagnostics`), pinned by a test. Newly exported: `OnlineSTM`,
  `TopicBlockPartition`, `leaves_first_seeds`, `gate_open_seed_counts` (from
  `spark_vi.models.topic`); `DagLayout`, `parse_dag`, `fit_node_set`,
  `learn_node_set`, `count_support`, `count_support_spark`, `drop_nodes`, `NodeSet`,
  `ParsedDag` (from `spark_vi.dag`); `heldout_split`, `support_fraction`,
  `support_fraction_by_domain`, `doc_concentration` (from `spark_vi.eval.topic`).
  Other submodules are internal.
- `VIConfig.blas_threads` (default 1): the BLAS thread limit per E-step worker in both
  engines, applied with `threadpoolctl` (a new dependency) and restored afterwards
  (docs/design/blas-threads.md). Without it, workers sharing a machine can run several times slower.
- `gate_open_seed_counts` accepts an in-memory list of documents as well as an RDD,
  and `leaves_first_seeds` returns the `(open_seed, init_seed)` pair
  `DagGatedOnlineLDA.set_gate_schedule` takes: a leaves-first DAG-gated fit can run
  with `LocalRunner` and no Spark.

### Changed
- STM follows R's `stm` in four more defaults (#9). Fitted STM results change slightly
  (poliblog5k, full batch: median matched JSD to R 0.233 -> 0.226; minibatch SVI
  0.185 -> 0.210, within the spread of nearby optima, see the benchmark):
  - **The reference topic is the last topic** (the last background topic with
    `topicBlocks`), as R pins topic K, the last anchor; it was topic 0.
    `referenceTopicIndex` / `reference_index` picks another. **Saved-model
    semantics:** Γ's zero column, and Σ's inert row and column, are now the last
    topic's, and Γ's other columns are log-odds against it. The fit records the index
    (`stm_hardening.reference_index`); `OnlineSTMModel.transform` reads it, and a model
    saved before 0.2.0, which records none, keeps topic 0.
  - **Γ's M-step is R's Bayesian regression** (`gammaPrior="pooled"`): per topic, a
    variational linear regression with a learned precision shared by the
    coefficients (the intercept unpenalized), R's `vb.variational.reg`.
    `gammaPrior="ridge"` is the previous least squares with `sigmaRidge`.
  - **Σ starts at 20 I** under the free covariance of an ungated fit, R's start
    (`sigmaInit` unset; 1 for a gated fit and under the correlation-based Σ models).
  - **The per-document optimizer's cap is 500 iterations**, R's (`lbfgsMaxIter`; was
    50). It does not bind on poliblog5k (median 16 iterations, max 35).
  The full-batch convergence tolerance (1e-4) and the per-document cold start are
  kept; `docs/design/stm.md` says why.
- `sigmaRidge`'s description said it was added to Σ's diagonal; it is the ridge of
  Γ's least-squares update, and never touched Σ.
- `OnlineSTM`'s `local_update` adds a `MuSq` statistic (each topic's sum of squared
  document modes), which the pooled Γ update needs; code that calls `update_global`
  with its own statistics must supply it, or use `gamma_prior="ridge"`.
- STM: Σ is a free covariance by default, as in R's `stm` (`opt.sigma` at its
  default `sigma.prior = 0`): `OnlineSTMEstimator(estimateSigmaDiagonal=True)`, and
  `OnlineSTM(estimate_sigma_diagonal=None)` resolves to it. Before, Σ was a
  correlation with unit diagonal, which is now `estimateSigmaDiagonal=False`. Left
  unset, the default gives way to `estimateGlobalScale` or a `sigmaDiagonalPin`
  other than 1. Gated fits (`topicBlocks`) take the free covariance too, starting at
  Σ = I (an ungated fit starts at R's 20·I); measured on a gated fit of about 240,000
  documents it converges, with a 5% better ELBO than the unit diagonal at 2.6 times
  the cost per iteration (docs/design/stm.md). Fitted
  ungated STM results change: on poliblog5k the topics are nearly the same (median
  matched JSD to R 0.185, against 0.187) and Σ's diagonal median is 3.2 (R's: 6.5);
  on a planted corpus whose true Σ has diagonal 4 the covariate effects are
  recovered at slope 0.97 against the truth, 0.61 under the unit diagonal. The
  `stm_hardening` metadata records the Σ model the fit used (#7).
- STM: a gated fit's Σ update is the factored maximum-likelihood estimate
  (`gatedSigma="factored"`, `OnlineSTM(gated_sigma=...)`), positive definite on every
  document's allowed set; `"pairwise"` is the update before. Foreground blocks of
  different groups are conditionally independent given the background, so a document
  in several groups no longer has its cross-group pairs estimated from its own scatter
  (use `"pairwise"` for that). `local_update` adds a `bg_scatter_groups_stat`
  statistic, which code calling `update_global` with its own statistics on a gated
  model must supply. Fitted gated STM results change (docs/design/stm.md).
- `OnlineSTMEstimator` starts the variational topics at the spectral initialization
  scaled to the corpus (tokens / K pseudo-counts per topic), as R's `stm` uses its
  spectral start; it was 100 pseudo-counts, which the first E-step read as much
  sparser topics. Fitted STM results change: on poliblog5k the topics move from a
  median Jensen-Shannon divergence of 0.45 to R's to 0.19, and the covariate effects
  from 0.30 to 0.71 of R's. `spectralScale=100` approximates the old start (#3).
- `OnlineSTM`'s repair of an indefinite Laplace Hessian floors its eigenvalues at the
  prior precision's smallest eigenvalue (it used a tiny relative floor, which let a
  free Σ's variance run away). Unchanged under the unit-diagonal Σ, where
  it never triggered (#3).
- `LocalRunner` fits that fork (`processes > 1`) take turns within a process. Two
  such fits in two threads could hang a worker (about 1 run in 20): a fork while the
  other thread was inside NumPy / BLAS copied its held locks into the child. The BLAS
  thread limit for forked workers is now set in the parent and inherited.
- On Python 3.12 and later, spark-vi depends on `setuptools`: pyspark 3.5's
  `pyspark.ml` imports `distutils`, which Python 3.12 removed, so MLlib stages failed
  in Spark's Python workers without it.
- `OnlineHDP`'s E-step read the topics as Dirichlet(η + λ), counting η twice (the
  update already adds η to λ). It now reads Dirichlet(λ). Fitted values change,
  slightly for used topics, and unused topics now relax to Dir(η) rather than
  Dir(2η), so ELBO values shift; `transform` on a saved model gives slightly
  different θ. Found while comparing with the reference implementation.
- `OnlineHDP(cavi_warmup_exit=True)`, opt-in: the reference implementation's
  per-document stopping rule, which in practice skips the stick-breaking priors for
  most documents and spreads usage over more topics. The default is the paper's
  algorithm, which concentrates documents on a few broad topics on real corpora
  (`docs/design/hdp.md`, "Topic collapse").
- `OnlineLDAModel` and `OnlineHDPModel` use MLlib persistence (docs/design/mllib-stages.md): `save(path)`
  writes `metadata/` (Params) and `result/` (the VIResult), refuses an existing path
  (`write().overwrite().save(path)` replaces it), and the models work inside a saved
  `PipelineModel`.
- Params metadata is written and read by spark-vi's own code in MLlib's format
  (`params_metadata_json`), no longer through pyspark private API; pyspark is declared
  `>=3.5` with no upper bound.
- The held-out split and predictive log-likelihood used by STM and `predictive_gain`
  live in `spark_vi.eval.topic.heldout`.
- `DagGatedLDAModel.transform` ships its scoring table (E[log β]) to the executors as a
  memory-mapped `.npy` (`spark_vi.core.broadcast.ship_array`) instead of a broadcast:
  one copy per executor rather than one per Python worker, and no pickled object near
  the 2 GB cap. Scores are bit-identical.
- `DagGatedLDAEstimator(engine="local")` computes the leaves-first seeds and the
  empirical-Bayes α histogram from the documents it collected, not with further Spark
  passes. Same results.
- Saving is crash-safe in the same way everywhere (docs/design/persistence.md): arrays go into a fresh
  directory, then the manifest is replaced atomically (`fs.replace_bytes`: temp file
  and rename locally and on HDFS, a direct write on an object store). A crash
  mid-save leaves the previous checkpoint loadable; before, a local crash during
  the renames, or an HDFS crash during the manifest write, could leave it torn.
- Packaging metadata is standard `[project]` (PEP 621): version 0.2.0, Python
  `>=3.10` (3.13 with pyspark 4), extras `formula`, `docs`, `dev`.
- A saved STM covariate spec stores a pandas string-typed column (pandas 3's default
  `str`, or `string`) as `object`, so it rebuilds the same under pandas 2 and 3
  (pandas 3 refused it before).
- DAG node ids and term ids are strings; a non-string label raises `TypeError`.
- `DagGatedLDA`: `topicConcentration` accepts one value per domain; a node block is
  flat only when every domain of every one of its topics is flat
  (`nodeStatistics` reports `supportFractionByDomain` and `dataMassByDomain`).

### Fixed
- STM: Σ was symmetric only to rounding. The per-document Laplace covariance came from
  `np.linalg.inv` of the Hessian, whose result is not exactly symmetric, and it enters
  the Σ scatter; with a near-singular fitted correlation that alone could give Σ a
  smallest eigenvalue of about -5e-9. The inverse is now symmetrized.
- STM: a gated fit could stop with `LinAlgError: Singular matrix` when a topic pair's
  clipped correlation reached exactly ±1, making the prior over a document's allowed
  topics singular while still passing Cholesky on rounding. The prior inverse now
  takes the eigenvalue-floor repair in that case too.
- STM: a gated fit's Σ could be indefinite over a document's allowed topics (the
  per-pair update mixes moments of different sets of documents), and the E-step's
  eigenvalue floor then replaced the prior the model had estimated (#19). The
  factored update (Changed) is positive definite by construction.

## [0.1.0]

The version the package has carried during development; never released.
