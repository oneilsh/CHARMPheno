# Design notes

These notes record why spark-vi is built the way it is: the decisions behind the
framework, the engines and the models, the alternatives that were weighed, and what
each choice costs. Each note states the decision as it stands in the current code;
where a decision was revised, the note gives the revised form and says what it
replaced only when that explains the present design. They are not user guides: the
guides and the API reference cover how to use the package.

Each note has the same shape: **Context**, **Decision**, **Alternatives considered**,
**Consequences**.

## Framework

- [Two engines, one model contract](two-engines.md): the `VIModel` contract, the
  shared SVI loop, `VIRunner` (Spark) and `LocalRunner` (in memory), and what is
  out of the package's scope.
- [Minibatch sampling](minibatch-sampling.md): per-iteration sampling with
  replacement, runner-side rescaling of the statistics, the step-size schedule, and
  why a full-batch fit steps at ρ = 1.
- [Persistence](persistence.md): one `VIResult` format for checkpoints and final
  results, resume, and the crash-safe save scheme on local, HDFS and object-store
  paths.
- [MLlib stages](mllib-stages.md): the Estimator / Model shims, their Param naming,
  explicit rejections, and MLlib-compatible persistence without private pyspark API.
- [Broadcasts](broadcasts.md): why per-iteration broadcasts are destroyed rather than
  unpersisted, why nothing array-shaped rides a task closure, and when large arrays
  are shipped as memory-mapped files instead.
- [BLAS threads](blas-threads.md): one BLAS thread per E-step worker by default.

## Models

- [Online LDA](lda.md): the SVI LDA engine and its concentration-parameter
  optimization.
- [Online HDP](hdp.md): the HDP port, its departures from the reference code, and
  the closed-form stick-concentration M-step.
- [Structural topic model](stm.md): the prevalence STM, its two-step Laplace E-step,
  stochastic-EM M-step, and the stabilizers its logistic-normal prior needs.
- [STM covariates](stm-covariates.md): covariates from DataFrame columns or an
  R-style formula, categorical-level discovery with Spark, and a pickle-free saved
  covariate spec.
- [Spectral initialization](spectral-init.md): anchor-word initialization for the STM,
  dense and random-projection variants, and the vocabulary-size routing between them.
- [DAG-gated LDA](dag-gated.md): LDA with topic blocks gated by a label DAG, and its
  engineering decisions.

## Evaluation

- [Topic coherence](coherence.md): NPMI over whole-document co-occurrence, the
  reference corpus, and the minimum pair count.
