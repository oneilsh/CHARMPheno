# MLlib stages

## Context

The engines take RDDs of model-specific rows ([two engines](two-engines.md)). Most
Spark users work with DataFrames and `pyspark.ml` Pipelines, and expect a topic model
to look like `pyspark.ml.clustering.LDA`: Params, `fit`, `transform`, `save`, `load`.
Each model therefore has an Estimator / Model pair in `spark_vi.mllib.topic`: LDA,
HDP, STM and DAG-gated LDA.

## Decision

**Subclass MLlib's base classes.** The stages subclass `pyspark.ml.base.Estimator`
and `Model`, not the concrete MLlib LDA, which gives Pipeline integration and Param
introspection without committing to every MLlib LDA Param. All SVI logic stays in the
engine; a shim converts columns to rows, builds the `VIConfig`, runs the runner and
wraps the `VIResult`.

**MLlib's names where they map.** Shared Params use MLlib's names exactly (`k`,
`maxIter`, `learningOffset`, `learningDecay`, `subsamplingRate`, `docConcentration`,
`topicConcentration`, `optimizeDocConcentration`, `featuresCol`,
`topicDistributionCol`, `optimizer`); extras follow MLlib's camelCase. A Params mixin
shared by the Estimator and the Model declares the surface once. Where a model has no
MLlib analogue the mapping is stated: for HDP, `k` is the corpus truncation $T$ (the
upper bound on topics), `docTruncation` the per-document truncation, and
`corpusConcentration` the corpus-stick concentration $\gamma$. Fitted values are
methods with a `trained` prefix (`trainedAlpha()`), not properties: a property named
like a Param shadows the Param descriptor and breaks the `_set` that copies Params
from Estimator to Model.

**Vector column in, vector column out.** The input is one Vector column, the shape
`CountVectorizer` produces; `transform` appends the per-document topic distribution
through a UDF over `infer_local`, which keeps every other column.

**Explicit rejections.** A configuration the engine cannot honour fails at fit time
with a message, rather than falling back silently: `optimizer` other than `"online"`;
for HDP, vector concentrations. `logLikelihood` and `logPerplexity` raise
`NotImplementedError` and point to the ELBO trace.

**Siblings, not a generic adapter.** Each model's Param surface differs enough
(HDP's two truncations and three concentrations, STM's covariates, the DAG-gated
model's DAG and labels) that a generic `VIModel`-to-MLlib adapter would abstract only
the mechanical parts, which live in shared helpers instead.

**Persistence MLlib can read.** Every fitted Model saves as `metadata/` (MLlib's
Params metadata document, `part-00000` plus `_SUCCESS`) and `result/` (the
`VIResult`, [persistence](persistence.md)), with `PipelineModel` save / load and
MLlib's refuse-unless-overwrite rule. The metadata is written and parsed by spark-vi's
own code from the public `Params` API, in MLlib's key order and layout; a fixture
written by pyspark's private writer pins the document byte for byte. pyspark is
therefore declared `>=3.5` with no upper bound. The STM's covariate spec is saved
beside the result as JSON ([STM covariates](stm-covariates.md)); its `topicBlocks`
Param is held as a JSON string so it round-trips through the metadata.

## Alternatives considered

- **Call pyspark's private `DefaultParamsWriter` / `DefaultParamsReader` helpers.**
  Any release may change them; it would force an upper bound on pyspark.
- **A bare `VIResult` directory as the saved model.** No Params, no Pipeline support.
- **Silent fallback for unsupported settings.** It misleads about what was fitted.

## Consequences

- `save` refuses an existing path; `write().overwrite().save(path)` replaces it.
- `load` reads only a saved stage. A bare result directory (a checkpoint written by
  `saveDir`, or `save_result` output) is wrapped with
  `OnlineLDAModel(load_result(path))` and the like, with Params at their defaults.
  There is no compatibility with older saved layouts.
- `Model.load` checks the saved class against the calling class.
- The remaining underscore pyspark API is deliberate: `Params._dummy`, `_set`,
  `_setDefault`, `_resetUid` and `_input_kwargs` (the documented pattern for Python
  stages, which pyspark's own stages use), and `sc._jvm` / `sc._jsc` /
  `SparkContext._active_spark_context` for Hadoop-filesystem access and context
  checks, for which PySpark has no public route.
- The LDA, HDP and STM Estimators are not persisted, only their fitted Models; the
  DAG-gated Estimator saves its Params (it is the one with a large configuration
  worth keeping).
