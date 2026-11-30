# Latent Dirichlet allocation

Latent Dirichlet allocation (Blei, Ng and Jordan, 2003) with online variational Bayes
(Hoffman, Blei and Bach, 2010): \(K\) topics, each a distribution \(\beta_k\) over the
vocabulary; each document has topic proportions \(\theta_d \sim \mathrm{Dir}(\alpha)\),
and each word a topic assignment.

- **Model:** `spark_vi.models.topic.OnlineLDA(K, vocab_size, alpha=1/K, eta=1/K, ...)`,
  rows are `BOWDocument`s.
- **MLlib stage:** `spark_vi.mllib.OnlineLDAEstimator` / `OnlineLDAModel`. Param names
  and defaults follow `pyspark.ml.clustering.LDA` (`k`, `docConcentration`,
  `topicConcentration`, `learningOffset`, `learningDecay`, `subsamplingRate`), with
  optional empirical-Bayes updates of \(\alpha\) (asymmetric) and \(\eta\).
- **Scoring:** `transform` adds each document's topic proportions;
  `describeTopics`, `topicsMatrix`, `logLikelihood` and `logPerplexity` as in MLlib.

The [getting started](../getting-started.md) page fits it both ways. Design: the
[LDA design note](../design/lda.md).

!!! note "Guide in progress"
    A worked example on a public text corpus is planned for this page.
