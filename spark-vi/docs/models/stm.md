# Structural topic model

The structural topic model (Roberts, Stewart and Airoldi, 2016) with prevalence
covariates: each document's topic proportions are logistic-normal with a mean
\(\Gamma^\top x_d\) set by its covariates \(x_d\) and a topic covariance \(\Sigma\), so
the fit estimates how covariates shift topic prevalence.

- **Model:** `spark_vi.models.topic.OnlineSTM`: Laplace-approximated E-step and a
  stochastic-EM M-step for \(\Gamma\) and \(\Sigma\), with optional topic-block gating
  (`TopicBlockPartition`).
- **MLlib stage:** `spark_vi.mllib.OnlineSTMEstimator` / `OnlineSTMModel`. Covariates
  are columns of the input DataFrame: a vector column with its names, or a formula
  over the columns (`covariateFormula`, needs the `formula` extra). `transform` adds
  each document's topic proportions.

Design: the [STM](../design/stm.md) and [STM covariates](../design/stm-covariates.md)
design notes; spectral initialization in [spectral init](../design/spectral-init.md).

!!! note "Guide in progress"
    A worked example on a public corpus with document covariates, compared with the R
    `stm` package, is planned for this page.
