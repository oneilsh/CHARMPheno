# Structural topic model

The structural topic model (Roberts, Stewart and Airoldi, 2016) lets document
metadata shape topic prevalence: each document's topic proportions are drawn from a
logistic-normal prior whose mean is a regression on the document's covariates, so the
fit estimates how a covariate (a source, a date, a group) shifts what documents talk
about, and uses that information while it finds the topics.

!!! note "Compared with R's `stm`"
    The estimator follows R's `stm` as closely as stochastic inference allows; the
    [comparison with R](#compared-with-rs-stm) below lists where they differ. Since
    0.2.0 the spectral initialization enters at the corpus's scale, as R uses it:
    before, it entered as 100 pseudo-counts per topic, which gave sharper topics and
    covariate effects about a third of R's size (#3).

- **Model:** `spark_vi.models.topic.OnlineSTM`: Laplace-approximated E-step and a
  stochastic-EM M-step for \(\Gamma\) and \(\Sigma\), with optional topic-block gating
  (`TopicBlockPartition`).
- **MLlib stage:** `spark_vi.mllib.OnlineSTMEstimator` / `OnlineSTMModel`. Covariates
  are columns of the input DataFrame: a vector column with its names, or a formula
  over the columns (`covariateFormula`, needs the `formula` extra). `transform` adds
  each document's topic proportions.

## The model

For \(K\) topics over a vocabulary of \(V\) words, and a covariate vector
\(x_d \in \mathbb{R}^P\) per document (an intercept column included):

\[
\beta_k \sim \mathrm{Dir}(\eta), \qquad
\eta_d \sim \mathcal{N}(\Gamma^\top x_d,\ \Sigma), \qquad
\theta_d = \mathrm{softmax}(\eta_d),
\]
\[
z_{dn} \sim \mathrm{Cat}(\theta_d), \qquad w_{dn} \sim \mathrm{Cat}(\beta_{z_{dn}}).
\]

\(\Gamma\) (\(P \times K\)) carries the covariate effects on prevalence and \(\Sigma\)
the topic correlations. The topics \(\beta\) are shared by all documents (prevalence
covariates only; content covariates are not implemented). Topic 0 is a reference with
\(\eta_{d0} = 0\), which removes the softmax's translation freedom, so its column of
\(\Gamma\) is 0 and the other columns are log-odds relative to it.

Each document's \(\eta_d\) is fitted by L-BFGS to its posterior mode and given a
Laplace (Gaussian) approximation there; the topics are updated by a natural-gradient
step, as in online LDA, and \(\Gamma\), \(\Sigma\) by a damped regression on the
documents' modes. The [STM design note](../design/stm.md) has the details and the
stabilizers that make the fit reliable (the reference topic, spectral initialization,
and a unit-diagonal \(\Sigma\)).

## Parameters

| Param | Default | Meaning |
|---|---|---|
| `k` | 10 | number of topics |
| `maxIter` | 20 | iterations (minibatch steps) |
| `subsamplingRate` | 0.2 | fraction of the documents per minibatch; `1.0` is full batch |
| `learningOffset`, `learningDecay` | 64, 0.7 | step size \(\rho_t = (\tau_0 + t)^{-\kappa}\) |
| `featuresCol` | `features` | word-count vector per document (as `CountVectorizer` makes) |
| `covariatesCol`, `covariateNames` | `covariates`, none | a covariate vector column and its \(P\) term names |
| `covariateFormula` | empty | an R-style formula over the DataFrame's columns instead |
| `categoricalCols`, `maxLevels` | auto, 10,000 | formula columns treated as factors, and their level cap |
| `spectralInit`, `spectralMethod` | on, `auto` | anchor-word initialization of the topics ([spectral init](../design/spectral-init.md)) |
| `referenceTopic` | on | pin topic 0's \(\eta\) at 0 |
| `sigmaDiagonalPin`, `estimateGlobalScale`, `estimateSigmaDiagonal` | 1.0, off, off | how \(\Sigma\)'s diagonal is set: pinned (default), one estimated scale, or estimated per topic |
| `minPairSupport` | 1 | documents a topic pair needs before its correlation is estimated |
| `lbfgsMaxIter`, `lbfgsTol` | 50, 1e-4 | the per-document optimization |
| `topicBlocks`, `docGroupCol` | none | gated topic blocks per document group |
| `seed` | none | minibatch sampling and initialization |

## Giving covariates

**A vector column.** Build the design matrix yourself (an intercept column, dummy
codes, a spline basis, anything) and put each document's row in a vector column:

```python
from pyspark.ml.linalg import Vectors
rows = [(Vectors.sparse(V, idx, cnt), Vectors.dense([1.0, liberal, *spline_of_day]))
        for idx, cnt, liberal, spline_of_day in ...]
stm = OnlineSTMEstimator(k=20, covariatesCol="covariates",
                         covariateNames=["(Intercept)", "ratingLiberal", ...])
```

**A formula** (`pip install spark-vi[formula]`). The design matrix is built per
partition from the DataFrame's columns; categorical levels are discovered with Spark
first, and the fitted model stores the formula so `transform` encodes new rows the same
way:

```python
stm = OnlineSTMEstimator(k=20, covariateFormula="~ C(rating) + day")
```

Formulas are encoded statelessly per partition, so transforms that learn from the
data (`bs`, `ns`, `cr`, `scale`, `center`, `standardize`) are rejected; for a spline,
build the basis into a vector column, as the example below does.

## Example: political blogs, 2008

poliblog5k is the corpus the R `stm` package uses for its own worked example: 5,000
posts from six US political blogs in 2008, stemmed, with a 2,632-word vocabulary, each
post labelled with its blog's leaning (`rating`, Conservative or Liberal) and its day of
the year (`day`). [`examples/data_poliblog.py`](https://github.com/oneilsh/spark-vi/blob/main/examples/data_poliblog.py)
downloads the R package's source from CRAN (a pinned, checksummed version) and reads
the data with the pure-Python `rdata` package, so no R is needed
(`pip install spark-vi[examples]`). The full script is
[`examples/stm_poliblog.py`](https://github.com/oneilsh/spark-vi/blob/main/examples/stm_poliblog.py).

The prevalence model is R's `~ rating + s(day)`: an intercept, a Liberal indicator, and
a cubic B-spline of the day with 10 columns, built exactly as R's `stm::s()` builds it:

```python
--8<-- "examples/stm_poliblog.py:design"
```

The fit, with 20 topics, a quarter of the posts per step and 60 steps:

```python
--8<-- "examples/stm_poliblog.py:fit"
```

Reading it: the top words per topic (`describeTopics`), the rating effect implied by
\(\Gamma\) (the change in each topic's expected share when a post is switched from
Conservative to Liberal, other covariates held at the post's own values), and each
post's topic proportions from `transform`:

```python
--8<-- "examples/stm_poliblog.py:read"
```

On 4 local cores the fit takes about two minutes. Among its topics are the Iraq war
(*iraq war forc secur militari iraqi*), the primaries (*hillari clinton democrat parti
win*), Sarah Palin, energy prices, and the Bush administration (*bush said report news
presid former*); the last is the topic the Liberal rating raises most, by about 4
points of expected share, and the topic built around Obama and Jeremiah Wright is among
those it lowers most.

## Compared with R's `stm`

[`benchmarks/stm_r_comparison/`](https://github.com/oneilsh/spark-vi/tree/main/benchmarks/stm_r_comparison)
fits R's `stm` 1.3.10 and spark-vi to poliblog5k with the same K, the same prevalence
design and spectral initialization, and compares them. The two implementations do not
run the same inference (R: batch variational EM to convergence, a freely estimated
\(\Sigma\), a pooled prior on \(\Gamma\); spark-vi: stochastic variational inference,
stochastic EM, \(\Sigma\) with unit diagonal), and topic models have many good optima,
so the benchmark also measures how far apart two R fits land.

With the example's settings, the stage's default fit lands farther from R than R's two
fits land from each other. Started at the corpus's scale (`spectralScale` set to the
token count over K), it lands closer:

| | spark-vi default | spark-vi, `spectralScale` = tokens / K | R (spectral init) vs R (LDA init) |
|---|---|---|---|
| matched topics, median Jensen-Shannon divergence | 0.45 | 0.19 | 0.31 |
| matched pairs with divergence below 0.2 | 1 of 20 | 12 of 20 | 7 of 20 |
| rating effect on matched topics: correlation, slope | 0.63, 0.30 | 0.75, 0.71 | 0.76, 0.53 |
| sign of the rating effect agrees, where R's is at least 0.01 | 9 of 11 | 10 of 11 | 9 of 11 |
| wall time on 4 cores | 105-140 s vs R's 65 s | 100 s | |

The default starts the variational topics at 100 pseudo-counts per topic, which the
first E-step reads as much sparser topics than the spectral initialization holds; the
fit then settles where topics are sharper than R's, documents flatter, and rating
effects a third of R's. `OnlineSTM` starts at the corpus's scale when it is given the
corpus size, and the stage's `spectralScale` sets it; the stage's default is
unchanged. The benchmark lists every difference between the two implementations and
measures them one at a time. Two more matter: the spectral initialization's anchor
candidates (with R's anchors, spark-vi's full-batch fit lands within divergence 0.027
of R's, effect slope 0.95; the floor that excludes them is kept by default because it
protects corpora with widespread noise words), and the model of \(\Sigma\): on a
planted corpus whose true \(\Sigma\) has diagonal 4, the unit diagonal recovers the
covariate effects at slope 0.61, a free covariance (`estimateSigmaDiagonal`) at 0.97,
matching R. The full numbers are in the benchmark's
[`results.md`](https://github.com/oneilsh/spark-vi/blob/main/benchmarks/stm_r_comparison/results.md).

Design: the [STM](../design/stm.md) and [STM covariates](../design/stm-covariates.md)
design notes; spectral initialization in [spectral init](../design/spectral-init.md).
