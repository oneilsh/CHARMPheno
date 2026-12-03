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
    covariate effects about a third of R's size (#3). Also since 0.2.0, \(\Sigma\) is
    a free covariance by default, as in R; before, it was a correlation with unit
    diagonal, which is now `estimateSigmaDiagonal=False` and the default of gated
    fits only (#7).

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
covariates only; content covariates are [not supported](#content-covariates-are-not-supported)). The last topic is a reference
with \(\eta_{d,K-1} = 0\), as in R's `stm`, which removes the softmax's translation
freedom, so its column of \(\Gamma\) is 0 and the other columns are log-odds relative
to it. (Before 0.2.0 the reference was topic 0; a model saved then keeps it.)

Each document's \(\eta_d\) is fitted by L-BFGS to its posterior mode and given a
Laplace (Gaussian) approximation there; the topics are updated by a natural-gradient
step, as in online LDA, and \(\Gamma\), \(\Sigma\) by a damped regression on the
documents' modes. \(\Sigma\) is estimated as a free covariance, as R's `stm` does,
gated fits included; a correlation with unit diagonal (`estimateSigmaDiagonal=False`)
is available as a stabilizer. The [STM design note](../design/stm.md) has the details and
the stabilizers that make the fit reliable (the reference topic and spectral
initialization).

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
| `spectralAnchorFloor`, `spectralMinDocFreq` | `auto`, 5 | which terms may be anchors: as frequent as the average term (`marginal`, the dense default) or in at least `spectralMinDocFreq` documents (`docFreq`; at 1, R's rule) |
| `referenceTopic`, `referenceTopicIndex` | on, the last topic | pin one topic's \(\eta\) at 0: the last (background) topic, as R's `stm` |
| `estimateSigmaDiagonal` | on | \(\Sigma\) a free covariance, as R's `stm`; off: a correlation with unit diagonal |
| `estimateGlobalScale`, `sigmaDiagonalPin` | off, 1.0 | instead, \(\Sigma = c R\) with \(R\) a unit-diagonal correlation and \(c\) one estimated scale, or \(c\) given; either replaces the default free covariance |
| `gatedSigma` | `factored` | \(\Sigma\)'s update in a gated fit: the maximum-likelihood covariance of the documents' allowed sets, positive definite on each (`factored`), or each entry from the documents sharing its pair (`pairwise`, before 0.2.0) |
| `minPairSupport` | 1 | documents a topic pair needs before its correlation is estimated (`factored`: a group, before its block is re-estimated) |
| `lbfgsMaxIter`, `lbfgsTol` | 500, 1e-4 | the per-document optimization (500 is R's cap) |
| `sigmaInit` | 20 (free covariance, ungated), else 1 | \(\Sigma\)'s start, \(\sigma I\); R starts at \(20 I\) |
| `gammaPrior`, `sigmaRidge` | `pooled`, 1e-6 | \(\Gamma\)'s update: R's Bayesian regression with a learned shrinkage of the coefficients (`pooled`), or least squares with a ridge (`ridge`) |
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
run the same inference (R: batch variational EM to convergence; spark-vi: stochastic
variational inference for the topics and stochastic EM for \(\Gamma\) and
\(\Sigma\)), and topic models have many good optima, so the benchmark also measures
how far apart two R fits land.

With the example's settings and the stage's defaults, spark-vi lands closer to R than
R's two initializations land to each other:

| | spark-vi (defaults) | spark-vi, unit-diagonal \(\Sigma\) | spark-vi before 0.2.0 | R (spectral init) vs R (LDA init) |
|---|---|---|---|---|
| matched topics, median Jensen-Shannon divergence | 0.185 | 0.187 | 0.45 | 0.31 |
| matched pairs with divergence below 0.2 | 11 of 20 | 11 of 20 | 1 of 20 | 7 of 20 |
| rating effect on matched topics: correlation, slope | 0.76, 0.70 | 0.76, 0.72 | 0.63, 0.30 | 0.76, 0.53 |
| sign of the rating effect agrees, where R's is at least 0.01 | 11 of 11 | 11 of 11 | 9 of 11 | 9 of 11 |
| wall time on 4 cores | 100-130 s vs R's 54 s | 96 s | 105-140 s | |

The change before 0.2.0 that mattered most is the scale of the spectral start (#3):
at 100 pseudo-counts per topic the first E-step read much sparser topics than the
initialization holds, and the fit settled where topics are sharper than R's,
documents flatter, and rating effects a third of R's. The model of \(\Sigma\)
changes little on poliblog5k but matters where the documents' spread in \(\eta\) is
far from unit scale: on a planted corpus whose true \(\Sigma\) has diagonal 4, the
unit diagonal recovers the covariate effects at slope 0.61, the free covariance (now
the default) at 0.97, as R does. The benchmark lists every difference between the two
implementations and measures them one at a time; the largest remaining one is the
spectral initialization's anchor candidates. R admits every term; spark-vi's dense
default admits terms at least as frequent as the average term. On poliblog5k, whose
vocabulary is pruned to terms in 51 or more posts, R's rule
(`spectralAnchorFloor="docFreq"`) picks R's anchors and the full-batch fit lands at
divergence 0.020 from R's (0.226 with the default). On a vocabulary with rare terms R
anchors topics on them: on 20 Newsgroups the default's topics were more coherent and
predicted held-out posts better than both R's and those from R's rule, and on the
tests' planted corpora R's rule recovers 0-2 of 14 planted topics against 14. The
default is kept; take the option to reproduce R on a pruned vocabulary. The full numbers are in the benchmark's
[`results.md`](https://github.com/oneilsh/spark-vi/blob/main/benchmarks/stm_r_comparison/results.md).

**Topics: a Dirichlet, not a point estimate.** R's `stm` keeps the topics \(\beta\) as
a point estimate (the normalized expected word counts, without content covariates)
and its E-step reads \(\log\beta\). That follows from its content-covariate model
(SAGE), in which \(\beta\) is log-linear in the covariates and has no conjugate
Dirichlet, so R fits it as a point estimate throughout. spark-vi keeps the variational
Dirichlet \(q(\beta_k) = \mathrm{Dir}(\lambda_k)\) and reads
\(E[\log\beta]\): it carries each topic's uncertainty and smoothing into the E-step,
it is the standard choice without SAGE, and it is the same machinery as spark-vi's
other topic models. With the spectral start at the corpus's scale the two behave
almost the same: R's fitted topics are a fixed point of spark-vi's updates (started
there, spark-vi stays within divergence 0.008, effect slope 0.97), and reading the
topics as a point estimate moves spark-vi's full-batch fit from divergence 0.233 to
R's to 0.201. Run much longer (to R's convergence tolerance), the Dirichlet's topics
keep sharpening a little, which is why spark-vi keeps its own tolerance. The
[design note](../design/stm.md) has the details.

## Content covariates are not supported

R's `stm` also takes content covariates (`content = ~ x`), which change the topics
themselves: each level of the covariate gets its own version of every topic, through
the SAGE model, where a topic's word distribution is log-linear in the covariate with
sparse deviations. spark-vi implements prevalence covariates only. SAGE's topics have
no conjugate Dirichlet and no natural-gradient update (R refits them by a penalized
regression over the whole vocabulary at every M-step), the regression grows with the
vocabulary times topics times levels, and the E-step and the minibatch update would
need level-specific topics and statistics; the [STM design
note](../design/stm.md) has the details. To see how a covariate changes the words of
a topic, fit one model per level and match the topics (as the benchmark's
`compare.py` matches two fits); a prevalence covariate only changes how much each
level uses each topic.

Design: the [STM](../design/stm.md) and [STM covariates](../design/stm-covariates.md)
design notes; spectral initialization in [spectral init](../design/spectral-init.md).
