# spark-vi STM vs R `stm` on poliblog5k

A one-time comparison of `spark_vi.mllib.OnlineSTMEstimator` with the reference
implementation of the structural topic model, the R package
[`stm`](https://cran.r-project.org/package=stm) (Roberts, Stewart and Tingley), on the
corpus that package ships for its own vignette. The numbers are in
[`results.md`](results.md). Nothing here runs in CI, and R is not a dependency of
spark-vi: this folder exists so the comparison can be rerun and checked.

## What is compared

Both sides fit the same model to the same data:

- **data:** poliblog5k from `stm` 1.3.10 (5,000 posts, 2,632 terms). R reads it with
  `data(poliblog5k)`; Python downloads the same source tarball from CRAN and reads
  it with `examples/data_poliblog.py`;
- **K = 20**, prevalence formula **`~ rating + s(day)`**. Python builds the same
  design matrix (`examples/stm_poliblog.py: prevalence_design`, a copy of R's
  `splines::bs(day, df = 10)`), and `compare.py` checks it against R's
  `model.matrix` to machine precision;
- **spectral initialization** of the topics on both sides.

The inference differs, and so will the fits. R's `stm` runs batch variational EM to
convergence, with a Laplace approximation per document, a freely estimated topic
covariance Σ, and a hierarchical prior on the prevalence coefficients.
spark-vi runs stochastic variational inference for the topics, a Laplace E-step per
document, and a stochastic-EM M-step for Γ and Σ, with Σ a free covariance as in R
(since #7; before, it was pinned to unit diagonal, a stabilizer the STM design note
describes and gated fits still use). Neither
fit is "the truth": topic models have many good local optima, so the comparison also
measures how far apart two R fits (spectral vs LDA initialization) and two spark-vi
fits (two seeds) land.

What `compare.py` reports for a pair of fits:

- **topic alignment:** Jensen-Shannon divergence (base 2, in [0, 1]) between
  topic-word distributions, topics paired one-to-one by minimum total JSD, and the
  overlap of the matched topics' top-10 words;
- **rating effect:** per topic, the OLS coefficient of `ratingLiberal` when the
  topic's document proportions are regressed on the design. This is the point
  estimate of R's `estimateEffect(1:K ~ rating + s(day), uncertainty = "None")`,
  computed the same way for both fits; its sign and size are compared on matched
  topics;
- **prior-level rating effect:** the change in softmax(Γᵀx)
  from Conservative to Liberal, averaged over the posts;
- **wall time** of each fit.

## Rerunning

Requirements: R (4.3 was used) with `stm` 1.3.10, and Python with spark-vi, its
`examples` extra and Java for local Spark. On Ubuntu:

```bash
sudo apt-get install -y r-base r-base-dev libxml2-dev libcurl4-openssl-dev libssl-dev
Rscript -e 'install.packages("remotes", repos = "https://cloud.r-project.org")' \
        -e 'remotes::install_version("stm", "1.3.10", repos = "https://cloud.r-project.org")'
pip install "spark-vi[examples]"
```

Then, from the repository root:

```bash
bash benchmarks/stm_r_comparison/run.sh            # about 3 hours on 4 cores
```

`run.sh` fits R twice (spectral and LDA initialization) and spark-vi five times (the
example's SVI settings, a second seed, full batch, an estimated scale of Σ, and Σ's
diagonal pinned at R's median), runs the comparisons and the initial-scale
diagnostic (`init_scale_check.py`): the first run. Then the second: the fits with the
fixes (`--spectral-scale corpus`, `--estimate-sigma-diagonal`), the one-at-a-time
differences (`differences.py`), and the planted corpora (`synthetic.py`). Then #7's: the stage's new default
(the free covariance) against `--unit-diagonal`, and the planted corpora again. Outputs go to the examples' cache directory
(`$SPARK_VI_DATA`, else `~/.cache/spark-vi`) under `stm_r_comparison/`, never into the
repository; `summary.md` there collects everything printed. The single steps:

```bash
Rscript benchmarks/stm_r_comparison/fit_r_stm.R OUT/r_spectral 20 500 Spectral
python benchmarks/stm_r_comparison/compare.py OUT/r_spectral --label svi
python benchmarks/stm_r_comparison/compare.py OUT/r_spectral --candidate OUT/r_lda
```

## Files

- `fit_r_stm.R`: fits R's `stm` and writes β, θ, Γ,
  Σ, the model matrix, the `estimateEffect` point estimates and the run's
  versions and timing.
- `compare.py`: fits spark-vi (or loads a saved fit) and compares two fits.
- `init_scale_check.py`: full-batch spark-vi fits from the spectral initialization
  and from R's topics, at two initial scales of the variational topics (results.md
  explains why).
- `differences.py`: full-batch spark-vi fits with one or more of R's choices switched
  in at a time (the initial scale, Σ's model, the Hessian repair, point-estimate
  topics, R's starting Σ, reference topic, optimizer tolerance, anchor floor, R's own
  spectral initialization), compared with the R fit.
- `synthetic.py`, `fit_r_synthetic.R`: corpora drawn from the STM itself, fitted by R
  and by spark-vi variants, scored against the truth and against R.
- `anchors.py`: the spectral init's anchor-candidate rules on the planted corpora of
  spark-vi's tests.
- `corpora.py`, `fit_r_corpus.R`: R and spark-vi on poliblog5k and 20 Newsgroups
  under each anchor rule, with agreement, NPMI coherence and held-out likelihood.
- `estep_check.py`: how often the per-document optimizer's iteration cap and
  tolerance bind at a fitted model.
- `run.sh`: every run behind `results.md`.
- `results.md`: the numbers, with versions and hardware.
