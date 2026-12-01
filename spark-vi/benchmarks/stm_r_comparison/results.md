# Results: spark-vi STM vs R `stm` on poliblog5k

Two runs. The first (2026-11-30, [below](#2026-11-30-the-first-run-before-the-fixes))
found spark-vi's default fit farther from R than R's two initializations are from each
other, and traced it to the scale of the spectral initialization. The second
(2026-12-01) lists every material difference between the two implementations, measures
the important ones one at a time, and reruns the comparison with the fixes. See
README.md for what is compared and how.

**Versions.** R 4.3.3, `stm` 1.3.10; spark-vi 0.2.0, PySpark 3.5.9, Python 3.12.3,
OpenJDK 21. **Hardware.** 4 vCPUs (Xeon, 2.1 GHz), 15 GB RAM, Spark `local[*]`. The
machine was shared with other jobs, so wall times are indicative to within a factor of
about two (the same spark-vi fit took between 105 s and 270 s across runs).

**Data and model.** 5,000 posts, 2,632 terms, 1,005,745 tokens; K = 20; prevalence
`~ rating + s(day)` (12 design columns). The Python design matrix equals R's
`model.matrix` to 5.6e-16. R's `estimateEffect(uncertainty = "None")` point estimates
equal the OLS computed in `compare.py` to 2.6e-4.

## 2026-12-01: the differences, and the fixes

### Summary

- **Three changes, none of which moves the MLlib stage's default fit** (`svi-v2`
  below reproduces `svi`):
  1. *Initial scale.* `OnlineSTM` starts the spectral topics at the scale an E-step
     produces, λ = η + (tokens / K) β₀, when it knows the corpus size (`data_summary`
     key `n_tokens`, or `spectral_scale`; the MLlib Param `spectralScale`). Without
     it, the legacy λ = 100 β₀.
  2. *Hessian repair.* Where a document's Laplace Hessian is indefinite, its
     eigenvalues are floored at the prior precision's smallest eigenvalue, not at
     λ_max · 1e-10. The old floor let one document carry a variance near 1e10, and
     with a free covariance Σ that one document set the M-step's scale: Σ ran away
     (median diagonal 679 after the first M-step, 5e8 after six). Under the default
     unit-diagonal Σ the repair did not trigger on poliblog5k.
  3. *Anchor floor (opt-in).* `spectral_init_beta(min_doc_freq=5)` admits as anchors
     the terms in at least 5 documents (the scalable path's rule) instead of those at
     or above the mean frequency.
- **With the corpus scale, spark-vi lands closer to R than R's two initializations
  land to each other**: median matched JSD 0.19 (SVI, the example's settings) against
  0.31 (R spectral vs R LDA-init), 12 of 20 pairs below 0.2 against 7, and rating
  effects correlating 0.75 with R's at slope 0.71 (before: 0.45, 1 of 20, 0.63, 0.30).
- **With R's anchors as well, spark-vi reproduces R's fit**: median JSD 0.027, 18 of
  20 pairs below 0.2, effects correlating 0.95 at slope 0.95 (full batch). The
  mean-frequency anchor floor is the largest remaining difference: it admits 669 of
  the 2,632 terms and excludes 15 of R's 20 anchors. It stays the default because on
  the planted corpora of spark-vi's tests, whose noise words occur in many documents,
  the document-frequency floor recovers 2 of 14 and 0 of 8 planted topics (14 and 7
  with the mean floor).
- **A free covariance Σ (`estimateSigmaDiagonal`, R's estimator) is now stable** (Σ
  diagonal median 2.7-3.5; R's 6.5, which is a fixed point of spark-vi's E-step and
  M-step to 0.3%) but changes little on poliblog5k. On a planted corpus whose true Σ
  has diagonal 4 it is what recovers the covariate effects (slope 0.97 against the
  truth, 0.61 under the unit diagonal), and there spark-vi with the corpus scale and
  the free Σ matches R: JSD 0.008, effect slope 0.99.
- **What remains is the optimum EM reaches.** From R's own initialization, with R's
  starting Σ = 20 I and a free Σ, spark-vi lands at JSD 0.016 from R (20 of 20 pairs
  below 0.2, effect corr 1.00, slope 0.90). The rest (R warm-starts each document's
  E-step from its last solution and reads the topics as point estimates; spark-vi
  cold-starts, statelessly, and reads E[log β] under the Dirichlet) shifts which
  nearby optimum is reached, not what is estimated.

### The rerun (`run.sh`, the MLlib stage via `compare.py`)

| spark-vi run | fit s | matched JSD median (min-max) | pairs < 0.2 / < 0.3 | top-10 overlap | topic entropy (bits) | largest share | rating OLS corr | slope | signs agree (all / big) | Σ diag median |
|---|---|---|---|---|---|---|---|---|---|---|
| `svi` (2026-11-30): the example, before the fixes | 140 | 0.451 (0.186-0.573) | 1 / 5 | 0.3 | 7.61 | 0.20 | 0.63 | 0.30 | 16/20, 9/11 | 1 |
| `svi-v2`: the example, after them (defaults) | 117 | 0.449 (0.186-0.573) | 1 / 5 | 0.3 | 7.61 | 0.20 | 0.64 | 0.30 | 16/20, 9/11 | 1 |
| `svi-corpus`: `spectralScale` = tokens / K | 100 | 0.187 (0.046-0.382) | 12 / 16 | 0.5 | 9.40 | 0.41 | 0.75 | 0.71 | 15/20, 10/11 | 1 |
| `svi-corpus-cov`: and `estimateSigmaDiagonal` | 102 | 0.186 (0.047-0.401) | 11 / 16 | 0.5 | 9.34 | 0.45 | 0.77 | 0.71 | 16/20, 11/11 | 3.24 |
| `svi-corpus-cov-seed1` | 101 | 0.198 (0.047-0.395) | 10 / 16 | 0.5 | 9.35 | 0.45 | 0.75 | 0.69 | 16/20, 11/11 | 3.23 |
| `full-batch` (2026-11-30, 40 iterations) | 75 | 0.426 (0.180-0.578) | 1 / 5 | 0.4 | 7.57 | 0.20 | 0.70 | 0.35 | 15/20, 9/11 | 1 |
| `full-batch-corpus` | 85 | 0.207 (0.044-0.448) | 10 / 15 | 0.4 | 8.92 | 0.34 | 0.76 | 0.72 | 17/20, 10/11 | 1 |
| `full-batch-corpus-cov` | 169 | 0.233 (0.055-0.523) | 7 / 15 | 0.4 | 8.58 | 0.34 | 0.75 | 0.69 | 17/20, 11/11 | 3.50 |

R (spectral): topic entropy 9.00 bits, largest share 0.37, Σ diagonal median 6.5.
Calibration: R spectral vs R LDA-init, median JSD 0.314, 7 / 9 pairs below 0.2 / 0.3,
rating corr 0.76, slope 0.53 (2026-11-30); spark-vi `svi-corpus-cov` seed 0 vs seed 1,
median JSD 0.004, slope 0.99. The anchor floor is not a Param of the stage, so its
runs are in the next table only.

### The differences

Read from `stm` 1.3.10 (`R/stm.R`, `stm.control.R`, `STMestep.R`, `STMlncpp.R`,
`STMmu.R`, `STMsigma.R`, `STMoptbeta.R`, `STMinit.R`, `STMconvergence.R`, `spectral.R`,
`src/STMCfuns.cpp`) and spark-vi's `OnlineSTM`, spectral initialization and MLlib
stage. "Documented" is whether spark-vi's design notes (`docs/design/stm.md`,
`spectral-init.md`) stated the difference before this audit; all are documented now.
Effects are from the next table unless stated.

| # | area | R `stm` | spark-vi | documented | effect on poliblog5k |
|---|---|---|---|---|---|
| 1 | initial scale of the topics | the spectral β₀ is a point estimate | λ = 100 β₀, read through digamma (now η + tokens / K · β₀ when the corpus size is given) | no | **large**: JSD 0.43 → 0.21, effect slope 0.35 → 0.72 |
| 2 | anchor candidates (spectral init) | any term | terms at or above the mean marginal (dense path); terms in ≥ 5 documents (scalable path) | dense floor yes, its effect no | **large once 1 is fixed**: JSD 0.21 → 0.027, slope 0.73 → 0.95 with the ≥ 5-document floor, which picks R's 20 anchors. Harmful on noisy planted corpora (above) |
| 3 | other spectral-init details | exponentiated-gradient recovery on the simplex; Bayes flip with token frequencies; zero weights → machine epsilon | NNLS then renormalize; flip with Q's row marginals; exact zeros kept | no | small: with R's anchors, the two inits are JSD 0.003 apart, and fits from each land at 0.027 and 0.028 from R |
| 4 | Hessian repair (indefinite H) | raise the diagonal to diagonal dominance | eigenvalues floored at λ_max 1e-10 (now: at the prior precision's smallest eigenvalue) | repair yes, its consequence no | **large with a free Σ**: Σ ran away to 2e7; with R's repair or the new floor it settles at 3.5. None under the unit diagonal |
| 5 | Σ model | free covariance, (residual scatter + Σ_d ν_d) / D, with `sigma.prior` (default 0) shrinkage toward its diagonal | unit-diagonal correlation (default); the free covariance is `estimate_sigma_diagonal`, the same estimator in an ungated fit (R's Σ is its fixed point to 0.3%) | yes, deliberately | small on poliblog5k (JSD 0.21 vs 0.23, slope 0.73 vs 0.69); **large on a planted corpus with Σ diagonal 4** (effect slope 0.61 vs 0.97). The unit diagonal also has optima with near-uniform θ (largest share 0.07-0.10) that some starts reach |
| 6 | topic representation | β a point estimate: the normalized expected counts, no prior; the E-step reads log β | q(β) = Dir(λ), λ = η + counts, η = 1/K; the E-step reads E[log β] | yes | small at convergence (R's topics are a fixed point of spark-vi's updates, JSD 0.008, 2026-11-30); its effect is through 1 |
| 7 | E-step optimizer | BFGS, ≤ 500 iterations, reltol 1e-8, warm-started from the document's last η | L-BFGS-B, ≤ 50 iterations, gtol 1e-4, cold-started at η = 0 | cold start yes | none with a free Σ (identical fits); under the unit diagonal it changes which optimum is reached (topic mass start: JSD 0.21 → 0.25, θ near-uniform) |
| 8 | Σ at the start | 20 I | `sigma_init` I | no | with a free Σ, small: Σ settles at 5.0 instead of 3.5, JSD 0.23 either way; from R's init 0.026 → 0.016 |
| 9 | reference topic | topic K (the last anchor) | topic 0 (the first anchor, here the rarest topic) | yes | small with a free Σ (JSD 0.22 vs 0.23); under the unit diagonal it moves the optimum (the unit diagonal is not invariant to the choice) |
| 10 | Γ M-step | per topic, Bayesian linear regression with a gamma prior on the coefficients' common precision (intercept unpenalized), on the MAP η | ridge 1e-6 on the MAP η | ridge yes | negligible for the rating effect: refitted on R's own η the two differ by 0.0014 (largest coefficient 1.6); up to 0.69 on spline coefficients (R's implied penalty 0.15-1.8 against an X'X diagonal of at least 84) |
| 11 | content covariates (κ), and η | SAGE content model with `content`; none here | not implemented; η is a symmetric Dirichlet prior on β with no R counterpart | yes | none here; η adds 132 pseudo-counts per topic against about 50,000 tokens |
| 12 | convergence | relative change of the bound < 1e-5 (`emtol`), ≤ 500 EM iterations | relative change of the ELBO (with the β KL) < 1e-4 in full batch; minibatch runs `maxIter` | yes | spark-vi stops after 13-30 iterations; at 1e-5 the covariance fit runs 77 and drifts to JSD 0.27 |
| 13 | inference scheme | batch variational EM | SVI for λ, stochastic EM for Γ and Σ | yes | none measurable: SVI 0.19 vs full batch 0.21-0.23 |

### One difference at a time (`differences.py`, full batch)

From the spectral start, full batch, at most 40 iterations at ELBO tolerance 1e-4.
"legacy" is λ = 100 β₀ (the stage's default); "corpus" is λ = η + (tokens / K) β₀;
"huge" is λ = η + 1e9 β₀; "topic mass" weights each topic by its anchor-recovered
share, λ_k = tokens · p(z = k) β₀_k. Toggles are listed in `differences.py`.

| run | JSD to R (median) | pairs < 0.2 | topic entropy (bits) | largest share | rating corr | slope | Σ diag median | iterations |
|---|---|---|---|---|---|---|---|---|
| legacy: base | 0.426 | 1 | 7.57 | 0.20 | 0.70 | 0.35 | 1 | 17 |
| legacy: cov | 0.426 | 1 | 7.54 | 0.21 | 0.72 | 0.36 | 1.44 | 20 |
| legacy: pin6.5 | 0.416 | 1 | 7.62 | 0.23 | 0.74 | 0.37 | 6.5 | 19 |
| legacy: siginit20 | 0.429 | 1 | 7.56 | 0.19 | 0.70 | 0.35 | 1 | 17 |
| legacy: point | 0.202 | 10 | 9.54 | 0.07 | 0.40 | 0.10 | 1 | 22 |
| legacy: df5 | 0.250 | 3 | 7.56 | 0.20 | 0.94 | 0.49 | 1 | 19 |
| huge: base | 0.207 | 10 | 8.91 | 0.34 | 0.75 | 0.72 | 1 | 14 |
| topic mass: base | 0.214 | 9 | 9.04 | 0.26 | 0.63 | 0.35 | 1 | 27 |
| topic mass: tight | 0.250 | 4 | 9.03 | 0.10 | 0.52 | 0.24 | 1 | 21 |
| topic mass: siginit20 | 0.258 | 4 | 9.01 | 0.09 | 0.45 | 0.25 | 1 | 29 |
| topic mass: ref_last | 0.231 | 8 | 8.93 | 0.34 | 0.76 | 0.75 | 1 | 13 |
| topic mass: pin6.5 | 0.220 | 7 | 8.88 | 0.36 | 0.69 | 0.47 | 6.5 | 34 |
| topic mass: cov + legacyrepair | 0.202 | 10 | 8.81 | 0.39 | 0.77 | 0.65 | 2.3e7 | 20 |
| topic mass: cov + rrepair | 0.221 | 9 | 8.58 | 0.34 | 0.77 | 0.71 | 3.46 | 30 |
| **corpus: base** | 0.207 | 10 | 8.92 | 0.34 | 0.76 | 0.73 | 1 | 13 |
| corpus: legacyrepair | 0.207 | 10 | 8.92 | 0.34 | 0.76 | 0.73 | 1 | 13 |
| **corpus: cov** | 0.233 | 7 | 8.58 | 0.34 | 0.75 | 0.69 | 3.50 | 30 |
| corpus: cov + legacyrepair | 0.201 | 10 | 8.83 | 0.39 | 0.77 | 0.66 | 2.5e7 | 17 |
| corpus: cov + tight | 0.233 | 7 | 8.58 | 0.34 | 0.75 | 0.69 | 3.50 | 30 |
| corpus: cov + tol5 | 0.272 | 6 | 8.27 | 0.31 | 0.73 | 0.65 | 3.46 | 77 |
| corpus: cov + siginit20 | 0.229 | 7 | 8.64 | 0.34 | 0.77 | 0.70 | 5.00 | 25 |
| corpus: cov + ref_last | 0.224 | 8 | 8.63 | 0.34 | 0.79 | 0.72 | 3.42 | 28 |
| corpus: cov + point | 0.201 | 10 | 8.80 | 0.35 | 0.71 | 0.69 | 4.44 | 40 |
| corpus: cov + point + siginit20 + ref_last + tight + tol5 | 0.235 | 8 | 8.56 | 0.33 | 0.67 | 0.63 | 4.90 | 200 |
| **corpus: df5** | 0.027 | 18 | 8.99 | 0.33 | 0.95 | 0.95 | 1 | 14 |
| corpus: df5 + cov | 0.025 | 18 | 8.68 | 0.33 | 0.98 | 0.86 | 2.86 | 27 |
| corpus: rinit | 0.028 | 19 | 8.98 | 0.33 | 0.97 | 0.99 | 1 | 14 |
| corpus: rinit + cov | 0.026 | 19 | 8.67 | 0.33 | 0.98 | 0.86 | 2.74 | 27 |
| corpus: rinit + cov + siginit20 | 0.016 | 20 | 8.68 | 0.33 | 1.00 | 0.90 | 5.24 | 24 |

Reading the table:

- **The scale (1)**: any start that digamma reads as β₀ (corpus or huge) gives the
  same fit, 0.207. The topic-mass weighting reaches similar topics (0.214) but not the
  effects (slope 0.35): it starts the small topics with fewer pseudo-counts. The fix
  uses the uniform tokens / K.
- **The anchors (2)** decide the optimum once the scale is right: R's anchors (df5,
  or R's own init) take the fit from 0.21 to 0.027. Both are needed: R's anchors at
  the legacy scale give 0.25.
- **The runaway (4)** is the old repair, not the free covariance: the same fit with
  R's repair or the new floor settles at 3.5. The runaway fits score well on topics
  because Σ ≈ 2e7 is no prior at all, which is not a model anyone means to fit.
- **The unit diagonal (5)** makes the fit path-dependent. With it, a tighter E-step,
  R's Σ = 20 I start, or a point-estimate start each land in an optimum where the
  documents are near-uniform over topics (largest share 0.07-0.10); with a free Σ the
  same toggles change almost nothing.
- R's Σ is a fixed point of spark-vi's M-step: one spark-vi E-step (point-estimate
  topics, tight optimizer) at R's final β, Γ and Σ, then the covariance M-step,
  returns Σ's diagonal median 6.51 from R's 6.54 (median ratio 0.998).

### Planted corpora (`synthetic.py`, `fit_r_synthetic.R`)

Drawn from the STM itself: β_k ~ Dir(0.05); x_d = [1, b_d, u_d] with b_d ~
Bernoulli(0.5) and u_d ~ U(0, 1); η_d ~ N(Γᵀx_d, Σ) with a reference topic and a full
Σ. Effects are the OLS coefficients of b on each topic's document proportions, against
the truth's (or R's) on matched topics. spark-vi runs full batch, at most 60
iterations.

**s1**: D = 4,000, V = 1,500, K = 12, 120 tokens per document, true Σ diagonal 4.

| fit | JSD to truth | effect corr | slope | JSD to R | effect corr (R) | slope (R) | largest share | Σ diag median |
|---|---|---|---|---|---|---|---|---|
| truth | 0 | 1 | 1 | 0.019 | 1.00 | 1.01 | 0.49 | 4 |
| R `stm` (24 s) | 0.019 | 1.00 | 0.99 | 0 | 1 | 1 | 0.49 | 4.52 |
| legacy | 0.046 | 0.86 | 0.54 | 0.046 | 0.86 | 0.55 | 0.27 | 1 |
| corpus | 0.035 | 0.78 | 0.61 | 0.035 | 0.79 | 0.63 | 0.37 | 1 |
| legacy + cov | 0.036 | 1.00 | 0.92 | 0.036 | 1.00 | 0.93 | 0.45 | 3.91 |
| **corpus + cov** | 0.014 | 1.00 | 0.97 | 0.008 | 1.00 | 0.99 | 0.48 | 4.95 |
| corpus + pin 4 (the true scale, given) | 0.014 | 1.00 | 0.97 | 0.008 | 1.00 | 0.99 | 0.47 | 4 |

**s2**: D = 6,000, V = 3,000, K = 20, 80 tokens per document, true Σ diagonal 2.

| fit | JSD to truth | effect corr | slope | JSD to R | effect corr (R) | slope (R) | largest share | Σ diag median |
|---|---|---|---|---|---|---|---|---|
| truth | 0 | 1 | 1 | 0.081 | 0.98 | 1.04 | 0.33 | 2 |
| R `stm` (85 s) | 0.081 | 0.98 | 0.93 | 0 | 1 | 1 | 0.31 | |
| legacy | 0.154 | 0.99 | 0.79 | 0.117 | 0.99 | 0.83 | 0.23 | 1 |
| **corpus** | 0.102 | 0.98 | 0.94 | 0.058 | 0.98 | 0.99 | 0.23 | 1 |
| legacy + cov | 0.150 | 1.00 | 0.82 | 0.115 | 0.99 | 0.87 | 0.26 | 2.00 |
| corpus + cov | 0.110 | 0.99 | 0.93 | 0.066 | 0.99 | 0.98 | 0.29 | 2.72 |

The corpus scale helps the topics on all three corpora (to R: poliblog 0.43 → 0.21,
s1 0.046 → 0.035, s2 0.117 → 0.058). The free covariance matters where the true Σ is
far from unit scale (s1) and costs little where it is not (s2).

### Recommended defaults (for the maintainer; the MLlib stage is unchanged)

- **Pass the corpus size**, so the spectral start is η + (tokens / K) β₀ by default:
  in `OnlineSTMEstimator._fit`, add `"n_tokens"` (the sum of the documents' lengths:
  one pass over the cached RDD, or a by-product of the spectral pass) to
  `data_summary`. Until then `spectralScale` sets it explicitly.
- **`estimateSigmaDiagonal=True` for ungated fits**: R's Σ estimator, stable since the
  repair fix, and what recovers covariate effects whose true scale is not 1. The unit
  diagonal can stay the default for gated fits until the gated clinical fit that
  motivated it is re-measured with the new repair.
- **The anchor floor** is corpus-dependent: the ≥ 5-document floor reproduces R on a
  pruned vocabulary and fails on vocabularies with widespread noise words. A Param
  that reaches the dense path (the stage's `spectralMinDocFreq` reaches only the
  scalable one) would let a user choose; which floor is the default is a separate
  decision.

## 2026-11-30: the first run (before the fixes)

Kept for contrast; the setup above applies. Numbers here are from the code before
the 2026-12-01 changes, whose default fit they still describe.

### Summary

- **spark-vi's default fit lands farther from R than R's two initializations land
  from each other.** Matched topics: median JSD 0.45 (spark-vi vs R) against 0.31
  (R spectral vs R LDA-init); 1 of 20 matched pairs below 0.2, against 7 of 20. The
  clearest topics agree (the Iraq war, the Democratic primary, the polls, the Bush
  administration, Obama and Wright), the diffuse ones do not.
- **The rating effects agree in sign and ordering but are attenuated about threefold.**
  On matched topics the spark-vi OLS effects correlate 0.63 with R's, with slope 0.30;
  the sign agrees on 16 of 20 topics and on 9 of the 11 topics where R's effect is at
  least 0.01. Both fits put the largest Liberal-minus-Conservative shift on the Bush
  administration topic (R +0.070, spark-vi +0.044).
- **spark-vi's topics are sharper and its documents flatter than R's**: median topic
  entropy 7.6 bits against 9.0, and median largest topic share per post 0.20 against
  0.37. The flat document proportions are what attenuate the OLS effects.
- **The cause is the scale at which the spectral initialization enters, not the
  inference** (the diagnostic below). Started from R's final topics at a realistic
  scale, spark-vi stays at R's solution (JSD 0.008, effect slope 0.97); started from
  its own spectral initialization at that scale, it lands at JSD 0.21 from R, closer
  than R's two fits are to each other, with effect slope 0.72. With the default scale
  (`gamma_shape` = 100) both starts end far from R.
- Neither minibatching, the seed, nor the scale of Σ explains the gap: full
  batch, a second seed, an estimated global scale of Σ and Σ's
  diagonal pinned at R's median (6.5) all give matched JSD 0.43-0.45 and slope
  0.30-0.35. spark-vi's per-document E-step, run with R's fitted globals, reproduces
  R's document proportions (mean absolute difference 5e-4).
- **Wall time:** R 65 s (20 EM iterations to its convergence tolerance); spark-vi
  105-140 s for the example's 60 SVI steps at `subsamplingRate` 0.25, 75 s for 40
  full-batch iterations.

### spark-vi vs R (spectral initialization)

| spark-vi run | fit s | matched JSD median (min-max) | pairs < 0.2 / < 0.3 | top-10 overlap | topic entropy (bits) | largest share | rating OLS corr | slope | signs agree (all / big) | prior-level corr |
|---|---|---|---|---|---|---|---|---|---|---|
| `svi`: the example (60 steps, rate 0.25, seed 0) | 140 | 0.451 (0.186-0.573) | 1 / 5 | 0.3 | 7.61 | 0.20 | 0.63 | 0.30 | 16/20, 9/11 | 0.68 |
| `svi-seed1` | 105 | 0.448 (0.187-0.572) | 1 / 5 | 0.3 | 7.61 | 0.20 | 0.63 | 0.30 | 16/20, 9/11 | 0.68 |
| `full-batch` (40 iterations) | 75 | 0.426 (0.180-0.578) | 1 / 5 | 0.4 | 7.57 | 0.20 | 0.70 | 0.35 | 15/20, 9/11 | 0.75 |
| `svi-global-scale` (Σ = c R, c estimated: 1.04) | 89 | 0.447 (0.187-0.575) | 1 / 5 | 0.3 | 7.61 | 0.20 | 0.64 | 0.30 | 16/20, 9/11 | 0.69 |
| `svi-sigma-6.5` (Σ diagonal pinned at 6.5) | 109 | 0.441 (0.184-0.573) | 1 / 5 | 0.3 | 7.63 | 0.22 | 0.65 | 0.31 | 16/20, 9/11 | 0.70 |

R (spectral): topic entropy 9.00 bits, largest share 0.37, Σ diagonal median
6.5 (range 3.4-11.0).

"big" = topics with |R effect| >= 0.01 (11 of 20). "prior-level corr" correlates the
Liberal-minus-Conservative change in softmax(Γᵀx), averaged over the posts.

### Calibration: two fits of one implementation

| pair | fit s | matched JSD median (min-max) | pairs < 0.2 / < 0.3 | top-10 overlap | rating OLS corr | slope | signs agree |
|---|---|---|---|---|---|---|---|
| R spectral vs R LDA-init | 65 / 454 | 0.314 (0.081-0.578) | 7 / 9 | 0.4 | 0.76 | 0.53 | 18/20, 9/11 |
| spark-vi seed 0 vs seed 1 | 140 / 105 | 0.002 (0.001-0.005) | 20 / 20 | 0.9 | 1.00 | 1.00 | 20/20 |

R with an LDA (Gibbs) initialization needed 199 EM iterations. spark-vi's two seeds
give the same fit: the spectral initialization is deterministic and the seed only
changes which posts are in each minibatch.

### The initial topic scale (`init_scale_check.py`)

`OnlineSTM` starts its variational topic parameters at λ = β₀ · `gamma_shape`, with
`gamma_shape` = 100: about 100 pseudo-counts per topic, against roughly 50,000 tokens
per topic in this corpus. The first E-step reads the topics through
E[log β_kw] = ψ(λ_kw) − ψ(Σ_w λ_kw), and for λ_kw ≪ 1 the digamma falls far below
log β₀_kw (for example ψ(0.01) ≈ −100), so the first pass sees a much sparser version
of the initialization than it holds. Full batch, 40 iterations each:

| start | init JSD to R | fit JSD to R (median) | topic entropy (bits) | largest share | rating OLS corr | slope | fit s |
|---|---|---|---|---|---|---|---|
| a. spectral, `gamma_shape` 100 (the default) | 0.230 | 0.426 | 7.57 | 0.20 | 0.70 | 0.35 | 71 |
| b. spectral, `gamma_shape` 50,287 (tokens / K) | 0.230 | 0.207 | 8.92 | 0.34 | 0.76 | 0.72 | 55 |
| c. R's topics, `gamma_shape` 50,287 | 0.000 | 0.008 | 8.82 | 0.31 | 1.00 | 0.97 | 16 |
| d. R's topics, `gamma_shape` 100 | 0.000 | 0.226 | 7.23 | 0.20 | 0.99 | 0.53 | 19 |

spark-vi's spectral initialization already sits at median JSD 0.23 from R's final
topics, before any iteration. Row c shows that R's
solution is a fixed point of spark-vi's updates, so the two inference schemes agree on
this model and data; rows a, b and d show that the default initial scale moves the fit
away from it. `gamma_shape` is a constructor argument of `OnlineSTM`, but the MLlib
stage does not expose it. Changing the default (for example, scaling the spectral
λ to the corpus size) is a change to the model and is left to a separate
decision.
