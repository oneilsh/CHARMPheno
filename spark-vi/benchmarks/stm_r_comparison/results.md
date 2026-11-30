# Results: spark-vi STM vs R `stm` on poliblog5k

Run 2026-11-30 with `run.sh` (see README.md for what is compared and how).

**Versions.** R 4.3.3, `stm` 1.3.10; spark-vi 0.2.0, PySpark 3.5.9, Python 3.12.3,
OpenJDK 21. **Hardware.** 4 vCPUs (Xeon, 2.1 GHz), 15 GB RAM, Spark `local[*]`. The
machine was shared with other jobs, so wall times are indicative to within a factor of
about two (the same spark-vi fit took between 105 s and 270 s across runs).

**Data and model.** 5,000 posts, 2,632 terms, 1,005,745 tokens; K = 20; prevalence
`~ rating + s(day)` (12 design columns). The Python design matrix equals R's
`model.matrix` to 5.6e-16. R's `estimateEffect(uncertainty = "None")` point estimates
equal the OLS computed in `compare.py` to 2.6e-4.

## Summary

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

## spark-vi vs R (spectral initialization)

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

## Calibration: two fits of one implementation

| pair | fit s | matched JSD median (min-max) | pairs < 0.2 / < 0.3 | top-10 overlap | rating OLS corr | slope | signs agree |
|---|---|---|---|---|---|---|---|
| R spectral vs R LDA-init | 65 / 454 | 0.314 (0.081-0.578) | 7 / 9 | 0.4 | 0.76 | 0.53 | 18/20, 9/11 |
| spark-vi seed 0 vs seed 1 | 140 / 105 | 0.002 (0.001-0.005) | 20 / 20 | 0.9 | 1.00 | 1.00 | 20/20 |

R with an LDA (Gibbs) initialization needed 199 EM iterations. spark-vi's two seeds
give the same fit: the spectral initialization is deterministic and the seed only
changes which posts are in each minibatch.

## The initial topic scale (`init_scale_check.py`)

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
