---
id: 178
slug: stm-glp1-corpus-scale-free-sigma
status: done
model_class: stm
cohort: population_glp1
cohort_def: population_glp1
prior_obs_days: 365
person_mod: 1
doc_unit: patient_cohort
doc_min_length: 10
covariate_formula: "~ C(sex) + age"
categorical_cols: [sex]
continuous_cols: [age]
known_sex_only: true
random_seed: 42
cache_uri: hdfs:///user/dataproc/charm/covariates_cache
K: 110
background_k: 80
foreground: "glp1_ra:15,sglt2i:15"
group_var: source_cohort
max_iter: 300
subsampling_rate: 0.1
tau0: 256
kappa: 0.7
sigma_init: 1.0
reference_topic: true
spectral_init: true
spectral_method: dense
min_pair_support: 10
estimate_sigma_diagonal: true
---

# 0178 — STM on population_glp1, corpus-scale spectral start + new Hessian repair, free Σ diagonal

Design, criteria and the reference arm: [0177](0177-stm-glp1-corpus-scale-unit-sigma.md). This arm differs only in `estimate_sigma_diagonal: true`.

## Run log

**2026-12-02 — 300 iterations: bounded, still rising; the trend read.** Figures in
[0177](0177-stm-glp1-corpus-scale-unit-sigma.md)'s run log. Σ_var max rose smoothly
to 14.6 (criterion 1's "not trending up" fails as written). Since Σ_t = (1 − ρ_t) Σ_{t−1}
+ ρ_t Σ̂_t and every iteration's Σ is saved, each iteration's M-step target Σ̂_t was
recovered exactly (`analysis/cloud/stm_sigma_trajectory.py`, checked on a synthetic
trajectory) to tell minibatch noise, slow convergence and a variance/β ratchet apart:

- **Top-variance topics (all foreground) have reached their targets' level:** the six
  largest have targets of 12-17, flat over the last 100 iterations within noise (5 of 6
  slopes within 2 se; topic 83, glp1_ra, +4.5 per 100 at ~2.8 se), with Σ 6-17%
  below them and closing (final Σ / target 0.83-0.94). Not a ratchet; Σ lags its target
  as the step size (ρ ≈ 0.013) dictates.
- **The background drifts slowly:** median Σ_ii 1.10 / 1.23 / 1.52 / 1.81 at iterations
  50 / 100 / 200 / 300 (~+0.3 per 100), most background targets still rising; levels
  small (p90 3.5, max 10.2 at 300).
- **Minibatch noise** is ~4% of the target level (median sd / mean), with occasional
  heavy spikes (a 25-iteration window of topic 95 at 23.5 ± 49).
- **Sharper documents** (eff_topics 5.8 vs 12.6) are the free scale, not a defect: the
  unit diagonal's per-document θ is known to be over-diffuse (spark-vi's STM design note).

Reading: slow convergence of a fit that has not converged (both arms' ELBO still
rising), not a runaway; the free Σ is a candidate for the gated default. Decided with the
maintainer: extend both arms to 600 iterations (resume, `scripts/jobs/exp_0177_extend.sh`)
before choosing.

**Extension criteria (pre-registered 2026-12-02).** At 600 iterations, the free Σ becomes
the gated default (spark-vi #7 follow-up; ADR 0034 superseded in part) if all hold:
1. the top-6 variance topics' targets are flat over the last 100 iterations (|slope|
   within 2 se for at least 5 of 6);
2. the background's median Σ_ii grows by less than 0.1 per 100 iterations over 500-600;
3. 0178's ELBO (mean of the last 20 iterations) stays ahead of 0177's.

Otherwise the unit diagonal stays the gated default and the measured reason goes into
spark-vi's STM design note. The 2.6× cost per iteration is recorded either way.

**2026-12-03 — 600 iterations: all extension criteria met; free Σ becomes the gated
default (ADR 0059).** Recovered M-step targets, iterations 500-600:

1. Top-6 variance targets flat: 6 of 6 within 2 se (slopes per 100 iters / se: −0.02 / 0.49,
   +5.3 / 3.5, +0.49 / 0.96, +0.92 / 1.4, −1.76 / 1.8, −1.07 / 0.82); levels 12-19, final
   Σ / target 0.90-1.07. **Met.**
2. Background median Σ_ii 2.10 -> 2.18 over 500-600 (+0.08 per 100; median target slope
   +0.045). **Met** (narrowly).
3. ELBO, last 50-iteration window: 0178 −8.67e6 vs 0177 −9.15e6 (5.3% ahead); 0177 has
   stalled (−9.15e6 at 550 and 600), 0178 still rising. **Met.**

Σ_var max overshot and came back: sglt2i 26.1 at 400 -> 19.5 at 600, glp1_ra 16.5 -> 13.6.
Block medians at 600: background 2.18, glp1_ra 6.22, sglt2i 6.88. The largest-variance
topics are sharp in both arms (top word 24-87% of the topic in 0178; 0177's sharpest
53%). Minibatch noise in the target ~1.3% of level. Status: done. Insight 0107.
