---
id: 180
slug: stm-glp1-pairwise-gated-sigma
status: done
model_class: stm
cohort: population_glp1
cohort_def: population_glp1
prior_obs_days: 365
person_mod: 4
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
max_iter: 150
subsampling_rate: 0.1
tau0: 256
kappa: 0.7
sigma_init: 1.0
reference_topic: true
spectral_init: true
spectral_method: dense
min_pair_support: 10
estimate_sigma_diagonal: true
gated_sigma: pairwise
---

# 0180 — STM on population_glp1 (1 in 4 persons), per-pair gated Σ M-step (reference arm)

Design, criteria and the other arm: [0179](0179-stm-glp1-factored-gated-sigma.md). This
arm differs only in `gated_sigma: pairwise`, the gated Σ M-step 0177/0178 ran.

## Run log

**2026-12-03 — 150 iterations.** Allowed-set Σ indefinite from iteration 44 (sglt2i) /
59 (glp1_ra) to the end (final smallest eigenvalues −0.549 / −0.238; whole Σ −1.92);
ELBO (last 20) −2.742e6, 0.9% behind 0179; foreground variances ~1.6× 0179's with
erratic M-step targets. Figures and the read in
[0179](0179-stm-glp1-factored-gated-sigma.md).
