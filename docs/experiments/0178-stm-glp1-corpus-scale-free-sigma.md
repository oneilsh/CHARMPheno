---
id: 178
slug: stm-glp1-corpus-scale-free-sigma
status: planned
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
