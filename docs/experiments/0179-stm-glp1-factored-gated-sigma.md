---
id: 179
slug: stm-glp1-factored-gated-sigma
status: planned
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
gated_sigma: factored
---

# 0179 — STM on population_glp1 (1 in 4 persons), factored gated Σ M-step

## Why

0177 and 0178 (gated STM, K = 110: 80 background + 15 + 15 foreground) both ended with
a Σ that was indefinite over a document's allowed topics, smallest eigenvalue near
−1.8, under the unit diagonal and the free covariance alike (spark-vi #19). The
per-pair M-step takes each Σ entry from the documents sharing its pair, so entries are
moments of different subsets of documents and need not form a covariance; the E-step's
eigenvalue-floor repair of the prior then stands in for a prior the model never had.

spark-vi `claude/stm-factored-sigma` replaces it, for gated fits, with the factored
maximum-likelihood estimate of monotone missing data (Anderson 1957): Σ_BB from every
document, each group's regression of its block on the background (W_g, Ψ_g) from its own
documents, reassembled; cross-group blocks W_g Σ_BB W_hᵀ. It is positive definite by
construction. On planted corpora (spark-vi docs/design/stm.md) it kept every allowed set
PD where the per-pair estimate went indefinite in 5 of 8 fits, with the same recovery, a
slightly better ELBO and the same cost. This pair checks it on the clinical corpus,
small and focused: one person in four (`person_mod: 4`), 150 iterations, free Σ
(the gated default since spark-vi #20, ADR 0059), both arms on the same vendored code:

- **0179** (this): `gated_sigma: factored`.
- **0180**: identical except `gated_sigma: pairwise` (the M-step 0177/0178 ran).

The vendor moves from 8eac025 (0177/0178) to the factored branch, which also carries
the reference topic at the last background topic, R's Γ prior and R's per-document
iteration cap (spark-vi #9, #15); so this pair is compared with itself, not with
0177/0178.

## Read (pre-registered)

Run with `analysis/cloud/stm_sigma_trajectory.py` on both run dirs (allowed-set
eigenvalues per iteration from the saved Σ trace) and the iteration logs.

1. **PD (the fix).** 0179: every group's allowed-set Σ has a positive smallest
   eigenvalue at every iteration. A failure is a bug in the implementation.
2. **The problem reproduces at this scale.** 0180 reaches an allowed-set eigenvalue
   ≤ 0 at some iteration. If it does not, this scale does not show #19, and 1 is
   checked only by construction; recorded as such, not as a failure of the fix.
3. **No worse.** 0179's ELBO (mean of the last 20 iterations) at least 0180's − 0.5%;
   largest Σ_ii over the last 50 iterations no more than 2× 0180's; s/iter no more
   than 1.3× 0180's; neither foreground block loses more than 30% of its Σλ mass
   against 0180.
4. **Context.** Background / foreground Σ_ii medians, doc concentration (top_mass,
   eff_topics p50).

If 1 and 3 hold, the factored M-step stays the gated default (spark-vi PR for #19
merged); if 3 fails, the failure is written into spark-vi's STM design note and #19
stays open for another estimator.

## Run log
