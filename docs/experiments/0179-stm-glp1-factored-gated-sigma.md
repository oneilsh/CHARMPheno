---
id: 179
slug: stm-glp1-factored-gated-sigma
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

**2026-12-03 — both arms, 150 iterations: all pre-registered criteria pass.** spark-vi
vendored at `claude/stm-factored-sigma` 6e041fa; reference topic 79 (the last background
topic). Reads from `scripts/jobs/exp_0179.sh` (allowed-set eigenvalues from the saved Σ
trace; iteration logs). Aggregate figures only.

| | 0179 factored | 0180 pairwise |
|---|---|---|
| allowed-set Σ smallest eigenvalue, glp1_ra: min / final | 0.918 / 0.918 | −0.238 / −0.238 |
| same, sglt2i | 0.904 / 0.904 | −0.549 / −0.549 |
| iterations with an allowed set ≤ 0 (glp1_ra, sglt2i) | 0, 0 of 150 | 92, 107 of 150 (first at 59, 44) |
| allowed-set eigenvalue at it 25 / 50 / 100 (glp1_ra, sglt2i) | 0.97,0.97 / 0.96,0.95 / 0.93,0.93 | 0.82,0.72 / 0.20,−0.05 / −0.20,−0.41 |
| whole-Σ eigenvalue range, final | [0.857, 16] | [−1.92, 16.4] |
| ELBO, mean of last 20 | −2.717e6 | −2.742e6 |
| s/iter, median | 9.9 | 10.1 |
| Σ_ii max (last 50: first → last) | 7.23 → 8.07 (background topic 44) | 7.23 → 8.04 (same topic) |
| foreground Σ_ii median / p90 / max at 150, glp1_ra | 1.59 / 3.31 / 3.94 | 2.49 / 5.67 / 6.31 |
| same, sglt2i | 1.59 / 3.47 / 3.77 | 2.61 / 6.42 / 8.01 |
| Σλ mass, glp1_ra / sglt2i | 7.63e4 / 5.82e4 | 8.07e4 / 6.70e4 |
| doc concentration top_mass / eff_topics p50 | 0.384 / 5.3 | 0.377 / 5.5 |

1. **PD: pass.** Every allowed set stayed positive definite at every iteration (smallest
   eigenvalue drifting 1.0 → 0.90 as the variances grow); the whole Σ too.
2. **Reproduces: pass.** The per-pair arm went indefinite by iteration 44 (sglt2i) and 59
   (glp1_ra) and stayed so for the rest of the fit, ending near the −1.8 of 0177/0178
   on the whole Σ (−1.92). #19 is a property of the per-pair update, not of 0178's scale.
3. **No worse: pass.** ELBO 0.9% better (−2.717e6 vs −2.742e6); largest variance the
   same (8.07 vs 8.04, a background topic both arms share); s/iter 0.98×; foreground Σλ
   mass −5% (glp1_ra) and −13% (sglt2i) against 0180, inside the 30% bound.
4. **Context.** The background is the same in both arms (median Σ_ii 1.31 vs 1.34; topic
   44's target 8.6 in both). The difference is in the foreground: the per-pair arm's
   foreground variances run about 1.6× higher (medians 2.5-2.6 vs 1.6, max 6-8 vs 4) and
   its M-step targets are erratic (the top sglt2i/glp1_ra targets swing 8.8 ± 11.5,
   7.4 ± 8.7, 7.2 ± 8.0 over the last 100 iterations, single windows at 12.9 ± 23),
   where the factored targets are steady (4.1-4.2 ± 0.3-0.7). The per-pair foreground
   variances are fitted under a prior the E-step has had to repair (an indefinite Σ_AA
   gets its eigenvalues floored), and their targets inherit that. Neither fit has
   converged at 150 iterations (most targets still rise slowly, both blocks; ELBO still
   climbing), so this is a comparison at equal effort, not of fixed points.

**Result:** the factored update stays the gated default (spark-vi #21, closing #19).
Insight 0108.
