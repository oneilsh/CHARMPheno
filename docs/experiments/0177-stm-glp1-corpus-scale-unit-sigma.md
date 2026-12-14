---
id: 177
slug: stm-glp1-corpus-scale-unit-sigma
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
# pinned 2026-12-14: the run used the driver defaults of the time (unit-diagonal Σ, start I); the driver now defers to spark-vi's free Σ
estimate_sigma_diagonal: false
---

# 0177 — STM on population_glp1, corpus-scale spectral start + new Hessian repair, unit-diagonal Σ (reference arm)

## Why

The STM's free-variance runaway (insight 0030: Σ max ~5e10 on the cancer cohort) is
why ADR 0034 pinned Σ to a block-wise unit-diagonal correlation. The R comparison for
the public spark-vi (oneilsh/spark-vi #3, #6) found the cause: the per-document
Hessian repair floored eigenvalues at λ_max·1e-10, so one document with a non-PD
Hessian could carry a variance of ~1e10 into the Σ scatter, and with a free diagonal
that one document set the scale of the M-step. The repair now floors at the prior
precision's smallest eigenvalue, so a repaired ν is never wider than the prior; with it
a free Σ settles on poliblog. The same PR (#6) starts the spectral init at the corpus
scale (λ = η + (tokens/K)·β₀) instead of 100 pseudo-counts per topic, which the first
E-step read as much sparser topics than β₀.

spark-vi #7 makes a free Σ the default to match R's stm, but keeps the unit diagonal
for gated (topic-block) fits until a gated fit on real data shows the free diagonal
stays bounded. This pair is that test, on exp 0164's configuration (population_glp1,
K = 110, 80 background + 15 + 15 foreground, dense spectral init), with spark-vi
vendored at oneilsh/spark-vi `claude/stm-init-scale` 8eac025 (PR #6, unmerged):

- **0177**: unit-diagonal Σ (as 0164), new code: the reference arm, and the effect of
  the corpus-scale start against 0164 (context only: 0164 ran on an earlier CDR).
- **0178**: identical except `estimate_sigma_diagonal: true` (free per-topic variances,
  block-wise correlations as before).

## Read (pre-registered)

1. **Bounded (decides #7's gated default).** 0178's `Σ_var` max over the last 50
   iterations stays below 100 and is not trending up (the 0030 runaway reached 5e10).
2. **No worse.** 0178's ELBO (mean of the last 20 iterations) within 2% of 0177's or
   better; neither foreground block loses more than 30% of its Σλ mass against 0177;
   no topic at the λ floor (min Σλ_k comparable to 0177).
3. **Context.** Σ eigenvalue range, doc concentration (top_mass / eff_topics p50),
   s/iter; for 0177 against 0164, the same figures (corpus-scale start, different CDR).

If 1 and 2 hold, gated fits take the free Σ by default too (spark-vi #7 updated,
ADR 0034 superseded in part by an ADR here). If 1 fails, the unit diagonal stays the
gated default and the failure is written into spark-vi's STM design note. If 1 holds
and 2 fails, the unit diagonal stays the gated default for that measured reason.

## Run log

**2026-12-02 — 300 iterations done (both arms).** Final figures, 0177 against 0178 (the
free diagonal); ELBO is the mean of the last 20 iterations:

| | 0177 unit Σ | 0178 free Σ |
|---|--:|--:|
| ELBO | −9.47e6 | −9.16e6 (3.2% better) |
| Σ_var max (iters 1/50/100/200/300) | 1 throughout | 1.1 / 4.7 / 6.8 / 10.5 / 14.6 |
| Σ eigenvalues | [−1.81, 23.7] | [−1.74, 26.9] |
| min / max Σλ_k | 4.45e3 / 1.72e6 | 2.93e3 / 2.30e6 |
| blocks bg / glp1_ra / sglt2i | 1.18e7 / 3.93e5 / 1.61e5 | 1.18e7 / 3.21e5 (−18%) / 1.67e5 (+4%) |
| doc concentration top_mass / eff_topics p50 | 0.227 / 12.6 | 0.349 / 5.8 |
| s/iter (median) | 11.5 | 29.8 |

Against the pre-registered read: criterion 2 holds (ELBO better, block masses within
30%, no topic at the floor); criterion 1's bound holds (14.6 < 100) but its "not
trending up" clause fails. Both arms' ELBO was still rising at 300 (0177 −9.64e6 ->
−9.51e6, 0178 −9.41e6 -> −9.22e6 over the last 50 iterations), so neither fit had
converged. Against 0164 (context, earlier CDR): foreground share of topic mass 4.5% vs
2.8%, Σ eigenvalue max 23.7 vs 22.7, eff_topics p50 12.6 vs 24.7. Read of the trend and
the extension to 600 iterations: [0178](0178-stm-glp1-corpus-scale-free-sigma.md).

**2026-12-03 — resumed to 600 iterations (reference arm of 0178's extension).** ELBO
window means −9.39e6 (350), −9.22e6 (450), −9.15e6 (550 and 600): stalled. Σ_ii = 1
throughout, by construction. Status: done; the decision is in 0178 / ADR 0059.
