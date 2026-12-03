# 0108 — A gated STM's per-pair Σ goes indefinite within ~50 iterations; the factored MLE stays positive definite and steadier
**Date:** 2026-12-03
**Topic:** stm | priors | gating | diagnostics
**Status:** Supported (exps 0179/0180; spark-vi #19, #21)

The gated STM's prior for a document is Σ over its allowed set (background + its
group's block). The per-pair M-step takes each Σ entry from the documents sharing that
pair, so the entries are moments of different document subsets and need not form a
covariance. On population_glp1 (K = 110, 80 + 15 + 15, free Σ) the allowed sets went
indefinite by iteration 44-59 and stayed so (final smallest eigenvalues −0.24 / −0.55;
whole Σ −1.92, as 0177/0178's −1.8). The E-step then floors the eigenvalues, so the
prior in use is not the one estimated.

The factored maximum-likelihood estimate of monotone missing data (every document sees
the background, a group's documents also see its block: Σ_BB from all documents, each
group's regression of its block on the background from its own) is positive definite
by construction: smallest allowed-set eigenvalue ≥ 0.90 at every iteration. Same cost,
ELBO 0.9% better at 150 iterations, same background. The foreground differs: per-pair
foreground variances ran ~1.6× higher with M-step targets swinging by ±100% of their
level, where the factored targets were steady (±5-15%).

**The discriminating diagnostic** is the allowed-set eigenvalue, not the iteration
log's whole-Σ Σ_eig: under the per-pair update the cross-group block was never meant
to be PD, so a negative whole-Σ eigenvalue alone did not show the allowed sets had
gone indefinite. `analysis/cloud/stm_sigma_trajectory.py` reports it per group per
iteration from the saved Σ trace.

**Setting context:** exps 0179 (factored) vs 0180 (per-pair), v9 CDR, gated
population_glp1 at person_mod 4, dense spectral init, free Σ, τ₀ = 256, κ = 0.7,
subsampling 0.1, 150 iterations, spark-vi `claude/stm-factored-sigma` 6e041fa.
