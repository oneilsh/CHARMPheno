# 0059 — Gated STM: Σ is a free covariance by default

**Status:** Accepted
**Date:** 2026-12-03
**Supersedes in part:** [0034](0034-stm-blockwise-unit-diagonal-correlation-sigma.md)
(the block-wise unit-diagonal Σ as the *default*; the estimator stays as an option)

## Context

ADR 0034 pinned Σ's diagonal at 1 because a free per-topic variance ran away on real
data (insight [0030](../insights/0030-spectral-init-closes-stm-sigma-blowup-on-real-data.md),
Σ ~1e10). The R comparison for the public spark-vi (oneilsh/spark-vi #3, #6) found a
mechanism: the per-document Hessian repair floored eigenvalues at λ_max·1e-10, so one
document could put ν ~1e10 into the Σ scatter. The repair now floors at the prior
precision (ν ⪯ Σ). spark-vi #7 then made the free covariance R's default for ungated
fits; gated fits waited for a re-measurement.

## Decision

Gated fits also default to the free covariance, starting at Σ = I. Exps
[0177](../experiments/0177-stm-glp1-corpus-scale-unit-sigma.md) /
[0178](../experiments/0178-stm-glp1-corpus-scale-free-sigma.md) (population_glp1,
K = 110, v9 CDR) met every pre-registered criterion at 600 iterations: the largest
variances' recovered M-step targets flat (12-19), background median settled near 2.2,
ELBO 5.3% better than the unit diagonal's and still improving. Upstream:
oneilsh/spark-vi #20.

## Alternatives considered

- **Keep the unit diagonal for gated fits** (the 300-iteration read): its "still
  rising" was the fit not having converged, not a runaway.
- **R's 20·I start under gating:** not measured on a gated fit; I is what was.

## Consequences

- 2.6× the cost per iteration (29.8 s vs 11.5 s at K = 110), and documents are sharper
  (eff_topics p50 5.8 vs 12.6): the free scale ADR 0034's over-diffuse θ discarded.
- Variances take several hundred iterations at τ₀ = 256, κ = 0.7 to settle; a 300-iteration
  gated fit is not converged.
- CHARMPheno adopts it with the next pull of spark-vi (the STM driver passes
  `estimateSigmaDiagonal` explicitly; its default moves to the package's then).
  Until then an experiment sets `estimate_sigma_diagonal: true`.
- Open (spark-vi #19): the gated block-wise Σ, free or unit-diagonal, can be indefinite
  (smallest eigenvalue ≈ −1.8 in both 0177 and 0178), and the per-document prior
  repair floors at λ_max·1e-10. #20 fixes the one crash this caused (an exactly
  singular Σ_AA); the conditioning question is not settled.
  Addressed by spark-vi #21 (2026-12-03): gated fits take the factored
  maximum-likelihood Σ M-step, PD on every allowed set by construction; on the
  clinical corpus it stayed PD where the per-pair update went indefinite by iteration
  44, at the same cost and a 0.9% better ELBO (exps 0179/0180, insight 0108).
