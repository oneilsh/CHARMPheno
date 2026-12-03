# 0107 — With the Hessian repair floored at the prior, a gated STM's free Σ converges; its early rise is the fit, not a runaway
**Date:** 2026-12-03
**Topic:** stm | svi | priors | diagnostics
**Status:** Supported (exps 0177/0178)

Insight 0030 traced the STM's Σ blowup (~1e10) to random init and closed it with
spectral init; ADR 0034 then pinned the diagonal. A second mechanism was the
per-document Hessian repair (floor λ_max·1e-10, so one document's ν could reach
~1e10). With the repair floored at the prior precision, a free Σ diagonal on a gated
fit (population_glp1, K = 110, 80 + 15 + 15) rises for a few hundred iterations
(Σ_var max 1.1 -> 14.6 by 300, 26.1 at 400), then comes back and settles (19.5 at 600).

The discriminating diagnostic: Σ is ρ-blended and saved every iteration, so the
M-step target is recoverable exactly, Σ̂_t = Σ_{t−1} + (Σ_t − Σ_{t−1}) / ρ_t
(`analysis/cloud/stm_sigma_trajectory.py`). A ratchet shows a rising target; here the
largest variances' targets were flat (within 2 se) by 500-600 with Σ at 0.90-1.07 of
them. A still-rising Σ_var max with a flat target is lag (ρ ≈ 0.01), and the target
itself moves only while β is still sharpening (both arms' ELBO was still rising at 300).
Minibatch noise in the target is ~1-4% of its level, with rare heavy spikes.

**Setting context:** exps 0177 (unit diagonal) vs 0178 (free), v9 CDR, gated
population_glp1, dense spectral init at the corpus scale, τ₀ = 256, κ = 0.7,
subsampling 0.1, spark-vi 8eac025.
