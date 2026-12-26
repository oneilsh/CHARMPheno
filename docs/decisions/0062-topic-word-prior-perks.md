# 0062 — Topic-word prior: a Perks prior per domain (`inv_vocab`)

**Status:** Accepted
**Date:** 2026-12-25

## Context

The gated model's topic-word rows have a symmetric Dirichlet prior η_m per domain.
Since exp 0175 it has been `inv_vocab`, η_m = 1/V_m. Insight 0106 left its strength
without a derivation. Exps 0191 and 0193 tested stronger flat priors sized in
documents, η_m = k · (mean tokens per document in domain m) / V_m, on the 0190
configuration and documents:

| total prior per row | exp | nodes kept | new diagnoses vs 0190 (median, shared nodes) | thin condition / drug rows vs 0190 (shared nodes) |
|---|---|--:|--:|--:|
| 1 token (`inv_vocab`) | 0190 | 2,879 | — | — |
| 1 average document (k = 1) | 0193 | 2,643 | −0.0005 | +10 / +11 pp |
| 20 average documents (k = 20) | 0191 | 1,564 | +0.0088 | +3 / +31 pp |

Prediction does not respond between 1 token and k = 1. Coverage and descriptions
get worse as k grows. A stronger prior drops nodes by size, not by meaning: about
745 of the 1,315 nodes 0191 dropped had two or three backed clinical rows and
predicted new diagnoses as well as the nodes it kept (insight 0110). 0191's
prediction gain appears only once half the node topics are gone, which points to
fewer readout features rather than smoothing.

## Decision

Keep `topic_concentration: inv_vocab`. This is the Perks prior (Perks 1947): a
symmetric Dirichlet with concentration 1/V per category, one pseudo-token of
uniform evidence in total per row. It is the least informative of the classical
reference priors: Laplace puts 1 on each category, Jeffreys ½ on each, Perks 1/V
on each, so its total stays 1 whatever the vocabulary size. It needs no tuning,
and the results are flat across the light end, so no tuned strength would buy
anything. The reference model (0190) is unchanged.

Exps 0190, 0193 and 0191 serve as the paper's prior-strength ablation (1 token, 1
document, 20 documents per row).

## Alternatives considered

- **Stronger flat priors (k = 1, k = 20).** Rejected on the table above: they cost
  nodes and descriptions; k = 20's prediction gain comes with losing half the nodes.
- **A prior centred on the corpus rate** (η_mw ∝ corpus rate of code w). It shrinks
  thin rows toward the average patient instead of toward uniform, but it risks
  turning thin node topics into background look-alikes. The HPO-profile prior
  (insights 0084/0085) bought legibility but not AUC; those runs predate later
  label and leakage fixes. Parked as an optional variation. It would also need the
  node drop to move to the data-based thin rule, because a corpus-shaped row is not
  flat by entropy.
- **Learned η (empirical Bayes).** Well posed only when pooled over many rows, e.g.
  per block (background vs nodes). Per node it reuses the row's own data and feeds
  the starvation loop. Parked as a reporting refinement: the gated engine does not
  optimise η today.
- **A prior proportional to node size.** A diagnostic for smoothing vs fewer
  features, not a reference choice; parked.

## Consequences

No code or configuration change. Insights 0106 and 0110 record the evidence; the
row checks (spec
[domain row meaning](../superpowers/specs/2026-12-22-domain-row-meaning-design.md))
measure description quality under any prior. The question of whether more readout
features or a stronger head penalty explains 0191's gain moves to the readout side.
