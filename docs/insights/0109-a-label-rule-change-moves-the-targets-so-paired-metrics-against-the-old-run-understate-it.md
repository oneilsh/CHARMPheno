# 0109 — Cleaner labels cut starvation by two thirds; the small losses in new-diagnosis AUC and NPMI score different targets
**Date:** 2026-12-18
**Topic:** labels | diagnostics | npmi | readout
**Status:** Observed (exp 0181 vs 0175)

Exp 0181 refit 0175 with the clinical paper's label rule: labels from
`condition_occurrence` through aou-on-mondo's ladder (source-exact first, guards-v5,
HPO phenotypes stopped), and the measurement presence tokens dropped. Its
pre-registered comparison with 0175:

- **Better:** flat blocks before the drop 195 → 63; stacked detection AUC 0.8202 →
  0.8240 (AP 0.9938 → 0.9920); ranking within the parent cohort macro AUC 0.7315 →
  0.7389, AP 0.4559 → 0.4757.
- **Slightly worse:** the median per-node new-diagnosis AUC change on 827 shared
  ribbon nodes is −0.0056 (criterion −0.001), all of it in nodes with more than 300
  incident positives (−0.008, −0.011), none below. Gated NPMI medians fall by 0.0106
  (conditions; criterion −0.01) and 0.0098 (measurements); the median of the per-node
  differences is −0.0048 and −0.0057.

Both losses compare different things, so neither is evidence of a worse model:

- A node's positives (and its incident cases) come from a different record and a
  different mapping. Broad nodes change most, since the HPO stop and source-exact
  precedence remove climbed and over-general labels. That is where new-diagnosis AUC
  drops; small nodes are unchanged.
- Gated NPMI is computed on the documents each block's gate admits, and the gates now
  follow the new labels. The measurement vocabulary also lost its presence tokens,
  which are frequent and co-occur with the labs they accompany.

**Implication.** A change of label rule cannot be judged by paired metrics against the
old run alone. Starvation and detection read the model; new-diagnosis AUC and gated
NPMI read the model on targets the rule itself defines. 0181 became the model of
record on the maintainer's decision (label correctness over a 0.0046 / 0.0006 miss).

**Setting context:** v9 CDR, whole Mondo, population cohort, person_mod 1, η = 1/V_m
per domain, one topic per node, 200 background topics, leaves-first balanced seeding,
150 iterations; readouts stacked on the DisMech ribbon, whole-history prior rule.
0181: 2,919 kept nodes on 276,411 training documents; 0175: 3,229 on 296,311 (fewer
documents because dropping presence tokens leaves more under the minimum length of 10).
