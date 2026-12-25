# 0110 — A topic-word prior sized in documents starves half the node topics, yet sharpens prediction on the nodes that survive
**Date:** 2026-12-22
**Topic:** prior | starvation | readout
**Status:** Observed (exp 0191 vs 0190)

Exp 0191 refit 0190 (same documents) with η_m = k · (mean tokens per document in
domain m) / V_m at k = 20. That is about 1,714 condition, 984 measurement, 768 drug
and 27 gene tokens of flat prior per row, against 1 token per row under `inv_vocab`.

**Starvation.** Node blocks flat before the drop went 42 → 1,357 of 2,921. Kept nodes
went 2,879 → 1,564, and 108 of the 845 nodes with ≥ 5,000 supporting documents went
flat. The trace shows the mechanism. Starved node topics stay at 3–6% while the gate
opens level by level, then jump to 35% within four iterations of the full gate and
creep to 46%. Once every topic competes for a document's tokens, a row that is mostly
flat prior explains those tokens less well than a background topic with concentrated
data. It loses them, and the prior's share grows. This feedback is not visible from
the prior's size alone.

**Why the size was wrong.** The guide "k documents' worth" compares the prior with a
document, but a node topic gets only a slice of each document's tokens. In 0190, a
node with support < 500 holds a median of 223 condition, 47 measurement and 77 drug
tokens of data; the 10th percentiles are 18, 0 and 2. Any k ≥ 1 is comparable to or
larger than that. `inv_vocab` (1 token per row, k ≈ 0.01–0.03 in the clinical
domains) sits below it. This answers insight 0106's question for this corpus: the
prior has to stay below the data mass of the smallest kept nodes.

**But prediction improved.** On the 650 shared ribbon nodes the new-diagnosis AUC
(history_stacked) rose by a median of +0.0088, with 0191 better on 475 of 650. Every
size band gained, the smallest most. Detection was flat (0.8206 → 0.8200). The
comparison is paired over the same nodes, so this is not survivorship. Two
explanations fit:
- Smoothing gives less overfit topic proportions on new documents (Asuncion et al.
  2009).
- The node heads see fewer, broader features (1,764 topics against 3,079).

**Implication.** Prior strength trades description and coverage against predictive
smoothness. Judge it with both the kept-node count and the paired readouts, never
one alone. An intermediate k separates the two explanations.

**Update (exp 0193, k = 1, 2026-12-25).** k = 1 kept 2,643 nodes (278 flat before
the drop) and left new-diagnosis AUC unchanged on 829 shared nodes (median −0.0005,
400/829). It also thinned the condition and drug rows by about 10 pp (exp 0192's
row checks). The prior buys no prediction between `inv_vocab` and k = 1, and
0191's gain shows up only once half the node topics are gone. That favours the
fewer-features explanation; the lever to test next is the readout head (penalty
or feature set), not the prior. `inv_vocab` stays the reference prior.

**Update (dropped-node audit, 2026-12-25).** Read in 0190, the 1,315 nodes 0191
dropped split into about 570 with at most one backed clinical row (cleanup) and
about 745 with two or three backed rows. Those 745 were as coherent (whole-topic
NPMI 0.126 vs 0.123) and predicted new diagnoses as well (median AUC 0.695 vs 0.687
on the nodes with a readout) as the nodes 0191 kept. A prior selects nodes by size,
not by meaning. 0190 itself keeps 248 nodes with no backed clinical row and 351 with
one. The row checks, not the prior, are the instrument to hide or flag nodes by
meaning.
