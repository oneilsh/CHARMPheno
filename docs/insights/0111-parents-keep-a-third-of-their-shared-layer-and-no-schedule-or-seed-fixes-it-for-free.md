# 0111: Parents keep only about a third of their shared layer, and neither the schedule nor the seed fixes that for free

**Date:** 2026-12-26
**Topic:** gate schedule | seed | hierarchy | simulation
**Status:** Observed (exp 0195, realistic simulator; not yet checked on real data)

## The setting

Exp 0195 built a simulated world whose structure comes from public sources:

- **DAG and node sizes:** the AllOfUs-on-Mondo usage export, giving 299 kept nodes,
  heights up to 8, and 23% of nodes with more than one parent.
- **Background:** the Hugging Face LDA topics.
- **Planted words:**
  - each node's specific concepts;
  - each interior node's shared layer, drawn by every document below it;
  - partly shared sibling sets.

Every token's source is known. The world was fitted with the production schedule
(minibatch, warm 4, `start` background, balanced seed) and variants of it.

## The observation

**Parents capture only 0.21–0.33 of their shared-layer tokens** (the mean per parent).
Pooled over all shared-layer tokens, about 65% end in descendants' blocks and about 8% in
the background. These are different averages, so they don't sum to 1.

- **Robust across settings.** This holds across multimorbidity (0–30%), iterations per
  level (1–4) and the shared layer's weight (15–45%).
- **Children and leakage are fine.** Children keep their own words (leaf specific
  capture 0.98), and leakage of background words into node topics is low (0.085).

**No schedule or seed variant moves shared words to parents without taking from the
children:**

- **Background timing.**
  - `after_leaves` against `start` trades about 0.002 of leak for about 0.003 of
    capture.
  - `last` makes both worse: leak +0.054, capture −0.013.
- **Open-time seed.** Subtree-mean and intersection-of-children seeds raise parent
  capture by 0.04 and 0.18. They lower leaf specific capture by 0.035 and 0.20.
  Intersection also collapses interior specific capture from 0.95 to 0.14: 90% of
  parents' specific tokens go to the background, because a min-of-children seed gives
  the parent no mass on words only its own documents carry.

## Why it plausibly happens

Leaves open first and absorb the words their documents share, including the parent's
layer. When the parent opens, it can only win those words back where its row scores
them higher than each child's row does. A balanced seed protects the children, so
the parent ends up winning only part of its layer back. A seed that gives the parent
more of the shared mass also pulls child-specific words toward the ancestors: under
intersection, 19% of leaf specific tokens. A seed built only from the children also
loses the parent's own words to the background. Single-child parents are about half of
all openings, but the collapse of interior specific capture is no worse for them (0.164)
than for multi-child parents (0.101).

## What it means

The leaves-first schedule with a balanced seed is a good compromise: children stay
specific and the background stays out. But node topics for parents describe their
children's shared workup only partially. Reading a parent topic as "what its children
share" overstates what it holds; most of that layer sits in the children.

No tested schedule or seed closes the gap without cost. An approximate oracle (λ set to
the planted distributions) captures about 0.89 with leak about 0.03, so the model can
represent far more. It is **untested** whether the fit lands in a local optimum (an
optimisation problem, which a schedule might still fix) or the model prefers the fitted
solution (an identifiability problem, which would take a modelling change such as a
hierarchical prior). An ELBO comparison of planted vs fitted λ would tell them apart.

**Caveat:** this is a simulated world. Its planted shared layers are cleaner than real
ones, and the 60/30/10 node mass split and closure mixing are assumptions, recorded in
the spec.
