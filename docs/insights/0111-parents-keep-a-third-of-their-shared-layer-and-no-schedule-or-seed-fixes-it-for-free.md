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

**Parents capture only 0.21–0.33 of their shared-layer tokens.** About 65% of the rest
stays in their descendants' blocks, and about 8% goes to the background.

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
  capture by 0.04 and 0.18. They lower leaf specific capture by 0.035 and 0.20, and
  intersection collapses interior specific capture from 0.95 to 0.14.

## Why it plausibly happens

Leaves open first and absorb the words their documents share, including the parent's
layer. When the parent opens, it can only win those words back where its row scores
them higher than each child's row does. A balanced seed protects the children, so
the parent ends up winning only part of its layer back. A seed that gives the parent
more of the shared mass also copies child-specific words into it. This is acute for
single-child parents, which are about half of all openings, because they survive the
splice only through documents of their own.

## What it means

The leaves-first schedule with a balanced seed is a good compromise: children stay
specific and the background stays out. But node topics for parents describe their
children's shared workup only partially. Reading a parent topic as "what its children
share" overstates what it holds; most of that layer sits in the children. Closing the
gap would take a modelling change (for example, a hierarchical prior tying children to
parents), not a schedule or seed change.

**Caveat:** this is a simulated world. Its planted shared layers are cleaner than real
ones, and the 60/30/10 node mass split and closure mixing are assumptions, recorded in
the spec.
