# 0112: The corpus-seeded background sharpens leaf heads but weakens parent heads, and the stacked score passes the parents' loss down

**Date:** 2026-12-29
**Topic:** background init | hierarchy | stacked readout | rare-disease evaluation
**Status:** Observed (exps 0197, 0198; real data, one seed per arm)

## The setting

0190 (background starts random) and 0197 (background starts at the corpus word counts,
`gateBackgroundInit: corpus`) share every other setting and the same documents. Exp 0198
re-read both on the Mondo rare evaluation set: rare-tagged kept nodes at any depth, 306
of them with at least 20 incident positives. `hierarchy_read.py` split the per-node
new-diagnosis AUCs by depth and height and paired the two runs on each set member's
ancestors.

## The observation

**The loss sits in the parents' heads, and stacking carries it to every node below.**

| nodes (0190 → 0197, paired) | own head (flat), median change | stacked, median change |
|---|--:|--:|
| set members (306) | −0.0001 | −0.0044 |
| set members that are ancestors of other members (130) | −0.0034 | −0.0052 |
| ancestors outside the set (378) | −0.0007 | −0.0024 |

- Each member's stacked change correlates with the mean own-head change of its scored
  ancestors (Spearman +0.44 over 306 members). Part of this is built in: the stacked
  score multiplies the ancestors' heads. The informative part is that the ancestors'
  own heads lose while the members' own heads do not.
- **Leaves gain on their own heads, parents lose.** Own-head AUC by fitted height: leaves
  0.606 → 0.612, height 1 0.600 → 0.594, height 2 0.592 → 0.589. Stacked AUC falls by
  about 0.005 at every height.

**This is the simulator's prediction (0196) on real data.** There the corpus seed lowered
the background leak (node-specific words ending in the background) and lowered the
parents' capture of their shared layer. On real data the first shows up as slightly
better leaf heads and the second as weaker parent heads. Because the stacked score is a
product over the closure, the parents' loss reaches every descendant, and it outweighs
the leaves' gain.

**The hierarchy itself, either run:**

- Stacking lifts the own head at every depth, more the deeper the node: median stacked −
  flat +0.08 at depth 4, +0.11 to +0.13 at depths 6 to 8. Stacked AUC stays level with
  depth (0.70–0.72) while the own head falls (0.63 → 0.58). Deep rare nodes are carried by
  their ancestors' heads.
- Leaves are not the weakest set under stacking: stacked AUC 0.717 (0190), the highest
  height band.
- A child scores higher than its parent in two thirds of pairs (stacked, median +0.025),
  less so deeper (+0.037 at depth 4, +0.010 at depth 8 and below). These are AUCs
  against all test patients; within a parent's own patients, stacking ranks children
  worse (0198's readout log), a different question.

## What it means

- For the stacked readout, parents' heads matter as much as a node's own. A change that
  sharpens leaves at the parents' expense loses on the paper's primary read.
- It ties the real-data loss to insight 0111 (parents keep only about a third of their
  shared layer in simulation): anything that further weakens parents costs the stacked
  read.
- One seed per arm. The direction matches the simulator and holds across bands, but
  run-to-run noise on this read is not measured.
