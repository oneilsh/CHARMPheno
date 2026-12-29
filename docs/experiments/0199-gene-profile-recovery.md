---
id: 199
slug: gene-profile-recovery
status: done
model_class: readout
# NOT A FIT. Reads 0197's saved topic-word lambda (gene domain) and the Mondo release
# (2026-06-02) on the workspace VM; no Spark. Counts of nodes and medians only; per-node
# lists stay in the run directory (gene_recovery.tsv, gene_single_nodes.tsv,
# gene_umbrellas.tsv).
---

# 0199 — Gene-profile recovery: do disease topics weight their Mondo genes?

**Status:** done. **Date:** 2026-12-29. **Run read:** [0197](0197-background-corpus-init.md).
**Spec:** [gene-profile recovery](../superpowers/specs/2026-12-29-gene-profile-recovery-design.md).
**Tool:** [gene_umbrellas.py](../../analysis/cloud/gene_umbrellas.py).

## Why

Genes enter the model only as patient features: carrier tokens of rare, likely damaging
variants, never labels. A genetic-test value-of-information evaluation was the first aim
(brainstorm 2026-12-29), but it lacked material (below). The interpretability question
remains: does a disease topic put its gene weight on the genes Mondo links to the disease
(RO:0004003, to the node or a Mondo descendant)?

## Counts that set the scope (0197)

- **Umbrellas** (kept nodes with ≥ 2 kept children): 855. 204 have ≥ 2 gene-linked members.
  10 have ≥ 2 members whose topic holds ≥ 20 expected tokens on their linked genes. None of
  the 10 is rare-tagged; they are broad groupings. A within-umbrella gene-test evaluation is
  not feasible.
- **Single nodes:** 730 of 2,891 kept nodes have a linked gene in the vocabulary. 17 are
  linked directly; the rest only through Mondo descendants, because the gene-defined
  subtypes are not coded in records and are pruned. 43 hold ≥ 20 expected tokens on their
  linked genes (12 rare-tagged). This selection was biased toward success, so it is not used
  below.
- Mondo germline links given only as NCBI Gene ids (not joinable): 789.

## Results: recovery against chance

Selection blind to the links: topics with ≥ 20 expected gene tokens on any gene, and a
linked gene in the vocabulary. Null 1 (corpus rate): the share expected if the topic's gene
tokens followed each gene's overall frequency. Null 2 (swap): the topic's share on the
other selected diseases' linked genes.

| | nodes | median share on linked genes (corpus null / swap null) | beats corpus / swap null | heaviest gene linked (expected: corpus / swap) | median rank of best linked gene |
|---|--:|--:|--:|--:|--:|
| all selected | 313 | 0.00 (0.00 / 0.03) | 68 / 70 | **44** (8.5 / 9.9) | 173 |
| rare-tagged | 45 | 0.05 (0.00 / 0.03) | 23 / 23 | **17** (0.3 / 1.5) | 8 |

## Reading

- **The heaviest gene is the clearest signal.** Across all 313 selected topics it is a
  Mondo-linked gene 44 times, against about 9 to 10 expected by chance. For the 45
  rare-tagged diseases it is 17 times, against 0.3 to 1.5: roughly 11 times the stricter
  (swap) null. The median best linked gene ranks 8th in a rare topic, 173rd overall.
- **It is a rare-disease result.** Most selected topics are common diseases whose gene weight
  does not sit on their Mondo genes (median share 0.00). Their Mondo links come from rare
  monogenic subtypes, and their carrier tokens reflect something else. One candidate is
  ancestry: carrier frequencies and disease prevalence both vary with it. Not tested.
- **The share read is weak even for rare diseases** (median 0.05 against 0.03 under the swap
  null; half beat it). A rare topic often names the right gene first but spreads the rest of
  its gene weight elsewhere.
- **Caveats.** Nested nodes are not independent: a parent and its child can share a top
  gene. Collapsing to distinct (gene, lineage) pairs would give a stricter count. Only one
  run was read.

## Use

- Paper: an interpretability result with a chance comparison. "Never supervised on genes,
  the topics of rare diseases put a Mondo-linked gene first in 17 of 45 cases, against about
  1.5 expected by chance." Rare-tagged nodes with their top gene linked supply the positive
  controls and the R18 worked examples (gene-test reasoning for a flagged patient).
- The value-of-information evaluation stays at R18's original scope: worked examples.
