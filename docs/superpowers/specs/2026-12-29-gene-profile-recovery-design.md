# Gene-profile recovery: do disease topics weight their Mondo genes?

**Date:** 2026-12-29. **Status:** approved (maintainer, 2026-12-29). **Size:** small change.
**Run:** 0197 (configuration of record). **Paper spec:** interpretability; R18's value-of-information
examples draw on its passing nodes.

## Intent

The gene domain enters the DAG-gated model only as patient features (attach-only: carrier
tokens of rare, likely damaging variants, HGNC genes). Genes are never labels. If a disease's
topic nonetheless puts its gene weight on the genes Mondo associates with the disease, the
model has learned curated biology without supervision. That is an interpretability result the
paper can state with a chance comparison.

How we got here: a genetic-test value-of-information evaluation was the goal (brainstorm
2026-12-29), but the counts on 0197 were thin. 10 umbrellas pass a carrier-evidence screen,
none rare-tagged. Gene-defined Mondo subtypes are not coded in health records, so they are
pruned from the fitted DAG. And 88% of node topics have thin gene rows. Value of information
stays at R18's scope (worked examples).

## Approaches considered

1. **Gene-profile recovery with nulls** (chosen): model-level, every node with gene evidence,
   cheap, likely positive, honest about chance.
2. **Gene-test prioritisation as a pooled patient-level study** on the ~43 nodes with gene
   evidence: more clinical, but small, needs a Spark pass for carrier counts, and noisy on the
   rare subset. Kept as a possible follow-on.
3. **Within-umbrella gene-test value of information:** dropped; 10 qualifying umbrellas, all broad.

## Design

- **Linked genes of a node:** HGNC genes Mondo links by "has material basis in germline
  mutation in" (RO:0004003) to the node or any Mondo descendant, restricted to the run's gene
  vocabulary.
- **Selection, blind to the links:** kept nodes whose topic holds at least 20 expected gene
  tokens in total (`lambda - eta`, any gene) and at least one linked gene in the vocabulary.
  Rare-tagged nodes (GARD, Orphanet, NORD subsets) are reported separately.
- **Per node:** the share of the topic's gene tokens on linked genes, whether its heaviest gene
  is linked, and the rank of its best linked gene.
- **Null 1, corpus rate:** the share expected if the topic's gene tokens followed each gene's
  overall frequency (column sums of the gene lambda over all topics), summed over the node's
  linked genes. Top gene: the same probability, counted against the frequency-weighted share.
- **Null 2, swap:** each node's statistics recomputed with another selected node's linked
  genes in place of its own (every other selected node, averaged). It asks whether topics
  match their own genes better than other diseases' genes.
- **Reported (pooled):** the number of nodes selected; medians of observed share, corpus-null
  share and swap-null share; how many nodes beat each null; the top-gene-linked count against
  each null's expectation; the same for the rare subset. Per-node lists stay in the run
  directory.

## Left to the builder

The exact output format. The tool: an extension of `analysis/cloud/gene_umbrellas.py`, with
tests. It runs on the VM in seconds, without Spark.
