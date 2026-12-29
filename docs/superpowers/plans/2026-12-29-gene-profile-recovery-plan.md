# Gene-profile recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Report, with two chance nulls, whether disease topics put their gene weight on the genes Mondo links to the disease.

**Architecture:** An extension of `analysis/cloud/gene_umbrellas.py` (pure Python and numpy over
the run directory and the Mondo release; no Spark). It adds selection blind to the links, the
per-node statistics, a corpus-rate null and a swap null, pooled summary lines, and a
workspace-internal per-node TSV.

**Tech Stack:** Python 3, numpy, pandas (Mondo frames via `aou_mondo.ontology.load_mondo`).

**Spec:** `docs/superpowers/specs/2026-12-29-gene-profile-recovery-design.md`

## Global Constraints

- Pooled output only: counts of nodes and summary statistics; per-node lists go to a TSV inside the run directory.
- Selection blind to the links: total expected gene tokens >= 20 (any gene) and >= 1 linked gene in the vocabulary.
- Linked genes: RO:0004003 to the node or any Mondo descendant, HGNC only, in the run's gene vocabulary.
- Expected tokens are `lambda - eta`, with eta taken as the gene lambda's minimum.

## Review Focus

- A node whose topic has zero gene mass must not divide by zero: it is not selected (total < 20).
- One selected node only: the swap null has no other node; report the swap fields as nan, and don't crash.
- Ties for the heaviest gene: take the first index (`argmax`); the best linked gene's rank counts genes with strictly more tokens, plus 1.
- Background topics never enter the per-node statistics; they enter only the corpus frequencies.
- The rare subset is reported even when empty ("0 nodes").

---

### Task 1: Recovery statistics, nulls and summary

**Files:**
- Modify: `analysis/cloud/gene_umbrellas.py`
- Test: `tests/scripts/test_gene_umbrellas.py`

**Interfaces:**
- Consumes: `mondo_gene_links`, `topic_gene_tokens(run, node_set) -> (tok, vmap)` (existing).
- Produces:
  - `gene_frequencies(run) -> np.ndarray`: the (V_gene,) shares of all topics' expected gene tokens.
  - `recovery(kept, links, tok, vmap, freq, rare, min_total=20.0) -> list[dict]`, with keys
    `node, total, share, top_linked, best_rank, null_share, rare, linked_idx`.
  - `add_swap_null(recs, tok) -> None`, which adds `swap_share` and `swap_top`.
  - `recovery_lines(recs) -> list[str]`.

- [ ] **Step 1: Write the failing tests** `test_recovery_selects_blind_to_links_and_scores_against_both_nulls`
  (a node with total tokens below 20 is not selected even if all of them are on linked genes;
  share, top_linked and best_rank as hand-computed; null_share = the sum of freq over the linked
  indices; swap_share for two nodes equals each topic's share on the other's genes), and
  `test_swap_null_with_one_node_is_nan`.
- [ ] **Step 2:** Run `pytest tests/scripts/test_gene_umbrellas.py -q`: the new tests fail.
- [ ] **Step 3:** Implement the four functions. Add to `main` the "gene-profile recovery" block
  after the single-node block, writing `gene_recovery.tsv`. Summary lines: nodes selected (rare
  n); median share vs median null_share vs median swap_share; beats corpus null in n/N, beats
  swap in n/N; top gene linked n/N against expected sum(null_share) and sum(swap_top); the same
  three lines for the rare subset.
- [ ] **Step 4:** Run `pytest tests/scripts/test_gene_umbrellas.py -q`: all pass.
- [ ] **Step 5:** Commit.
