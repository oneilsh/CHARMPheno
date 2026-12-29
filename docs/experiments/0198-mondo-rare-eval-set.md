---
id: 198
slug: mondo-rare-eval-set
status: done
model_class: readout
# NOT A FIT. Re-reads the finished runs 0190 and 0197 with the per-node stacked readout
# restricted to the Mondo rare evaluation set, and the new-diagnosis check on it.
# Pooled counts and summary AUCs only; per-node JSON stays in the run directories.
---

# 0198 — The Mondo rare evaluation set: rare-tagged kept nodes at any depth

**Status:** done. **Date:** 2026-12-28. **Runs re-read:** [0190](0190-gene-domain-total-floor.md),
[0197](0197-background-corpus-init.md) (the configuration of record). **Tools:**
[eval_sets.py](../../analysis/cloud/eval_sets.py),
[compare_incident_runs.py](../../analysis/cloud/compare_incident_runs.py) (`--only`).

## Why

The per-node readout has been evaluated on the DisMech ribbon (`--readout-nodes
dismech_ribbon.tsv`). The maintainer decided (2026-12-28) to replace it, for three
reasons:

1. DisMech is growing toward Mondo in general and is less of a ribbon.
2. There is no reference to cite for it.
3. It moves fast and would be out of date by the end of review.

The paper is rare-disease focused. The replacement is a rule over things the run
already pins: **rare-tagged kept nodes at any depth**. A kept node is in the fitted
node set after the drop. Rare-tagged means GARD, Orphanet or NORD lists the Mondo term
in the release's `subsets` (`aou_mondo.usage.rare_from_nodes`; Mondo's umbrella `rare`
token alone does not count). It is the rule the public usage dashboard uses. The set
also carries a category: `Genetic` when Mondo has a "has material basis in germline
mutation in" relation (RO:0004003) for the term, else `Rare`.

**Not leaves.** A fitted leaf is defined by coverage: its children were pruned for too
few training documents. A leaf set selects the nodes with the least training data,
the hardest set chosen for its hardness alone. Leaves are not reported separately.
How results change up and down the hierarchy is a separate read (below).

## What the ribbon readout covered (counts on 0197, Mondo 2026-06-02)

From `eval_sets.py` on 0197's ribbon readout. Counts of nodes only.

| set | nodes | with ≥ 20 incident positives (ribbon readout) |
|---|--:|--:|
| kept | 2,891 | 835 |
| kept ∩ ribbon | 408 | 224 |
| kept leaves | 1,437 | 113 |
| rare kept | 789 | 171 (at least: only ribbon nodes and their ancestors were read) |
| rare kept leaves | 455 | 33 (all in the ribbon) |
| kept leaves with a germline gene | 26 | 4 |

- **The ribbon's per-node result was mostly about groupings.** Of the 835 kept nodes
  with incident results, 224 are ribbon nodes. The rest are their ancestors, which get
  heads because the stacked score multiplies up the closure, and they enter the
  median. Here `compare_incident_runs.py --only` restricts the comparison to the set's
  own nodes.
- **Rare kept leaves are thin on new diagnoses** (33 of 147 ribbon leaves reach 20,
  most in the 20–50 band). The germline-gene leaves are too few for a per-node read.
- **Mondo release:** 16,137 rare-tagged terms of 33,842; 6,948 with a germline gene.
  The DisMech ribbon: 3,226 terms, 2,780 (86%) rare-tagged, 1,583 with a germline gene.

## Measurements

Reported, not gated. The 0197 decision stands (a maintainer override, recorded in
0197).

1. **The set.** Rare-tagged terms kept in 0190 or 0197 (their union, written to the
   run directory). In each run: rare kept nodes, and how many have ≥ 20 incident
   positives, by band.
2. **New diagnoses on the set,** 0190 (A) vs 0197 (B): `history_stacked` and
   `history_flat`, set members only, paired by Mondo id. Macro incident AUC, median
   paired B − A, wins, bands of incident positives. The same within `Genetic` (a
   germline gene) and `Rare`.
3. **Detection and ranking** as the node-subset readout reports them.

The per-node results stay in each run directory as
`prevalence_check_stacked_nodes_rare.json`.

## Next read: up and down the hierarchy (not in this job)

Tool: [hierarchy_read.py](../../analysis/cloud/hierarchy_read.py) (no Spark; runs on the
VM against the two run directories and the set TSV).

Once both runs have per-node results on the set, a follow-on read uses them with the
readout DAG. It needs no new readout:

- incident AUC by node height in the fitted DAG and by Mondo depth (pooled per band);
- parent–child pairs where both have results: child minus parent AUC, and how much the
  stacked product adds over each node's own head (`history_stacked` − `history_flat`)
  as a function of depth. This shows whether children gain from stacking within their
  parents, or are capped by them.

## Run

Readout only. Needs the 0190 and 0197 run directories, each with `### DONE` and
`conversion_sidecar.json`. On a fresh cluster the first readout rebuilds the bundle
(`case-finding-cache MISS`); 0190 and 0197 share it.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0198-mondo-rare-eval-set"
L="$RUNS_DIR/0198-mondo-rare-eval-set/job_log.md"
nohup bash scripts/jobs/exp_0198.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

## Run log

- 2026-12-28. Planned.
- 2026-12-28. First launch on a fresh cluster: the bundle rebuilt (11,571 s), the 0190
  rare-set heads solved (798 set terms → 1,457 of 2,934 readout heads with ancestors;
  6,444 s) and were saved, then the new-diagnosis check stopped: the conversion sidecar
  lives on HDFS and was gone with the earlier cluster. The readout swallowed the
  refusal message (fixed: `[readout] EXIT: …`). The job now builds both sidecars first
  and, where the rare-set heads are already saved, runs the check from them with no
  solve (exp 0181's resume path). Relaunch with the same command.
- 2026-12-28. Relaunched to `### DONE 0198`. Both sidecars built; 0190's check ran from
  the saved heads; 0197's readout solved (798 set terms → 1,457 of 2,947 readout heads).

## Results

**The set.** 788 rare-tagged kept nodes in 0190 and 789 in 0197 (798 in their union; 22
with a germline gene). 306 reach 20 incident positives in each run: 165 with 20–50,
75 with 50–100, 47 with 100–300, 17 with 300–1,000 and 2 with more. The rare kept
leaves among them: 123 (the ribbon readout reached 33).

**Detection and ranking** (as the node-subset readout reports them): root / stacked
detection AUC 0.8206 (0190) and 0.8246 (0197); ranking within parent cohort macro AUC
0.7177 in both (1,055 and 1,056 heads, ancestors included).

**New diagnoses on the set, 0190 (A) vs 0197 (B), set members only:**

| read | nodes | A | B | median B − A | B wins |
|---|--:|--:|--:|--:|--:|
| history_stacked | 306 | 0.7122 | 0.7069 | −0.0044 | 132 / 306 |
| history_flat | 306 | 0.5998 | 0.6003 | −0.0001 | 149 / 306 |
| stacked, Genetic (germline gene) | 5 | 0.7847 | 0.7940 | +0.0070 | 4 / 5 |

By band of incident positives, the stacked median B − A is −0.005 (20–50), −0.001
(50–100), −0.008 (100–300) and −0.000 (300–1,000). Five germline-gene nodes are too
few to read.

**Reading.** On the paper's evaluation set the corpus-seeded background costs more
than it did on the ribbon: stacked median −0.0044 (ribbon: −0.0014), B better on 43% of
nodes (a sign test puts that about 2.4 standard deviations below an even split, though
nodes are not independent). The per-node heads alone (`history_flat`) do not move.
Because the stacked score is the node's head times its ancestors' heads, an unchanged
flat read with a worse stacked read points at the ancestors' heads: the rare nodes'
parents and groupings predict a little worse under the corpus seed. That fits the
simulator (0196: parents capture less of their shared layer under the corpus seed) and
0197 (the background ends with about 8 points more of the topic-word mass). It is a
hypothesis; the hierarchy read can test it from these outputs, by comparing the two
runs' ancestor heads directly.

The 0197 adoption was an override on a ribbon cost of −0.0014 against a −0.001
threshold. On this set the same read misses by 0.0034. Whether `corpus` stays the
configuration of record is the maintainer's call.

### The hierarchy read (`hierarchy_read.py`, 2026-12-29)

The mechanism holds: members' own heads do not move (−0.0001), but their ancestors' heads
lose (rare ancestors −0.0034, other ancestors −0.0007), and each member's stacked change
tracks its ancestors' (Spearman +0.44). Leaves' own heads gain a little (0.606 → 0.612)
while parents' lose. Stacking lifts the own head by +0.08 (depth 4) to +0.13 (depth 6 and
below) and keeps stacked AUC level with depth (0.70–0.72). Leaves are not the weakest
band under stacking (0.717). Write-up: [insight 0112](../insights/0112-the-corpus-seeded-background-sharpens-leaf-heads-but-weakens-parent-heads-and-stacking-passes-the-parents-loss-down.md).

### Decision (maintainer, 2026-12-29): `corpus` stays

The corpus seed's cost falls on one claim only. The per-node heads estimate P(child |
parent), so conditional diagnosis (paper spec R17) reads them directly: within-parent
ranking ties (0.7177 in both runs). Value of information (R18) works within a group from
the same conditionals. New-diagnosis case-finding (R19) reads the stacked product and
pays about −0.005, roughly an eighth of the gap R19 already reports between raw codes
and topics. The maintainer weighs R19 least (common in this literature, a low ceiling,
not strongly clinically informed), and the loss may be within run-to-run noise. 0197
remains the configuration of record; no seed replicate is planned. Next: a design for
value of information beyond worked examples.

