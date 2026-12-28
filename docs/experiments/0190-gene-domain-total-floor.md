---
id: 190
slug: gene-domain-total-floor
status: done
model_class: dag_gated
gate_background_init: random   # pinned 2026-12-28: the recommended preset moved to corpus (exp 0197); this run used random
cohort: population_mondo_all
cohort_def: population_mondo_all
disease: rare_priority
dag_source: mondo_native
mondo_branch: ""
mondo_version: 2026-06-02
mondo_cache_dir: data/mondo
min_docs_per_node: 100   # spec 2026-10-30: replaces min_positives 100
extra_domains: measurement,drug
gate_attestation: ever   # the node set and the gate read gate_labels (all-ever)
label_mask_mode: closure
strip_mode: both
window_mode: lookback
lookback_days: 1825
label_window_days: 365
prior_obs_days: 0
person_mod: 1
doc_min_length: 10
holdout_frac: 0.2
vocab_size: 5000
min_df: 20
min_patient_count: 20
n_bg: 200
tpn: 1
max_iter: 150   # 0168: 60; ~2.5x the production iterations after the leaves-first rounds
doc_concentration: 0.5
topic_concentration: inv_vocab   # eta_m = 1 / V_m per domain (0174: unset = 1/K)
optimize_doc_concentration: false
gate_warm: 4   # 0169/0171: 2
gate_seed_mode: balanced
gate_seed_leaves: true
subsampling_rate: 0.1
tau0: 64.0
kappa: 0.51
cavi_max_iter: 100
cavi_tol: 0.001
num_partitions: 96
seed: 42
trace_flat_every: 5   # print starved node topics every 5 iterations
drop_unsupported: true
drop_max_support_fraction: 0.9   # the stable core (0171/0172: starved blocks sit at ~0.999)
cache_uri: hdfs:///user/dataproc/charm/case_finding_cache
spark_conf:
  # 0163's geometry, unchanged.
  spark.executor.cores: 2
  spark.executor.memory: 8g
  spark.executor.memoryOverhead: 3g
  spark.dynamicAllocation.enabled: "false"
  spark.executor.instances: 20
  spark.excludeOnFailure.timeout: 10m
  spark.cleaner.periodicGC.interval: "5min"
mondo_ladder: aou            # aou-on-mondo 9b0ecb2 (guards-v5), vendored
hpo_version: 2026-06-23      # the HPO rung's xrefs
measurement_presence: false  # drop the "measured" tokens (physical measurements, range-less labs)
gene_domain: merged_con
gene_carriers_uri: gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/merged_all
gene_min_gq: 20
gene_max_per_person: 20
gene_flagged_samples_uri: gs://dataproc-staging-wb-astute-amaranth-4999/gene_carriers/v9/flagged_samples.tsv
doc_floor_mode: total   # eligibility on the total of counting-domain tokens, floor 10 (ADR 0061)
---

# 0190 — E1 gene domain under total-token eligibility

**Status:** planned. **Date:** 2026-12-21. **Control:** [0189](0189-total-floor-baseline.md)
(paired: same rule, no genes). **Reference:** [0181](0181-aou-mondo-labels-model-of-record.md).
**Spec:** [Document eligibility and drop rule](../superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md).
**Decision:** [ADR 0061](../decisions/0061-document-eligibility-on-total-tokens.md).
**Replaces:** the readout verdict of [0188](0188-gene-domain-merged-con.md).

## Rationale

Repeat 0188 (the `merged_con` gene domain) with genes attach-only: they join
documents already eligible on clinical tokens, never create one, and the drop rule
reads only the counting domains. With the document set held fixed, the 0190 vs 0189
difference is the effect of genes. It is also the evaluated deviation "genes on/off"
from the reference model. The gene arm, QC and vocabulary are 0188's, unchanged.

## Acceptance and measurements

- Document set. At the end of the job (after the readouts, which write the
  test-person count) it prints `DOCUMENT SET: MATCHES 0189`, `DIFFERS FROM 0189`
  or `INCOMPLETE` (a count missing: re-run `paired_doc_set.py` once readout_log.md
  exists; not a verdict) from the fit log's `node set: N docs` and the readout's
  `(N persons)`. **If it differs, stop: the readout is confounded again.**
- Bundle and fit. The gene receipt (pooled), gene vocabulary size, gene λ
  dimensions, runtime, kept nodes, flat blocks and census, against 0189.
- Starved nodes. **Caveat:** the fit's `[trace]` starved count and the census
  (inspect_topics, "flat in EVERY domain") still read all domains including genes,
  while `node_statistics.tsv` and the drop use only the counting domains
  (manifest `node_statistics.support_domains`). So 0190's trace/census starved
  counts are not like-for-like with 0189; read starvation from
  `node_statistics.tsv` for the comparison. Trace the starved-node fraction. 0188's low-evidence node
  topics each held one memorized gene; under the counting-domain drop rule they
  should now be dropped, and none should survive on a lone gene.
- Readout (against 0189). Stacked detection AUC and AP each within 0.005,
  median paired per-node new-diagnosis AUC delta ≥ −0.001, and paired NPMI on
  domains 0 and 2 with a median delta ≥ −0.01. These were 0188's criteria, now
  on a fixed document set.
- Positive controls. Re-read the gene table from 0188 (PKD1 for polycystic
  kidney disease, LDLR for familial hypercholesterolemia, FBN1 for Marfan, and the
  rest). Model weights only.
- Egress. Pooled figures and counts-of-nodes only.

## Run

Needs 0189's run directory and its `### DONE 0189` line; the job refuses to start
otherwise. The preflight also checks the flagged-sample list and the 0186 variant index.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0190-gene-domain-total-floor"
L="$RUNS_DIR/0190-gene-domain-total-floor/job_log.md"
nohup bash scripts/jobs/exp_0190.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

## Run log

- 2026-12-21. Planned; waits for 0189.
- 2026-12-22. Ran `exp_0190.sh` to `### DONE 0190`. `DOCUMENT SET: MATCHES 0189`
  (284,710 fit documents, 71,013 test persons in both). Fit 6,934 s (0189: 5,482 s).

## Results

First clean genes-on vs genes-off comparison: same documents, same test persons.
Genes cost a little on every population-wide readout and miss two of the three
acceptance criteria, narrowly. They also keep 27 more node topics alive.

| | 0189 (no genes) | 0190 (genes, attach-only) | change | criterion |
|---|--:|--:|--:|---|
| fit documents / test persons | 284,710 / 71,013 | 284,710 / 71,013 | 0 / 0 | matched |
| flat blocks before the drop (> 0.9) | 69 | 42 | −27 | |
| nodes after the drop | 2,852 | 2,879 | +27 | |
| census signature / stratum / starved | 2,788 / 64 / 0 | 2,816 / 63 / 0 | | |
| detection, stacked AUC / AP | 0.8272 / 0.9917 | 0.8206 / 0.9914 | −0.0066 / −0.0003 | within 0.005: **AUC misses** |
| detection, flat AUC | 0.7012 | 0.7064 | +0.0052 | |
| ranking within parent, macro AUC / AP | 0.7418 / 0.4788 (955 nodes) | 0.7405 / 0.4775 (962 nodes) | −0.0013 / −0.0013 | |
| new diagnoses, history_stacked (854 nodes) | 0.6998 | 0.6977 | median −0.0019, B wins 355/854 | ≥ −0.001: **misses** |
| new diagnoses, history_flat (854 nodes) | 0.6041 | 0.6028 | median −0.0020, B wins 361/854 | |
| NPMI conditions / drugs, gated, median B−A | | | +0.0000 / +0.0000 | ≥ −0.01: passes |

Gene receipt (pooled): 429,168 participants, 6,654 genes in, gene vocabulary 3,729,
879,178 person–gene rows, 1,009 flagged participants excluded, 84 over the 20-gene cap.

- **The gene effect on the population is small and negative.** About −0.002 on new
  diagnoses (genes better on only 42% of nodes, in every size band) and −0.007 on the
  root head's detection AUC. 0188's −0.01 was therefore mostly its document-set
  confound, not genes.
- **Genes rescue flat nodes.** Flat blocks drop 69 → 42 even though the drop rule
  reads only the clinical domains, so gene tokens help a small node's topic claim
  its documents and learn clinical words. Most of the rescue is in the
  [200, 500) support bin (52 → 36).
- **Genes do not affect the clinical topics' coherence:** NPMI deltas are zero.
- **The trace starved count** (19 at the end vs 69 in 0189) reads all domains,
  genes included, so it is not like-for-like; read starvation from
  `node_statistics.tsv` (42 vs 69).
- **Positive controls hold** (model weights, read in the workspace with
  `inspect-topics --grep`; pooled here). 12 of the 13 named control nodes from
  0188 put the expected gene first, one more than 0188: familial
  hypercholesterolemia type 1 now has LDLR first. G6PD deficiency is still noise. Dilated
  cardiomyopathy keeps TTN first but with a much smaller share than in 0188.
  Several common-disease nodes also put a textbook gene first with diffuse
  weight: hyperlipidemia and coronary atherosclerosis (LDLR), obesity (MC4R),
  hypothyroidism (TG); type 2 diabetes has two MODY genes (HNF1A, GCK) in its top six.
- **Lone-gene node topics persist.** A few node topics with prior-floor evidence
  (ev below 10) still carry one gene at weight about 0.5. More topics with modest
  evidence (ev in the hundreds to low thousands) do the same with a gene that has
  no known link to the disease. These look memorized from a handful of
  carriers. They survive the drop because their clinical rows are not flat.
- **Background carving persists, at little measurable cost.** Pooled over the 200
  background topics (`inspect-topics`, evidence bins; "carved" = top gene weight
  at least 0.3):

  | run | ev < 5e4 | 5e4–1.5e5 | > 1.5e5 | carved (of them ev < 5e4) |
  |---|--:|--:|--:|--:|
  | 0188 (genes, per-domain floor) | 140 | 46 | 14 | 60 (46) |
  | 0189 (no genes) | 145 | 41 | 14 | 0 |
  | 0190 (genes, attach-only) | 147 | 41 | 12 | 133 (107) |

  Evidence is the topic's posterior pseudo-count mass. Below 5e4 is small, not
  unused: about 3.5e4 token assignments each, with an effective vocabulary of about
  50, so these are small, sharp background patterns. With genes the evidence
  distribution barely moves, so genes attach to the smaller background topics
  without taking clinical evidence from them. The other 26 carved topics are
  larger ones with a gene attached. Carving doubles against 0188
  because gene tokens no longer have documents of their own: each must be explained
  inside a clinical document, and a sparsely used background topic is the cheapest
  place for it. The root topic ("human disease") collects the common
  recessive-carrier genes (ABCA4, CFTR, USH2A, PKHD1, PAH, TYR). Background gene
  rows are noise for description; hide them in any descriptor view. Zygosity and
  carrier filtering stay deferred: the readout cost is not in the background.
  These counts do not show that `n_bg` is oversized: small background topics are
  still readout features, and background width moved the root head before
  ([insight 0095](../insights/0095-under-the-stacked-head-the-topic-side-is-second-order-four-topic-sides-decode-within-002-the-blend-restores-the-root-head-0811-and-tpn1-is-the-legible-choice.md):
  1,200 strata took it from 0.781 to 0.811).

**By DisMech category** (`compare_incident_runs.py --by-category`, new diagnoses,
paired): only 14 Mendelian or Genetic nodes reach 20 incident positives in both
runs. On them genes win 5/14 (stacked, median −0.0046) and 7/14 (flat, +0.0007), so
there is no detectable gain. The other 211 categorized nodes lose −0.0024. The
incident readout cannot power a gene verdict: rare Mendelian diseases seldom reach
20 new diagnoses in the label window.

### Decision (2026-12-22)

**Genes stay in the reference model.** The readout cost is small (about −0.002 on
new diagnoses, −0.007 stacked detection AUC). In return, the gene rows describe the
model and check it against known biology (the positive controls), and genes keep
27 more nodes. The two missed criteria are accepted knowingly, not waived silently.

Before gene rows are used as descriptors outside the workspace:

- **Egress floor on gene weights.** A gene word in a low-evidence topic stands for
  a handful of carriers. Any exported or published gene descriptor must show only
  genes whose expected count in that topic is at least 20 (`EGRESS_FLOOR`).
- **Evidence floor for display.** Lone-gene rows on low-evidence topics are
  memorization, not association; a descriptor view should hide gene rows below
  an evidence floor.
