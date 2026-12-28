---
id: 191
slug: per-doc-mean-prior-k20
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
topic_concentration: per_doc_mean:20   # eta_m = 20 * mean tokens per doc / V_m: 20 documents' worth of prior per row (0175-0190: inv_vocab, 1 token)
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

# 0191 — Prior strength in people's worth: per_doc_mean, k = 20

## Rationale

Every domain's topic-word prior has been η_m = 1/V_m since 0175: one token of prior
mass per topic row, in every domain. One token is a small fraction of a person in
the condition domain (dozens of tokens per person) and about half a person in the
gene domain (about 2). So a single memorized gene token outweighs the prior and a
row backed by one carrier reads sharp (0190: node topics at prior-floor evidence
carrying one gene at weight about 0.5). Insight 0106 left the strength c in c / V_m
underived and a sweep open.

0191 puts the prior in people's worth: η_m = k · n_m / V_m, with n_m the mean tokens
per training document in domain m, so each row's prior mass is k typical documents
of that domain. k = 20: a row has to outweigh about 20 people before it departs
from flat. This errs toward flat (a falsely flat row hides an association; a
falsely sharp one invents it). 20 echoes the egress floor but is a modeling choice,
not an egress control: the display floor in the row-meaning design
([spec](../superpowers/specs/2026-12-22-domain-row-meaning-design.md)) protects
egress whatever k is.

One change from 0190 (all domains at once, accepted to save a fit): the prior. Same
documents, so the readouts pair exactly.

## Acceptance and measurements

- Document set. `DOCUMENT SET: MATCHES 0190` (the prior does not touch eligibility).
- Fit. The resolved η and the mean tokens per document per domain (driver log),
  kept nodes, flat blocks (> 0.9 and > 0.5), census, against 0190 (2,879 kept; 42
  flat).
- Readout against 0190. Stacked detection AUC and AP, ranking within parent cohort,
  new diagnoses (history_stacked, history_flat, paired by Mondo id; and by DisMech
  category), paired NPMI on domains 0 and 2.
- Genes. Positive controls (inspect `--grep`, model weights, pooled in this doc),
  lone-gene node topics (expect gone or near flat), background carving (the pooled
  bg count against 0190's 133 carved).
- Risk to watch. The smallest node topics (about 100 documents) get a prior of
  roughly 20% of their data: more flat blocks and fewer kept nodes would show it.
  If the readouts drop, k = 5 is the fallback.
- Egress. Pooled figures and counts-of-nodes only.

## Run

Needs 0190's run directory and its `### DONE 0190` line.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0191-per-doc-mean-prior-k20"
L="$RUNS_DIR/0191-per-doc-mean-prior-k20/job_log.md"
nohup bash scripts/jobs/exp_0191.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

## Run log

- 2026-12-22. Planned.
- 2026-12-22. Ran to `### DONE 0191` (fit 6,566 s). Results below.

## Results

Fit and readouts finished; `DOCUMENT SET: MATCHES 0190` (284,710 fit documents,
71,013 test persons). **Verdict: fails as a reference model (coverage and
description collapse), but improves prediction on the nodes it keeps.** Not adopted;
an intermediate k is the follow-up.

**Prior as resolved.** Mean tokens per training document: condition 85.7,
measurement 49.2, drug 38.4, gene 1.36. η = [0.3428, 0.1968, 0.4262, 0.007303], i.e.
flat prior mass per row of about 1,714 / 984 / 768 / 27 tokens (0190: 1 token per
row in every domain).

**The planning estimate was wrong.** The "Risk to watch" above put the prior at about
20% of a small node's data. 0190's `node_statistics.tsv` (pooled quantiles of data
mass λ − η per node and domain) says otherwise: for nodes with support < 500 the
median data mass is 223 (condition), 47 (measurement), 77 (drug) and 4 (gene)
tokens; over all nodes the 25th percentiles are 266 / 68 / 102 / 3. A node topic
receives only a slice of each document's tokens, so "k documents' worth" is many
times a typical node's data at k = 20.

| | 0190 | 0191 |
|---|--:|--:|
| node blocks flat before the drop (> 0.9) | 42 (1.4%) | 1,357 (46.5%) |
| flat (> 0.5) | 42 | 1,487 |
| flat among nodes with support ≥ 5,000 | 0 / 845 | 108 / 845 |
| nodes kept | 2,879 | 1,564 |
| census: signature / starved block topics | 2,816 / 0 | 1,425 / 93 |
| background topics with top gene ≥ 0.3 | 133 | 128 |

Trace: starved node topics 6.2% at iteration 40, 35.2% at 60, 46.0% at 140. The rise
follows the full gate opening at iteration 56. Reading: a node topic whose row is
mostly flat prior explains its documents' codes less sharply than the background
topics, loses tokens to them, and becomes more prior-dominated (insight 0110).

**Readouts against 0190.**

| | 0190 | 0191 |
|---|--:|--:|
| detection, root head / stacked (AUC) | 0.8206 | 0.8200 |
| detection, flat max (AUC) | 0.7064 | 0.6997 |
| ranking within parent cohort, macro AUC | 0.7405 (962 nodes) | 0.7625 (692 nodes; not paired) |
| new diagnoses, history_stacked, 650 shared nodes | 0.6984 | 0.7105; median B−A +0.0088; 0191 better on 475/650 |
| new diagnoses, history_flat, 650 shared nodes | 0.6027 | 0.6128; median +0.0072; better on 433/650 |
| Mendelian or Genetic (9 nodes), stacked | 0.7665 | 0.7929; +0.0234; 6/9 |
| every other category (191 nodes), stacked | 0.7280 | 0.7431; +0.0116; 141/191 |

The new-diagnosis gain is paired over the same nodes and holds in every band of
incident positives (+0.003 to +0.015 stacked; smallest nodes gain most). The ranking
row is not paired: 0191 lost about 270 ranked nodes, so part of its gain is which
nodes survived. Paired NPMI (training split): condition +0.002 gated / +0.005
all-documents; drug −0.001 / −0.009.

**Genes.** Positive controls that survived keep the expected gene first (PKD1 in
both polycystic kidney nodes, LDLR, MYBPC3, FBN1, F8, BRCA1 in breast and ovarian);
dilated cardiomyopathy lost TTN. The surviving small nodes' gene rows are near flat
(support fraction 0.6–0.7), as intended; the cost is that the clinical rows of many
nodes went flat too.

**Reading.** Two explanations fit the prediction gain and this run cannot separate
them: (1) smoothing (a smoother topic-word matrix gives less overfit topic
proportions on new documents; Asuncion et al. 2009, "On smoothing and inference for
topic models"); (2) fewer, broader features for the L2-penalised node heads (1,764
topics against 3,079). An intermediate k that keeps most nodes separates them: the
gain surviving with few nodes dropped points to (1).

**Were the dropped nodes thin? (added 2026-12-25)** No, mostly not. The 1,315
nodes 0191 dropped, described as 0190 fitted them (0190's row checks from exp 0192,
node statistics and new-diagnosis readout; pooled):

| | dropped by 0191 | kept by both |
|---|--:|--:|
| nodes | 1,315 | 1,564 |
| clinical rows with a backed word: 0 / 1 / 2 / 3 | 244 / 326 / 363 / 382 | 4 / 25 / 151 / 1,384 |
| condition row thin | 23% | 0% |
| median support / condition data mass | 355 / 253 | 4,310 / 4,330 |
| median whole-topic NPMI (all documents) | 0.126 | 0.123 |
| new-diagnosis AUC: nodes with a readout, median | 264, 0.695 | 571, 0.687 |
| AUC ≥ 0.70 / ≥ 0.75 | 126 / 64 | 247 / 131 |

About 570 of the dropped nodes had at most one backed clinical row, so dropping
them is a cleanup. The other ~745 had two or three backed rows, were as coherent as
the kept nodes, and predicted new diagnoses at least as well: real signal thrown
away. The k = 20 prior drops small nodes (median support 355), not meaningless
ones. Exp 0193 (k = 1) drops 253 nodes of the same kind on a smaller scale: 132
with at most one backed clinical row, 121 with two or three.
