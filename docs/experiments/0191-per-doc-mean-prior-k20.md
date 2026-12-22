---
id: 191
slug: per-doc-mean-prior-k20
status: planned
model_class: dag_gated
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

## Results

Pending.
