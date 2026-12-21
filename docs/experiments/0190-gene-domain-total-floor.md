---
id: 190
slug: gene-domain-total-floor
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

## Results

Pending.
