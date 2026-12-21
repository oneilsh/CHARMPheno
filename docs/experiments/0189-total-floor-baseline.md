---
id: 189
slug: total-floor-baseline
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
doc_floor_mode: total   # eligibility on the total of counting-domain tokens, floor 10 (ADR 0061)
---

# 0189 — The 0181 configuration under total-token eligibility

**Status:** planned. **Date:** 2026-12-21. **Control:** [0181](0181-aou-mondo-labels-model-of-record.md).
**Spec:** [Document eligibility and drop rule](../superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md).
**Decision:** [ADR 0061](../decisions/0061-document-eligibility-on-total-tokens.md).
**Follows:** [0188](0188-gene-domain-merged-con.md), whose gene domain changed the document set.

## Rationale

0188 could not be read against 0181: gene-only documents (+12% in training, +8,433
test persons) re-entered the corpus under the per-domain floor. 0189 is the clean
baseline for the new rule. It is 0181's configuration with no genes and
`doc_floor_mode: total`: a document is eligible when its tokens summed over the
counting domains (conditions, measurements, drugs) reach the floor of 10, and an
eligible document keeps every token in every domain. It is the paired control for
[0190](0190-gene-domain-total-floor.md).

## Acceptance and measurements

- Two differences from 0181. `total` mode builds the vocabulary over all documents
  and then floors on in-vocabulary tokens, whereas `per_domain` floors the raw
  token-list length before the vocabulary is built. So 0189 vs 0181 differs in the
  eligibility rule and in the vocabulary population, not the rule alone.
- Document set. Record the node-set training documents and the readout's test
  persons, and their change against 0181. A change is expected (the rule's own
  effect: persons with several short bags now qualify); report it, do not gate on it. The job prints it last (after the readouts, which
  write the test-person count); `INCOMPLETE` means a count is missing, not a verdict.
- Fit. Record runtime, kept nodes (K), flat blocks (supportFraction > 0.9 and
  > 0.5) and the census, against 0181 (2,856 kept; 63 / 64 flat blocks).
- Readout. Stacked detection AUC and AP, ranking within parent cohort, new
  diagnoses (history_stacked, history_flat, paired by Mondo id) and paired NPMI on
  domains 0 and 2 (top 10, pair minimum 20) against 0181. Report the deltas
  alongside the document-set change; this is the number that says what the rule
  itself costs.
- Egress. Pooled figures and counts-of-nodes only.

## Run

Same cluster geometry as 0188. The job prints `### DONE 0189` on completion;
launch [0190](0190-gene-domain-total-floor.md) only after that line.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0189-total-floor-baseline"
L="$RUNS_DIR/0189-total-floor-baseline/job_log.md"
nohup bash scripts/jobs/exp_0189.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

The Mondo-native cache key moved at commit 004a42d8 (`001258319f3fb2d8` →
`4bd12ffcace25b34`), so the bundle rebuilds (expect `case-finding-cache MISS`).

## Run log

- 2026-12-21. Planned.

## Results

Pending.
