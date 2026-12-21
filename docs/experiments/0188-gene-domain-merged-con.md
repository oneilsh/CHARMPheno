---
id: 188
slug: gene-domain-merged-con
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
---

# 0188 — E1 fit with the merged_con gene domain

**Status:** planned. **Date:** 2026-12-21. **Control:** [0181](0181-aou-mondo-labels-model-of-record.md).
**Plan:** [Gene domain WP7](../superpowers/plans/2026-12-19-gene-domain-plan.md#wp7-cluster-runs).
**Spec:** [Gene-domain corpus](../superpowers/specs/2026-12-19-gene-domain-corpus.md#the-experiments-this-enables).

## Rationale

Fit 0181 with a fourth domain of binary HGNC gene tokens. The `merged_con` arm
keeps rare ClinVar pathogenic and likely pathogenic variants and qualifying
LOFTEE high-confidence loss-of-function variants in genes with gnomAD v4.1
LOEUF < 0.6. The loader selects the arm from the `con` flag in the shared
[0186 extract](0186-gene-carrier-extraction.md). The URI points to the
`merged_all` extract directory containing `variants.tsv.gz` and `carriers/`.

Apply GQ ≥ 20 and keep null or PASS FT. Participants on the v9 flagged-sample
list or above 20 distinct genes in the QC-filtered `merged_all` arm lose
their gene tokens and remain eligible for the corpus. The training gene
vocabulary has no size cap and requires at least 20 carriers per gene.

## Acceptance and measurements

- Bundle. Confirm the gene domain is present. Record its training vocabulary
  size and the pooled `gene_receipt` from `bundle_meta.json`, including QC
  retention, missing HGNC ids, the flagged and over-cap participant counts and
  their overlap, and retained participants, genes and participant–gene pairs.
  Record pooled coverage in the indexed corpus where measurable. The loader
  receipt describes the extract before the index join.
- Fit. Record driver peak memory against 0181 using the same measure, along
  with runtime and the gene λ dimensions. WP7 estimates about 15 million
  gene λ entries for this arm. Record the mapping receipt, kept nodes and
  counts of high-support-fraction blocks for comparison with 0181.
- Readout. Pair Mondo labels with 0181. On the stacked ribbon, detection AUC
  and AP may each fall by at most 0.005, and the median paired per-node
  new-diagnosis AUC delta must be ≥ −0.001. For conditions, measurements and
  drugs, the difference in paired median gated NPMI must be ≥ −0.01 in each
  domain 0181 scored (`--npmi-domains 0,2`), with top 10 features and a pair
  minimum of 20, against 0181's own `npmi_top10.json`.
- Follow-up. WP8 evaluates positive-control gene ranks and Monarch recall,
  linkage disequilibrium, ancestry and candidate gene–disease links. Keep
  per-node and per-gene tables in the workspace and report only pooled
  figures subject to the disclosure floor. Review E1 before starting E2.

## Run

0187 (the separate no-gene rebuild) is skipped: the job compares 0188's
non-gene bundle (domains 0–2, label DAG, ledger) with 0181's right after the
fit and prints `NON-GENE BUNDLE: MATCHES 0181` or `DIFFERS FROM 0181`. Use an n2-standard-8 master and at least
eight n2-standard-4 workers. The job checks access to the staged flagged-sample
list and the 0186 variant index before fitting. If the flagged-sample check
fails, the job prints the requester-pays copy command from
[plan WP0](../superpowers/plans/2026-12-19-gene-domain-plan.md#wp0-facts-to-check-first-vm-no-cluster).

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0188-gene-domain-merged-con"
L="$RUNS_DIR/0188-gene-domain-merged-con/job_log.md"
nohup bash scripts/jobs/exp_0188.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

The job records the fit receipts and census, runs NPMI on 0181's domains
(conditions and drugs) and compares it with 0181's own NPMI, then builds
the conversion sidecar and runs the stacked ribbon readout. Per O4, the job
skips gene NPMI. WP8 defines the gene evaluation. The job prints pooled
comparisons and keeps the detailed stage logs in the workspace run directories.

## Run log

- 2026-12-21. Planned.

## Results

Pending.
