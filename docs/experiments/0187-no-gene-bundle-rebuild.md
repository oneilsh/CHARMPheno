---
id: 187
slug: no-gene-bundle-rebuild
status: abandoned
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
doc_floor_mode: per_domain   # explicit since the default became total (2026-12-22, exps 0189/0190)
---

# 0187 — Rebuild the 0181 bundle with the gene domain off

**Status:** planned. **Date:** 2026-12-21. **Control:** [0181](0181-aou-mondo-labels-model-of-record.md).
**Plan:** [Gene domain WP7](../superpowers/plans/2026-12-19-gene-domain-plan.md#wp7-cluster-runs).

## Rationale

Check that the static-domain seam and the per-domain length floor preserve the
0181 corpus when the gene domain is off. The experiment front matter reproduces
0181's configuration with all gene fields omitted. CACHE DROP commit `484a20fb`
changed the source hash in every multi-domain bundle key. On the first run
without a post-drop bundle, 0187 must miss the old key and rebuild.

## Acceptance

The job compares the original and rebuilt `bundle_meta.json`. It checks the
label ledger, including the foreground document counts for both splits, the
label DAG, and the condition, measurement and drug vocabulary maps. It checks
the fitted node bridge from the copied 0181 model and requires the gene receipt
to be absent on both sides. The log prints pooled counts and field-level match
status. A mismatch ends the job with `FAIL`.

`PASS` covers the metadata comparison. Total train and test document counts
remain unverified because the bundle-only path emits foreground counts only.
The copied model's fitted node counts describe 0181.

## Run

Use an n2-standard-8 master and at least eight n2-standard-4 workers. The job
copies the saved 0181 fit inputs into the 0187 run directory, then uses the saved
corpus manifest for the bundle-only rebuild.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0187-no-gene-bundle-rebuild"
L="$RUNS_DIR/0187-no-gene-bundle-rebuild/job_log.md"
nohup bash scripts/jobs/exp_0187.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

The rebuilt `bundle_meta.json`, `code_map.tsv` and `readout_log.md` land in the
0187 run directory. The readout stops before transforming documents or training
heads. Check the final line of `job_log.md` for `PASS` or `FAIL`.

## Run log

- 2026-12-21. Planned.
- 2026-12-21: abandoned before running. The no-op is pinned locally (pre/post
  bundle digests in charmpheno/tests/test_multi_domain.py), and 0188's job compares
  its non-gene bundle with 0181's instead, which saves a separate rebuild.

## Results

None (not run).

