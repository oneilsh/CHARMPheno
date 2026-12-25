---
id: 193
slug: per-doc-mean-prior-k1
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
topic_concentration: per_doc_mean:1   # eta_m = mean tokens per doc / V_m: 1 document's worth of prior per row (0175-0190: inv_vocab, 1 token; 0191: k = 20)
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

# 0193 — Prior strength between the extremes: per_doc_mean, k = 1

## Rationale

0191 (k = 20 documents' worth of flat prior per row) failed as a reference model:
1,357 of 2,921 node blocks went flat and only 1,564 nodes were kept. But on the 650
ribbon nodes it shares with 0190, new-diagnosis AUC rose by a median +0.0088 (0191
better on 475 of 650; insight 0110). Two explanations fit and 0191 cannot separate
them:

1. **Smoothing.** A smoother topic-word matrix gives less overfit topic proportions on
   new documents (Asuncion et al. 2009).
2. **Fewer features.** The L2-penalised node heads see 1,764 broader topics instead of
   3,079.

k = 1 sits between 0190 (`inv_vocab`, 1 token per row, k ≈ 0.01–0.03 in the clinical
domains) and 0191 on a log scale. Its prior per row is about 86 condition, 49
measurement, 38 drug and 1.4 gene tokens. 0190's node data masses (pooled
quantiles, support < 500) are a median of 223 / 47 / 77 / 4 tokens, so k = 1 should
flatten some small nodes but far fewer than k = 20.

- If most nodes survive **and** most of the new-diagnosis gain remains, the gain is
  smoothing, and k = 1 is a candidate for the reference model.
- If the gain shrinks in step with the nodes dropped, it is the feature count. The
  better lever would then be on the readout (e.g. a stronger head penalty), not the
  prior.

One change from 0190: the prior. Same documents, so the readouts pair exactly.

## Acceptance and measurements

- Document set. `DOCUMENT SET: MATCHES 0190`.
- Fit. The resolved η (expect about [0.0171, 0.0098, 0.0213, 0.000365]); kept nodes
  and flat blocks against 0190 (2,879 kept; 42 flat) and 0191 (1,564; 1,357); the
  starvation trace around the full gate (iteration 56).
- Readout against 0190. Stacked detection, ranking within parent cohort, new
  diagnoses (history_stacked and history_flat paired by Mondo id; by DisMech
  category), paired NPMI on domains 0 and 2. Read the new-diagnosis gain against the
  number of nodes lost: the 0191 point is +0.0088 at 1,315 nodes lost.
- Row meaning. `row_meaning.py score` for 0193, and `compare` against 0190. This
  needs 0190's `npmi_cross_top10.json`, written by exp 0192. Shares of thin rows,
  rows with nothing over the corpus rate, and hidden words are paired on the shared
  nodes.
- Genes. Positive controls and background carving, both read in the raw view
  (`--show-all-words`) so they compare with 0190 and 0191.
- Egress. Pooled figures and counts-of-nodes only.

## Run

Needs 0190's run directory. Run after exp 0192 has finished, so that the row-meaning
comparison has 0190's cross-domain file; the fit itself does not depend on 0192.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0193-per-doc-mean-prior-k1"
L="$RUNS_DIR/0193-per-doc-mean-prior-k1/job_log.md"
nohup bash scripts/jobs/exp_0193.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

Trimmed log for the write-up. It skips the base run's receipts and memory hints and
the "unpaired" compare lines, and keeps only the named controls' gene rows. It needs
no cluster:

```bash
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
L="$RUNS_DIR/0193-per-doc-mean-prior-k1/job_log.md"
awk '/^### / { skip = ($0 ~ /^### (Receipts 0190|Driver peak-memory)/); ctrl = ($0 ~ /^### Positive controls/); print; next }
     skip { next }
     /^  unpaired/ { next }
     ctrl { if ($0 ~ /^ *- \*\*(condition|measurement|drug):\*\*/) next;
            if ($0 ~ /^ *- \*\*gene:\*\*/) { if (keep) print "    " substr($0, 1, 200); next }
            h = $0; sub(/ — .*/, "", h); keep = (h ~ /polycystic kidney|hypercholesterol|hypertrophic cardiomyopath|dilated cardiomyopath|Marfan|hemophilia A|ovarian cancer|breast carcinoma|G6PD/) && !(h in seen); if (keep) { seen[h] = 1; print substr($0, 1, 140) }; next }
     { print substr($0, 1, 260) }' "$L"
```

## Run log

- 2026-12-22. Planned (queued behind exp 0192).
- 2026-12-24. Launched after 0192; finished per the maintainer (results pending).

## Results

Pending.
