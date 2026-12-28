---
id: 181
slug: aou-mondo-labels-model-of-record
status: done
model_class: dag_gated
gate_background_init: random   # pinned 2026-12-28: the recommended preset moved to corpus (exp 0197); this run used random
# 0175 with the clinical paper's label space: labels from the vendored aou-on-mondo
# ladder on condition_occurrence (source-exact first, guards-v5, HPO rung) and the
# measurement domain without bare-presence tokens. Plan 2026-12-15-aou-mondo-labels.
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

# 0181 — The clinical paper's label space: aou-on-mondo labels, measurements cleaned

**Status:** done. **Date:** 2026-12-15. **Follows:** [0175](0175-eta-inv-vocab-per-domain.md).
**Plan:** [2026-12-15-aou-mondo-labels](../superpowers/plans/2026-12-15-aou-mondo-labels-plan.md).

## Why

0175's labels came from CHARMPheno's own code ladder: standard-exact then climb, on
`condition_era`, guards as of October. The mapping now lives in aou-on-mondo. Four
model-free experiments there settled the clinical paper's label rule (experiments
`2026-12-15-1936-label-sizing`, `-2021-label-rules` and `-2055-hpo-claims` in that
repository):

1. labels come from `condition_occurrence`; tokens stay `condition_era` counts;
2. a term's own ICD code labels that term first (source-exact). This removes
   over-specific subtype labels such as moyamoya disease 1 from a general code;
3. otherwise the standard concept's exact terms, under guards-v5. guards-v4 added
   subtype capture: 27 links where a general SNOMED concept sat on a subtype.
   guards-v5 adds the most-specific guard: a code that reaches a Mondo term and that
   term's ancestor keeps only the term (44 OHDSI standard concepts on the v9
   vocabulary; aou-on-mondo experiment `2026-12-15-2149-mapping-stats`, run 2);
4. codes with an exact HPO term do not climb. This removes about 1.02M climbed
   symptom-into-disorder labels for 13 nodes at support 100;
5. everything else climbs.

The measurement domain also drops its bare-presence state. That is the AoU enrollment
physical measurements ("enrolled", not clinical) and the site-dependent range-less lab
rows (insight 0099). Results stay: low / normal / high and the coded states.

## Design

0175's front matter, with three changes:
- `mondo_ladder: aou`;
- `hpo_version: 2026-06-23`;
- `measurement_presence: false`.

Same v9 CDR, cohort, split, seed, η = 1/V_m, node threshold and preset. The bundle key
moves (a new corpus), and the conversion sidecar rebuilds under the aou identity.

## Decision criteria (fixed before the run)

0181 **replaces 0175 as the model of record** if all of these hold:

1. **Build sanity:** the `[aou-ladder]` receipt names guards-v5, 27 subtype-capture
   links and 44 most-specific standard codes, and the kept node set is within ±10% of 0175's 3,229.
2. **Starvation:** blocks with supportFraction > 0.9 / > 0.5 before the drop are no
   more than 0175's + 5% (195 / 195).
3. **Coherence:** median NPMI per exported domain (pair minimum 20), paired by Mondo id,
   no more than 0.01 below 0175's.
4. **Detection and new diagnoses** (stacked, ribbon nodes, paired by Mondo id):
   AUC / AP no more than 0.005 below 0175's; median per-node new-diagnosis AUC delta
   ≥ −0.001.

The labels are expected to be cleaner (fewer, more specific). If a criterion fails,
the failure is recorded as an insight, and the maintainer decides between label
correctness and the failed metric. The label rule is the paper's methods either way.

**Risks:** the HPO release downloads from purl.obolibrary.org on the master. If the
cluster cannot reach it, copy `hp.obo` (release 2026-06-23) into `data/hpo/` as
`2026-06-23_hp.obo`.

## Run

On a warm v9 cluster:

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p $RUNS_DIR/0181-aou-mondo-labels-model-of-record
L=$RUNS_DIR/0181-aou-mondo-labels-model-of-record/job_log.md
nohup bash scripts/jobs/exp_0181.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

## Run log

- 2026-12-15: before the first run, the vendored mapping moved from guards-v4 (e6cdbf1)
  to guards-v5 (9b0ecb2), so the run uses the released mapping. Criterion 1 updated to
  match (written before any run).
- 2026-12-15/16, job 1 (d752d8b4): the fit finished (7,453 s; receipt guards-v5;
  kept 2,919 nodes, 63 dropped as unsupported). The ribbon readout then stopped at the
  drift gate: `corpus_spec_from_manifest` dropped `mondo_ladder`, `hpo_version` and
  `measurement_presence`, so the readout rebuilt a native-ladder, presence-kept corpus.
  NPMI had already run on that corpus, before the gate, so its numbers are void. Fixed
  in the readout (the three fields are read back; a test checks the key round-trips);
  `scripts/jobs/exp_0181_resume.sh` redoes NPMI and the readouts. 0175 also had no
  ribbon readout to compare with; the resume job runs it.
- 2026-12-16, resume attempts on a 4-worker cluster: the 0181 ribbon readout lost
  executors to JVM heap exhaustion (`OutOfMemoryError: Java heap space` while caching
  the scored frames, ~455 MB partitions); with 7–8 workers the hierarchy step took
  756 s instead of 2,923 s. The readout then failed after scoring (6,615 s) with
  "Attempted to use Broadcast after it was destroyed": executors lost late in the solve
  forced Spark to recompute cached blocks from the CAVI transform after its broadcast
  was cleaned. Fixed by `--materialize-scored` (default on): the scored frames are
  written to HDFS once and re-read, so a lost executor costs a re-read.
- 2026-12-16, resume 5 (8 workers): the 0181 ribbon heads solved and saved
  (`readout_heads_gated_pc_stacked_nodes.npz`, `results_readout_stacked_nodes.json`).
  The new-diagnosis check after them failed: it reads the conversion sidecar, which
  was built on job 1's cluster's HDFS and died with it. The resume job now builds the
  0181 and 0175 sidecars first, and `FROM_SAVED_HEADS_181=1` reruns only the check from
  the saved heads, on the ribbon subset.
- 2026-12-17, resume 6 (new 8-worker cluster): sidecars built; 0181's new-diagnosis
  check rerun from its saved heads; the 0175 ribbon readout (8,545 s) and the
  comparisons completed. A "broadcast destroy fell back to unpersist" message in the
  0175 readout is a warning (the broadcast had already been cleaned), not a failure.

## Results

Fit (job 1): 7,453 s; 276,411 training documents (0175: 296,311). The `[aou-ladder]`
receipt names guards-v5 with `most_specific` on. Node set: 6,684 given, 2,919 kept,
3,611 pruned, 154 spliced; 63 dropped as unsupported, leaving 2,856 (K = 3,056).

| criterion | 0175 | 0181 | threshold | result |
|---|--:|--:|---|---|
| 1. kept nodes | 3,229 | 2,919 (−9.6%) | ±10% | pass (narrowly) |
| 2. flat blocks > 0.9 / > 0.5 | 195 / 195 | 63 / 64 | ≤ 205 / 205 | pass |
| 3. median NPMI per node, paired by Mondo id (gated): conditions; measurements | 0.1941; 0.2913 | 0.1835; 0.2815 | ≥ −0.01 | conditions −0.0106 (**fail by 0.0006**); measurements −0.0098 (pass) |
| 4a. stacked detection AUC / AP | 0.8202 / 0.9938 | 0.8240 / 0.9920 | ≥ −0.005 | pass |
| 4b. new-diagnosis median per-node AUC delta (whole-history prior, stacked, 827 shared ribbon nodes) | | −0.0056 | ≥ −0.001 | **fail** |

Also, on the ribbon (stacked):
- ranking within the parent cohort: macro AUC 0.7315 → 0.7389, AP 0.4559 → 0.4757
  (995 → 953 nodes);
- new diagnoses, whole-history prior, macro AUC 0.7046 → 0.6935; 0181 wins 350 of
  827 nodes. By incident positives the change is about zero below 300 positives
  (+0.008, +0.001, +0.000) and negative above (−0.008 for 300–1,000, −0.011 above
  1,000);
- the flat arm (no closure product) is unchanged: 0.6056 → 0.6017, median −0.0001.

NPMI (top 10, train split, pair minimum 20; 2,339 and 2,517 paired nodes): the median
of the per-node differences is −0.0048 (conditions) and −0.0057 (measurements), with
0181 better on 44% and 43% of nodes. Over all documents rather than the gated ones
(`npmi_all`, 2,710 nodes) the drop is larger: −0.0141 and −0.0182. Read as in 0175
(the difference of the paired medians), conditions miss the threshold by 0.0006.

Detection is read on fewer test persons (68,939 vs 73,903; positive share 0.965 vs
0.974): dropping the measurement presence tokens leaves more documents under the
minimum length of 10.

## Interpretation

The cleaner labels cost nothing on detection and ranking within the parent cohort,
and cut starvation by two thirds (195 → 63 flat blocks). They miss the new-diagnosis
criterion by 0.0046, with the loss in the nodes with the most incident positives, and
miss coherence on conditions by 0.0006 (measurements pass).

Both misses are small and both compare different things. Coherence: the gated NPMI of
a block is computed on the documents its gate admits, and the gates now follow the
new labels; the measurement vocabulary also lost its presence tokens, which are
frequent and co-occur with the labs they accompany.

The two runs do not score the same outcome. Under 0181's rule a node's positives are
those whose condition_occurrence records reach it by source-exact first, with HPO
phenotypes stopped; under 0175's, condition_era records by standard-exact and climb.
The incident cases of a broad node therefore differ between the runs, and a lower AUC
on 0181's more specific targets is not by itself a worse model. Per the decision rule,
the maintainer decides between label correctness and the failed criterion; the label
rule is the paper's methods either way.

## Decision

2026-12-18 (maintainer): **0181 replaces 0175 as the model of record.** Criteria 1, 2
and 4a pass; 4b (new diagnoses) misses by 0.0046 and 3 (condition NPMI) by 0.0006. The
maintainer chose label correctness over the two misses, which score targets the label
rule redefines (insight 0109).
