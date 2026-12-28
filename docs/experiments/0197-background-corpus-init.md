---
id: 197
slug: background-corpus-init
status: done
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
topic_concentration: inv_vocab   # the Perks prior, eta_m = 1 / V_m per domain (ADR 0062), as 0190
optimize_doc_concentration: false
gate_warm: 4   # 0169/0171: 2
gate_seed_mode: balanced
gate_seed_leaves: true
gate_background_init: corpus   # the one change from 0190: background starts at the corpus word counts (spark-vi PR #30; sim exp 0196)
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

# 0197 — Background seeded with the corpus word counts, on 0190's configuration

**Status:** done. **Date:** 2026-12-26. **Control:** [0190](0190-gene-domain-total-floor.md)
(paired: same documents, same configuration). **Simulator:** [0196](0196-background-corpus-seed.md).
**Engine:** spark-vi PR #30 (`gateBackgroundInit`), vendored at 4ab1f06.

## Rationale

The maintainer's hypothesis (exp 0196): at iteration 0 each leaf topic starts at its
own documents' word counts, which are full of the codes common to every patient,
while the background starts near flat (random Gamma(100, 1/100) rows). In the first
steps a leaf can therefore claim common codes before the background has learned
them. Seeding the background with the corpus word counts at iteration 0 (at the
seeded leaves' mean row mass, with the same multiplicative jitter) removes that head
start. It also matches how node blocks already start: from counts, not at random.

On the simulated world (0196) the corpus seed lowered the background-leak score by
0.005–0.012 (lower in 10 of 11 paired seeds) and the parents' shared-layer capture by
0.002–0.004. Under 0195's pre-registered rule it was not a win. The maintainer's
call: adopt it as the default if it is **no worse** on real data, since it starts the
background the way the nodes start. This run decides that.

One change from 0190: `gate_background_init: corpus`. Everything else is 0190's,
including the Perks topic-word prior (`inv_vocab`, ADR 0062), the warm-4 leaves-first
schedule with the balanced seed, and the seed. The documents are 0190's, so every
readout pairs exactly.

## Acceptance (pre-registered)

Adopt `gateBackgroundInit: corpus` as the recommended default if all of these hold
against 0190:

1. Document set: `DOCUMENT SET: MATCHES 0190`. If it differs, stop: nothing below is
   paired.
2. The fit log carries the `background starts at all documents' counts (corpus
   average)` receipt. The job fails without it.
3. Nodes: flat blocks before the drop (0190: 42) rise by at most 10, and kept nodes
   (0190: 2,879) fall by at most 1%.
4. Readout, the criteria 0190 was judged by: stacked detection AUC and AP each
   within 0.005; median paired per-node new-diagnosis AUC delta ≥ −0.001; paired NPMI
   on domains 0 and 2 with median delta ≥ −0.01.
5. Row meaning (`row_meaning.py compare`, shared nodes): the share of node rows with
   nothing over the corpus rate does not rise by more than 2 percentage points in any
   clinical domain. This is the closest real-data reading of "leak": a node row that
   looks like the average patient.

If any fails, the default stays `random` and the result is recorded here. A pass
with a clear gain (e.g. fewer flat blocks, or the corpus-rate share falling) is
reported as such, but the criterion is non-inferiority.

Also read, not gated: the starvation trace and the node topics' share of λ mass
around the full gate (iteration 56), for both runs; background gene carving; the
positive-control gene rows; the census counts.

Egress: pooled figures and counts-of-nodes only.

## Run

Needs 0190's run directory (with `### DONE 0190`) and 0190's
`npmi_cross_top10.json` from exp 0192 for the row-meaning comparison.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0197-background-corpus-init"
L="$RUNS_DIR/0197-background-corpus-init/job_log.md"
nohup bash scripts/jobs/exp_0197.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

The fit is about 2 hours (0190: 6,934 s); the readouts follow. No `git pull` on the
cluster while it runs.

## Run log

- 2026-12-26. Planned.
- 2026-12-28. Ran `exp_0197.sh` to `### DONE 0197`. `DOCUMENT SET: MATCHES 0190`
  (284,710 fit documents, 71,013 test persons). Receipt present ("background starts at
  all documents' counts (corpus average)"). Fit 6,810 s (0190: 6,934 s).

## Results

**Verdict: misses criterion 4 by 0.0004, so under the pre-registered rule the default
stays `random`.** Everything else passes, and coverage and detection improve slightly.

| | 0190 (random) | 0197 (corpus) | change | criterion |
|---|--:|--:|--:|---|
| fit documents / test persons | 284,710 / 71,013 | 284,710 / 71,013 | 0 / 0 | 1: matched |
| corpus-average receipt | | present | | 2: passes |
| node blocks flat before the drop (> 0.9) | 42 | 30 | −12 | 3: passes |
| nodes kept | 2,879 | 2,891 | +12 | 3: passes |
| detection, root / stacked: AUC / AP | 0.8206 / 0.9914 | 0.8246 / 0.9916 | +0.0040 / +0.0002 | 4: passes |
| ranking within parent cohort, macro AUC / AP (not paired) | 0.7405 / 0.4775 (962) | 0.7409 / 0.4773 (963) | +0.0004 / −0.0002 | |
| new diagnoses, history_stacked (855 shared nodes) | 0.6978 | 0.6960 | median −0.0014, B wins 372/855 | 4: ≥ −0.001, **misses** |
| new diagnoses, history_flat (855) | 0.6029 | 0.6028 | median −0.0001, B wins 414/855 | |
| Mendelian or Genetic, stacked (14 nodes) | 0.7624 | 0.7750 | median +0.0088, B wins 10/14 | |
| NPMI conditions / drugs, gated, median B−A | | | +0.0000 / +0.0000 | 4: passes |
| node rows with nothing over the corpus rate, per clinical domain | | | +0.0 pp in each | 5: passes |
| node topics' share of λ mass, iteration 140 | 72.6% | 64.3% | −8.3 pp | |

- **The miss.** The stacked new-diagnosis median is −0.0014, against a threshold of
  −0.001. It is the read 0190 itself was judged on (0190 vs 0189: −0.0019, also a
  miss). The loss is small but consistent: B wins 372 of 855 nodes (43.5%), and the
  median is −0.001 to −0.005 in every band of incident positives. The flat read is null
  (−0.0001, 414/855). No seed replicate exists for this read, so the run-to-run noise
  is not known.
- **Where the mass went.** The background ends with 35.7% of the λ mass instead of
  27.4%, about 8 percentage points more. From iteration 20 on, the node share stays
  7–10 points below 0190's. Node rows got a little thinner (thin rows: condition
  +1.3, measurement +1.0, drug +2.2 pp; hidden condition words +3.3 pp). This is
  what the seed was meant to do: common codes go to the background. It may also be
  where the small new-diagnosis loss comes from: thinner node rows give the per-node
  heads slightly weaker features. This run cannot tell which.
- **The background is more general.** Background topics dominated by one gene (top gene
  ≥ 0.3, raw view): 79 of 200, against 133. Hidden background gene words −19 pp. The
  background topics' evidence is spread more evenly (fewer below 5e4, more above).
- **Coverage.** 12 fewer flat blocks, nearly all in the 200–500 support bin (36 → 24).
- **Positive controls hold** (raw view, model weights read in the workspace; pooled
  here). PKD1, LDLR (familial hypercholesterolemia), MYBPC3, FBN1, F8, BRCA1 and BRCA2
  come first, and TTN first for dilated cardiomyopathy. As in 0190/0193, G6PD
  deficiency is noise, and "hypercholesterolemia, familial, 1" does not put LDLR first.

**Reading.** The simulator's prediction (0196) holds in direction: a small trade, with
no big win and no big loss. On real data the trade shows up as more background mass,
more general background topics, slightly better coverage and detection, and a slightly
worse stacked new-diagnosis read. The pre-registered rule asked for non-inferiority on
that read and it misses narrowly, so `gateBackgroundInit` stays `random`. Adopting it
anyway would mean changing the rule after seeing the result. That is the maintainer's
call, and it should be recorded as such.

## Decision (2026-12-28): adopted, overriding the rule

The maintainer adopted `corpus` despite the miss: it starts the background the way
every node block starts (from the documents it serves), and the cost is one read short
of its threshold by 0.0004, with coverage, detection and the background's generality
better. This is a post-hoc override of the pre-registered rule, recorded as such.

- spark-vi PR #31 moves the recommended preset to `gateBackgroundInit: corpus` (the
  Param default stays `random`).
- Every earlier gated experiment's front matter pins `gate_background_init: random`
  (guard test `test_pre_0197_gated_experiments_pin_random_background_init`), so each
  re-runs as recorded.
- 0197 replaces 0190 as the configuration of record.
