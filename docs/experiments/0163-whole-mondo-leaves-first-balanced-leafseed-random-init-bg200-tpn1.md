---
id: 163
slug: whole-mondo-leaves-first-balanced-leafseed-random-init-bg200-tpn1
status: done
model_class: gated_pc
gate_background_init: random   # pinned 2026-12-28: the recommended preset moved to corpus (exp 0197); this run used random
cohort: population_mondo_all
cohort_def: population_mondo_all
disease: rare_priority
dag_source: mondo_native
mondo_branch: ""
tpn: 1   # as 0152; K = 200 + ~2,700
max_iter: 60   # as the branch runs; 2 iters/level keeps about a third of the fit in rounds
diag_only: true
init: random   # exp 0162: every block data-seeded (leaves at iter 0, parents at opening)
count_transform: none
preindex_closure: false
gate_attestation: ever      # 0146: neutral on AUC, the cleaner gate
readout_mode: distributed
readout_theta_mass: 0.99    # excess-over-prior-floor coverage (0135 launch 3 fix)
weight_y: 0.0
weight_y_warmup_iters: 0
skip_unsup_gated: true
min_positives: 100
mondo_version: 2026-06-02
mondo_cache_dir: data/mondo
extra_domains: measurement,drug
label_mask_mode: closure
localize_head: true
head_support: path_cousins_kids
head_intercept: true
head_standardize: true
doc_concentration: 0.5
head_lr: 1.0
person_mod: 1
prior_obs_days: 0
doc_min_length: 10
min_n: 0
holdout_frac: 0.2
vocab_size: 5000
min_df: 20
min_patient_count: 20
window_mode: lookback
lookback_days: 1825
label_window_days: 365
strip_mode: both
n_bg: 200   # the central configuration (0156/0160); 0152 had 1200
optimize_doc_concentration: false   # insight 0091; see 0134's LANDMINE note
head_optimizer: newton
head_newton_ridge: 0.05
head_l2: 0.01
grad_cavi_iters: 15
topic_trust: 0.05
subsampling_rate: 0.1
tau0: 64.0
kappa: 0.51
cavi_max_iter: 100
cavi_tol: 0.001
with_dag_head: false
baseline_max_iter: 100
min_label_count: 20
eval_every: 0
num_partitions: 96
seed: 42
cache_uri: hdfs:///user/dataproc/charm/case_finding_cache
spark_conf:
  # 0134's geometry. K is ~4x 0134's; if executors OOM in the E-step, raise
  # spark.executor.memory before touching min_positives.
  spark.executor.cores: 2
  spark.executor.memory: 8g
  spark.executor.memoryOverhead: 3g
  spark.dynamicAllocation.enabled: "false"
  spark.executor.instances: 20
  spark.excludeOnFailure.timeout: 10m
  spark.cleaner.periodicGC.interval: "5min"
gate_warm: 2   # leaves-first; whole Mondo is deeper than the CV branch (heights 0..7 there)
gate_seed_mode: balanced   # exp 0160
gate_seed_leaves: true   # exp 0162: leaf blocks start from their own documents' word counts
doc_floor_mode: per_domain   # explicit since the default became total (2026-12-22, exps 0189/0190)
---

# 0163 — whole Mondo, 0161 with the spectral init replaced by the leaf seed

## Why

On the cardiovascular branch, exp 0162 replaced the spectral init with a leaf seed (each
leaf block starts from its own documents' word counts; random background) and raised
own-code identity 77% → 90%, with new-diagnosis AUC and NPMI unchanged. On whole Mondo
the spectral seeding was about 6.5 h of 0161's ~24 h. This is the single-parameter
variation of the central configuration (0161): the leaves' starting point, spectral →
own-document counts. Everything else, including the bundle and corpus, is 0161's.

## Evaluations (all against 0161)

1. **Own-code census** by depth (0161's `census_own10.md` exists).
2. **Gated NPMI**, conditions and drugs.
3. **New-diagnosis AUC** on the 827 DisMech ribbon nodes, stacked and flat.
4. **Framings** on the 9 same-question groups (`--diff-members top`).

## Run (one background job)

Ordered so the cheap reads land first: fit, census, NPMI, then the sidecar and the
ribbon readout (the long step), the new-diagnosis comparison, and last the survey.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
RUNS=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs
RIBBON=$HOME/repos/CHARMPheno/analysis/cloud/anchor_selection_data/dismech_ribbon.tsv
R152=$(ls -d $RUNS/0152-*); R161=$(ls -d $RUNS/0161-*); ls -la $RIBBON $R152/groups_4b.json $R161/census_own10.md
mkdir -p $RUNS/0163-whole-mondo-leaves-first-balanced-leafseed-random-init-bg200-tpn1
L=$RUNS/0163-whole-mondo-leaves-first-balanced-leafseed-random-init-bg200-tpn1/job_log.md
nohup bash -c '
set -o pipefail
RIBBON='$RIBBON'; R152='$R152'; R161='$R161'
echo "### fit 163"
make -C analysis/cloud exp ID=163 GPR_SPARK_CONF=spark.eventLog.enabled=false || { echo "FAILED: fit 163"; exit 1; }
R163=$(ls -d '$RUNS'/0163-*)
echo "### census 163 (then 0161 for reference)"
make -s -C analysis/cloud inspect-topics ID=163 RESOLVE_NAMES=1 INSPECT_ARGS="--profile-census --own-codes --own-top 10 --out $R163/census_own10.md" > /dev/null
for R in "$R163" "$R161"; do echo "-- $(basename $R)"; sed -n "/^block topics/p;/^own-code-decidable/p;/^depth · nodes/,/^\$/p" "$R"/census_own10.md; done
echo "### npmi 163"
make -C analysis/cloud gated-pc-readout ID=163 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS="--npmi --npmi-top 10 --npmi-domains 0,2 --acq-tag top10" || { echo "FAILED: npmi 163"; exit 1; }
echo "### npmi 0161 vs 0163"
python3 analysis/cloud/topic_npmi.py compare "$R161" "$R163" top10
echo "### sidecar + ribbon readout 163"
make -C analysis/cloud build-conversion-sidecar ID=163 || { echo "FAILED: sidecar 163"; exit 1; }
make -C analysis/cloud gated-pc-readout ID=163 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS="--readout-mode distributed --readout-l2 100 --readout-theta-mass 0.99 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history" || { echo "FAILED: readout 163"; exit 1; }
echo "### new diagnoses 0161 vs 0163 (ribbon nodes)"
python3 analysis/cloud/compare_incident_runs.py "$R161" prevalence_check_stacked_nodes_mass99.json "$R163" prevalence_check_stacked_nodes_mass99.json | cut -c1-220
echo "### survey (9 same-question groups) 163"
make -C analysis/cloud gated-pc-readout ID=163 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS="--differential . --diff-survey 25 --diff-members top --diff-incident --diff-groups-like $R152/groups_4b.json --acq-heads stacked_nodes_mass99 --diff-max-patients 1500 --diff-crossfit --diff-next-question --diff-nq-hide 0.8 --acq-tag survey_inc_top" || { echo "FAILED: survey 163"; exit 1; }
echo "### framings 0163 vs 0161 (same-question groups)"
python3 analysis/cloud/survey_analysis.py "$R163" survey_inc_top "$R161" survey_inc_top | cut -c1-220
echo "### DONE"
' > "$L" 2>&1 &
tail -f "$L"
```

In the fit log, the `[pc] leaves-first gate` line must end with `leaf blocks seeded at
iteration 0 from their own documents`, and no `scalable_block_aligned_lambda` lines
should appear. Record the fit's wall time against 0161's (~1 h fit after ~6.5 h seed).

## Run log

**2026-10-24 — done (about 7 h end to end against 0161's ~24 h).** One job; the gate line
confirmed the leaf seed and no spectral seeding ran. Against 0161, pooled figures only.

- **Wall time** (file mtimes, approximate): code map to fitted model about 1.1 h against
  0161's 7.75 h (the spectral seed). The ribbon readout also ran in 5.5 h against 0161's
  14.6 h; not explained yet (fewer topics carrying θ mass, or fewer L-BFGS iterations, would
  both do it), worth checking in the readout logs before relying on it.
- **Own-code census:** signature 88% → 95%; stratum 12% → 5%; starved 15 → 0. Own-code
  identity 1,123 → 1,379 of 1,442 decidable nodes (78% → 96%). Stratum share at depths 5–14
  falls from 8–25% to 0–5%; depths 1–4 unchanged (depth 3 41 → 44%, one node of 32).
  Caveat: a leaf now starts from its own documents, which carry its own code, so leaf
  identity is partly by construction; that it holds through 60 iterations is the finding,
  and NPMI and prediction are the independent checks.
- **NPMI (top 10):** conditions gated unchanged (median 0.000, 1,180 of 2,416; mean
  0.183 → 0.186), all-documents up (median +0.005, 1,428 of 2,581; mean 0.220 → 0.237).
  Drugs unchanged (gated median 0.000, 1,129 of 2,464). The root (depth 1, one node)
  drops 0.47 on conditions; depth-3 drug coherence falls (median −0.04, 5 of 32).
- **New diagnoses, 827 ribbon nodes:** stacked 0.7124 → 0.7104, median −0.0003, 0163
  better on 406; the 20–300 new-case strata are −0.002 to −0.004. Flat 0.6064 → 0.6059,
  median +0.0004, 419 better. Unchanged to within about 0.003.
- **Framings, 9 same-question groups:** identical within noise (median kappa change
  0.000; 0163 better in 3 of 9; kappa ≥ 0.3 in 4 against 4; E5 codes-only identical, so
  this time both surveys scored the same patients).
- **Read:** the branch result transfers. The leaf seed with random init matches 0161 on
  prediction, coherence and framings, makes the topics markedly more legible, and cuts the
  job from about 24 h to about 7 h. It is the central configuration from here.


**2026-10-24 — readout speed and convergence.** The 0161/0163 readouts solved the same
problem (C 2,768, K 2,894, 1,060 fittable nodes, full-K θ in both) with the same work
(791 / 882 passes, 198,911 / 205,198 node-passes), but 0161 took 65 s per pass and 0163
22 s, uniformly from iteration 1 (no climb, so not progressive cache eviction) and with no
other run overlapping 0161's readout. The speedup is per-pass throughput, not less work;
its cause (cluster state, or θ recompute cost) is not pinned down. Both solves hit the
200-iteration cap with about 45% of nodes converged (gtol or stall), about 140 line-search
failures. A warm-started continuation (`--readout-warm-from stacked_nodes_mass99
--readout-max-iter 400`, outputs tagged `..._warm_it400`) checks whether the AUCs move.

**2026-10-26 — convergence re-solve result.** Warm-started from the 200-iteration heads
for 400 more iterations (fresh cluster, ~26 h solve): converged 471 → 933 of 1,060
(381 gtol, 554 stalled), max|grad| 145 → 5.5, line-search failures 573. New-diagnosis
AUC on the 827 ribbon nodes did not move: stacked 0.7104 → 0.7105 (median +0.0001; every
stratum ±0.000), flat 0.6059 → 0.6059. The 200-iteration cap is enough for these
comparisons; 0161 vs 0163 stands. Timing: 48 s per pass with 68 nodes per pass on this
cluster, against 22 s with 233 nodes on 0163's original cluster. A pass costs the scan of
the θ frame, not the nodes still searching, and that cost varies about 2–3× between
clusters for the same model, which is the likeliest reading of 0161's slow readout.

**2026-10-27 — raw-code comparison on 0163's bundle (readout-only).** Same heads, l2 100,
readout DAG, ribbon nodes and whole-history new-diagnosis rule as θ; 200 iterations.

| new-diagnosis AUC, 827 nodes | stacked | flat |
|---|--:|--:|
| θ (0163) | 0.710 | 0.606 |
| raw 2,000, by train document frequency (680 cond / 978 meas / 342 drug) | **0.735** | **0.631** |
| raw 2,000, the model's node-topic top words (1,594 / 44 / 362; 551 shared with frequency) | 0.683 | 0.583 |
| raw 2,000, LDAvis relevance λ = 0.6 over node topics, own + descendant codes excluded, frequency's domain mix (660 shared with frequency) | 0.717 | 0.623 |

- Frequency codes beat θ: median +0.019 stacked (696 of 827 nodes) and flat (609);
  largest for small nodes (+0.03 at 20-300 new cases), +0.009 above 1,000. The gap was
  ~0.035-0.04 against 0137/0152 (insight 0101); θ closed part of it, the codes did not move.
- The model-selected codes lose to both (median −0.024 vs θ, −0.045 vs frequency, on
  every size stratum). Two reasons sit in the selection itself: (1) a node topic's top
  words are now its own attesting codes (96% identity), and a patient with a new
  diagnosis has, by the incident rule, none of the node's codes before the index, so
  those features cannot fire for the patients being scored; (2) the round-robin draws
  almost no measurement tokens (44 vs 978), and utilization/measurement presence is
  where frequency codes carry new-diagnosis signal (insight 0101's length hypothesis).
  This selector therefore does not test "can the model pick predictors"; a selector that
  excludes own codes and keeps the domain mix would.
- Solver: frequency 600/1,060 converged (88 stalled); model-selected 1,017 (418 stalled,
  998 line-search failures): sparse, rare codes are near-separable for many heads.
- **Relevance selector (`rawr2000`, 2026-10-27).** Fixing both flaws of the naive
  selector (own and descendant codes excluded on 1,877 topics; per-domain quota 680 /
  978 / 342 copied from the frequency set) recovers most of its loss. Against θ it now
  wins narrowly: stacked median +0.005 (517 of 827 nodes), flat +0.016 (594), on every
  size stratum. Against frequency it still loses: stacked median −0.012 (178 wins), flat
  −0.003 (360), and the loss sits on the small nodes (−0.024 / −0.032 at 20-100 new
  cases; within ±0.01 from 300 up). λ = 0.6 weights lift over p(w|k), which pushes out
  the common codes; that those common codes are what the small nodes lose points to
  utilization (insight 0101's length hypothesis) rather than to specific predictors.
- Solver: relevance 753/1,060 converged (190 stalled, 502 line-search failures) in 200
  iterations at 177 s/iter (8.2 h for the solve; 768 passes, 191 nodes per pass), so
  convergence is not what separates it from frequency (600 converged).


**2026-10-28 — framings within 0163, per engine** (`survey_analysis.py "$R163"
survey_inc_top`, no new compute; the 0161 comparison above only checked that nothing
moved). 9 deduplicated groups. Best-engine kappa quartiles 0.07 / 0.18 / 0.33; kappa ≥ 0.3
in 4 groups, ≥ 0.5 in 2 (viral hepatitis 0.55, aortic aneurysm 0.51). The code engines
carry framing 1: best engine E5 in 4 groups, E6 in 3, E3 in 2 (both at kappa 0.00). E6 −
E3 kappa quartiles +0.04 / +0.15 / +0.21, so codes add to θ in every quartile. Framing-1
skill tracks the number of scored patients (Spearman +0.52, n = 9) and framing 2's VOI −
table (+0.38), not framing 3's AUC (+0.07 θ, +0.02 raw). E5's top reasons repeat the same
three concepts (cid 4329041, 44824625, 40325768) across unrelated groups (viral
hepatitis, aortic aneurysm, social phobia, bulimia). Read at first as codes common to
every member; exp 0166 shows they survive pure-lift selection, so within each group
they do separate the members (broad codes whose rate differs by member). Exp 0166
tests within-group relevance selection.
