---
id: 152
slug: whole-mondo-hierarchical-tpn1-bg1200-v6codemap
status: done
model_class: gated_pc
gate_background_init: random   # pinned 2026-12-28: the recommended preset moved to corpus (exp 0197); this run used random
cohort: population_mondo_all
cohort_def: population_mondo_all
disease: rare_priority
# WHOLE-MONDO, HIERARCHICAL (DAG-gated) — 0110 redone with everything learned since.
# 0110 (2026-09) fit the whole native Mondo DAG (C = 2,714 nodes at min_positives 100;
# 1,855 evaluable) at tpn 1 with 8 background topics on native-mondo-v1, and read it
# with flat heads only: within-cohort macro AUC 0.735. Since then: the code map is v6
# (insight 0097: O90.3 / multi-map ancestor targets — the "same-vocabulary child gets a
# cohort" failure of insight 0094 was partly a code-map defect); a 1,200-topic shared
# background restores the root head (0134, insight 0095); the stacked closure product
# is the de-novo read; the gate can read all-ever attestation (0146); and evaluation is
# new-diagnosis-only on the whole history (0145) with a raw-code anchor (0147).
# CHANGES vs 0137 (the flat ribbon record): no label set (every Mondo term with closure
# support >= 100, branch ALL, nested induced-Hasse DAG, so the gate is hierarchical:
# a document may use the blocks of every ancestor of its attested terms); tpn 5 -> 1;
# gate_attestation ever. Everything else as 0137 (bg 1200, multi-domain, lookback 5 y,
# label window 1 y, spectral closure / forward init, alpha 0.5, mass-0.99 readout).
# NOT in this run: the [measured] filter and code-map additions (hashed rebuild, R4 of
# the label-redesign spec) — they would confound the hierarchy comparison.
# AUDIT FIRST (bundle build): the powering line (expect C ~2,700, K ~3,900), the
# multi-map guard, the attestation audit, and the [gate-ever] receipt.
# PRE-REGISTERED READS (all on the whole-history new-diagnosis rule, 0145):
# (1) on the ribbon nodes shared with 0137, stacked incident macro AUC vs 0137's 0.694
#     and the raw-code anchor 0.733 (0147) — does the hierarchical gate close the gap
#     to raw codes (> ~0.02 over 0.694 counts);
# (2) the same by depth and by node size (0147's table: raw wins most on the rarest);
# (3) block legibility at the same-vocabulary children of 0094 (DCM, intrinsic CM,
#     persistent AF, non-familial restrictive CM): do they get their own words now;
# (4) framings: the incident survey (0151's protocol) on this fit vs 0151.
# COST: bundle MISS (no label set; gate-ever); fit at K ~3,900 over the whole
# population (longer than 0137); readout C ~2,700 fit heads + ancestors — several
# times 0137's stacked solve.
dag_source: mondo_native
mondo_branch: ""
tpn: 1                      # 0095/0134: the legible nested choice; K = 1200 + ~2,700
max_iter: 50
diag_only: true
init: spectral
spectral_method: scalable
spectral_d: 768             # 0134's: only 8 bg anchors + 3 per node are anchored
anchor_scope: closure       # on a flat forest, closure(node) = {node, root}: own block
spectral_topo_order: forward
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
n_bg: 1200                  # 0134's (insight 0095: width is the root head's lever)
spectral_bg_anchors: 8      # 0134's: anchor eight bg rows as deflation seeds, random-init the rest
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
doc_floor_mode: per_domain   # explicit since the default became total (2026-12-22, exps 0189/0190)
---

# 0152 — whole-Mondo hierarchical gated fit, tpn 1, bg 1200, v6 code map

## Run

Step 1 — fit (bundle MISS, then the fit). Audit the bundle lines as soon as they print.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
RUN=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs/0152-whole-mondo-hierarchical-tpn1-bg1200-v6codemap
mkdir -p "$RUN"
nohup make -C analysis/cloud exp ID=152 GPR_SPARK_CONF="spark.eventLog.enabled=false" > "$RUN"/sweep_log.md 2>&1 &
grep -E "powering:|multi-map guard|attestation audit|gate-ever|corpus: V=" "$RUN"/sweep_log.md | cut -c1-250
```

Step 2 — readout on the RIBBON nodes (and their readout ancestors) only. A full
readout of ~2,700+ heads at K = 3,894 is several times 0137's solve (a day-plus); the
pre-registered reads are on the ribbon nodes shared with 0137, so every other head is
masked to a constant (`--readout-nodes`, it drops out of the solve at iteration 1). The
sidecar is rebuilt for this run's code map first. A solve that dies with the cluster
resumes from its checkpoint when the same command is rerun.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
RUN152=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs/0152-whole-mondo-hierarchical-tpn1-bg1200-v6codemap
RIBBON=$HOME/repos/CHARMPheno/analysis/cloud/anchor_selection_data/dismech_ribbon.tsv
nohup bash -c "
  make -C analysis/cloud build-conversion-sidecar ID=152 || exit 1
  make -C analysis/cloud gated-pc-readout ID=152 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS='--readout-mode distributed --readout-l2 100 --readout-theta-mass 0.99 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history'
" > "$RUN152"/readout_sweep_log.md 2>&1 &
grep -E "node subset|fittable nodes|batched L-BFGS iter" "$RUN152"/readout_sweep_log.md | tail -3 | cut -c1-200
```

Step 3 — compare with 0137 (θ) and 0147 (raw codes), nodes matched by Mondo id:

```bash
R137=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs/0137-dismech-ribbon-record-tpn5-v2codemap
python3 analysis/cloud/compare_incident_runs.py "$R137" prevalence_check_history.json "$RUN152" prevalence_check_stacked_nodes_mass99.json prevalence_check_stacked_raw2000.json
```

**Read 4 result (2026-10-20): confounded by the member rule.** The 0151 protocol on the
same group names: 184 candidate groups, 163 scored, about 4.5 h.
- **Overall:** kappa quartiles 0.03 / 0.10 / 0.16 against 0137's 0.04 / 0.11 / 0.24 on
  the 162 shared groups. 9 groups reach kappa ≥ 0.3 against 30. Paired, 0152 − 0137 has
  median −0.035 and 0152 is better in 55 of 162.
- **Same member count:** only 25 of 162 groups have it. On those the median is −0.046
  and 0152 is better in 7 of 25.
- **The cause is the member rule, not the representation.** On the nested label space
  read 4 scored each group's MOST SPECIFIC members, which drops every patient coded at an
  intermediate term. Viral hepatitis lost hepatitis C, its bulk, because hepatitis C has
  subtypes. In most groups only one member reached the 20-patient floor for reasons.
  Skill fell with patient count (Spearman −0.45).
- **The E5 code head ignores θ,** so its losses (Sjögren's, cor pulmonale, viral
  hepatitis) reflect different members and patients, not DAG against flat. E6 − E3 was
  only +0.03.
- **Gains were real but small-sample:** cirrhosis 0.00 → 0.63 on 45 patients; narcolepsy,
  heart septal defect and migraine on the same two members each.
- **Fix:** `--diff-members top`, now the nested default. A group's members are its
  top-level label terms, and each rolls up its subtypes, since a nested label is the
  closure of its descendants'. The survey JSON now records each group's members and the
  rule used.

**Read 4b (re-run with top-level members).** A fresh cluster needs the sidecar and
rebuilds the bundle (about 35 min).

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
RUNS=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs
RUN152=$(ls -d $RUNS/0152-*); R137=$RUNS/0137-dismech-ribbon-record-tpn5-v2codemap
make -C analysis/cloud build-conversion-sidecar ID=152 > "$RUN152"/sidecar_log.md 2>&1
nohup make -C analysis/cloud gated-pc-readout ID=152 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS="--differential . --diff-survey 25 --diff-members top --diff-incident --diff-groups-like $R137/differential_survey_inc.json --acq-heads stacked_nodes_mass99 --diff-max-patients 1500 --diff-crossfit --diff-next-question --diff-nq-hide 0.8 --acq-tag survey_inc_top" > "$RUN152"/survey_inc_top_log.md 2>&1 &
python3 analysis/cloud/survey_analysis.py "$RUN152" survey_inc_top "$R137" survey_inc | cut -c1-220
```

**Read 4b result (2026-10-20).** `--diff-members top`, on the 9 groups whose top-level
members are the SAME Mondo terms as 0137's (`select_survey_groups.py`).
- Best-engine kappa quartiles 0.07 / 0.33 / 0.43 against 0137's 0.00 / 0.35 / 0.57.
  Paired 0152 − 0137 quartiles −0.078 / −0.027 / +0.000; 0152 better in 1 of 9, with 3
  exact ties. Both runs have 5 groups at kappa ≥ 0.3.
- The fix took effect: viral hepatitis 0.17 → 0.43, Sjögren's 0.00 → 0.61 (equal to
  0137's).
- **Per engine.** E5 (codes only) is even: median 0.00, kappa 0.33 against 0.29. Same
  patients, same records, so the sanity check passes. E3 (θ only) is worse in all 9:
  quartiles −0.082 / −0.053 / −0.034, median kappa 0.02 against 0.10. E6 (θ + codes) is
  mostly equal (median 0.00, lower quartile −0.105). On 0152 it rarely beats E5, so θ adds
  little on top of the codes.
- **Read:** on identical questions the hierarchical tpn-1 topics carry less
  sibling-discriminating signal than the flat tpn-5 ribbon. The engines that carry
  framing 1, E5 and E6, are about even. This is confounded with tpn: 0137 has 5 topics per
  member, 0152 has 1, so the θ-only gap may be capacity, not the DAG. Nine groups.

## Run log

**2026-10-15 — launch 0 never ran** (the queued wait loop's `pgrep` pattern matched its
own command line; nothing submitted).

**2026-10-16 — launch 1, bundle audit.** Powering: 30,044 standard codes -> 8,883 Mondo
terms; 6,024 with closure support; **2,962 clear min_positives 100**. Induced Hasse
2,963 nodes (1,369 multi-parent); splice removed 253 thin-chain + 15 childless ->
**2,695 nodes** (1,269 multi-parent), so K = 1,200 + 2,695 = 3,895 at tpn 1, as planned.
Multi-map guard: 3 source codes, 0 ancestor targets dropped. Hierarchy test: 53
over-broad non-SNOMED targets dropped over 52 terms (Finding of head and neck region,
Primary malignant neoplasm, Disorder of GI tract, Enzymopathy, …); 12 suspect SNOMED
xrefs kept for review (eye degenerative disorder, hearing loss, HMSN, …). Attestation:
30,044 codes -> 2,651 label nodes; 7,352 codes attest >= 2 nodes (4,204 exact-shared,
3,148 climb-tie) across 1,640 nodes — far more sharing than the ribbon (220 / 4,871),
as expected on a multi-parent DAG where unpowered terms' codes climb to every nearest
kept ancestor. Most-attested nodes are broad groupings that collect unpowered rare
terms' codes (bone disorder 1,128, hereditary disease 974, skin disorder 950, syndromic
disease 923, arthropathy 817). The ancestor-group code gap of 0141 ("Cardiomyopathy"
321319) is closed by construction: the group term is a label node here.

**2026-10-19 — readout, launch 1.** Readout DAG 2,694 label nodes + 73 ancestor heads ->
C = 2,768; node subset (ribbon + ancestors + root) keeps 1,080 heads, 1,060 fittable.
Transient executor losses (exit 143, all nodes RUNNING afterwards). Solve at ~220 s per
pass after the line-search start; restarted with `--readout-max-iter 100` (half the
default 200) so it finishes within a cluster's lifetime — a departure from 0137's
solve, noted for the comparison (unconverged heads at 100 iterations are usually
ranking-stable).

**2026-10-19 — readout result.** 100 iterations, 192/1,060 heads at gtol (293 passes,
3.6 h); within-cohort macro AUC 0.724 over 906 nodes (not comparable to 0137: different
nodes and nested cohorts); the de-novo all-docs lines include the 1,688 masked
constant heads and are not read. Whole-history prevalence check on the 827 kept nodes:
stacked all 0.809 -> incident 0.693, flat 0.713 -> 0.597, median prior share 0.58.

## Results

**On the 492 ribbon nodes shared with 0137 (whole-history new-diagnosis AUC, matched by
Mondo id; `compare_incident_runs.py`):**

| | 0137 θ (flat ribbon) | **0152 θ (whole-Mondo hierarchy)** | raw codes (0147) |
|---|--:|--:|--:|
| stacked macro | 0.694 | **0.700** (median +0.007, wins 294/492) | 0.733 (raw − 0152 median +0.030) |
| flat macro | 0.612 | 0.604 (median −0.005, wins 222/492) | 0.641 |

By incident positives (stacked, 0137 → 0152, raw): 20–50 0.704 → 0.712 (0.754) · 50–100
0.684 → 0.700 (0.730) · 100–300 0.700 → 0.707 (0.739) · 300–1000 0.701 → 0.697 (0.727)
· ≥ 1000 0.661 → 0.658 (0.686).

1. **Read (1): not met.** +0.006 stacked (median +0.007), below the +0.02 bar; the
   flat heads are slightly WORSE (−0.005). What little the hierarchy adds comes through
   the stacked product (more and better-specified ancestor heads), not through the
   topics.
2. **Read (2): the rare end is not rescued.** The small gains sit at 50–300 incident
   positives (+0.01–0.02); raw codes still lead by ~0.03–0.04 in every band, most at the
   smallest.
3. Caveat: heads under-converged (100 iterations). The gap to raw codes (+0.03) is far
   larger than what more iterations typically move; the 0137 comparison (+0.006) is
   within that margin, so read it as "no change".

**Read.** Across every topic-side change tried — label-year vs all-ever gating (0146),
flat ribbon vs whole-Mondo hierarchy with the repaired code map (0152) — new-diagnosis
AUC from θ stays at ~0.69–0.70, ~0.03–0.04 below 2,000 binary codes. The representation
limit is structural to how θ is read (normalized, mass-dominated by frequent tokens),
not to labels, gating, hierarchy or the code map. Insight 0101 updated. Read (3) (block
legibility at the same-vocabulary children) and read (4) (framings on this fit) remain —
they belong to the characterization side, which is now the main line.

## Reads 3 and 4 (run 2026-10-19)

**Read 3 — block legibility** (readout-free; the saved fit + bundle meta). The four
same-vocabulary children of insight 0094, their parents, and the redundancy section;
0137 alongside for the ribbon nodes:

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
G='dilated cardiomyopathy|intrinsic cardiomyopathy|persistent atrial fibrillation|restrictive cardiomyopathy|^cardiomyopathy|heart failure|peripartum|hypertrophic cardiomyopathy'
make -C analysis/cloud inspect-topics ID=152 RESOLVE_NAMES=1 INSPECT_ARGS="--digest --redundancy 30 --grep '$G'" | tee "$RUN152"/read3_digest.md | cut -c1-220
make -C analysis/cloud inspect-topics ID=137 RESOLVE_NAMES=1 INSPECT_ARGS="--digest --grep '$G'" | cut -c1-220 > "$RUN152"/read3_digest_0137.md
```

**Read 3 result (2026-10-19).** 0% of blocks starved; redundancy collapses only 3 of
836 parents (worst: digestive system neuroendocrine neoplasm, 0.90). So the
whole-hierarchy fit does not have the duplicate-children problem.

- **Fixed since insight 0094** (v6 code map plus the full hierarchy). These children now
  carry their own vocabulary:
  - dilated CM (evidence 1.9e4): "Dilated cardiomyopathy · Chronic systolic heart failure · …".
  - persistent AF (1.4e4): "Atrial fibrillation · Persistent atrial fibrillation".
  - intrinsic CM (1.1e4): "Cardiomyopathy · Primary cardiomyopathy · Ventricular
    tachycardia · Dilated cardiomyopathy".
  - peripartum CM (303): "Finding related to pregnancy · Postpartum finding · Primary
    cardiomyopathy".
- **Still failing:**
  - Low-evidence children read as junk: non-familial restrictive CM (285) shows raised
    eosinophil count, Sjögren's and backache; restrictive CM (64) is noise.
  - Hypertrophic CM (108) reads as breast findings. Its own codes went to the parent
    instead: the "cardiomyopathy" node reads "Hypertrophic cardiomyopathy · Hypertrophic
    obstructive cardiomyopathy". The parent claims the child's words, which is the
    40565500 code-map gap R4.2 already names.
  - Systolic HF (3.7e3) reads as knee osteoarthritis, junk despite decent evidence.
    Congestive HF (1.1e4) reads as a comorbidity mix.
  - Broad nodes are generic symptom strata. Digestive system disorder reads as nausea
    and abdominal pain; brain disorder reads as anxiety and shortness of breath.
- **Read:** the hierarchy fixes legibility where the record has the codes and the
  evidence. It does not fix low evidence (fewer than about 300 gated documents) or
  missing code-map pairs. With 0152's AUC result, the topics became more legible but no
  more predictive.

**Read 3b — broader legibility, with init and HPO provenance.** Eight areas outside the
cardiac branch, 25 best-fed matches each, plus a two-per-depth tree tour. The digest now
carries how each block was seeded and what it is made of:
- an `init:` line. For 0152 it reads spectral (scalable, d 768, closure anchors,
  forward order, 8 bg anchors). HPO was not used: no guided anchors, no profile-eta prior.
- `⚓word` per node: its spectral anchor from `spectral_anchors.json`.
- `†` on the node's own attesting codes from `code_map.tsv`. This is the mapping read: a
  fed block with no `†` word is not carrying its own diagnosis.
- `*` on HPO-profile matches among the shown top-N words, whether or not the init used
  them. This needs a whole-Mondo profile table: stage 1 is offline (public ontology),
  then `hpo_profile_marks.py` maps the SNOMED codes to standard concepts with a plain
  `bq query`. No Spark and no bundle; the digest applies vocabulary membership itself.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
make -C analysis/cloud hpoa-profile-survey HPOA_BRANCH=MONDO:0000001 HPOA_OUT="$RUN152"/hpoa_all HPOA_ARGS="--emit-codes $RUN152/profile_codes_all.tsv"
python3 analysis/cloud/hpo_profile_marks.py --run-dir "$RUN152" --profile-codes "$RUN152"/profile_codes_all.tsv --out "$RUN152"/profile_marks.tsv
OUT="$RUN152"/read3b_areas.md; : > "$OUT"
for G in \
  'diabetes mellitus|thyroid|hyperlipid|obesity|gout|osteoporosis' \
  'rheumatoid|lupus|psoria|ankylosing|sj.gren|crohn|ulcerative colitis|celiac|multiple sclerosis' \
  'parkinson|alzheimer|dementia|epilep|migraine|neuropathy|stroke' \
  'depress|bipolar|schizo|anxiety|attention deficit|autism|alcohol|substance' \
  'carcinoma|lymphoma|leukemia|melanoma|myeloma' \
  'asthma|chronic obstructive|pulmonary fibrosis|sleep apnea|kidney|cirrhosis|hepatitis|pancrea' \
  'HIV|tuberculosis|sickle|cystic fibrosis|hemophilia|ehlers|marfan|amyloid|sarcoid' \
  'pregnan|endometriosis|polycystic ovary|infertility|prostat|glaucoma|cataract|macular' ; do
  make -s -C analysis/cloud inspect-topics ID=152 RESOLVE_NAMES=1 CREDITED="$RUN152"/profile_marks.tsv INSPECT_ARGS="--digest --digest-exemplars 0 --top-words 10 --grep '$G'" | sed -n "/^init:/p;/^\`/p;/^grep '/,/^\$/p" | cut -c1-260 >> "$OUT"
done
make -s -C analysis/cloud inspect-topics ID=152 RESOLVE_NAMES=1 INSPECT_ARGS="--tour 2 --top-topics 0 --top-words 8 --out $RUN152/read3b_tour.md" > /dev/null
```

**Read 3b result (2026-10-19).** The areas read were metabolic/endocrine, autoimmune,
neuro, infectious/rare, and eye/GU/pregnancy, plus the tree tour.
- **Specific nodes carry their own diagnosis broadly.** A `†` word leads most fed leaves:
  T1DM, T2DM, gout, SLE, psoriasis, UC, Crohn's, celiac, RA, MS, HIV, sickle cell, CF,
  sarcoidosis, Marfan, BPH, prostate cancer, glaucoma subtypes, wet AMD, endometriosis.
  Co-riders are clinically coherent: diabetic nephropathy and neuropathy, the gout
  comorbidity set, HIV with anal dysplasia, HCV and syphilis. Marfan's aortic
  aneurysm and dissection carry the HPO `*` mark without any HPO in the init.
- **The parent-holds-generic, child-holds-specific pattern recurs.** Parents with no `†`
  word whose children do carry theirs: hypothyroidism (shows thyroid-cancer and
  post-surgical words), osteoporosis (menopause; the postmenopausal child carries the
  codes), epilepsy, migraine disorder, cataract, stroke disorder. Most read as related
  strata. A few borrow a sibling's vocabulary: migraine disorder shows seizure and
  epilepsy words, and cataract shows COPD. These are the cardiomyopathy pattern again.
- **The evidence floor is about 300 to 1,000.** Leaves above about 1,000 are legible (MS
  1.3e3, juvenile RA 1.0e3, Marfan 886, amyloidosis 908). Below about 300 most are
  junk: Crohn ileitis shows pregnancy words, hemophilia shows diabetic eye disease,
  cutaneous and drug-induced lupus are a comorbidity mix.
- **Some shallow nodes are one-code sinks.** Tree-tour support of 1 to 3 words: "human
  disease" is 98% anxiety disorder, "vascular disorder" 98% essential hypertension,
  "metabolic disease" 96% pure hypercholesterolemia, "disease by developmental
  process" 91% mixed hyperlipidemia. Each block absorbed one very common code, not a
  symptom stratum. Digestive (support 74) and brain disorder (61) are the true strata.
- **Spectral anchors are outliers the fit abandoned.** With tpn 1 the per-node anchor is
  an extreme rare word: T2DM ⚓esotropia, T1DM ⚓Parkinson's, gout ⚓corneal abrasion.
  The same few anchors recur across unrelated nodes. Blocks still recover their
  diagnosis, so in this fit the gate and the EM carry identity, not the seed.
  (Digest fix: anchors index the concatenated multi-domain vocab; non-condition ones
  now print as `[measurement]` or `[drug]`.)
- **Artifacts.** Pneumococcal vaccine serotype antigens (about 20 ingredient tokens per
  vaccine) dominate the drug slice of pancreas disorder and brain disorder.
  `[measured]` tokens fill the measurement slices (the R4.1 filter target).
- **HPO overlap is thin.** 227 nodes have an HPO-profile concept in the condition vocab.
  HPO phenotypes mostly map to symptom concepts, while these words are diagnoses, so
  `*` is rare. Where it fires (T1DM, SLE, BPH, Marfan, Sjögren tear film), it agrees.

**Read 4 — framings on this fit**: the 0151 protocol (incident patients, fast engines,
framing 2 on E5) on the SAME group names 0151 scored (`--diff-groups-like`). On the
nested label space a group's members are its MOST SPECIFIC label descendants
(`most_specific_members`, automatic when the fit has no label set); every label node
in the group's subtree still counts as attestation. Bundle rebuilds on a fresh cluster
(cache MISS, ~35 min); the sidecar for this run must be on the cluster.

```bash
R137=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs/0137-dismech-ribbon-record-tpn5-v2codemap
nohup make -C analysis/cloud gated-pc-readout ID=152 GPR_SPARK_CONF=spark.eventLog.enabled=false GPR_ARGS="--differential . --diff-survey 25 --diff-incident --diff-groups-like $R137/differential_survey_inc.json --acq-heads stacked_nodes_mass99 --diff-max-patients 1500 --diff-crossfit --diff-next-question --diff-nq-hide 0.8 --acq-tag survey_inc" > "$RUN152"/survey_inc_log.md 2>&1 &
python3 analysis/cloud/survey_analysis.py "$RUN152" survey_inc | cut -c1-220
```
