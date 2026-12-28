---
id: 137
slug: dismech-ribbon-record-tpn5-v2codemap
status: done
model_class: gated_pc
gate_background_init: random   # pinned 2026-12-28: the recommended preset moved to corpus (exp 0197); this run used random
cohort: population_mondo_all
cohort_def: population_mondo_all
disease: rare_priority
# THE RIBBON RECORD (spec 2026-10-07 §Experiments), on the REPAIRED code map.
# Changes vs 0135: tpn 3 -> 5 (0136: the ceiling binds); native-mondo-v2 (insight 0097:
# multi-map ancestor targets dropped — O90.3 no longer hands every pregnancy code to
# peripartum cardiomyopathy); readout by mass on the excess over the prior floor; the
# Mondo readout DAG (WP-B) and own-code census (WP-C') on by default.
#
# AUDIT FIRST (minutes into the run, before the fit is worth anything): the powering
# line's "multi-map guard: ... dropped: <named examples>" (Finding related to pregnancy
# should lead it) and the "attestation audit" line (codes shared across label nodes,
# exact-shared vs climb-tie, and the most-attested nodes by code count); the full
# per-node list is in <run>/code_map.tsv (0136's audit snippet).
# NOT in 0137, deliberately: a source-exact rung (condition_source_concept_id against
# Mondo's own source codes, main's usage-dashboard rung 1). It changes attestation for
# every node, so it is its own comparison after the record (0138).
# Peripartum CM should drop from 106 codes to a handful; tularemia (93), thrombophilia
# (162) and osteochondrosis (211) need a look. Kill and fix if another node's own codes
# are generic.
# READS: within-cohort and stacked de-novo macro (vs 0135; vs 0134 on shared nodes by
# Mondo id), root head, own-code census (n_profiles at tpn_max 5), DCM / peripartum /
# preeclampsia blocks with words.
# COST: K = 1200 + 5 x ~390 ~ 3,150 (0135: 2,373); bundle MISS (v2 key), sidecar MISS
# (code-map identity moved). Readout after the fit, as 0135 launch 3.
dag_source: mondo_native
mondo_branch: ""
label_set: analysis/cloud/anchor_selection_data/dismech_ribbon.tsv
tpn: 5                      # tpn_max from 0136 (ceiling binding for ~1/3 of decidable nodes)
max_iter: 50
diag_only: true
init: spectral
spectral_method: scalable
spectral_d: 768             # 0134's: only 8 bg anchors + 3 per node are anchored
anchor_scope: closure       # on a flat forest, closure(node) = {node, root}: own block
spectral_topo_order: forward
count_transform: none
preindex_closure: false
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

# 0137 — DisMech ribbon record: tpn_max 5 on the repaired code map

## Run

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
RUN=/home/dataproc/workspace/dataproc-staging-getting-started-with-registered-tier-data-copy/runs/0137-dismech-ribbon-record-tpn5-v2codemap
mkdir -p "$RUN"
nohup bash -c '
  make -C analysis/cloud exp ID=137 || exit 1
  echo "=== readout START $(date)"
  make -C analysis/cloud gated-pc-readout ID=137 GPR_ARGS="--readout-mode distributed --readout-l2 100 --readout-theta-mass 0.99"
  echo "=== stacked START $(date)"
  make -C analysis/cloud gated-pc-readout ID=137 GPR_ARGS="--readout-mode distributed --readout-l2 100 --readout-theta-mass 0.99 --readout-stacked"
  echo "=== DONE $(date)"
' > "$RUN"/sweep_log.md 2>&1 &
```

Audit, as soon as `code_map.tsv` appears in the run dir (right after the bundle is built):

```bash
grep -E "multi-map guard|hierarchy test|attestation audit|label set|powering:" "$RUN"/sweep_log.md
python3 - "$RUN" <<'PY'
import csv, json, sys, collections
run = sys.argv[1]
names = json.load(open(f"{run}/bundle_meta.json"))["name_by_id"]
n = collections.Counter(int(r["node_cid"]) for r in csv.DictReader(open(f"{run}/code_map.tsv"), delimiter="\t"))
for c, k in n.most_common(25):
    print(k, names.get(str(c), c))
PY
```

## Run log

**2026-10-09 — launch 1 (native-mondo-v2) stopped at the audit.** The multi-map guard
dropped 8 links over 2 concepts (Disorder of pregnancy ×5, Finding related to pregnancy
×3); peripartum CM and preeclampsia left the most-attested list. But the audit showed
single-target captures the guard cannot see: tularemia (GI-tract disorders), thrombophilia
(every DVT code), osteochondrosis (spine fractures, scoliosis). Relaunched on
native-mondo-v3 (anchor test; insight 0097 addendum); the audit line gains `anchor test:
N uncorroborated non-SNOMED target(s) dropped over M term(s): <names>`.

**2026-10-09 — launch 2 (native-mondo-v3) stopped at the audit.** The anchor test
dropped 151 targets over 147 terms, and the label set lost 15 members vs 0135 (dilated
cardiomyopathy, Down syndrome, Lyme disease, giardiasis, coccidioidomycosis, atrial
septal defect, IPAH, MALT lymphoma, …; 378 nodes), while tularemia (93) and thrombophilia
(165) were unchanged and HELLP rose to 97. Relaunched on native-mondo-v4 (hierarchy-
consistency test; insight 0097). Audit line: `hierarchy test: N over-broad non-SNOMED
target(s) dropped over M term(s): <names>`. Acceptance before the fit is read: DCM, Down
syndrome and Lyme back in the label set; tularemia and thrombophilia down to modest code
counts.

**2026-10-09 — launch 3 (native-mondo-v4, threshold 3) stopped at the audit.** Right on
the captures: 168 targets over 163 terms (pregnancy, vertebral column, …); DCM, Lyme,
giardiasis and peripartum CM back; tularemia leaves the label set (its real support is
under 100 once the GI capture is gone); osteochondrosis's spine capture gone. Wrong on a
few real diseases SNOMED subdivides more finely than Mondo: Down syndrome, acute kidney
injury, autoimmune thrombocytopenic purpura and acne left the label set. Thrombophilia
(162, every DVT code) unchanged: its Mondo subtree has no vein-thrombosis term (it holds
DIC, TTP, purpura fulminans), so the DVT codes arrive through one of its protected SNOMED
xrefs — traced with a vocabulary query. Relaunched on v5 (threshold 10; the receipt lists
dropped targets with their unrelated-term counts and the kept borderline band 3–9, so the
threshold is calibrated on data).

**Thrombophilia traced (vocabulary query, 2026-10-09):** the 106 DVT codes descend from
SCTID 111293003 *Venous thrombosis*, which Mondo lists as the SNOMED `same_as` of
*thrombophilia due to thrombin defect* (MONDO:0008559) — a Mondo curation error, protected
from the hierarchy test because it is a SNOMED xref. v6 adds a curated exclusion list
(`EXCLUDED_MONDO_XREFS`, this one entry) and REPORTS (never drops) any other Mondo SNOMED
xref that fails the hierarchy test, as `SUSPECT Mondo SNOMED xrefs ...`, for review into
the list. To report upstream to Mondo with the DisMech curation list.

**2026-10-09/10 — launch 5 (native-mondo-v6) is the record.** 389 label nodes (0135: 390);
K = 3,145; fit 5,309 s (50 iterations, diag_only). Readout DAG 389 + 308 ancestor heads
= 698; 683 fittable; observed train cells 23.9M (0135: 25.5M).
**θ is diffuse even above the prior floor.** Excess-mass coverage (mean / p10): m=16
0.356 / 0.146, m=256 0.593 / 0.388, m=1024 0.810 / 0.713, m=2048 0.985 / 0.972 → q=0.99
resolves to FULL K. The floor was not the whole story: with 1,200 overlapping background
topics, the variational responsibilities spread each token's mass across many near-tied
topics, so a document's own signal occupies hundreds to thousands of θ entries, not tens.
Top-m truncation is not a readout lever at this configuration; the cost levers are the
mask (cells) and the head count. Bears directly on "are patients spiky?": not in this
model's θ at α = 0.5 and n_bg = 1,200 — the fixed-α ladder (α 0.1, 0.02) is the test.

## Results

### Readouts (launch 5; 2026-10-10, both passes complete)

Hierarchical readout, 698 heads (389 label + 308 ancestor + root), ridge 100, dense θ
(see the run log), 54,753 test persons. Stacked solve 371/684 converged at the
200-iteration cap (295 gtol, 76 stalled; max|grad| 125).

| read | 0137 (record, v6 map, tpn 5) | 0135 launch 3 (v1 map, tpn 3) |
|---|--:|--:|
| flat head, within-cohort macro AUC / AP | 0.7967 / 0.515 (554) | 0.8012 / 0.517 (559) |
| root head alone (= stacked detection) | **0.8357** / 0.954 | 0.8206 / 0.954 |
| foreground prevalence (test persons) | 0.802 | 0.819 |
| flat detection, max over heads | 0.7242 | 0.7038 |
| stacked de-novo macro AUC / AP | 0.8219 / 0.293 (582) | 0.8308 / 0.291 (587) |
| flat de-novo macro AUC / AP | 0.7286 / 0.168 | — |
| stacked − flat, de novo | +0.076 (552/29), d1 +0.010 → d5 +0.123 | +0.074 (572/14) |
| stacked − flat, within-cohort | −0.042 (96/458) | −0.042 (95/464) |
| marginal ECE stacked / flat, by depth | 0.002–0.009 / 0.017–0.473 | 0.002–0.010 / 0.010–0.474 |

**Read (provisional, before the census and the shared-node pairing).**
- **Decoding is unchanged within about 0.01 on every axis**, on a label space whose
  captures were removed (insight 0097). That is the important null: the record's numbers
  are not propped up by the pregnancy / GI / DVT captures. The de-novo macro AUC dipped
  0.009 with AP flat; nodes whose label WAS a broad concept (thrombophilia = DVT codes) were
  easy to predict, and an honest label is a harder one.
- **The root head is the best of the series (0.836)**, with foreground prevalence down 1.7
  points: pregnant women and DVT-only patients are no longer foreground for a disease they
  do not have, so case-vs-background is a cleaner contrast.
- The stacked product behaves exactly as on 0135 and 0134: a within-cohort tax growing with
  depth, a de-novo gain growing with depth, and calibrated marginals.
- **Still to read:** the own-code census at tpn 5 (n_profiles; DCM, peripartum, preeclampsia
  blocks) and the de-novo pairing by Mondo id against 0135 and 0134.

### Own-code census at tpn 5 (2026-10-12)

`block topics 1945 · signature 1395 (72%) · stratum 472 (24%) · duplicate 8 · starved 70
(4%)`. On the 280 own-code-decidable nodes: n_profiles 0: 3 · 1: 23 · 2: 58 · 3: 67 · 4: 85
· 5: 44 (16% at the ceiling; median 3, p90 5); 109 nodes have no own code in the condition
vocabulary and fall back to the cosine rule. At tpn 3 (0136) a third of decidable nodes sat
at the ceiling; at 5 it is 16%.

- **The code-map repair shows in the blocks.** Thrombophilia is now textbook (hereditary
  thrombophilia, prothrombin G20210A, factor V Leiden, PE // warfarin), where it was every
  DVT code. DCM stays textbook (DCM, chronic systolic HF, LBBB // carvedilol,
  spironolactone; plus a decompensated-HF profile). Peripartum cardiomyopathy is now a
  small block (evidence 10–261, was 6e4) whose best topics pair cardiomyopathy and heart
  failure with pregnancy and pre-eclampsia — the right combination at the right size. Its
  own codes are not in the vocabulary, so its "4 signatures" come from the cosine fallback
  and are not to be trusted as a count.
- **The ceiling binds for the common diseases, by comorbidity context.** Hypertension (4:
  diabetic/coronary, metabolic, pain-clinic lumbar, …), T2D (4, incl. a foot/eye-care
  profile), insomnia (4). For a very common disease the own code appears in almost every
  topic about older adults, so the own-code rule is lenient there: these are care-context
  profiles of a common condition, not distinct phenotypes. A stricter rule (own-code mass
  share in the topic, or own code in the top 5) would separate them; not built.
- **Verdict: keep `tpn_max` 5.** The tool's mechanical verdict says "binding" (16% at 5), but
  the nodes at the ceiling are dominated by common diseases splitting by care context;
  raising tpn would buy more of those at +K cost. Revisit with the stricter own-code rule.

### De-novo pairing by Mondo id (2026-10-12) — and the verdict

Stacked de-novo per-node AUC: 582 scored (283 label nodes median 0.837; 299 ancestor heads
median 0.829).

| paired against | shared nodes | median dAUC | mean | up / down |
|---|--:|--:|--:|--:|
| 0135 (v1 map, tpn 3) | 581 | −0.005 | −0.009 | 211 / 370 |
| 0134 (CV branch, nested, v1 map) | 71 | −0.026 | −0.027 | 13 / 58 |

Against 0134 the gap widened from 0135's −0.014 to −0.026, and it sits on the label nodes
(−0.028; ancestor heads −0.002). Both baselines carry the v1 code map, so part of every
"loss" here is the price of honest labels (a node whose label was a broad concept is easier
to rank); the remaining confounds of the 0134 comparison (a CV-only topic budget, a nested
CV closure product) are unchanged from 0135's verdict.

**Verdict.** 0137 is the record for the ribbon: honest label space (insight 0097), decoding
within ~0.01 of 0135, the best root head of the series (0.836), calibrated stacked marginals
at every depth, legible blocks where the earlier runs were contaminated (thrombophilia,
DCM, peripartum CM). `tpn_max` 5 stays; the census needs an evidence floor (rare diseases
grow thin, noisy "signatures" at tpn 5: Marfan's evidence-36 carotid-dissection/goiter topic,
hEDS's evidence-33 hearing-loss topic) and a stricter own-code rule for common diseases.
Next is WP-D (conditional diagnosis + VOI) on this run.

