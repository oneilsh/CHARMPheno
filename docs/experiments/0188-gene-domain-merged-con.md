---
id: 188
slug: gene-domain-merged-con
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

**Status:** done. **Date:** 2026-12-21. **Control:** [0181](0181-aou-mondo-labels-model-of-record.md).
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
- 2026-12-21. Ran. Fit 6,487 s on 12 executors. The job's `NON-GENE BUNDLE: MATCHES 0181` compared ledger fields that count before the length floor, so it missed a +12% document-set shift. Readouts vs 0181 are confounded. Superseded by [0189](0189-total-floor-baseline.md) / [0190](0190-gene-domain-total-floor.md) (ADR 0061).

## Results

Fit: 6,487.0 s on 12 executors (0181: 7,452.6 s on 20). Bundle: case-finding-cache
MISS (keys moved by the cache drop). Corpus V = condition 5000 + measurement 5000 +
drug 1781 + gene 3729; eta inv_vocab per domain [0.0002, 0.0002, 0.0005615, 0.0002682].
Gene λ: 3105 × 3729 (11,578,545 entries; the spec estimated about 15M).

**Gene receipt (pooled).** Arm merged_con; 429,168 participants; 879,178
person-gene rows; 6,654 genes (3,729 after the vocabulary cut, min_df 20 /
min_patient_count 20). Genotypes 3,691,723 in, 3,607,323 after QC. Flagged
participants 1,009; over the gene cap 84; both 72. Variants without an HGNC id 2,249.
min_gq 20; max_genes_per_person 20.

### The document-set shift (the confound)

| | 0181 | 0188 |
|---|--:|--:|
| node-set training documents (fit) | 276,411 | 310,208 (+33,797, +12%) |
| readout test persons | 68,939 | 77,372 (+8,433) |
| test prevalence (cases) | 0.965 | 0.954 |
| bundle ledger train_fg_docs / test_fg_docs | 309,514 / 77,090 | 309,514 / 77,090 (identical) |

Cause: domains merge by full outer join and the gene domain had floor 0, so persons
whose clinical bags were all under 10 tokens re-entered as gene-only documents. The
ledger counts before the length floor, so the job's bundle check passed anyway.

### Node set and model

| | 0181 | 0188 |
|---|--:|--:|
| nodes kept by minDocsPerNode=100 (before drop) | 2,919 | 2,941 |
| pruned / spliced | 3,611 / 154 | 3,586 / 157 |
| flat blocks (supportFraction > 0.9 / > 0.5) | 63 / 64 | 36 / 37 |
| kept after drop (K) | 2,856 (3,056) | 2,905 (3,105) |
| census signature / stratum | 2,764 (97%) / 91 | 2,846 (98%) / 58 |

Trace (0188): starved node topics 50.6% at iteration 1, 0% at iterations 60–80,
1.3% at iteration 140; node topics hold about 72% of λ mass.

### NPMI (gated, top 10, pair min 20), paired by Mondo id, 0181 (A) vs 0188 (B)

- Domain 0 (conditions): 2,376 nodes, A 0.1848, B 0.1970, median B−A +0.0105, B better on 1,667 / 2,376.
- Domain 2: 2,613 nodes, A 0.2834, B 0.2912, median B−A +0.0088, B better on 1,641 / 2,613.
- npmi_all: +0.0194 and +0.0202.

### Readouts vs 0181 (confounded by the document-set shift; not a gene verdict)

| | 0181 | 0188 |
|---|--:|--:|
| stacked detection AUC / AP | 0.8240 / 0.9920 | 0.8131 / 0.9887 |
| ranking within parent cohort, macro AUC / AP | 0.7389 / 0.4757 (953 nodes) | 0.7289 / 0.4644 (973 nodes) |
| new diagnoses, history_stacked, 850 shared nodes | A 0.6929 | B 0.6814; median B−A −0.0116; B wins 195 / 850; flat across incident-positive strata (−0.008 to −0.014) |
| new diagnoses, history_flat | A 0.6004 | B 0.5916; median B−A −0.0081; B wins 238 / 850 |

Acceptance as written: 4a fails (AUC −0.011 < −0.005), 4b fails (−0.0116 < −0.001);
criterion 3 (NPMI) passes and improves. The uniform loss of about 0.01 across strata
fits the +12% thin documents in the scored test set, so genes cannot be judged from it.

### Positive controls (model weights, top gene words per node topic)

| node | top genes |
|---|---|
| polycystic kidney disease | PKD1 0.76, PKD2 0.18 |
| autosomal dominant polycystic kidney disease | PKD1 0.64, PKD2 0.32 |
| familial hypercholesterolemia | LDLR 0.70, APOE 0.10, APOB 0.008 |
| hypercholesterolemia, familial, 1 | CPT2 0.27, LDLR 0.26 (partial) |
| hypertrophic cardiomyopathy | MYBPC3 0.64, MYH7 0.22, TNNT2 0.045 |
| dilated cardiomyopathy | TTN 0.63 |
| Marfan syndrome | FBN1 0.88 |
| Marfan and Marfan-related disorder | SMAD3 0.34, TGFB3 0.11, TGFBR2 (Loeys-Dietz genes) |
| hemophilia A | F8 0.62 |
| ovarian cancer | BRCA1 0.64, BRCA2 0.20, CHEK2, RAD51D |
| female breast carcinoma | PALB2 0.13, BRCA1, BRCA2, ATM, CHEK2, TP53 |
| breast carcinoma | BRCA2 0.86 |
| breast cancer / invasive ductal / lobular in situ / invasive breast carcinoma | noise genes (thin gene mass; the signal sits at breast carcinoma and female breast carcinoma) |
| G6PD deficiency | noise (evidence 52; X-linked, common variant likely not tokenized) |

### Finding

The gene-only documents both rescued starved nodes and caused the confound.
Low-evidence node topics (evidence about 4–5, the prior floor; for example
actinomycosis, tympanosclerosis, trichotillomania, splenic infarction, inherited
primary ovarian failure) carry one gene at weight 0.3–0.5 and nothing else: they
memorized gene-only documents. One sharp gene row makes `supportFraction` (the
minimum over domains) small, so the drop kept them (K 2,905 vs 2,856). Background
topics each concentrate gene mass on two or three common recessive-carrier genes
(for example HPDL / PROC / WNT10A; DNHD1 / EXOSC3) with generic clinical content.
The positive controls show the model does learn real gene–disease structure
(PKD1 → polycystic kidney disease, LDLR → familial hypercholesterolemia, FBN1 → Marfan).

### Decisions that followed

Eligibility on the total of counting-domain tokens, attach-only static domains and a
drop rule over counting domains ([ADR 0061](../decisions/0061-document-eligibility-on-total-tokens.md),
[spec](../superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md)).
Reruns: [0189](0189-total-floor-baseline.md) (no genes, new rule) and
[0190](0190-gene-domain-total-floor.md) (genes, paired with 0189). Gene token
semantics (zygosity, recessive-carrier drop via Monarch inheritance) are deferred
until 0190 shows whether the background carving costs anything. Genes on or off
becomes an evaluated deviation from the reference model, decided from 0190 vs 0189.
