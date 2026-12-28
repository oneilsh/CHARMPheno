---
id: 193
slug: per-doc-mean-prior-k1
status: done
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
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0193-per-doc-mean-prior-k1"
L="$RUNS_DIR/0193-per-doc-mean-prior-k1/job_log.md"
nohup bash scripts/jobs/exp_0193.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

Trimmed log for the write-up. It skips the base run's receipts and memory hints and
the "unpaired" compare lines, and keeps only the named controls' gene rows. It needs
no cluster:

```bash
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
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
- 2026-12-24. Launched after 0192 (bundle cache rebuilt on the new cluster); `### DONE 0193`, 0 WARNs (fit 6,734 s).

## Results

`DOCUMENT SET: MATCHES 0190` (284,710 fit documents, 71,013 test persons). η as
resolved: [0.01714, 0.009842, 0.02131, 0.0003652].

**Verdict: no gain, some cost. k = 1 is not a reference candidate; `inv_vocab` stays.**

| | 0190 (inv_vocab) | 0193 (k = 1) | 0191 (k = 20) |
|---|--:|--:|--:|
| node blocks flat before the drop (> 0.9) | 42 | 278 | 1,357 |
| nodes kept | 2,879 | 2,643 | 1,564 |
| flat among nodes with support 1,000–5,000 | 0 / 724 | 55 / 724 | 243 / 724 |
| starved node topics, last trace | 0 | 5.2% | 46.0% |
| detection, root / stacked (AUC) | 0.8206 | 0.8217 | 0.8200 |
| ranking within parent cohort (macro AUC; not paired) | 0.7405 (962) | 0.7428 (926) | 0.7625 (692) |
| new diagnoses, stacked, median B − A on shared nodes | — | −0.0005 (400/829) | +0.0088 (475/650) |
| new diagnoses, flat, median B − A | — | −0.0000 (401/829) | +0.0072 (433/650) |
| Mendelian or Genetic, stacked | — | +0.0048 (7/13) | +0.0234 (6/9) |

- **Prediction:** null. New-diagnosis AUC is flat in every band of incident
  positives (−0.003 to +0.002). Detection and ranking move by about 0.001–0.002.
  Paired NPMI is flat (condition −0.002 all-documents, drug 0).
- **Coverage:** 236 nodes lost (278 flat before the drop). The losses now reach
  nodes with 1,000–5,000 supporting documents (55 of 724). Starvation reappears
  after the full gate (0 at iteration 60, 5.2% by 140): the same feedback as 0191,
  much weaker.
- **Descriptions** (row meaning, paired on 2,626 shared nodes, 0190 → 0193): thin
  condition rows +10.0 pp, thin drug rows +10.7 pp, thin measurement rows +6.4 pp.
  Hidden words and uncoupled rows barely move; background gene hidden words
  +13.6 pp. Background gene carving (raw view, top gene ≥ 0.3): 160 of 200 against
  133.
- **Positive controls** (raw view) hold. PKD1, LDLR (both hypercholesterolemia
  nodes), MYBPC3, FBN1, F8, BRCA1 and BRCA2 come first. "Marfan and Marfan-related
  disorder" puts SMAD3 first. Dilated cardiomyopathy has TTN second, behind BBS1.

**Reading (insight 0110, updated).** Between `inv_vocab` (k ≈ 0.01–0.03) and k = 1
the prior buys nothing for prediction, yet already costs nodes and descriptions.
0191's gain appears only at k = 20, where half the node topics are gone. That
pattern fits the fewer-features explanation better than smoothing: the node heads
did better with about 1,760 inputs than with about 3,080. Smoothing that only pays
off once half the topics starve cannot be told apart from losing those topics.
The next test belongs on the readout side, with no refit: re-read 0190 with a
stronger per-node head penalty, or a reduced feature set, and see whether
new-diagnosis AUC moves the way 0191's did.
