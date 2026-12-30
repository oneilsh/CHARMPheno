---
id: 200
slug: voi-ranking-validation
status: done
model_class: readout
# NOT A FIT. Re-reads the finished run 0197: a counting pass in the readout
# (--voi-eval) and the value-of-information (VOI) tables and scores on the workspace VM
# (analysis/cloud/voi_eval.py). Pooled counts and medians only; per-umbrella and
# per-fact files stay in the 0197 run directory.
---

# 0200 — VOI ranking validation: do the topics rank the facts that separate sibling diseases?

**Status:** done (2026-12-30). See [Results](#results) and insight [0113](../insights/0113-topic-voi-ranks-held-out-information-in-conditions-drugs-and-measurements-but-genes-cannot-be-validated-and-diagnosis-codes-leak-past-the-code-map.md). **Date:** 2026-12-29. **Run re-read:**
[0197](0197-background-corpus-init.md) (the configuration of record; Mondo 2026-06-02).
**Spec:** [2026-12-29-voi-ranking-validation-design](../superpowers/specs/2026-12-29-voi-ranking-validation-design.md).
**Plan:** [2026-12-29-voi-ranking-validation-plan](../superpowers/plans/2026-12-29-voi-ranking-validation-plan.md).
**Tools:** [voi_eval.py](../../analysis/cloud/voi_eval.py),
[dag_gated_readout.py](../../analysis/cloud/dag_gated_readout.py) (`--voi-eval`),
[exp_0200.sh](../../scripts/jobs/exp_0200.sh).

## Why

The paper's case for the model is interpretability: every disease has a topic that can be
read. For VOI, that means the model can say, for a group of related diseases, which facts
separate the members, and which member topics weight each fact. Earlier work on older fits
(0138, 0167, insight 0105) showed this in a few groups: the tables read clinically, and per
fact, expected gain tracked realized gain. This experiment tests the model's ranking on
held-out patients across every qualifying group of run 0197, not only in worked examples.

The claim tested is "the topics recognise what distinguishes sibling diseases", not "the
model tells a clinician what to order next". Facts in the pre-index record include the
work-up and treatment that led to a diagnosis, so a correct ranking partly reflects each
disease's care pattern.

## Design

The spec is normative; in short:

- **Umbrella:** a kept node of 0197's fitted label DAG with at least two kept children
  (its **members**). A member's profile, per domain, is the evidence-weighted mixture of the
  topics of the member and its kept descendants.
- **Profile topics:** every topic of the member's subtree, not only the signature topics
  that [0138](0138-wpd-conditional-diagnosis-voi-on-0137.md)'s tables used.
- **Model VOI table** (model parameters and training counts only): facts (vocabulary tokens)
  ranked within a domain (condition, measurement, drug, gene) by expected information gain
  about which member a patient has. The prior over members comes from the umbrella's
  qualifying training patients. The presence model uses L = 40, rho = 0.3. Excluded facts:
  the condition codes in 0197's code map (`code_map.tsv`) that attest the umbrella or any
  node below it, and (pre-score amendment, see the run log) every condition code the OMOP
  concept hierarchy places below one of them, the codes of each member's kept parents, and
  codes whose "Maps to" standard equivalent is excluded.
- **Qualifying patients:** label-year labels (closure on the fitted node set) in exactly
  one member's subtree, counted on a 25% sample of the training split and on the whole test
  split. Primary population: all of them. Secondary: incident at the umbrella, meaning no
  attestation of the umbrella or any Mondo descendant before the index (whole-history rule
  from the conversion sidecar).
- **Incident prior:** the incident population's prior over members comes from all
  qualifying training patients, not incident ones: the training split has no conversion
  sidecar, so incidence is defined on the test split only.
- **Majority share:** the largest member's share of the scored members' patients (members
  under the floor are not counted).
- **Held-out information of a fact:** the Miller–Madow-corrected mutual information (bits)
  between fact presence and member among the umbrella's qualifying test patients.
- **Thresholds (fixed before any result is read):** a member is kept with at least 20
  qualifying test patients; a candidate fact is present in at least 20 and absent in at least
  20 of them; an (umbrella, domain) pair is eligible with at least 2 kept members and at least
  10 candidate facts.
- **Measures per pair:** Spearman between model EIG and held-out information over the
  candidates; mean held-out information of the model's top 5 and top 10 facts against random
  (all candidates), frequency (top facts by training presence) and the oracle (top facts by
  held-out information).
- **Build order:** `voi_eval.py tables` writes the model tables first; it reads the training
  counts and the test member totals only, never a test fact count. The maintainer picks two
  or three worked-example umbrellas from those tables (one a gene contrast: the umbrella above
  one of [0199](0199-gene-profile-recovery.md)'s rare nodes whose top gene is Mondo-linked).
  Only then does `voi_eval.py score` read the test facts.
- **Gene example rule:** if no gene fact of the picked umbrella clears the candidate floor,
  its gene table is shown as model-only, labelled "not validated", with no held-out numbers.
  No threshold is relaxed.

## Pre-registered

Read on the non-nested pairs: eligible (umbrella, domain) pairs whose umbrella has no
eligible umbrella below it. Reported per population and per domain, by majority share
(≤ 0.5, 0.5–0.8, > 0.8) and for rare-tagged umbrellas.

- **H1:** median Spearman > 0, and model top-5 above random in most eligible umbrellas.
- **H2:** model top-5 above frequency in most eligible umbrellas. This is the test that the
  topics know the contrast, not just what is common.

Both are reported whatever the outcome. If H1 holds and H2 does not, the claim narrows to
"the topics know which facts are informative in a group" without "beyond frequency".

## Run

Readout only. Needs the 0197 run directory with `### DONE 0197` in its job log and
`conversion_sidecar.json`. On a fresh cluster the readout rebuilds the bundle
(`case-finding-cache MISS`). Outputs in the 0197 run directory:
`voi_eval_counts_train.npz`, `voi_eval_counts_test.npz`, `voi_model_tables.tsv`, then (after
the pick) `voi_scores.tsv` and `voi_examples.md`. All workspace-internal.

Step 1, on the cluster: the counting pass and the model tables. The job stops there.

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0200-voi-ranking-validation"
L="$RUNS_DIR/0200-voi-ranking-validation/job_log.md"
nohup bash scripts/jobs/exp_0200.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

Step 2, the pick: the maintainer reads
`$RUNS_DIR/0197-background-corpus-init/voi_model_tables.tsv` and writes the two or three
worked-example umbrellas (Mondo ids) to a TSV with an `umbrella` column, in the 0200 run
directory.

Step 3, held-out scores (no Spark; on the VM or the cluster). `widen` writes the
widened exclusions (a targeted BigQuery query on `concept_ancestor`); `tables` rebuilds
the model tables with them; `score` refuses without them:

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=$HOME/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
export PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud
python3 analysis/cloud/voi_eval.py widen "$RUNS_DIR/0197-background-corpus-init"
python3 analysis/cloud/voi_eval.py tables "$RUNS_DIR/0197-background-corpus-init"
python3 analysis/cloud/voi_eval.py score \
  "$RUNS_DIR/0197-background-corpus-init" \
  --examples "$RUNS_DIR/0200-voi-ranking-validation/examples.tsv" \
  >> "$RUNS_DIR/0200-voi-ranking-validation/job_log.md" 2>&1
tail -60 "$RUNS_DIR/0200-voi-ranking-validation/job_log.md"
```

## Results

Scored 2026-12-30 at 0a76bf44 (`voi_eval.py score`, picks file sha256 in `voi_scores.tsv`),
with the exclusions amended before scoring (run log). Pooled from the job log; per-pair
scores and the worked examples stay in the 0197 run directory.

**Coverage.** All qualifying patients: 2,312 (umbrella, domain) pairs scored, 1,789
eligible (at least 10 candidate facts) over 577 umbrellas (54 rare-tagged), 883 nested-free.
Incident: 1,788 scored, 1,299 eligible over 446 umbrellas (26 rare-tagged), 665 nested-free.

**All qualifying patients, by domain** (eligible pairs; "> random" and "> frequency" are
the share of pairs where the model's top 5 carry more held-out information):

| domain | pairs | median Spearman (pairs > 0) | top 5 > random | top 5 > frequency | top 5 / oracle (median) | H1 | H2 |
|---|--:|---|--:|--:|--:|---|---|
| condition | 550 | 0.150 (494) | 501 (91%) | 372 (68%) | 0.39 | holds | holds |
| drug | 562 | 0.171 (469) | 484 (86%) | 429 (76%) | 0.45 | holds | holds |
| measurement | 577 | 0.127 (431) | 430 (75%) | 453 (79%) | 0.26 | holds | holds |
| gene | 100 | −0.002 (50) | 41 (41%) | 50 (50%) | 0.29 | fails | fails |

Nested-free pairs read the same (condition 0.154, drug 0.142, measurement 0.095, gene
−0.068).

**By majority share** (median Spearman, condition / drug / measurement): majority ≤ 0.5:
0.189 / 0.267 / 0.204; 0.5–0.8: 0.175 / 0.186 / 0.140; > 0.8: 0.097 / 0.113 / 0.086. The
ranking is best when the members are balanced; a dominant member shrinks it but does not
remove it.

**Rare-tagged umbrellas:** condition 47 pairs, Spearman 0.218, top 5 > random 44, >
frequency 38; drug 50 pairs, 0.171, 40 and 40; measurement 54 pairs, 0.142, 38 and 45; gene
1 pair.

**Incident patients** (no attestation of the umbrella or below before the index): weaker
but H1 and H2 hold in the three clinical domains. Condition 415 pairs, Spearman 0.087, >
random 309 (74%), > frequency 221 (53%); drug 435, 0.066, 294 (68%), 248 (57%);
measurement 446, 0.044, 272 (61%), 320 (72%). Gene: 3 eligible pairs (H1 holds, H2 does
not; too few to read). Rare-tagged incident measurement is the one negative cell (26
pairs, −0.018).

**Worked examples** (MONDO:0000426 autosomal dominant disease, MONDO:0000591 intrinsic
cardiomyopathy, MONDO:0006025 autosomal recessive disease). No row of any example clears
the publication rule (every member × present/absent cell ≥ 20), so the examples are
published as model tables, with the held-out validation carried by the pooled result.
- Gene tables are model-only ("not validated": no gene fact clears the candidate floor in
  any of the three): FBN1, PKD1, PKD2 lead autosomal dominant disease (Marfan syndrome vs
  ADPKD); TTN (dilated), MYBPC3 and MYH7 (hypertrophic) lead intrinsic cardiomyopathy;
  CFTR leads autosomal recessive disease. Below the top 1 to 3 the gene rows are diffuse
  (for sickle cell disease possibly ancestry-linked; not checked).
- Clinical tables read as care patterns and complications: aortic dissection, aneurysm,
  scoliosis, warfarin and atenolol for Marfan syndrome; kidney transplant, end-stage
  renal disease, cerebral aneurysm, tacrolimus for ADPKD; left bundle branch block,
  spironolactone, sacubitril/valsartan, carvedilol for dilated cardiomyopathy; systolic
  anterior motion of the mitral valve, sudden cardiac death, verapamil for hypertrophic;
  asthma, eosinophils, sarcoidosis, prednisone, mepolizumab for restrictive (through the
  topics of its descendants: pulmonary eosinophilia, cardiac sarcoidosis,
  hypereosinophilic syndrome); hydroxyurea, reticulocytes, hemoglobin F, iron overload
  for sickle cell disease; dornase alfa, pancreatic enzymes, tobramycin, secondary
  diabetes for cystic fibrosis.
- Caveat for the sickle cell example: in this mapping the sickle cell disease label is
  attested by the hemoglobin SC codes only (run log), so that member is the HbSC group.

**Reading.** On held-out patients, across every qualifying group of sibling diseases, the
topics rank the facts that separate the siblings: the ranking agrees with held-out
information in most groups and beats a frequency list in two thirds to four fifths of
them, in conditions, drugs and measurements, including rare-tagged groups and (more
weakly) patients not yet diagnosed at the umbrella. The model's top 5 carry a quarter to
a half of the best achievable top 5. Genes cannot be validated this way: Mendelian carrier
counts per group fall under the floor of 20, so the gene contrast stays a model-only
illustration (with 0199's recovery result as its population-level support). The claim
supported is the spec's narrow one ("the topics recognise what distinguishes sibling
diseases"), partly through each disease's care pattern, not a test-ordering policy.

## Run log

- 2026-12-29. Planned.
- 2026-12-29. First launch stopped at the preflight: the scripts-tests Spark fixture
  passed `-Djava.security.manager=allow`, which the Dataproc image's Java 11 reads as a
  class name, so the JVM died at startup (no work ran). Fixed in `tests/scripts/conftest.py`
  (the flag only on Java 12+), e9e8bfe1.
- 2026-12-29. Step 1 done (`### DONE 0200 (tables)`). Preflight `1 passed`. Pooled counts:
  - 855 umbrellas; 852 touched by the counting pass (train 14,423,347 count rows on the 25%
    sample, test 5,836,945).
  - Test prior: 4,386 sidecar Mondo nodes attested before the index, all at or under a
    kept node.
  - Exclusions: 795 of 855 umbrellas have at least one excluded condition code.
  - Model tables: 578 umbrellas with at least 2 kept members (at least 20 qualifying test
    patients each) and a profile, 54 of them rare-tagged; 578 tables in each of the four
    domains. Eligibility (at least 10 candidate facts) is decided at `score`.
  - Set aside, summed over umbrellas: two or more members positive, train 731,844, test
    727,975 (incident 98,449); positive only at the umbrella, train 227,514, test 226,917
    (incident 91,702). Both are large: a patient often carries more than one sibling
    diagnosis, or only the umbrella's. The qualifying counts they are set aside from come
    with `score`.
- 2026-12-29. Names: the run directory had no `concept_names.csv`, so the first model
  tables showed raw ids, and some gene words took condition names through a fallback
  keyed on concept ids (fixed in `voi_tables.code_name`, ed3fda81; names resolved with
  `resolve_vocab_names.py`, 15,533 of 15,533 features).
- 2026-12-29. **Pre-score amendment (no test fact read yet).** The named model tables
  showed a member's own diagnosis under more specific codes among the top condition facts
  (SNOMED "hypertrophic obstructive cardiomyopathy" and "hypertrophic cardiomyopathy" for
  hypertrophic cardiomyopathy; three "hemoglobin SS disease" codes for sickle cell
  disease; "multiple congenital cysts of kidney" for autosomal dominant polycystic kidney
  disease). The code map lists only the standard codes Mondo's cross-references reach, so
  codes below them stayed candidates. Decision (maintainer): widen the exclusion to every
  condition code the OMOP concept hierarchy places below an excluded code
  (`voi_eval.py widen`, `code_map_descendants.tsv`); `score` refuses without it. Not
  caught by design: codes above or beside the excluded ones (a generic "cardiomyopathy"
  is shared by all members and stays). Measurement, drug and gene facts cannot name a
  diagnosis and are unaffected.
- 2026-12-30. Amendment, second step (still no test fact read). The first widening
  (+333 condition vocabulary codes over all umbrellas) removed "hypertrophic obstructive
  cardiomyopathy" but not the rest. A hierarchy check of the picks' members showed why:
  "multiple congenital cysts of kidney" attests polycystic kidney disease, the Mondo parent
  of autosomal dominant polycystic kidney disease (and is the SNOMED parent of its code);
  the hemoglobin SS codes attest anemia and inherited hemoglobinopathy, Mondo ancestors of
  sickle cell disease, whose code map holds only the hemoglobin SC codes; one
  "hypertrophic cardiomyopathy" concept (40565500) has no hierarchy rows at all. Added:
  exclude the codes of every kept ancestor of a member (`voi_eval.lineage`), and codes
  whose "Maps to" target is excluded. Unrelated diagnoses (aortic dissection, sarcoidosis,
  end-stage renal disease) stay candidates. Side finding, for aou-on-mondo upstream:
  hemoglobin SS codes do not attest sickle cell disease in this mapping.
- 2026-12-30. Amendment, step 3 (still no test fact read). The all-ancestors rule removed
  every leak found (+574 condition vocabulary codes over all umbrellas; 855 of 855
  umbrellas with an excluded code) but overshot: broad kept ancestors (kidney disease,
  cardiovascular disease) hold the codes of unrelated diagnoses, so aortic dissection,
  aortic aneurysm, scoliosis, end-stage renal disease and cerebral aneurysm left the
  autosomal dominant disease table. Decision (maintainer): exclude the codes of each
  member's direct kept parents, not every ancestor. This still covers the leaks found
  (polycystic kidney disease and inherited hemoglobinopathy are direct parents of the
  members concerned). Generic "cardiomyopathy" (the umbrella's own parent) returns as a
  candidate: an unspecified code that names no member.
- 2026-12-29. Proposed picks, confirmed by the examples file the maintainer writes (its
  sha256 is the first line of `voi_scores.tsv`). From the blind, unwidened model tables; the amendment changes which
  facts are candidates, not which umbrellas qualify): MONDO:0000426 autosomal dominant
  disease (the gene example: FBN1, PKD1, PKD2 lead its gene table), MONDO:0000591
  intrinsic cardiomyopathy (rare-tagged), MONDO:0006025 autosomal recessive disease.
- 2026-12-30. Scored (0a76bf44, on the workspace VM, no Spark). Picks confirmed as
  proposed (`examples.tsv`: MONDO:0000426, MONDO:0000591, MONDO:0006025). Results above.
  Done.
