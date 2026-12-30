# 0113: Topic VOI ranks held-out information in conditions, drugs and measurements; genes cannot be validated at population scale; diagnosis codes leak past the code map

**Date:** 2026-12-30
**Topic:** value of information | interpretability | evaluation | leakage
**Status:** Observed (exp 0200 on run 0197; real data, one fit)

## The observation

Exp 0200 ranked facts by the model's expected information gain about which sibling
disease a patient has, for every umbrella of run 0197 with at least two kept members, and
scored the ranking against the information each fact carries among held-out patients.

- **The ranking holds in three domains.** Median Spearman with held-out information is
  0.13 to 0.17; the model's top 5 beat random in 75 to 91% of groups and a frequency list
  in 68 to 79%, and carry 0.26 to 0.45 of the oracle top 5's information (conditions,
  drugs, measurements; all qualifying patients). Rare-tagged groups do as well. Patients
  not yet diagnosed at the umbrella give a weaker but positive result (Spearman 0.04 to
  0.09).
- **A dominant member shrinks it.** Spearman roughly halves from groups with no majority
  member (0.19 to 0.27) to groups where one member has over 80% (0.09 to 0.11).
- **Genes cannot be scored this way.** Only 100 of 578 gene tables clear the candidate
  floor (at least 20 carriers and 20 non-carriers among a group's qualifying test
  patients), one of them rare-tagged; on those the ranking is at chance. The Mendelian
  genes the tables lead with (FBN1, PKD1, TTN, MYBPC3, CFTR) never clear it. Gene tables
  are illustrations; their population-level support is profile recovery (0199).

## The leakage lesson

Excluding a group's attestation codes from the code map (`code_map.tsv`) did not keep the
diagnosis out of the candidate facts. The model's top condition facts included the
member's own diagnosis under other codes, by three routes:

1. **More specific codes** below an attestation code (SNOMED "hypertrophic obstructive
   cardiomyopathy" under hypertrophic cardiomyopathy). Fixed by the OMOP concept hierarchy
   (`concept_ancestor` descendants).
2. **Codes of a member's second parent** ("multiple congenital cysts of kidney" attests
   polycystic kidney disease, a parent of ADPKD; the hemoglobin SS codes attest inherited
   hemoglobinopathy, a parent of sickle cell disease). Fixed by excluding the codes of each
   member's direct kept parents. Excluding every ancestor overshot: broad ancestors hold
   the codes of unrelated diagnoses, and comorbidities (aortic dissection, end-stage renal
   disease) left the tables.
3. **Non-standard concepts** with no hierarchy rows (a second "hypertrophic cardiomyopathy"
   concept). Fixed through "Maps to".

Any per-disease feature ranking on this corpus should apply all three before reading a
condition table; the named model tables are what showed the problem, and reading them
before scoring is what let the fix stay pre-registered.

**Side finding:** in this Mondo-to-OMOP mapping the hemoglobin SS codes do not attest
sickle cell disease (only the hemoglobin SC codes do), so that label is the HbSC group. An
upstream question for aou-on-mondo.

**Setting context:** run 0197 (DAG-gated LDA, configuration of record, corpus-seeded
background, four domains: condition, measurement, drug, gene); presence model L = 40,
rho = 0.3; member profiles over each member's whole kept subtree; candidate floor 20;
training prior from a 25% sample of the training split.
