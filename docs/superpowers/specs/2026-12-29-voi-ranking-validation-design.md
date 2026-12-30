# Value of information: do the topics rank the facts that separate sibling diseases?

**Date:** 2026-12-29. **Status:** for the maintainer's review (builder check done; six calls marked). **Run:** 0197 (configuration
of record). **Paper spec:** [topic-model paper](2026-12-16-topic-model-paper.md), R18 (value of
information), widened from worked examples to a validated, every-group result.

## Intent

The paper's case for this model is interpretability: every disease has a topic you can read. For
value of information (VOI), that means the model can say, for any group of related diseases,
which facts separate the members, and say why (the member topics that weight each fact). This
design tests whether that ranking is right, measured on held-out patients across every
qualifying group, not only in two or three worked examples.

The claim is "the topics recognise what distinguishes sibling diseases", **not** "the model tells
a clinician what to order next". Facts in the pre-index record include the work-up and
treatment that led to a diagnosis, so a correct ranking partly reflects each disease's care
pattern. That is an honest interpretability result, and the paper frames it that way.

## What earlier work established (older fits, 0137 and 0163)

- 0138: VOI tables built from the member diseases' topic profiles (`voi_tables.py`) read
  clinically in four groups. In simulated questioning, greedy expected information gain beat a
  static table, which beat random, in every set (pre-registered).
- 0167 / insight 0105: per fact, expected gain tracked realized gain (Spearman +0.24 and +0.31 in
  two powered groups). The top 5 facts realized 3–15× the average fact.
- Limits that stand: the information is small (0.02–0.13 nats per patient); patient-specific
  ranking barely beats one list per group (0102); re-inferring the topic mix from a few revealed
  codes fails (0098, 0139); topics compress rather than contrast (0105).

## Goals

1. For every qualifying umbrella on 0197, a model VOI table: candidate facts ranked by expected
   information gain about which member a patient has, computed from model parameters only.
2. A held-out check of that ranking against the facts' actual information in test patients.
3. Pooled results, split by how dominant the majority member is, and for rare-tagged umbrellas.
4. Two or three worked examples for the paper, one of them a gene example from exp 0199.

## Non-goals

- Sequential questioning, or a patient-specific acquisition policy.
- Re-inferring a patient's topic mix from revealed facts.
- Post-index work-up facts (the workup sidecar of the 2026-10-28 spec).
- Decision-theoretic VOI with costs or utilities.

## Anti-goals (failures even if the code works)

- A member's own attestation codes among the candidate facts (the diagnosis in other words; 0103).
- Choosing umbrellas, facts or thresholds after seeing held-out results.
- Reporting a gain that a "majority member" or "most frequent facts" baseline explains.

## Approaches considered

1. **Model ranking validated against held-out information, every umbrella** (chosen). No
   sequential policy and no fold-in. Scales to every group, and reads only the model for the
   ranking.
2. **Re-run 0138's simulated questioning on 0197.** Rejected: it answers questions from the
   patients' own records and needs a tempered presence engine; the workup spec flagged both.
3. **Worked examples only** (R18 as first written). Kept, but as a companion to (1).

## Design

### Umbrellas and members

- **Umbrella:** a kept node of 0197's fitted DAG (`label_dag.json`) with at least two kept
  children. **Members:** its kept children. Readout-only grouping nodes are not umbrellas.
  (Builder's note: `voi_tables.candidate_sets` uses all label descendants as members; this design
  uses direct kept children, so members are siblings.)
- **Member profile, per domain:** the evidence-weighted mixture (`voi_tables.disease_profile`) of
  the topics of the member and its kept descendants. A patient of the member can be labelled
  anywhere in its subtree. Background profile as in `voi_tables.background_profile`.
- **Domains:** condition, measurement, drug and gene; facts are vocabulary tokens. **Facts are
  ranked within a domain** (one table per umbrella and domain, as `voi_tables` already does):
  EIG is comparable across facts of one domain, but across domains it depends on each domain's
  record length (the gene domain is capped at 20 tokens per person). *(Builder check; my call.)*
- **Members below the floor:** a member with fewer than 20 qualifying test patients is dropped
  from both the model's member set and the held-out measure, so both answer the same question;
  the prior is renormalised over the remaining members. An umbrella left with fewer than two
  members is not eligible. *(Builder check; my call.)*

### Model VOI table (model parameters only)

- **Prior over members:** each member's share of the umbrella's qualifying *training* patients,
  defined exactly as the test patients below (label-year labels, exactly one member), counted
  in the same Spark pass. Not test counts. *(Builder check; my call: train and test defined
  alike.)*
- **Presence model and expected information gain:** `voi_tables.presence_prob` and `eig_table`,
  as in 0138, defaults L = 40 and rho = 0.3. The ranking is insensitive to them over a wide
  range.
- **Excluded facts:** codes that attest any member or the umbrella (the code map's attestation
  codes for the umbrella's subtree), as `voi_tables` already excludes "own" codes.
  **Amended 2026-12-29, before `score` read any test fact:** also every condition code
  that the OMOP concept hierarchy (`concept_ancestor`) places below one of those codes.
  The model tables showed more specific codes for a member's own diagnosis among the top
  facts (SNOMED "hypertrophic obstructive cardiomyopathy" for hypertrophic
  cardiomyopathy; "hemoglobin SS disease" codes for sickle cell disease), which are
  informative only because they are the diagnosis. Second step of the same amendment,
  after the first widening missed some: also the codes that attest a member's kept parents
  (a member under a second parent is often coded by that parent's name), and codes whose
  "Maps to" standard equivalent is excluded. Parents, not every ancestor: an all-ancestors
  rule was tried and removed comorbidities held by broad ancestors (step 3). Codes of unrelated diseases (comorbidities)
  stay candidates. `voi_eval.py widen` writes `code_map_descendants.tsv`; `score` refuses
  without it (`--no-widen` overrides).

### Held-out information (one Spark pass over the train and test splits)

- **Patients:** test patients whose label-year labels (`labels`, closure on the fitted node set)
  fall in exactly one member's subtree of the umbrella. Patients in two members, or only at the
  umbrella itself, are set aside and counted.
- **Primary population:** all such patients. **Secondary:** incident at the umbrella, meaning no
  attestation of the umbrella or any descendant before the index (whole-history rule from the
  conversion sidecar, as the readout's `--prev-history` uses). The secondary is the honest
  "before diagnosis" version; it is smaller.
- **Fact presence:** the token is present in the patient's pre-index features (the bundle's
  lookback window), the same features the model was fitted on.
- **Counts:** per (umbrella, member, fact) and split (train, test), the number of qualifying
  patients with the fact present, and per (umbrella, member, split) the number of qualifying
  patients. Train counts give the prior and the frequency baseline; test counts give the
  held-out measure. Workspace-internal.
- **Candidate facts per umbrella:** present in at least 20 and absent in at least 20 of the
  umbrella's qualifying test patients (the egress floor, which also keeps estimates stable).
- **Empirical information of a fact:** the mutual information (bits) between fact presence and
  member among the umbrella's qualifying test patients, with the Miller–Madow bias correction.

### Umbrella eligibility (fixed before any result is read)

- At least two members with at least 20 qualifying test patients each.
- At least 10 candidate facts, counted per domain: an (umbrella, domain) pair is the unit of
  evaluation.

**Nested umbrellas.** A parent and a child umbrella share patients, so they are not independent.
The H1/H2 counts are read on the **non-nested** set: eligible (umbrella, domain) pairs whose
umbrella has no eligible umbrella below it. Medians and distributions are reported on all
eligible pairs as well. *(Builder check; my call, fixed before results.)*

### Measures

Per umbrella:

- the Spearman correlation between model EIG and empirical information over the candidate facts;
- the mean empirical information of the model's top 5 and top 10 facts, against:
  - **random:** the mean over all candidates;
  - **frequency:** the top 5 and top 10 facts by presence among the umbrella's training
    patients, a list with no contrast between members;
  - **oracle:** the top 5 and top 10 by empirical information, the ceiling.

Pooled over eligible umbrellas:

- the median Spearman, and how many umbrellas have it above 0;
- how many umbrellas have model top-5 above random, and above frequency;
- the median ratio of model top-5 to the oracle top 5.

Measures are reported per domain, condition, drug and measurement first and gene separately.
Each is also reported by majority share (the largest member's share of qualifying
patients: ≤ 0.5, 0.5–0.8, > 0.8), for rare-tagged umbrellas, and for the incident population.

### Pre-registered reading

- **H1:** median Spearman > 0, and model top-5 above random in most eligible umbrellas.
- **H2:** model top-5 above frequency in most eligible umbrellas. This is the test that the topics
  know the contrast, not just what is common.

Both are reported whatever the outcome. If H1 holds and H2 does not, the claim narrows to "the
topics know which facts are informative in a group" without "beyond frequency".

### Build order and worked examples

The model tables come first and are their own step: they need only model parameters, the label
DAG and the training-side counts. The maintainer picks two or three worked-example umbrellas from
those model-only tables. Only then are the held-out measures computed and read. *(Builder check;
my call: this makes the choice blind by construction.)* For each example:

- the model's top facts, with the member each favours and the topic behind it;
- the same facts' empirical information.

One example is a gene contrast, using the umbrella above one of exp 0199's rare nodes whose top
gene is Mondo-linked. **Rule fixed now:** if no gene fact of that umbrella clears the candidate
floor, the gene example is shown as a model-only table, labelled as not validated, with no
held-out numbers; no threshold is relaxed. *(Builder check; my call.)* Published tables show
only facts with at least 20 patients in every reported cell.

## Constraints

- Egress: per-umbrella and per-fact tables stay in the workspace; the paper reports pooled figures
  and counts of umbrellas. Worked-example tables follow the floor above.
- Run 0197; Mondo 2026-06-02; the 0197 run directory's code map, label DAG and bundle meta.
- No hashed module edits: the Spark pass is a driver-owned module or a readout-style mode.
- The conversion sidecar must exist on the cluster (it lives on HDFS).

## Left to the builder

- Where the Spark counting lives (a new driver-owned module, or a mode of `dag_gated_readout.py`)
  and the counts' file format inside the run directory.
- The exact output layout of the pooled summary.
- Reuse versus refactoring of `voi_tables.py` functions for subtree profiles.
