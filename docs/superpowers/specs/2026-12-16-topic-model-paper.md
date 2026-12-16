# The topic-model paper: claims, sensitivity design, HPO reading, clinical utility

**Date:** 2026-12-16
**Status:** draft for discussion (maintainer, 2026-12-16). No plan yet. The paper
repository is not spun out yet.
**Follows:** the model of record (exp 0175, to be replaced by 0181 if it passes its
criteria). Also aou-on-mondo's label rule (guards-v5) and spark-vi 0.2.0 (concept DOI
10.5281/zenodo.24720788).
**Touches:** nothing in code yet. Experiments and readouts follow in a plan.

## Why

The DAG-gated topic model is new enough to publish, and its descriptive results are
interesting on their own. The work so far is spread over about 180 experiments and
100 insights. The paper needs a smaller, fixed set of claims, each with the runs and
measures that support it. A reader should be able to tell which settings matter and
which don't.

## Claims

- **C1. The model.** A topic model whose topics are gated by an ontology: each
  Mondo label node in the model has its own topic, and a document can use a node's
  topic only where the document carries that label or a descendant. Background topics
  are shared by all documents. It is fit with stochastic variational inference on
  Spark at whole-cohort scale (All of Us CDR v9), leaves first with seeded gates.
- **C2. What it finds.** Per-disease topics across conditions, drugs and
  measurements: how coherent they are, and what the background topics carry (care
  context rather than disease; insights 0080, 0081). Also where the model fails: the
  nodes whose topics stay flat (starved).
- **C3. How the topics compare with HPO.** For each Mondo label with an HPO
  annotation profile: how many of the topic's top condition concepts are phenotypes in that
  profile, and how many of the profile's phenotypes the topic misses (R13–R16).
- **C4. What it is worth clinically, and at what cost.** Conditional diagnosis and
  value of information, measured against simple baselines. The claim is
  "interpretable structure at a small cost in prediction", not "better prediction"
  (R17–R21).

Out of scope: digital-twin uses of the model (a later paper); replicate fits across
random seeds (R6).

## Requirements

### Reference configuration

- **R1.** One reference configuration, frozen before the sensitivity runs: the model
  of record (0181's configuration if it passes its criteria, else 0175's), with
  aou-on-mondo's label rule at a named mapping identity.
- **R2.** One topic per Mondo label node, fixed and argued in the methods, not swept
  (insights 0094, 0095: it is the most readable choice, and it keeps the gate's gain).
- **R3.** Every reported number names the run, the mapping identity, the CDR version
  and the code commit it came from.

### Sensitivity: one setting at a time

- **R4.** Each sensitivity arm changes exactly one setting from R1 and is fit and read
  out like the reference, on the same corpus, split and node-selection rule.
- **R5.** The arms:
  1. **Initialization** (four arms): weighted by use (the reference), random, seeded
     from HPO, and spectral. Earlier branch-scale evidence: 0158 (HPO-seeded), 0162
     (random), insights 0082 and 0083 (spectral) and 0104 (leaves-first seeding).
  2. **Background topics:** two values around 200 (e.g. 100 and 400).
  3. **Gate warm-up iterations per level:** two values around 4 (e.g. 2 and 8).
  4. **Learning-rate schedule:** one change each to κ and τ0.
  5. **Minimum documents per node:** two values around 100 (e.g. 50 and 200). This
     changes the node set itself, so its comparisons use only the nodes the two arms
     share.
  6. **Topic-word prior η:** 1/K vs 1/V_m, already run (0174 vs 0175); cited, not
     rerun.
- **R6.** No replicate fits across random seeds. Arms are read against each other and
  against the reference. The one seed comparison available (0175 vs 0176: 195 vs 204
  starved blocks) is reported as context for how large a difference is meaningful.
- **R7.** Every arm reports the same measures (R8–R12). The table is fixed before the
  first arm runs.

### Measures for every arm

- **R8. Starvation:** the number of node blocks that are flat before the drop
  (supportFraction > 0.9 and > 0.5).
- **R9. Coherence:** median NPMI per domain, pair minimum 20, paired by Mondo label.
- **R10. Agreement with the reference, by Jensen-Shannon divergence (JSD).** Because
  each node's topic is tied to a Mondo label, the topics of two arms are matched by
  label, with no topic matching step. For each shared Mondo label node and each
  domain, compute the JSD between the two arms' topic-word distributions (λ
  normalized per domain). Report its distribution: median, share of nodes under a
  fixed threshold, and the nodes that move most. Background topics are not tied to
  labels: match them by minimum total JSD (Hungarian assignment) and report them
  separately. JSD is bounded (0 to log 2), symmetric and defined on the topics
  themselves, so it compares arms without a downstream task.
- **R11. HPO agreement:** the measures of R13–R14 per arm. In the HPO-seeded arm,
  agreement with HPO is partly built in; that arm is reported as an upper reference
  and is left out of any claim about the other arms.
- **R12. Utility:** conditional-diagnosis AUC and calibration (R17) and
  new-diagnosis AUC (R19), on the node set of R20.

### Topics through an HPO lens

- **R13.** For each Mondo label node with an HPO annotation profile (HPOA, at the
  HPO version of the label rule), map the profile's HPO phenotypes to OHDSI standard
  concepts through HPO's SNOMED cross-references.
- **R14.** Two measures per node, on the topic's top N condition concepts (OHDSI standard concepts, N fixed,
  e.g. 20):
  - **Precision:** of the top condition concepts that map to an HPO phenotype, the share that are
    in the node's profile.
  - **Recall:** of the profile's phenotypes that map to an OHDSI standard concept,
    the share found among the top condition concepts.

  Report the phenotypes left out, and separately those with no OMOP mapping at all:
  the second is a limit of the record, not of the model.
- **R15.** A baseline for both measures: the same counts for a topic from an
  unrelated node of similar size, and for the background topics. Agreement must beat
  frequency alone.
- **R16.** The JSD between a node's topic and its HPO profile, both as distributions
  over OHDSI standard concepts. This is a second view of R14, without the top-N cut.

### Clinical utility

- **R17. Conditional diagnosis.** The P(child | parent) heads: AUC and calibration
  (pooled and per-node ECE) by depth, as in 0138 (there: AUC 0.77–0.81, pooled ECE
  0.020).
- **R18. Value of information.** Two or three worked examples where the clinical
  contrast is focused (e.g. Marfan vs Ehlers-Danlos syndromes): the questions ranked
  by expected information gain, and how the order beats a static table and random.
  The probabilities come from the topic model and its heads, not from a separate
  code-presence model (0138's finding). If the model-based acquisition of 0138's
  "next step" is not built, this section reports the ranking only.
- **R19. New diagnoses.** For Mondo labels first recorded after the index date: AUC
  and AP of the topic-based heads, against two baselines: heads on raw codes
  (insight 0101: about +0.04 AUC for raw codes) and a flat topic model without the
  gate. The difference is reported as the cost of interpretability.
- **R20. Node set for utility measures.** A node set with a definition that can be
  cited, in place of the DisMech ribbon. For example, every node above a support
  threshold, or the nodes in Mondo's rare-disease subset. To be decided (O2).
- **R21.** Detection of prevalent cases (the ribbon detection AUC) is not a headline
  measure. It goes to the supplement or is dropped (O3).

### Disclosure

- **R22.** Everything published respects the All of Us floor: any cell under 20 is
  not disclosable. Per-node tables of patient counts stay in the workspace. Published
  figures show pooled measures, counts of nodes, and topic-word distributions. Topic
  vocabularies are aggregate, but any per-node figure that carries a patient count is
  checked against the floor.

## Settled

- One topic per node (R2).
- No random-seed replicates (R6).
- The η comparison is cited, not rerun (R5.6).
- The digital twin is out of scope.
- Venue lean: JAMIA, or a clinically oriented or rare-disease venue that also
  publishes topic modelling of health records. npj Digital Medicine if the
  supplement's scope supports it. Decided later.

## Open

- **O1.** The exact settings behind each initialization arm (which flags make
  "weighted by use", "HPO-seeded", "spectral" and "random" on the record pipeline).
- **O2.** The node set for utility measures (R20).
- **O3.** Ribbon detection: supplement or dropped (R21).
- **O4.** The values for each sensitivity arm (R5), and the JSD threshold (R10).
- **O5.** Whether the model-based acquisition for R18 is built for the paper.
- **O6.** The cluster budget: about a dozen fits and their readouts. Size the cluster
  per AGENTS.md (8+ workers). One record fit took about 2 hours on 8 workers; 0176
  took 11.5 hours on 2 executors.
- **O7.** The paper repository: when it is spun out, it holds the manuscript, the
  figure and table scripts, the frozen configurations, and pins to a CHARMPheno
  commit, the spark-vi DOI and the aou-on-mondo mapping identity. CHARMPheno keeps
  the code and the full history, with a Zenodo snapshot at submission.
