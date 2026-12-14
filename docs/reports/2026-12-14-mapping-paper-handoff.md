# Mondo → OMOP mapping paper: handoff for the new repository

**Date:** 2026-12-14
**Purpose:** give a fresh session (in a new, mapping-only repository) everything it needs
to start the Mondo-in-All-of-Us mapping paper. That session harvests code and history from
CHARMPheno. Nothing here has been built yet. This is a plan and an inventory.

---

## 0. Bootstrap: read this first

**Reading the source repository.** CHARMPheno is `https://github.com/oneilsh/CHARMPheno`.
This file lives on branch `claude/dismech-ribbon`. Everything cited as `main:path` lives
on `main`. Read either branch without checking it out:

```bash
git clone https://github.com/oneilsh/CHARMPheno && cd CHARMPheno
git fetch origin main claude/dismech-ribbon
git show origin/main:analysis/cloud/mondo_usage_cloud.py | less
git show origin/claude/dismech-ribbon:charmpheno/charmpheno/mondo/native_dag.py | less
```

CHARMPheno's `AGENTS.md` (on `claude/dismech-ribbon`) holds the conventions this work
inherits: the egress floor, the cluster rules, and the docs discipline of experiments,
insights, ADRs and reports. Read its "Operational invariants" and "Cluster practices"
sections. **Do not edit CHARMPheno itself from the new session.** Copy what you harvest.

**What the dashboard driver pulls in from CHARMPheno.** `main:analysis/cloud/mondo_usage_cloud.py`
is not standalone. Its `main()` imports:

- `charmpheno.omop.bigquery.load_omop_bigquery`;
- `anchor_selection_cloud._download_cached` (the Mondo KG-TSV download and cache) and
  `_read_bq` (BigQuery table reads), both from `main:analysis/cloud/anchor_selection_cloud.py`;
- `mondo_to_omop_mapping` (the port).

Its pure helpers (ladder pieces, disclosure, payload assembly, HPO parsing) have no
CHARMPheno dependencies. The topic-model port `omop_mapping.py` imports
`spark_vi.dag.ops.descendants` (a plain transitive closure). Replace that import, or
copy the function; don't depend on spark-vi for it.

**How it runs today.**

- On the AoU Dataproc cluster as
  `make -C analysis/cloud exp ID=<n>`, with `model_class: mondo_usage` in the experiment
  front matter.
- `main:scripts/run_experiment.py` maps that class to the driver and turns the front matter
  into flags. See exp 0120's front matter in §2a for a working configuration.
- Outputs go to the run directory. They are copied by hand into `mondo-usage-dashboard/`
  after a disclosure check, then deployed to GitHub Pages at `/mondo-aou-usage/` by
  `main:.github/workflows/dashboard.yml` (the "Add Mondo-usage dashboard" step).
- The new repository needs its own run harness and Pages workflow. Port the minimal parts;
  don't pull in the topic-model dashboard.

**Suggested first steps in the new repository.**

1. Write the new repo's `AGENTS.md`:
   - egress floor;
   - no patient data;
   - cluster rules;
   - docs discipline;
   - pin the versions in §8.
2. Port the mapping core into one package: the mondo2omop port, the ladder, and the three
   guards from `native_dag.py`. Rungs and guards are switchable, and the identity tuple from
   §4 is declared. Carry the tests over from both branches.
3. Port the dashboard driver, its run harness, and the static page with its Pages workflow.
   Reproduce exp 0120's aggregates with the guards **off**. That's the equivalence check.
4. Turn the guards on and produce the before/after comparison (§7.1). This is the first new
   result.
5. In parallel, do the reading in §6 and settle §9.1 (the OHDSI relationship) with the
   maintainer before the design goes further.

**Not in this file.**

- The colleagues' "Mondo AoU Paper Planning" notes are summarized in §7, not reproduced.
  Ask the maintainer for the original.
- The new repository's name and location are the maintainer's call.
- Items marked *not yet verified* came from summaries; check them before relying on them.

---

## 1. Why a separate paper (and repository)

CHARMPheno's topic-model work (DAG-gated LDA over Mondo) needs a Mondo → OMOP mapping, and
colleagues started a mapping strategy of their own. There is enough for a standalone paper
about the mapping and what it shows about rare disease in AoU. The clinical (topic-model)
paper then cites the mapping instead of re-deriving it.

**Split rule (agreed in planning):**

- **Mapping paper:** "who has which (rare) disease in AoU, and what is recorded about
  them". Model-free.
- **Clinical paper:** "what structure the records have, given that label space". Cites the
  mapping paper.

**Where the papers would overlap, and who owns what:**

| Topic | Mapping paper | Clinical paper |
|---|---|---|
| Patient-vs-reference HPO profiles | Model-free coverage of profiles | Learned topics vs reference profiles |
| Diagnostic journeys | Descriptive | Case-finding prediction |
| Cohort tables | Full per-disease tables, here only | Cites them |

**Practical points:**

- Preprint the mapping paper first.
- Freeze a shared basis: CDR v9, Mondo 2026-06-02, HPO 2026-06-23, and the released mapping
  table with its version.
- Decide the "<20" display rule up front.
- Colleagues lead.

**Repository plan:**

- The new repo owns the mapping pipeline and the counts-only dashboard (moved from
  CHARMPheno `main`).
- CHARMPheno eventually *imports* the mapping as a package.
- CHARMPheno's `main` may later be slimmed to the clinical paper's work, with exploratory
  lines kept on branches. That is a separate decision, not part of this handoff.

---

## 2. Where things live in CHARMPheno (harvest map)

CHARMPheno has two relevant lines. They do not share recent history, and **experiment and
insight numbers collide between them** (both have a 0120, a 0121 and so on, meaning
different things). Always cite as `branch:path`.

- **`main`:** the counts-only *mondo-usage* dashboard line.
- **`claude/dismech-ribbon`:** the active topic-model line, and the newest copy of the
  model's mapping code.

### 2a. Counts dashboard: `main`

| What | Path |
|---|---|
| Driver: whole-Mondo EHR usage, the four-rung ladder, HPO axis, disclosure banding, provenance | `analysis/cloud/mondo_usage_cloud.py` (~2,000 lines) |
| mondo2omop port: `same_as` → concept → Maps to → standard Condition | `analysis/cloud/mondo_to_omop_mapping.py` |
| Tests | `analysis/cloud/tests/test_mondo_usage.py`, `scripts/tests/test_run_experiment_mondo_usage.py` |
| Static dashboard and published payloads | `mondo-usage-dashboard/` (`index.html`, `mondo_usage.json`, `hpo_usage.json`, sample) |
| Experiments | `docs/experiments/0105`–`0109`, `0120`–`0122` (`mondo-ehr-usage-*`, `mondo-hpo-dual-axis`, `mondo-usage-*`) |
| Insights | `docs/insights/0075` (the exact map is source-injective; collisions come from Maps to), `0076` (ICD Maps to decomposition inflates counts: the O90.3 case) |
| Specs and plans | `docs/superpowers/specs/2026-08-27-mondo-hpo-dual-axis-design.md`, `2026-11-02-mondo-usage-mapping-provenance-design.md`, `2026-08-24-mondo-dag-reachability-browser-design.md`, and the matching `plans/` |

Driver details worth knowing:

- **Count spaces:**
  - `standard`: same_as → Maps to.
  - `source`: the condition's source code is one of the term's own `same_as` codes. No
    decomposition, and SNOMED-licence-free.
  - `source_climb`: the ladder, and the dashboard default.
  - `all`: runs all three.
- **Ladder** (`source_climb`; precedence order, first hit wins, never climbs past an exact):
  1. source-exact;
  2. standard-exact;
  3. HPO-exact (only with `--with-hpo`; credited to a separate HPO axis and removed from
     the climb);
  4. climb `concept_ancestor` to the nearest Mondo-mapped SNOMED ancestor, then
     `reduce_tie_map` to the most specific term(s).
- **Input table:** `condition_occurrence`. The source-exact rung needs it.
- **Disclosure:** counts are three-state (unused / ≤20 / exact). There is a two-sided
  tripwire (`assert_diff_safe`), banded totals, and no `frac` field. See exp 0120 for the
  audit that motivated this.
- **Provenance per source code:** the ladder step, the standard concept it went through,
  and one SNOMED `Is a` chain for climbed codes. Each term gets a split into named vs
  rolled-up-only patients.

Headline aggregates from exp 0120, run 2 (CDR-wide, `population_rare_priority` config):

- **Mondo terms:** 4,822 used, 3,063 reported.
- **Catalog entries by step:** step 1 = 5,074; step 2 = 13,595; step 4 = 44,520. Nearly all
  climbed entries have a reconstructed SNOMED chain.
- **HPO axis:** 1,347 terms used, from 4,371 SNOMED-xref'd HPO codes.
- **Persons reaching a Mondo term by climbing:** 322,454 with the HPO rung, 329,296
  without it (0120 run 1, when HPO came out empty).

### 2b. Topic-model mapping: `claude/dismech-ribbon`

| What | Path |
|---|---|
| mondo2omop port (same semantics as `main`'s; uses `spark_vi.dag.ops.descendants`) | `charmpheno/charmpheno/mondo/omop_mapping.py` |
| Native Mondo label space: the code ladder, the three guards, the subgraph handover, `MONDO_NATIVE_VERSION = "native-mondo-v7"` | `charmpheno/charmpheno/mondo/native_dag.py` |
| Mondo download and parse | `charmpheno/charmpheno/mondo/ontology.py` |
| Bundle assembly | `charmpheno/charmpheno/mondo/bundle_assembly.py` |
| Code map → sidecar (keyed independently of the bundle) | `analysis/cloud/conversion_sidecar.py` |
| Tests | `charmpheno/tests/test_mondo_native_dag.py`, `test_mondo_omop_mapping.py` |
| DisMech flat label set | `analysis/cloud/dismech_ribbon.py`, `analysis/cloud/label_sets/dismech_ribbon.tsv` |
| HPOA reference-profile survey | `analysis/cloud/hpoa_profile_survey.py`, `hpo_profile_marks.py`, `docs/reports/2026-09-06-hpoa-profile-survey-*` |
| Coverage and completeness history | exps `0086` (Mondo–SNOMED coverage probe), `0087` (whole-Mondo completeness, unplaced-condition diagnostic), `0088`, `0110` (native Mondo label space), `0136` (DisMech profile census), `0137` (repaired code map, guards) |
| Insights | `0070` (whole Mondo is a near-complete disease backbone; what is left unplaced is HPO phenotypes), `0097` (the O90.3 → "Finding related to pregnancy" defect: every pregnancy code was labelled peripartum cardiomyopathy) |
| Arc handoff | `docs/reports/2026-08-31-whole-mondo-arc-handoff.md` |

**Hashed modules.** The `charmpheno/mondo/*.py` modules are *source-hashed into
CHARMPheno's cache keys* (see AGENTS.md, "The cache-key landmine"). In the new repo, copy
them; never edit them in place in CHARMPheno.

---

## 3. How the two mappings have diverged

**Shared core:**

- The same mondo2omop port: Mondo `same_as` for SNOMED / MeSH / ICD10CM → OMOP concept →
  Maps to → standard Condition.
- The same disease filters (human disease, minus susceptibility / characteristic / injury /
  obsolete) and rare-subset flags.
- The same Mondo default (2026-06-02).
- The model's ladder was ported from the dashboard's `source_climb`.

**Differences:**

| | Dashboard (`main`) | Topic model (`dismech-ribbon`) |
|---|---|---|
| Rungs | source-exact → standard-exact → HPO-exact → climb | standard-exact → climb |
| Source-exact rung | yes | **off**: `condition_era` has no source-concept column |
| HPO rung | yes (`--with-hpo`, separate axis) | no (out of scope so far) |
| Multi-map guard (drop a Maps to target that is an is-a ancestor of a sibling target, or a shared context concept) | **no**; collisions are flagged only (insight 0076) | yes (v2) |
| Hierarchy-consistency test (drop a non-SNOMED row whose target subsumes ≥10 unrelated Mondo terms' concepts) | **no** | yes (v4/v5) |
| Curated wrong-xref exclusions (`EXCLUDED_MONDO_XREFS`; currently thrombophilia due to thrombin defect → Venous thrombosis) | **no** | yes (v6) |
| Input table | `condition_occurrence` | `condition_era` |
| Population | whole CDR | training cohort and window, per document |
| Output | per-term distinct persons, no roll-up | per-document labels at the most specific terms, plus the ancestor subgraph |

Rows 4–6 are the **real divergence**: the dashboard's counts for affected terms are inflated
relative to the labels the model trains on. Rows 7–9 are legitimate differences of purpose.

**The canonical mapping should carry all three guards.** They are curation findings in their
own right (O90.3, tularemia → GI-tract disorders, thrombophilia → DVT) and belong in the
mapping paper's results.

---

## 4. Recommended design for the new repository

1. **One ladder implementation, every rung and guard switchable.** Consumers pick what their
   input frame can express:
   - the dashboard on `condition_occurrence`: all rungs;
   - the model on `condition_era`: no source-exact.
2. **Mapping identity is a declared tuple:**
   `(package version, Mondo version, HPO-source version, OMOP vocabulary version, guard version)`.
   - Every released table and payload records it.
   - CHARMPheno's cache keys should fold this tuple *instead of* module source hashes once
     it imports the package. Otherwise every upstream refactor silently invalidates its
     caches.
3. **Pure Python, flat layout.** It must ship on Spark `--py-files` the way spark-vi does:
   no C extensions, no import-time optional dependencies.
4. **HPO rung takes SSSOM mapping sets** (with predicates) instead of reading `hp.obo` xrefs
   directly. This makes the source swappable. See §5.
5. **A released mapping table** (Mondo → OMOP standard concept, with provenance and
   identity). This is what the paper and the community workspace publish, and what OHDSI's
   pending Mondo mappings could use (§6b).
6. **Port the guards with before/after reporting.** The first concrete work package: switches
   default on, plus a comparison mode that reports per-term counts with and without each
   guard, with small cells shown as "<20".

---

## 5. The HPO situation

- **HPO v2026-09-01 (PR #11730) removed the inline `SNOMEDCT_US` and UMLS xrefs** from
  `hp.obo` / `hp.owl`. They were unmaintained, had drifted between releases, and had no
  match predicates.
  - **v2026-06-23 is the last release with them:** 4,594 SNOMED xrefs.
  - Exp 0120 used 4,371 SNOMED-xref'd codes. The gap is presumably xrefs whose SNOMED code
    is not in AoU's vocabulary.
  - The dashboard driver now pins `hpo_obo_url` to 2026-06-23 and fails loudly if it loads
    zero SNOMED xrefs.
- **There is no production replacement yet.** Monarch and SNOMED International are building
  bidirectional SSSOM mapping sets, but nothing comprehensive has been released.
- **The legacy xrefs cover little:** about 25% of HPO and under 5% of SNOMED clinical
  findings. They were curated in the HPO → SNOMED direction, not SNOMED → HPO.

**Candidate sources for a SNOMED → HPO rung** (feed each in as SSSOM):

1. **The frozen 2026-06-23 xrefs.** Use as the baseline.
2. **A UMLS crosswalk** (SNOMEDCT_US → CUI → HPO). Higher recall, but:
   - **Routing becomes the main decision.** A UMLS CUI often holds both a SNOMED *disorder*
     and an HPO *abnormality* (hypertension, for example), so the crosswalk would pull
     disease codes onto the HPO axis unless filtered. OMOP2OBO reportedly routes by UMLS
     semantic type (findings and symptoms → HPO, diseases and syndromes → Mondo; not yet
     checked against the paper's Methods). Our ladder routes by precedence (Mondo-exact
     beats HPO). **Compare both rules; that is a paper result.**
   - **Licensing.** Building it needs an NLM UTS licence, and the UMLS licence restricts
     redistributing derived content. Check whether a released table carrying UMLS-derived
     SNOMED links can be published. The xref-only path (Mondo `same_as` plus frozen HPO
     xrefs) has no such issue, which argues for keeping UMLS an optional input.
3. **OMOP2OBO's condition mappings.** An SSSOM version exists; the JAMIA Open 2025 paper
   below converted them.
4. **EBI OLS4 / OxO, or NCBO BioPortal.** Filter by predicate and confidence.
5. **Monarch–SNOMED SSSOM sets**, when they ship.

**Sensitivity of the HPO axis and of the Mondo climb to the HPO source is itself a result.**

**Effect on the topic model** (CHARMPheno-side; recorded here so the two papers agree):

- **No technical blocker.** The HPO rung matches on the *standard* concept, which
  `condition_era` has.
- **It changes labels, not tokens.** In the DAG-gated model the code map only decides a
  document's Mondo labels (its allowed topics). HPO-claimed symptom codes would stop creating
  disease labels through the climb but stay in the document as words the topics explain.
  That is probably the right division.
- **Expected effects:**
  - fewer labels per document;
  - some documents may lose every label;
  - some broad nodes may drop below minDocsPerNode = 100.
  - It would also mean a refit of the model of record (exp 0175) and a cache drop in the
    hashed module.
- **A cheap sizing check before committing:** build the model's code map with and without
  the HPO rung over the 0175 training corpus, without refitting, and report:
  - labels lost;
  - documents that lose all labels;
  - nodes that drop below 100.

  Report counts of nodes only.

---

## 6. Related work and positioning

### 6a. OMOP2OBO (Callahan et al., *npj Digital Medicine* 2023)

What it is:

- Maps OMOP standard concepts to eight OBO ontologies; conditions go to HPO and Mondo.
- Methods: exact label and synonym matching, UMLS / database cross-references, TF-IDF cosine
  similarity, then manual curation.
- Each mapping is tagged with its approach (automatic, manual, similarity), its cardinality,
  and its level. "Ancestor" level means: when no concept-level match exists, the concept is
  mapped to its ancestors.

Results:

- Of 109,719 conditions, 66.9% map to HPO and 57.8% to Mondo. For concepts used in
  practice, the figures are 83.9% and 68.9%.
- One resident physician reviewed 2,000 manual mappings and judged 73.9% correct.

Build basis:

- the pediatric CHCO OMOP database;
- Mondo 2020-09-14, HPO 2020-08-11, SNOMED 2018;
- coverage checked across 24 OHDSI sites.

**Already used on All of Us.** The clinical-utility demonstration ran on AoU v6, using the
HPO mappings to find likely undiagnosed patients for five genetic diseases. The authors say
they have "yet to establish an infrastructure or policies for the mappings".

*Not yet verified:* the method details, versions and semantic-type routing above come from a
model summary of the Methods section, not the paper's own text. Check them before citing.

**How the two differ (the paper's comparison table):**

1. **Direction.** OMOP2OBO is concept-centric: a static table that gives each OMOP concept a
   target. Ours is Mondo-anchored: it starts from Mondo's curated `same_as`, and each patient
   code is resolved up the ladder at run time.
2. **Where the links come from.** OMOP2OBO uses string similarity, UMLS and manual curation.
   Ours uses only xrefs, Maps to and `concept_ancestor`, plus a short reviewed exclusion
   list. That makes ours **regenerable** from declared versions.
3. **Disease vs phenotype.** Semantic-type routing (OMOP2OBO) vs ladder precedence (ours).
4. **Ancestor-level mappings vs the climb.** Static ancestor mappings vs a per-code
   nearest-mapped-ancestor climb with tie reduction, and per-code provenance (step, SNOMED
   chain, named vs rolled-up-only patients).
5. **Failure modes we documented.** Maps to decomposition contamination, over-broad ICD
   captures, and wrong Mondo xrefs. OMOP2OBO maps *standard* concepts, so decomposition
   happens upstream in OMOP's ETL. Whether OMOP2OBO-based cohorts inherit it is testable.
6. **Currency and population.** 2020 ontologies on pediatric data vs 2026 releases on adult
   AoU. Mondo has merged and obsoleted terms since, so any comparison must resolve old IDs
   through Mondo's `replaced_by`.
7. **Validation is our gap.** They have expert review; we have none yet (§7).

**Framing:**

- We cannot claim to be first to map Mondo or HPO onto AoU. Cite OMOP2OBO's v6 use directly.
- What is ours to claim:
  - a regenerable, versioned, Mondo-anchored mapping with per-code provenance;
  - documented failure modes, with guards for them;
  - current ontology releases;
  - a whole-Mondo characterization of rare disease in AoU.
- Consider contacting the OMOP2OBO authors: their mappings could be an extra xref source or
  a validation reference.

### 6b. Mondo in the OHDSI vocabularies: check this first

- [OHDSI Vocabulary-v5.0 issue #1266](https://github.com/ohdsi/vocabulary-v5.0/issues/1266),
  opened 2026-06-30 on behalf of Monarch / TISLab (UNC), proposes Mondo (v2026-06-02, human
  diseases) as a **non-standard (source)** OMOP vocabulary. It promises "curated mappings to
  existing Standard concepts".
- As of the last comment (2026-08-31), the concepts are in Athena **without mappings**. The
  issue stays open until the mappings are integrated.
- The issue does not say how the mappings will be built. Nothing is said about the hierarchy
  in `concept_ancestor`. HPO is described as parallel work.
- A Monarch Medium post is titled "Mondo is now an OHDSI standard vocabulary", which
  contradicts the issue's "non-Standard/source". It could not be fetched (403), so this is
  unresolved.

**Why it matters:**

- The pending Mondo → standard mappings are close to what this pipeline produces, so this
  paper could be the documented method behind them.
- Reviewers will ask why not just use OHDSI's mapping, either way.
- **Talk to whoever owns that issue on our side before designing anything.**

### 6c. Other work to read

From Semantic Scholar's list of papers citing OMOP2OBO, about 30 papers; most cite it only
in passing. Only titles were checked.

- **"Implications of mappings between ICD clinical diagnosis codes and Human Phenotype
  Ontology terms"** (arXiv 2024). Closest to the HPO-rung question; **read first**.
- **"Converting OMOP CDM to Phenopackets: a model alignment and patient data representation
  evaluation"** (J Biomed Inform 2024).
- **"Increased discoverability of rare disease datasets through knowledge graph
  integration"** (JAMIA Open 2025). Uses OMOP2OBO condition mappings converted to SSSOM.
- **"A scalable approach for genomic-first rare disorder detection in a healthcare-based
  population"** (AJHG 2025).
- **"PheBee: a graph-aware system for scalable, traceable, and semantic phenotyping"**
  (medRxiv 2026).
- **N3C long-COVID subtypes** (EBioMedicine 2022, plus a 2023 follow-up). If remembered
  correctly, these cluster patients on HPO terms from OMOP2OBO mappings. Also relevant to the
  clinical paper.
- **Background:** Dhombres & Bodenreider 2016 (J Biomed Semantics).
  - HPO → SNOMED through UMLS gave complete lexical mappings for about 30% of HPO, rising to
    92% when partial and logical mappings were counted.
  - It did not study the SNOMED → HPO direction, which is the one the rung needs.
- **"Mondo: integrating disease terminology across communities"** (Genetics 2025). The Mondo
  citation of record.

---

## 7. Analyses to plan

**Mapping quality:**

1. **Guard before/after.** Per-term count changes from each guard, on the dashboard's
   whole-CDR basis. Named cases: O90.3, tularemia, thrombophilia.
2. **Validation review** (fills the gap in §6a). A stratified sample across ladder steps,
   weighted toward climbed and guard-flagged mappings, with expert review and
   inter-reviewer agreement if possible.
3. **HPO-source sensitivity.** Run the frozen xrefs, OMOP2OBO, UMLS (if licensed) and later
   Monarch–SNOMED. Measure how much the HPO axis and the Mondo climb move.
4. **Routing comparison.** Semantic type vs precedence, on the codes the HPO rung takes.

**Comparison with OMOP2OBO:**

5. **Concept-level agreement.** Over SNOMED condition concepts used in AoU, compare our
   resolved Mondo term(s) with OMOP2OBO's. Categories: exact; one is an ancestor or
   descendant of the other; disjoint; only one side maps it. Weight by patients as well as
   by concept.
6. **Cohort impact.** Cohort sizes for the RAPID priority diseases under each mapping, and
   with and without the guards. The list: Alport, classic EDS, Fabry, Fanconi anemia, GSD I,
   GSD V, Huntington, myasthenia gravis, myotonic dystrophy, NCL, PBC, tuberous sclerosis.
7. **Contamination check.** Does an OMOP2OBO-based cohort for peripartum cardiomyopathy (and
   the other guard cases) pick up the same spurious patients?

**Colleagues' research questions** (from the "Mondo AoU Paper Planning" notes), with what
already exists:

| Question | Existing material |
|---|---|
| How many Mondo diseases have identifiable AoU cohorts | dashboard 0120–0122; exps 0086, 0087 |
| Missing mappings | 0087 unplaced diagnostic; insight 0070 |
| Breakdown by category; prevalence vs general population / DisMech | DisMech ribbon TSV; 0136 |
| Patient-vs-reference HPO profile similarity (get Melissa's input first) | `hpoa_profile_survey.py`; 2026-09-06 reports |
| Multi-diagnosis cross-checks (ancestor/descendant vs disjoint) | collision kinds in `mondo_usage_cloud.py` (`classify_collision_kinds`) |
| Diagnostic journeys | none yet |
| Note NLP | `docs/reports/2026-11-23-note-nlp-scouting.md` |
| Survey agreement, genomic variants, wearables / omics availability | none yet |
| IMO, LOINC2HPO | none yet |

Deliverable named in the notes: a Mondo → OMOP table in the AoU community workspace.

---

## 8. Constraints that carry over

- **AoU egress floor:** any cell < 20 is not disclosable.
  - Published payloads and tables carry three-state or banded counts only.
  - Never publish per-code patient counts, or differences that reconstruct a suppressed cell.
  - The dashboard's tripwire is the reference implementation; reuse it.
- **No patient-level data** in any repository, ever.
- **Cluster:** BigQuery + Spark on Dataproc in the AoU workbench.
  - Nothing durable goes in `~` or `/tmp` on the cluster.
  - HDFS caches die with the cluster.
  - Ask for the in-boundary bucket name; don't guess it.
- **Version pins:** CDR v9, Mondo 2026-06-02, HPO 2026-06-23 (the last release with SNOMED
  xrefs).

---

## 9. Open decisions for the maintainer

1. **What the mapping paper contributes alongside the OHDSI Mondo integration** (§6b),
   including whether its table is the source of the pending OHDSI mappings.
2. **HPO rung sources.** Frozen xrefs only, or add UMLS (licence) and OMOP2OBO. And which
   routing rule is the default.
3. **Packaging and naming of the new repository.** How CHARMPheno will import it, and when
   CHARMPheno's model switches to it (a cache drop and a refit of the model of record).
4. **Whether CHARMPheno `main` is slimmed** to the clinical paper's work, and when.

## Sources

- [OMOP2OBO, Callahan et al., npj Digital Medicine 2023](https://www.nature.com/articles/s41746-023-00830-x)
  ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10196319),
  [arXiv](https://arxiv.org/abs/2209.04732),
  [Zenodo condition mappings](https://zenodo.org/records/6917227))
- [OHDSI Vocabulary-v5.0 issue #1266](https://github.com/ohdsi/vocabulary-v5.0/issues/1266)
- [Monarch Medium post (not readable from the session)](https://monarchinit.medium.com/mondo-is-now-an-ohdsi-standard-vocabulary-092026aee880)
- [Increased discoverability of rare disease datasets, JAMIA Open 2025](https://academic.oup.com/jamiaopen/article/8/1/ooaf001/8005796)
- [Dhombres & Bodenreider 2016](https://jbiomedsem.biomedcentral.com/articles/10.1186/s13326-016-0047-3)
- [Mondo, Genetics 2025](https://academic.oup.com/genetics/article/232/4/iyaf215/8276117)
- [Semantic Scholar citations of OMOP2OBO](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1038/s41746-023-00830-x/citations)
