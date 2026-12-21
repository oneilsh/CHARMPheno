# Document Eligibility and Clinical Drop Rule Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A document's eligibility is decided once, on its total token count over the domains that count, attach-only domains (genes) never create documents, and the unsupported-node drop reads only the counting domains.

**Architecture:** A `doc_floor_mode` corpus setting (`per_domain` default = today; `total` = new) and a per-domain `counts_for_eligibility` flag in the hashed assembler (`multi_domain.py`). A `supportDomains` argument on the framework's node-statistics / drop methods. The driver, readout and experiment runner carry the setting end to end; two experiments (0189 baseline, 0190 + genes) use it.

**Tech Stack:** Python, PySpark 3.5, pytest; `spark-vi` (domain-agnostic framework) and `charmpheno` (clinical layer).

**Spec:** [docs/superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md](../specs/2026-12-21-document-eligibility-and-drop-rule-design.md)

## Global Constraints

- `multi_domain.py` is source-hashed (AGENTS.md "cache-key landmine"): Task 1 is ONE commit titled `CACHE DROP: ...`, re-pins the tripwires in `tests/scripts/test_case_finding_cache_mondo.py`, and names the moved keys. SNOMED single-domain pins stay byte-identical.
- `per_domain` is the default everywhere; an old manifest (0181, 0188) builds the same bundle as before. The five pre-seam digests in `charmpheno/tests/test_multi_domain.py` (`_PRE_SEAM_DIGESTS`, `c8f8f061c442fea1`) must still pass unchanged.
- `doc_floor_mode` values: exactly `"per_domain"` and `"total"`. The floor value is the existing `doc_min_length` (manifest) / `DocSpec.min_doc_length`; 0189/0190 use 10.
- In `total` mode the count is the sum of feature-vector values over counting domains, after the vocabulary cut. A floor < 1 in `total` mode raises `ValueError` (a floor of 0 would let attach-only-only documents through).
- `spark-vi` must not name a domain: the drop rule takes domain *indices*.
- `--py-files`: anything new that runs executor-side must ship in the charmpheno zip (prefer native Spark SQL over a Python UDF).
- Tests: `export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home` (Java 26 and 11 both fail locally), run with `.venv/bin/python -m pytest ... -p no:randomly`; `-m ""` for the slow local-Spark tier. Known environment failures (missing `sklearn` / `threadpoolctl`) are not regressions.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- **The readout rebuilds a different corpus.** `corpus_spec_from_manifest` must carry `doc_floor_mode`; if it drops it, the readout rebuilds a `per_domain` corpus under the wrong key (0181 lost three fields exactly this way). Test in Task 3.
- **TEST split eligibility.** The frozen TEST bag must apply the same `total` rule and keep `counts_for_eligibility`. Test in Task 1.
- **Floor 0 in `total` mode.** Must raise, not silently admit attach-only-only documents. Test in Task 1.
- **A node sharp only in an attach-only domain.** Dropped when `supportDomains` excludes that domain, kept with the default. Test in Task 2.
- **Paired-run checks read the fit, not the ledger.** 0188's bundle-ledger check passed while the fit had 12% more documents. The job scripts compare `[dag-gated-lda] node set: N docs` and the readout's test-person count. Task 4.

---

### Task 1: Eligibility in the assembler + cache key (CACHE DROP)

**Files:**
- Modify: `charmpheno/charmpheno/omop/multi_domain.py` (`DomainVocabSpec`, `multidomain_bow`, `assemble_multidomain_from_events`, `assemble_multidomain_case_finding_corpus`)
- Modify: `analysis/cloud/_case_finding_cache.py` (`compute_bundle_cache_key`)
- Test: `charmpheno/tests/test_multi_domain.py`, `tests/scripts/test_case_finding_cache_mondo.py`

**Interfaces:**
- Produces: `DomainVocabSpec.counts_for_eligibility: bool = True`.
- Produces: `multidomain_bow(domain_events, vocab_specs, *, doc_spec, doc_floor_mode="per_domain")`.
- Produces: `assemble_multidomain_from_events(..., doc_floor_mode="per_domain")` passing the mode to BOTH the TRAIN and the frozen TEST `multidomain_bow` calls.
- Produces: `assemble_multidomain_case_finding_corpus(..., doc_floor_mode="per_domain")`.
- Produces: `compute_bundle_cache_key(..., doc_floor_mode="per_domain")`; folds `payload["doc_floor_mode"]` only when not `"per_domain"`, and raises `ValueError` if not `multidomain`.

- [ ] **Step 1: Write the failing tests** in `charmpheno/tests/test_multi_domain.py` (reuse the `_events` helper and `PatientCohortDocSpec`):

```python
def test_total_floor_counts_across_counting_domains(spark):
    # person 1: 4 cond + 7 drug = 11 >= 10 -> kept, both bags intact (no per-domain floor)
    # person 2: 4 cond + 5 drug = 9 < 10 -> not a document
    ...
    train, vms = multidomain_bow([cond, drug], [spec, spec],
                                 doc_spec=PatientCohortDocSpec(min_doc_length=10),
                                 doc_floor_mode="total")
    rows = {r.person_id: r for r in train.collect()}
    assert set(rows) == {1}
    assert rows[1].features_0.values.sum() == 4 and rows[1].features_1.values.sum() == 7

def test_total_floor_attach_only_never_creates_a_document(spark):
    # person 3: 0 clinical tokens, 3 gene tokens -> not a document;
    # person 1 (eligible) keeps its gene tokens.
    gene_spec = DomainVocabSpec(vocab_size=None, min_df=1, min_patient_count=1,
                                binary=True, counts_for_eligibility=False)
    ...
    assert 3 not in rows and rows[1].features_2.numNonzeros() == 2

def test_total_floor_rejects_floor_below_one(spark):
    with pytest.raises(ValueError, match="floor"):
        multidomain_bow([cond], [spec], doc_spec=PatientCohortDocSpec(min_doc_length=0),
                        doc_floor_mode="total")

def test_unknown_doc_floor_mode_raises(spark):
    with pytest.raises(ValueError, match="doc_floor_mode"):
        multidomain_bow([cond], [spec], doc_spec=PatientCohortDocSpec(min_doc_length=10),
                        doc_floor_mode="sum")

def test_total_floor_applies_to_frozen_test_split(spark):
    # assemble_multidomain_from_events(..., doc_floor_mode="total") on a fixture where a
    # TEST-split person has 9 clinical tokens and 3 attach-only tokens:
    # that person is absent from bundle.test_df.
    ...
```

And in `tests/scripts/test_case_finding_cache_mondo.py`:

```python
def test_doc_floor_mode_total_moves_only_its_own_key():
    base = dict(...)  # the existing multi-domain key kwargs used by the gene tests
    assert compute_bundle_cache_key(**base) == compute_bundle_cache_key(**base, doc_floor_mode="per_domain")
    assert compute_bundle_cache_key(**base, doc_floor_mode="total") != compute_bundle_cache_key(**base)

def test_doc_floor_mode_requires_multidomain():
    with pytest.raises(ValueError, match="multidomain"):
        compute_bundle_cache_key(**snomed_kwargs, doc_floor_mode="total")
```

- [ ] **Step 2: Run to verify they fail**

Run: `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud .venv/bin/python -m pytest charmpheno/tests/test_multi_domain.py tests/scripts/test_case_finding_cache_mondo.py -p no:randomly -m "" -q`
Expected: the new tests FAIL (unexpected keyword `doc_floor_mode` / `counts_for_eligibility`).

- [ ] **Step 3: Implement.**
  - `DomainVocabSpec.counts_for_eligibility: bool = True`. Check `_frozen_vocab_spec` keeps it (it must, via `dataclasses.replace`).
  - `multidomain_bow`: validate the mode (`ValueError` naming `doc_floor_mode`). In `per_domain` mode, behave exactly as today. In `total` mode: raise `ValueError` mentioning "floor" if `doc_spec.min_doc_length < 1`; build every domain's bag with `replace(doc_spec, min_doc_length=0)` (ignore `spec.min_doc_length`); keep the existing full-outer join and empty-vector fill; then keep rows whose sum over the counting domains' vectors is `>= doc_spec.min_doc_length`. Compute the sum natively: `pyspark.ml.functions.vector_to_array` + `F.aggregate`, no Python UDF.
  - Thread `doc_floor_mode` through `assemble_multidomain_from_events` (TRAIN and TEST calls) and `assemble_multidomain_case_finding_corpus`. Document it in both docstrings beside `static_domains`.
  - `compute_bundle_cache_key`: the new kwarg and fold described in Interfaces.

- [ ] **Step 4: Run the assembler, tripwire and gene-token suites**

Run: `PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud .venv/bin/python -m pytest charmpheno/tests/test_multi_domain.py charmpheno/tests/test_gene_tokens.py tests/scripts/test_case_finding_cache_mondo.py -p no:randomly -m "" -q`
Expected: the pre-seam digest tests PASS unchanged. The only failing tripwire is `_MONDO_NATIVE_KEY`, because `multi_domain_src` changed.

- [ ] **Step 5: Re-pin `_MONDO_NATIVE_KEY`** to the value the failure reports. Confirm that no SNOMED pin moved (`git diff` shows exactly one pin line changed). Re-run Step 4: all PASS.

- [ ] **Step 6: Commit** (one commit):

```bash
git add charmpheno/charmpheno/omop/multi_domain.py charmpheno/tests/test_multi_domain.py analysis/cloud/_case_finding_cache.py tests/scripts/test_case_finding_cache_mondo.py
git commit -m "CACHE DROP: multi_domain doc_floor_mode (total clinical floor) + counts_for_eligibility" -m "<body: names the moved key old->new, says every multi-domain bundle moves, SNOMED pins and the conversion sidecar are untouched, per_domain digests unchanged>"
```

---

### Task 2: Framework drop rule reads chosen domains

**Files:**
- Modify: `spark-vi/spark_vi/mllib/topic/dag_gated_lda.py` (`_node_stat_rows`, `nodeStatistics`, `dropUnsupportedNodes`)
- Test: the existing spark-vi test file for `dropUnsupportedNodes` / `nodeStatistics` (find it with `grep -rln dropUnsupportedNodes spark-vi/tests`)

**Interfaces:**
- Produces: `nodeStatistics(flatThreshold=0.5, supportDomains=None)`, `dropUnsupportedNodes(maxSupportFraction=0.5, supportDomains=None)`. `supportDomains` is a sequence of domain indices. `None` means all domains (today). `supportFraction` and `flat` read the minimum over `supportDomains`. `supportFractionByDomain` and `dataMassByDomain` still report every domain.

- [ ] **Step 1: Write the failing tests.** Build a model fixture whose node block is flat (> threshold) in domain 0 and sharp in domain 1. Use the construction the existing drop tests use.

```python
def test_drop_with_support_domains_ignores_other_domains():
    m = <fixture>
    assert m.dropUnsupportedNodes(0.9).unsupportedNodes() == {}                      # sharp in 1 rescues
    assert set(m.dropUnsupportedNodes(0.9, supportDomains=[0]).unsupportedNodes()) == {<node>}

def test_node_statistics_support_domains_and_by_domain_report():
    row = <the node's row in m.nodeStatistics(0.9, supportDomains=[0]).collect()>
    assert row.flat is True and len(row.supportFractionByDomain) == 2

def test_support_domains_out_of_range_raises():
    with pytest.raises(ValueError, match="supportDomains"):
        <fixture>.nodeStatistics(0.9, supportDomains=[5])
```

- [ ] **Step 2: Run to verify they fail.** Run the file with `cd spark-vi && ../.venv/bin/python -m pytest tests/<file> -p no:randomly -q`. Expected: FAIL (unexpected keyword).

- [ ] **Step 3: Implement.** Take `min` over `by_dom[i] for i in supportDomains`, validate the indices against the number of domains, and pass the argument through from both public methods into `_node_stat_rows`.

- [ ] **Step 4: Run the spark-vi unit suite.** `cd spark-vi && ../.venv/bin/python -m pytest tests -p no:randomly -q -m "not slow and not cluster" --continue-on-collection-errors`. Expected: all PASS, except the known `threadpoolctl` collection error.

- [ ] **Step 5: Commit** `dag_gated_lda: supportDomains for nodeStatistics / dropUnsupportedNodes`.

---

### Task 3: Carry the setting end to end (fit driver, readout, runner)

**Files:**
- Modify: `analysis/cloud/dag_gated_fit.py`: the CLI, the corpus-spec field list near line 1197, `multidomain_corpus_spec` near 1232, `_multidomain_params` near 1292, the gene `DomainVocabSpec` near 1400, and the drop call near 1813.
- Modify: `analysis/cloud/dag_gated_readout.py` (`corpus_spec_from_manifest`, `_pick` list near 757)
- Modify: `scripts/run_experiment.py` (front-matter → `--doc-floor-mode`, next to the gene flags near 764)
- Test: `tests/scripts/test_gate_schedule_args.py`, `tests/scripts/test_case_finding_cache_mondo.py`

**Interfaces:**
- Consumes: Task 1's `doc_floor_mode` kwargs and `counts_for_eligibility`. Consumes Task 2's `supportDomains`.
- Produces: CLI `--doc-floor-mode {per_domain,total}` (default `per_domain`), manifest/front-matter field `doc_floor_mode`, and `key_extra["doc_floor_mode"]` only when `total`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_doc_floor_mode_front_matter_reaches_fit_argv(...):      # run_experiment forwards it
def test_doc_floor_mode_round_trips_manifest_to_readout_key():   # fit key == corpus_spec_from_manifest key, for total
def test_doc_floor_mode_absent_is_per_domain_and_key_unchanged(): # old manifest -> identical key to today
def test_gene_spec_is_attach_only():                              # the gene DomainVocabSpec has counts_for_eligibility=False
def test_drop_uses_counting_domain_indices():                     # with genes on: supportDomains == [0, 1, 2]; without: None
```

Model each test on the gene-field tests that already sit in those files.

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
  - `assembly["doc_floor_mode"]` is passed to `assemble_multidomain_case_finding_corpus`.
  - The gene spec gets `counts_for_eligibility=False`.
  - The drop call passes `supportDomains=[i for i, name in enumerate(args._domain_names) if name != "gene"]` when a gene domain is present, else `None`, so a no-gene run is byte-for-byte today's.
  - The readout reads the field with default `"per_domain"`.
- [ ] **Step 4: Run** `tests/scripts/test_gate_schedule_args.py tests/scripts/test_case_finding_cache_mondo.py tests/scripts/test_resolve_vocab_names.py` with `-m ""`, then the whole `tests/scripts` unit tier (`-m "not slow and not cluster" --continue-on-collection-errors`). Expected: no failures beyond the `sklearn` ones that also fail on `ba548b3d`.
- [ ] **Step 5: Commit** `doc_floor_mode end to end: fit driver, readout, run_experiment; genes attach-only; drop reads counting domains`.

---

### Task 4: Experiments 0189 / 0190, ADR, STATE

**Files:**
- Create: `docs/experiments/0189-total-floor-baseline.md` and `docs/experiments/0190-gene-domain-total-floor.md`. Copy 0188's front matter: 0189 drops the five `gene_*` fields and both add `doc_floor_mode: total`, `status: planned`.
- Create: `scripts/jobs/exp_0189.sh` and `scripts/jobs/exp_0190.sh`, from `scripts/jobs/exp_0188.sh`. 0189 is compared with 0181 and 0190 with 0189. 0190 waits for 0189's `### DONE 0189`. Only 0190 has the gene preflight and gene receipt.
- Create: `docs/decisions/0061-document-eligibility-on-total-tokens.md`
- Modify: `docs/experiments/0188-gene-domain-merged-con.md` (status `done`, results), `STATE.md`

**Interfaces:**
- Consumes: the `doc_floor_mode` front-matter field from Task 3.

- [ ] **Step 1: Replace the `### Non-gene bundle vs 0181` block in the new scripts** with a paired-run check. Print, for both runs: the `[dag-gated-lda] node set: N docs` count from each run's fit log (`fit_job_log.md` or `job_log.md`), and the `detection ... (N persons)` count from `readout_log.md`. In 0190 vs 0189 both must match exactly: print `DOCUMENT SET: MATCHES 0189` or `DIFFERS FROM 0189`. In 0189 vs 0181, print the change; it is expected to differ, since that is the eligibility rule's own effect. Aggregate counts only.
- [ ] **Step 2: `bash -n` both scripts.** Mock-test the paired check on two fake run directories whose logs hold one `node set` line and one `detection` line each, once matching and once differing.
- [ ] **Step 3: Write 0188's results** into its doc:
  - the tables from the session: fit and test document shift, NPMI, census, flat blocks, the gene receipt (pooled), and readouts vs 0181 marked "confounded by the document-set shift";
  - the positive-control gene table (model weights);
  - the finding that the gene-only documents both rescued starved nodes and caused the confound.

  Status `done`.
- [ ] **Step 4: Write ADR 0061** (~200 words): eligibility on total counting-domain tokens, attach-only static domains, and a drop rule over counting domains. It supersedes the per-domain floor as the recommended mode; `per_domain` stays the default for reproducibility.
- [ ] **Step 5: Update `STATE.md`** per the AGENTS.md end-of-milestone protocol: active work, decisions, the cache drop, and the exact next step (launch 0189).
- [ ] **Step 6: Commit** `exp 0189/0190 (total floor), ADR 0061, 0188 results, STATE`.
