# Design: document eligibility on total clinical tokens, and a clinical-domain drop rule

**Date:** 2026-12-21
**Status:** proposed (short design; small project)
**Branch:** `claude/dismech-ribbon`
**Grounded in:** exp 0188 (gene domain E1, `merged_con`). Follows the gene-domain spec
[2026-12-19-gene-domain-corpus](2026-12-19-gene-domain-corpus.md).

## Why

Exp 0188 added a gene domain with its own length floor of 0. Domains are merged per
document by a full outer join (`multi_domain.multidomain_bow`), so any domain that
survives its floor creates a document. About 33,800 training documents (+12%) whose
clinical bags were all under the per-domain floor of 10 came back as gene-only
documents, and the test split grew the same way (68,939 → 77,372 persons). The
readout's −0.01 against 0181 is confounded by that shift.

Two related defects surfaced:

1. **The per-domain floor does two jobs badly.** It decides both "is this bag worth
   keeping" and "is this person a document". A person with 6 conditions and 30 drugs
   loses their condition bag (spec 2026-12-19, O3). Any surviving domain, genes
   included, makes a document.
2. **The drop rule is rescued by any domain.** `support_fraction` takes a topic's
   *sharpest* domain row. A node with a few gene-only documents has one memorized gene
   (weight 0.3–0.5) and reads as sharp, so `dropUnsupportedNodes` keeps it. 0188 kept
   2,905 node topics against 0181's 2,856.

The presence of data is not the presence of signal: genes (and any future static
domain) should never decide who is in the corpus or which nodes survive.

## Goals

- Eligibility is decided once per document, on the **total** of clinical tokens.
- An eligible document keeps all of its tokens in every domain (no per-domain floor).
- Static domains (genes now; ancestry or a polygenic score later) only attach to
  eligible documents.
- A node survives the drop only on the strength of the domains that count for
  eligibility.
- Old manifests (0181 and earlier) reproduce their corpus unchanged.

## Non-goals

- Changing gene token semantics (zygosity, inheritance mode, carrier tokens). Deferred:
  revisit only if the rerun shows the background carving of carrier genes costs
  something. The simplest candidate then is dropping heterozygous carriers of recessive
  genes, with inheritance from Monarch.
- Any model change to background topics (no frozen or shared gene background: real
  per-disease genotype associations may live there).

## Anti-goals

- A silent change to what an existing manifest builds.
- Domain names hard-coded in `spark-vi` (it must stay domain-agnostic).

## Approaches considered

1. **Total clinical floor in the assembler, with per-domain roles** (chosen). Each
   `DomainVocabSpec` says whether it counts toward eligibility. `multidomain_bow` builds
   every domain's bag with no floor, sums in-vocabulary tokens over the counting domains
   per document, keeps documents at or over the floor, and inner-joins the attach-only
   domains to them. General: one knob per domain, the same rule for every future
   domain.
2. **Attach-only genes, per-domain floor unchanged.** Smallest change; reproduces 0181's
   document set exactly. Rejected as the end state: it keeps defect 1 for the clinical
   domains. (It remains the 0181-compatible behaviour when the new mode is off.)
3. **Conditions-only floor.** Simplest; drops the few-conditions, heavy-care records
   that are the "not coded yet" profile case-finding and value-of-information work
   needs. Rejected.

## Design

**Eligibility (assembler; `multi_domain.py`, source-hashed → one CACHE DROP commit).**
- `DomainVocabSpec` gains a role: counts toward eligibility (default for event
  domains) or attach-only (default for `static_domains`).
- (Note 2026-12-21: the implemented mode value is `total`, not `clinical_total`; the text below keeps the design-time name.)
- A new corpus setting selects the floor mode: `per_domain` (today's behaviour,
  default, so old manifests build the same bundle) or `clinical_total`. In
  `clinical_total` mode the per-domain floor is off, a document is eligible when its
  in-vocabulary token total over the counting domains is ≥ the floor
  (`doc_min_length`, 10), and attach-only domains join only eligible documents.
- The setting folds into the bundle cache key only when it is not `per_domain`, so
  existing keys move only through the hashed-module source change itself.

**Drop rule (framework + driver).**
- `support_fraction` / `nodeStatistics` / `dropUnsupportedNodes` take an optional set
  of domain indices; the node's support is the sharpest row **among those domains**.
  Default: all domains (today's behaviour).
- The driver passes the counting domains' indices. Per-domain support fraction and data
  mass stay reported for every domain, genes included (already in
  `node_statistics.tsv`).

**Experiments (the gene question becomes a deviation from the reference model).**
- 0189: no-gene baseline, 0181's manifest plus `clinical_total`.
- 0190: 0189 plus the gene fields of 0188.
- 0190 vs 0189 is the gene comparison (positive controls, NPMI, census, readouts).
  Whether genes join the reference model is decided from it.
- The job scripts compare the **fit's** document count and the readout's test-person
  count between paired runs, not only the bundle ledger (0188's check passed while the
  corpus had moved).

## Left to the builder

- The exact field names, and where the floor mode rides in the manifest and corpus
  spec.
- Whether the token total is computed before or after the vocabulary cut (after is the
  natural reading: tokens the model actually sees).
- Tests: the `per_domain` digests pinned in `test_multi_domain.py` must hold; new tests
  for `clinical_total` (eligibility on the total, short bags kept, attach-only domains
  never create a document) and for the restricted drop rule (a node sharp only in an
  attach-only domain is dropped).
