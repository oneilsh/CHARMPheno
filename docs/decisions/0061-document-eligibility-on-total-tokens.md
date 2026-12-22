# 0061 — Document eligibility on total counting-domain tokens

**Status:** Accepted
**Date:** 2026-12-21

## Context

Multi-domain bags merge by full outer join under a per-domain length floor
([0060](0060-static-domains-and-length-floor.md)). In exp 0188 the gene domain's
floor of 0 let persons with short clinical bags re-enter as gene-only documents
(+12% training documents, +8,433 test persons), confounding the readout. The drop
rule's `supportFraction` also took each topic's sharpest domain, so a node that
memorized one gene row survived.

## Decision

With `doc_floor_mode: total`, a document is eligible when its tokens summed over
the counting domains (conditions, measurements, drugs) reach the floor of 10, and
an eligible document keeps all its tokens in every domain. Static domains (genes)
are attach-only: they join eligible documents and never create one. The unsupported
node drop reads only the counting domains. This supersedes the per-domain floor as
the recommended mode. `per_domain` stays the default so existing manifests (0181
and earlier) reproduce their corpus.

**Amended 2026-12-22.** After 0189 (total floor safe: +3% documents, readouts
slightly up) and 0190 (genes kept in the reference model), `total` became the fit
driver's default. Reproducibility is kept explicitly: every earlier multi-domain
gated experiment carries `doc_floor_mode: per_domain` in its front matter (a test
guards this), and a manifest without the field still reads as `per_domain`, so old
cache keys are byte-identical. The hashed assembler's own default is unchanged
(no cache drop).

## Alternatives considered

Keeping per-domain floors with the gene floor raised: a person with 6 conditions
and 30 drugs would still lose a bag, and any future static domain would need its
own patch. Dropping gene-only documents after the join: eligibility would be
decided twice.

## Consequences

The assembler change moved the Mondo-native cache key (`001258319f3fb2d8` →
`4bd12ffcace25b34`): a deliberate cache drop. Reference-model comparisons use
0189 (new rule, no genes); 0190 is paired with it. See the
[spec](../superpowers/specs/2026-12-21-document-eligibility-and-drop-rule-design.md).
