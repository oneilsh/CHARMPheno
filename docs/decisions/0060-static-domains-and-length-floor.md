# 0060 — Static domains and per-domain length floors

**Status:** Accepted
**Date:** 2026-12-21

## Context

The gene carrier extract supplies undated facts per participant. A gene token
must be placed in the same indexed document as the participant's EHR features,
but it must not create a diagnosis label. The shared document-length floor can
remove short gene bags before they reach the model.

## Decision

The multi-domain assembler accepts driver-supplied static domain frames and
vocabulary specifications. It dates each token at `index_date - 1` and applies
the ordinary lookback window and split. Each domain may override the document
length floor. The gene domain uses zero. The cache key folds the gene extract's
identity and the source of its token loader when enabled.

## Alternatives considered

A gene-specific assembler path would require another edit to the source-hashed
multi-domain assembler for every later static domain. A shared floor would drop
short gene bags.

## Consequences

The assembler source edit moves every multi-domain bundle key, including 0181.
SNOMED single-domain keys and the conversion sidecar keep their identities.
The static frame never supplies labels; a vocabulary collision with a label node
is rejected.
