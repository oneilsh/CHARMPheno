# Plan: DAG-gated labels from aou-on-mondo (clinical paper's label space)

**Date:** 2026-12-15
**Status:** proposed; three decisions open (end of this file)
**Branch:** `claude/dismech-ribbon` (CHARMPheno), `claude/label-sizing` (aou-on-mondo)

## Why

The model of record (exp 0175) labels each document with Mondo terms through CHARMPheno's
own copy of the code ladder (`charmpheno/mondo/native_dag.py`, `native-mondo-v7`):
standard-exact then climb, on `condition_era`, with the three guards as they were in
October. The mapping now lives in aou-on-mondo, and four model-free experiments there
settled the label rule for the clinical paper:

- `aou-on-mondo:experiments/2026-12-15-1936-label-sizing`: the HPO rung removes about
  1.02M climbed labels (8.6%; 72% of labelled persons) for 13 nodes at support 100;
  source-exact removes over-specific subtype labels (moyamoya disease 1, limb-girdle
  MD, EPO-receptor polycythemia) at a cost of 0.3% of labels.
- `...-2021-label-rules`: a disorder-only climb is nearly a no-op; the subtype-capture
  guard catches the same subtype pattern from the vocabulary alone (27 links).
- `...-2055-hpo-claims`: no one-sentence rule separates the HPO rung's disease-like
  claims from its phenotype claims; several apparent losses were wrong climbs.

The rule, one methods sentence per step:

1. Labels come from `condition_occurrence` (it carries the source concept); tokens stay
   `condition_era` counts.
2. A term's own ICD code labels that term first (source-exact).
3. Otherwise the standard concept's exact Mondo terms, under the release guards plus
   subtype capture.
4. Codes with an exact HPO term (HPO 2026-06-23 xrefs) are phenotypes: they do not climb.
5. Everything else climbs to its nearest mapped SNOMED ancestor.

## Work packages

**WP0 (aou-on-mondo).** Merge `claude/label-sizing` into the active branch. If decision 2
is yes, release guards-v4 with `subtype_capture` on by default (changelog line, the 27
links listed in a report). Keep `make zip` green.

**WP1: vendor `aou_mondo`.** As spark-vi is vendored: `aou-mondo/aou_mondo/` pinned to one
public commit (`aou-mondo/VENDORED_FROM`), refreshed by a pull script (generalize
`scripts/pull_spark_vi.py`). Add it to `make zip` / `--py-files`, the Makefile's
`PYTHONPATH` and the test paths. Never edited in place.

**WP2: a Spark vocabulary source.** `charmpheno/mondo/aou_vocab.py`: `SparkVocab`, the
`aou_mondo.vocab.VocabSource` interface over the spark-bigquery reads CHARMPheno already
uses (`ontology.read_bq`), so the ladder builds on Dataproc without the BigQuery Python
client. Tested against `aou_mondo.vocab.FrameVocab` on the same synthetic frames.

**WP3: the ladder build.** `charmpheno/mondo/aou_ladder.py`:
`build_aou_label_inputs(spark, ...) -> MondoLabelInputs`, with `aou_mondo.build_mapping`
(rungs `source_climb_hpo`, the release guards plus subtype capture, HPO 2026-06-23) in
place of `native_dag`'s steps 1-2. It hands over two code maps: `source_map_sdf`
(source concept -> term, rung 1) and `standard_map_sdf` (standard concept -> term, rungs
2 and 4 after the HPO rung), the subgraph over carried codes (as today), and the
identity tuple. `native_dag.py` stays for the old path and the readout.

**WP4: labels from `condition_occurrence`.**
- A loader for `(person_id, event_date, src_cid, std_cid)` (new, small; folded into the
  keys).
- The lookback windowing applied to it as to today's label frame
  (`lookback_feature_label_events`), passed as `label_events`.
- `make_ladder_attested_provider(source_map, standard_map, doc_spec)`: source hits, plus
  standard hits on rows whose source concept is not a source key (a LEFT JOIN ... IS
  NULL, as `aou_mondo.counting`). Joins only (ADR 0047).
- Its precedence is tested against `aou_mondo.ladder.CodeLadder.resolve` on synthetic
  rows.

**WP5: driver and keys (the announced cache drop).**
- `dag_gated_fit.py` and `run_experiment.py`: `mondo_ladder: aou` (default for new
  experiments) and `label_table: condition_occurrence`. The old path stays reachable
  for reruns of 0175.
- Bundle and sidecar keys fold the aou_mondo identity tuple and `VENDORED_FROM` (not
  module source hashes).
- `MONDO_NATIVE_VERSION` -> `native-mondo-v8`.
- Re-pin the tripwire suite. One commit, named as a cache drop.

**WP6: measurement cleanup** (same rebuild, decision 3).
- Drop bare-presence tokens (`measured`) and AoU physical-measurement tokens.
- Optionally drop `normal`.
- Report token counts before and after.

**WP7: tests and the new model of record.**
- Slow-tier tests for the provider and the loader.
- `make test-all`.
- A new experiment doc (0181): 0175's settings with the new labels and measurement
  cleanup, compared against 0175 by kept nodes, starved blocks and the readout.
- The cluster command.

## Decisions open

1. **How CHARMPheno gets the mapping.** Recommended: vendor `aou_mondo` and build the
   ladder on Dataproc (WP1-WP3), one step per fit. Alternative: run aou-on-mondo's
   `build_mapping.py` on the Jupyter VM and read its released tables from a bucket
   (no vendoring, but a second manual step and a bucket to agree on).
2. **Release subtype capture as guards-v4** (27 links; the minority that run in the
   conservative direction lose specificity, never add a wrong subtype). Recommended: yes.
3. **Measurement cleanup:** drop `measured` and physical measurements (recommended);
   also drop `normal`, keeping only high / low / abnormal? (Sharper disease signal and a
   smaller vocabulary, but loses "tested and normal".)
