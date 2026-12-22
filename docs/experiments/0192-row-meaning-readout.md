---
id: 192
slug: row-meaning-readout
status: planned
model_class: readout
# NOT A FIT. Cross-domain NPMI (--npmi-cross, top 10 words, min joint count 20) and the
# pooled row-meaning score (row_meaning.py) on the finished runs 0188, 0189, 0190 and
# 0191. Pooled counts, shares and medians only; per-topic JSON stays in the run dirs.
---

# 0192 — row meaning: does a non-condition row mean what its label says?

## Why

Spec: [domain row meaning](../superpowers/specs/2026-12-22-domain-row-meaning-design.md)
(see "Pooled score" and "First use"). A measurement, drug or gene row in a node topic
is only a description if it is coupled to the topic's condition words in the same
patients. This job re-reads 0188–0191 with the cross-domain NPMI readout
(`dag_gated_readout --npmi-cross`) and the pooled score
(`analysis/cloud/row_meaning.py score`), then compares paired share deltas
(`row_meaning.py compare`) for 0189 → 0190 (adding genes) and 0190 → 0191 (prior k = 20).
No new fit.

## Expectations

- **0190 background gene rows:** mostly uncoupled or can't-tell.
- **0190 positive-control node gene rows** (PKD1, LDLR, MYBPC3, FBN1, F8, BRCA1):
  coupled under all-documents.
- **0189:** no gene domain, so no gene rows.
- **0191 (prior k = 20):** far fewer thin rows and hidden words among its surviving
  nodes. It keeps only 1,564 nodes (insight 0110), so compare shares, not counts.
- 0188 is read for completeness; its document set differs (+12%), so it is not a base.

Reading notes:

- `compare` pairs node topics by Mondo id and recomputes every share on the nodes both
  runs kept (the shared-node count is printed); an unpaired pooled line is labelled as such.
  Share deltas are in percentage points.
- A row is "thin" when no word reaches the 20-token data floor; a row with data but no word
  over its corpus rate is counted separately ("nothing over the corpus rate").
- Older job scripts that parse inspect-topics output (0191's controls grep and
  background-carving awk) need `--show-all-words` to reproduce their numbers.
- The joint-count floor (>= 20) makes rare-word pairs (most gene pairs) read "can't tell"
  rather than "uncoupled", so the uncoupled counts are lower bounds.
- Positive controls on 0190 are written to `controls_0192.md` in the run dir
  (workspace-internal); the pooled k/13 is counted by hand from it.

## Run

Needs the four run directories under `$RUNS_DIR` (a missing one is skipped with a WARN).

```bash
cd ~/repos/CHARMPheno && git fetch origin claude/dismech-ribbon && git checkout claude/dismech-ribbon && git pull --ff-only
export RUNS_DIR=/home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs
mkdir -p "$RUNS_DIR/0192-row-meaning-readout"
L="$RUNS_DIR/0192-row-meaning-readout/job_log.md"
nohup bash scripts/jobs/exp_0192.sh > "$L" 2>&1 &
sleep 5; ls -la "$L"; tail -f "$L"
```

Each run's readout log goes to `<run>/npmi_cross_job_log.md`; the scores land in
`<run>/row_meaning_top10.{json,md}` and `<run>/npmi_cross_top10.json`.

## Run log

- 2026-12-22. Planned.

## Results

Pending.
