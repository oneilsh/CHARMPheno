---
id: 192
slug: row-meaning-readout
status: done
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
- 2026-12-23. Ran to `### DONE 0192`, 0 WARNs; all four runs scored (code at f6819de2: thin and "nothing over the corpus rate" already split in the driver).

## Results

Pooled shares from `row_meaning_top10.md` per run (node topics; background in the
text). "Thin": no word reaches the 20-token data floor. "Hidden": top-10 slots of
rows that are not thin holding a word the data does not back. "Uncoupled": among
rows in topics with 3+ scorable domains, coupling under the all-documents reference
≤ 0.

| node rows | 0188 | 0189 | 0190 | 0191 (k = 20) |
|---|--:|--:|--:|--:|
| node topics | 2,905 | 2,852 | 2,879 | 1,564 |
| condition thin / hidden | 10.6% / 43.3% | 9.9% / 42.7% | 10.6% / 42.3% | 3.1% / 46.5% |
| measurement thin / hidden | 39.0% / 19.3% | 37.6% / 19.1% | 38.2% / 19.1% | 46.1% / 13.5% |
| drug thin / hidden | 21.4% / 33.4% | 19.8% / 33.3% | 19.3% / 34.2% | 33.2% / 29.1% |
| gene thin / hidden | 87.1% / 78.6% | — | 86.5% / 65.6% | 79.1% / 61.9% |
| gene rows uncoupled / scorable | 226 / 375 (60%) | — | 117 / 389 (30%) | 83 / 313 (27%) |
| clinical rows uncoupled (3 domains) | 0 | 2 | 6 | 1 |
| median whole-topic NPMI, all docs | +0.150 | +0.133 | +0.125 | +0.137 |

| background gene rows | 0188 | 0190 | 0191 |
|---|--:|--:|--:|
| uncoupled / scorable | 176 / 200 (88%) | 76 / 197 (39%) | 85 / 199 (43%) |
| hidden top-10 words | 2.8% | 42.8% | 49.5% |

Rows with data but nothing over the corpus rate are essentially absent (0 in
0188–0190; 4 rows in 0191): a row that is fed always over-represents something.

**Against the expectations.**

- *0190 background gene rows mostly uncoupled or can't-tell:* **not borne out.** 76
  of 197 are uncoupled and 2 can't tell, so about 60% of background gene rows
  co-occur with their topic's clinical words beyond chance. In 0188, which
  admitted gene-only documents, 88% were uncoupled. The total floor with
  attach-only genes (0189/0190) turned most background gene carving from noise
  into association. Caveat: a pair enters only with a joint count ≥ 20, which
  keeps pairs that already co-occur, so "coupled" leans optimistic; "uncoupled"
  is a lower bound.
- *Node gene rows:* 86.5% of node topics have a thin gene row (too few carriers
  reach the node). Of the 389 that are scorable, 30% are uncoupled (0188: 60%).
  Positive controls (0190, default backed view, counted by hand from
  `controls_0192.md`): of 18 matched control nodes, 7 show a gene row and every one
  of them puts the expected gene first (BRCA2, BRCA1, MYBPC3 with MYH7, LDLR, PKD1
  with PKD2 in both polycystic nodes, FBN1); none is flagged uncoupled. The other 11
  gene rows are hidden as thin. That includes the two controls the raw view already
  read as weak or noise (dilated cardiomyopathy's TTN, G6PD deficiency). It also
  includes real signals below the 20-token floor that the raw view read correctly:
  hemophilia A's F8, LDLR in familial hypercholesterolemia type 1, and BRCA1 in
  female breast carcinoma. The rule shows no wrong gene; what it costs is recall, at
  the floor egress already requires.
- *Clinical rows are coupled:* 0–6 uncoupled clinical rows per run out of about
  1,700 scorable per domain. Cross-domain coupling singles out the gene domain, as
  intended.
- *0191 fewer thin rows:* **wrong.** Paired on the 1,564 shared nodes (0190 →
  0191): thin measurement rows +34.9 pp, thin drug rows +31.3 pp, hidden condition
  words +16.2 pp, gene uncoupled −3.1 pp. The median whole-topic NPMI rises
  +0.013. The k = 20 prior flattens the measurement and drug rows of the surviving
  nodes. So 0191's prediction gain (insight 0110) comes with worse descriptions
  even on the nodes it keeps.
- *Genes on/off, paired on 2,829 shared nodes (0189 → 0190):* clinical rows move
  ≤ 1 pp. The median whole-topic NPMI falls (node −0.008, background −0.046)
  because the gene pairs enter the mean, not because the clinical rows worsen.

**Display impact.** In 0190, the default `inspect-topics` view hides 42% of the
top-10 condition words of node rows that are not thin, and 19% of measurement
words. Those words carry fewer than 20 expected tokens, or are not credibly over
their corpus rate. Background rows lose 0–3% of their clinical words.

**Reading.** The row checks work as a model-quality score:
- they separate the gene domain from the clinical ones;
- they confirm that the 0189/0190 eligibility change cleaned up background gene
  carving;
- they show that a strong flat prior (k = 20) costs descriptions on the nodes it
  keeps.

The open question from 0191 moved to 0193 (k = 1). There, prediction did not move, and the condition and drug rows thinned by about 10 pp, so `inv_vocab` stays.
