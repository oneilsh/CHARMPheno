#!/usr/bin/env bash
# Fit 0190's configuration with the background topics seeded at iteration 0 from
# every document's word counts (gate_background_init: corpus; spark-vi PR #30,
# simulator exp 0196) and compare with 0190 (same documents, random background
# init). Everything else is 0190's, the Perks prior (inv_vocab) included. Waits for
# 0190 to be done.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
base="$RUNS_DIR/0190-gene-domain-total-floor"
run="$RUNS_DIR/0197-background-corpus-init"
RIBBON=${RIBBON:-$PWD/analysis/cloud/label_sets/dismech_ribbon.tsv}
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history"

[ -f "$base/job_log.md" ] && grep -q '^### DONE 0190' "$base/job_log.md" ||
  { echo "FAILED: 0190 not finished (no '### DONE 0190' in $base/job_log.md). Run exp_0190.sh first." >&2; exit 1; }
[ -d "$base" ] || { echo "FAILED: 0190 run missing: $base" >&2; exit 1; }
[ -f "$RIBBON" ] || { echo "FAILED: ribbon missing: $RIBBON" >&2; exit 1; }
mkdir -p "$run"

echo "### Preflight gene inputs"
uris=$(python3 - <<'PY'
from pathlib import Path

from scripts.run_experiment import read_frontmatter

config = read_frontmatter(Path("docs/experiments/0197-background-corpus-init.md"))
for key in ("gene_flagged_samples_uri", "gene_carriers_uri"):
    uri = config.get(key)
    if not isinstance(uri, str) or not uri.startswith("gs://") or any(c.isspace() for c in uri):
        raise SystemExit(f"FAILED: expected a GCS URI for {key} in 0197 front matter")
    print(uri)
PY
)
flagged_uri=${uris%%$'\n'*}
carriers_uri=${uris#*$'\n'}
variants_uri="${carriers_uri%/}/variants.tsv.gz"
# WP0 gives the relative QC path. The 2026-12-18 variant-domain handoff gives
# the controlled v9 short-read SNP/indel release root in its VAT URI.
flagged_source=gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc/flagged_samples.tsv
preflight_failed=0
if ! gsutil ls "$flagged_uri" > /dev/null; then
  echo "FAILED: flagged samples missing or unreadable at $flagged_uri" >&2
  printf 'WP0 one-time staging copy from an authorized workspace VM:\n  gsutil -u "$GOOGLE_PROJECT" cp %q %q\n' \
    "$flagged_source" "$flagged_uri" >&2
  preflight_failed=1
fi
if ! gsutil ls "$variants_uri" > /dev/null; then
  echo "FAILED: 0186 carrier variant index missing or unreadable at $variants_uri" >&2
  preflight_failed=1
fi
[ "$preflight_failed" -eq 0 ] || exit 1

echo "### Fit 0197"
if ! make -C analysis/cloud exp ID=197 "$SPARK" > "$run/fit_job_log.md" 2>&1; then
  echo "FAILED: fit 0197. See $run/fit_job_log.md" >&2
  exit 1
fi

receipt_pattern='\[dag-gated-lda\] (node set|leaves-first gate)|topicConcentration|mean tokens per training document|node statistics|dropped [0-9]+ unsupported|\] +node set:|case-finding-cache (HIT|MISS)|\[aou-ladder\]|\[gate-ever\]|<<< gated_pc fit|saved the fitted model|\[driver\] +corpus: V=\(|\[gene[^]]*\]'
for dir in "$base" "$run"; do
  echo "### Receipts $(basename "$dir")"
  grep -hE "$receipt_pattern" "$dir/driver_log.md" "$dir/summary.md" "$dir/job_log.md" "$dir/fit_job_log.md" 2>/dev/null |
    sort -u | cut -c1-320 || true
  echo "### Driver peak-memory hints $(basename "$dir")"
  grep -hiE '(peak|max(imum)?)[[:space:]_-]*(driver[[:space:]_-]*)?(rss|resident|heap|memory)|driver.*(peak|max(imum)?).*(rss|resident|heap|memory)|maxrss' \
    "$dir/driver_log.md" "$dir/summary.md" "$dir/job_log.md" "$dir/fit_job_log.md" 2>/dev/null |
    sort -u | cut -c1-260 || echo "No driver peak-memory hint found in fit logs"
done
# WP4 records the QC receipt in metadata. The fit's corpus banner lists gene:V.
if python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

from charmpheno.egress import EGRESS_FLOOR

run = Path(sys.argv[1])
meta = json.loads((run / "bundle_meta.json").read_text())
vocab_maps = meta["vocab_maps"]
if len(vocab_maps) != 4 or not meta.get("gene_receipt"):
    raise SystemExit("FAILED: expected four vocabularies and a gene_receipt")
size = len(vocab_maps[3])
if 0 < size < EGRESS_FLOOR:
    print(f"Gene vocabulary size: <{EGRESS_FLOOR}")
else:
    topics = json.loads((run / "manifest.json").read_text())["K"]
    print(f"Gene vocabulary size: {size}; gene λ: {topics} × {size} ({topics * size:,} entries)")
print("Gene receipt:", json.dumps(meta["gene_receipt"], sort_keys=True))
PY
then :; else echo "WARN: gene receipt summary failed (the fit itself finished)"; fi

echo "### Criterion 2. Flat blocks before the drop, 0190 then 0197"
for dir in "$base" "$run"; do
  python3 - "$dir/node_statistics.tsv" <<'PY' || echo "WARN: flat-block count failed for $dir"
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open() as source:
    fractions = [float(r["supportFraction"]) for r in csv.DictReader(source, delimiter="\t")
                 if r["supportFraction"]]
print(f"{path.parent.name}: supportFraction > 0.9: {sum(x > 0.9 for x in fractions)}, "
      f"> 0.5: {sum(x > 0.5 for x in fractions)} of {len(fractions)} nodes")
PY
done
echo "### Background init receipt 0197 (expect: background starts at all documents' counts)"
# Hard check: without it the fit is 0190's random background init again, and every
# comparison below would read noise as an effect.
bg_receipt=$(cat "$run/driver_log.md" "$run/fit_job_log.md" 2>/dev/null |
  grep -E 'corpus average|gateBackgroundInit' | sort -u | cut -c1-320 || true)
[ -n "$bg_receipt" ] && echo "$bg_receipt" ||
  { echo "FAILED: no 'corpus average' receipt in the 0197 fit log: gate_background_init did not reach the fit" >&2; exit 1; }
for dir in "$base" "$run"; do
  echo "### Trace $(basename "$dir") (every 20: starved node topics, node share of lambda mass)"
  grep -h '^\[trace\]' "$dir/fit_job_log.md" "$dir/driver_log.md" "$dir/summary.md" 2>/dev/null |
    sort -u | sort -t' ' -k3,3n | awk 'NR%4==1' | cut -c1-120 || true
done

echo "### Census 0197, summary counts for 0190 then 0197"
make -s -C analysis/cloud inspect-topics ID=197 RESOLVE_NAMES=1 \
  INSPECT_ARGS="--profile-census --own-codes --own-top 10 --out $run/census_own10.md" \
  > "$run/census_job_log.md" 2>&1 || echo "WARN: census failed. See $run/census_job_log.md"
for dir in "$base" "$run"; do
  echo "# $(basename "$dir")"
  if [ -f "$dir/census_own10.md" ]; then
    sed -n '/^block topics/p;/^own-code-decidable/p' "$dir/census_own10.md"
  else
    echo "WARN: census output missing"
  fi
done

echo "### Criterion 3. NPMI 0197 on the same domains as 0190 (--npmi-domains 0,2), then 0190 (A) vs 0197 (B)"
echo "Gene-domain NPMI skipped (plan O4; WP8 replaces it)."
if make -C analysis/cloud dag-gated-readout ID=197 DGR_RUN_DIR="$run" "$SPARK" \
    DGR_ARGS="--npmi --npmi-cross --npmi-top 10 --npmi-domains 0,2 --npmi-min-pair-count 20 --acq-tag top10" \
    > "$run/npmi_job_log.md" 2>&1; then
  if [ -f "$base/npmi_top10.json" ]; then
    python3 analysis/cloud/topic_npmi.py compare "$base" "$run" top10 |
      awk '/^#|^domain/' || echo "WARN: paired NPMI comparison failed"
  else
    echo "WARN: 0190 has no npmi_top10.json to compare with"
  fi
else
  echo "WARN: NPMI 197 failed. See $run/npmi_job_log.md"
fi
echo "### Conversion sidecar"
make -C analysis/cloud build-conversion-sidecar ID=197 > "$run/sidecar_job_log.md" 2>&1 ||
  { echo "FAILED: conversion sidecar. See $run/sidecar_job_log.md" >&2; exit 1; }
echo "### Ribbon readout 0197 (stacked, top-m 100)"
make -C analysis/cloud dag-gated-readout ID=197 DGR_RUN_DIR="$run" "$SPARK" \
  DGR_ARGS="$READOUT_ARGS" > "$run/ribbon_job_log.md" 2>&1 ||
  { echo "FAILED: ribbon readout. See $run/ribbon_job_log.md" >&2; exit 1; }

echo "### Criterion 4. Stacked detection and ranking, 0190 then 0197"
for dir in "$base" "$run"; do
  echo "# $(basename "$dir")"
  if [ -f "$dir/readout_log.md" ]; then
    grep -m1 -A6 -F '[stacked readout: gated_pc_stacked_nodes]' "$dir/readout_log.md" |
      cut -c1-200 || echo "WARN: stacked readout summary missing"
  else
    echo "WARN: readout log missing"
  fi
done
echo "### Criterion 4. New diagnoses 0190 (A) vs 0197 (B), paired by Mondo ID"
incident=prevalence_check_stacked_nodes.json
if [ -f "$base/$incident" ] && [ -f "$run/$incident" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$base" "$incident" "$run" "$incident" ||
    echo "WARN: incident comparison failed"
else
  echo "WARN: incident comparison needs $incident in both run directories"
fi
echo "### New diagnoses by DisMech category, 0190 (A) vs 0197 (B)"
if [ -f "$base/$incident" ] && [ -f "$run/$incident" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$base" "$incident" "$run" "$incident" \
    --by-category "$RIBBON" | grep '^###' || echo "WARN: by-category comparison failed"
fi
echo "### Positive controls 0197 (gene rows; model weights, workspace-internal)"
make -s -C analysis/cloud inspect-topics ID=197 RESOLVE_NAMES=1 \
  INSPECT_ARGS="--show-all-words --grep 'polycystic kidney|hypercholesterol|hypertrophic cardiomyopath|dilated cardiomyopath|Marfan|hemophilia A|ovarian cancer|breast carcinoma|G6PD'" \
  > "$run/controls_job_log.md" 2>&1 || echo "WARN: controls inspect failed. See $run/controls_job_log.md"
grep -E '^\s*- \*\*' "$run/controls_job_log.md" | grep -vE '\*\*(condition|measurement|drug):\*\*' |
  cut -c1-220 || true
echo "### Background gene carving, 0190 then 0197"
for d in "$base" "$run"; do
  f="$d/inspect_full.md"
  [ -s "$f" ] || make -s -C analysis/cloud inspect-topics ID="$(basename "$d" | cut -c1-4 | sed 's/^0*//')" \
    RESOLVE_NAMES=1 INSPECT_ARGS="--show-all-words" > "$f" 2>&1 || echo "WARN: inspect failed for $d"
  awk -v run="$(basename "$d")" '
    /^- \*\*BG[0-9]+\*\* — ev / { id=$2; if (id in seen) { cur=""; next }; seen[id]=1; cur=id; n++;
      match($0, /ev [0-9.e+]+/); ev=substr($0, RSTART+3, RLENGTH-3)+0; E[id]=ev;
      if (ev < 5e4) lo++; else if (ev < 1.5e5) mid++; else hi++; next }
    /^- \*\*/ { cur=""; next }
    cur != "" && /\*\*gene:\*\*/ { match($0, /\([0-9.]+\)/); w=substr($0, RSTART+1, RLENGTH-2)+0;
      if (w >= 0.3) { g++; if (E[cur] < 5e4) glo++ }; cur="" }
    END { printf "%s: %d bg topics; ev <5e4: %d, 5e4-1.5e5: %d, >1.5e5: %d; top gene >=0.3: %d (%d with ev <5e4)\n",
                 run, n, lo, mid, hi, g+0, glo+0 }' "$f"
done
echo "### Row meaning 0197, then 0190 (A) vs 0197 (B) (needs 0190's npmi_cross_top10.json from exp 0192)"
python3 analysis/cloud/row_meaning.py score "$run" --tag top10 ||
  echo "WARN: row-meaning score failed"
if [ -f "$base/npmi_cross_top10.json" ] && [ -f "$run/npmi_cross_top10.json" ]; then
  python3 analysis/cloud/row_meaning.py compare "$base" "$run" --tag top10 ||
    echo "WARN: row-meaning compare failed"
else
  echo "WARN: npmi_cross_top10.json missing in 0190 or 0197 (run exp 0192 first for 0190)"
fi
echo "### Paired-run document set vs 0190"
# Runs after the readouts: the test-person count comes from readout_log.md, which
# only the readout steps write. The check 0188 lacked: its ledger comparison passed while the fit had 12% more
# documents (the ledger counts before the length floor). Read the counts the fit
# and the readout actually used.
python3 scripts/jobs/paired_doc_set.py "$base" 0190 "$run" 0197 match ||
  echo "WARN: document-set comparison failed to run"
echo "### DONE 0197"
