#!/usr/bin/env bash
# Fit the 0181 configuration with doc_floor_mode total and compare with 0181.
# Not an acceptance gate on the readout: the document set is expected to change.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
base="$RUNS_DIR/0181-aou-mondo-labels-model-of-record"
run="$RUNS_DIR/0189-total-floor-baseline"
RIBBON=${RIBBON:-$PWD/analysis/cloud/label_sets/dismech_ribbon.tsv}
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history"

[ -d "$base" ] || { echo "FAILED: 0181 run missing: $base" >&2; exit 1; }
[ -f "$RIBBON" ] || { echo "FAILED: ribbon missing: $RIBBON" >&2; exit 1; }
mkdir -p "$run"

echo "### Fit 0189"
if ! make -C analysis/cloud exp ID=189 "$SPARK" > "$run/fit_job_log.md" 2>&1; then
  echo "FAILED: fit 0189. See $run/fit_job_log.md" >&2
  exit 1
fi

receipt_pattern='\[dag-gated-lda\] (node set|leaves-first gate)|topicConcentration|node statistics|dropped [0-9]+ unsupported|\] +node set:|case-finding-cache (HIT|MISS)|\[aou-ladder\]|\[gate-ever\]|<<< gated_pc fit|saved the fitted model|\[driver\] +corpus: V=\('
for dir in "$base" "$run"; do
  echo "### Receipts $(basename "$dir")"
  grep -hE "$receipt_pattern" "$dir/driver_log.md" "$dir/summary.md" "$dir/job_log.md" "$dir/fit_job_log.md" 2>/dev/null |
    sort -u | cut -c1-320 || true
  echo "### Driver peak-memory hints $(basename "$dir")"
  grep -hiE '(peak|max(imum)?)[[:space:]_-]*(driver[[:space:]_-]*)?(rss|resident|heap|memory)|driver.*(peak|max(imum)?).*(rss|resident|heap|memory)|maxrss' \
    "$dir/driver_log.md" "$dir/summary.md" "$dir/job_log.md" "$dir/fit_job_log.md" 2>/dev/null |
    sort -u | cut -c1-260 || echo "No driver peak-memory hint found in fit logs"
done
echo "### Criterion 2. Flat blocks before the drop, 0181 then 0189"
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
echo "### Trace 0189 (every 20)"
grep -h '^\[trace\]' "$run/fit_job_log.md" "$run/driver_log.md" "$run/summary.md" 2>/dev/null |
  sort -u | sort -t' ' -k3,3n | awk 'NR%4==1' | cut -c1-120 || true

echo "### Census 0189, summary counts for 0181 then 0189"
make -s -C analysis/cloud inspect-topics ID=189 RESOLVE_NAMES=1 \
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

echo "### Criterion 3. NPMI 0189 on the same domains as 0181 (--npmi-domains 0,2), then 0181 (A) vs 0189 (B)"
if make -C analysis/cloud dag-gated-readout ID=189 DGR_RUN_DIR="$run" "$SPARK" \
    DGR_ARGS="--npmi --npmi-top 10 --npmi-domains 0,2 --npmi-min-pair-count 20 --acq-tag top10" \
    > "$run/npmi_job_log.md" 2>&1; then
  if [ -f "$base/npmi_top10.json" ]; then
    python3 analysis/cloud/topic_npmi.py compare "$base" "$run" top10 |
      awk '/^#|^domain/' || echo "WARN: paired NPMI comparison failed"
  else
    echo "WARN: 0181 has no npmi_top10.json to compare with"
  fi
else
  echo "WARN: NPMI 189 failed. See $run/npmi_job_log.md"
fi
echo "### Conversion sidecar"
make -C analysis/cloud build-conversion-sidecar ID=189 > "$run/sidecar_job_log.md" 2>&1 ||
  { echo "FAILED: conversion sidecar. See $run/sidecar_job_log.md" >&2; exit 1; }
echo "### Ribbon readout 0189 (stacked, top-m 100)"
make -C analysis/cloud dag-gated-readout ID=189 DGR_RUN_DIR="$run" "$SPARK" \
  DGR_ARGS="$READOUT_ARGS" > "$run/ribbon_job_log.md" 2>&1 ||
  { echo "FAILED: ribbon readout. See $run/ribbon_job_log.md" >&2; exit 1; }

echo "### Criterion 4. Stacked detection and ranking, 0181 then 0189"
for dir in "$base" "$run"; do
  echo "# $(basename "$dir")"
  if [ -f "$dir/readout_log.md" ]; then
    grep -m1 -A6 -F '[stacked readout: gated_pc_stacked_nodes]' "$dir/readout_log.md" |
      cut -c1-200 || echo "WARN: stacked readout summary missing"
  else
    echo "WARN: readout log missing"
  fi
done
echo "### Criterion 4. New diagnoses 0181 (A) vs 0189 (B), paired by Mondo ID"
incident=prevalence_check_stacked_nodes.json
if [ -f "$base/$incident" ] && [ -f "$run/$incident" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$base" "$incident" "$run" "$incident" ||
    echo "WARN: incident comparison failed"
else
  echo "WARN: incident comparison needs $incident in both run directories"
fi
echo "### Paired-run document set vs 0181"
# Runs after the readouts: the test-person count comes from readout_log.md, which
# only the readout steps write. The check 0188 lacked: its ledger comparison passed while the fit had 12% more
# documents (the ledger counts before the length floor). Read the counts the fit
# and the readout actually used.
python3 scripts/jobs/paired_doc_set.py "$base" 0181 "$run" 0189 report ||
  echo "WARN: document-set comparison failed to run"
echo "### DONE 0189"
