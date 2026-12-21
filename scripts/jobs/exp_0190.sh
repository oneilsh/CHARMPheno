#!/usr/bin/env bash
# Fit merged_con genes under doc_floor_mode total and compare with 0189 (the paired
# control: same documents, no genes). Waits for 0189 to be done.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
base="$RUNS_DIR/0189-total-floor-baseline"
run="$RUNS_DIR/0190-gene-domain-total-floor"
RIBBON=${RIBBON:-$PWD/analysis/cloud/label_sets/dismech_ribbon.tsv}
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history"

[ -f "$base/job_log.md" ] && grep -q '^### DONE 0189' "$base/job_log.md" ||
  { echo "FAILED: 0189 not finished (no '### DONE 0189' in $base/job_log.md). Run exp_0189.sh first." >&2; exit 1; }
[ -d "$base" ] || { echo "FAILED: 0189 run missing: $base" >&2; exit 1; }
[ -f "$RIBBON" ] || { echo "FAILED: ribbon missing: $RIBBON" >&2; exit 1; }
mkdir -p "$run"

echo "### Preflight gene inputs"
uris=$(python3 - <<'PY'
from pathlib import Path

from scripts.run_experiment import read_frontmatter

config = read_frontmatter(Path("docs/experiments/0190-gene-domain-total-floor.md"))
for key in ("gene_flagged_samples_uri", "gene_carriers_uri"):
    uri = config.get(key)
    if not isinstance(uri, str) or not uri.startswith("gs://") or any(c.isspace() for c in uri):
        raise SystemExit(f"FAILED: expected a GCS URI for {key} in 0190 front matter")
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

echo "### Fit 0190"
if ! make -C analysis/cloud exp ID=190 "$SPARK" > "$run/fit_job_log.md" 2>&1; then
  echo "FAILED: fit 0190. See $run/fit_job_log.md" >&2
  exit 1
fi

receipt_pattern='\[dag-gated-lda\] (node set|leaves-first gate)|topicConcentration|node statistics|dropped [0-9]+ unsupported|\] +node set:|case-finding-cache (HIT|MISS)|\[aou-ladder\]|\[gate-ever\]|<<< gated_pc fit|saved the fitted model|\[driver\] +corpus: V=\(|\[gene[^]]*\]'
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

echo "### Criterion 2. Flat blocks before the drop, 0189 then 0190"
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
echo "### Trace 0190 (every 20)"
grep -h '^\[trace\]' "$run/fit_job_log.md" "$run/driver_log.md" "$run/summary.md" 2>/dev/null |
  sort -u | sort -t' ' -k3,3n | awk 'NR%4==1' | cut -c1-120 || true

echo "### Census 0190, summary counts for 0189 then 0190"
make -s -C analysis/cloud inspect-topics ID=190 RESOLVE_NAMES=1 \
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

echo "### Criterion 3. NPMI 0190 on the same domains as 0189 (--npmi-domains 0,2), then 0189 (A) vs 0190 (B)"
echo "Gene-domain NPMI skipped (plan O4; WP8 replaces it)."
if make -C analysis/cloud dag-gated-readout ID=190 DGR_RUN_DIR="$run" "$SPARK" \
    DGR_ARGS="--npmi --npmi-top 10 --npmi-domains 0,2 --npmi-min-pair-count 20 --acq-tag top10" \
    > "$run/npmi_job_log.md" 2>&1; then
  if [ -f "$base/npmi_top10.json" ]; then
    python3 analysis/cloud/topic_npmi.py compare "$base" "$run" top10 |
      awk '/^#|^domain/' || echo "WARN: paired NPMI comparison failed"
  else
    echo "WARN: 0189 has no npmi_top10.json to compare with"
  fi
else
  echo "WARN: NPMI 190 failed. See $run/npmi_job_log.md"
fi
echo "### Conversion sidecar"
make -C analysis/cloud build-conversion-sidecar ID=190 > "$run/sidecar_job_log.md" 2>&1 ||
  { echo "FAILED: conversion sidecar. See $run/sidecar_job_log.md" >&2; exit 1; }
echo "### Ribbon readout 0190 (stacked, top-m 100)"
make -C analysis/cloud dag-gated-readout ID=190 DGR_RUN_DIR="$run" "$SPARK" \
  DGR_ARGS="$READOUT_ARGS" > "$run/ribbon_job_log.md" 2>&1 ||
  { echo "FAILED: ribbon readout. See $run/ribbon_job_log.md" >&2; exit 1; }

echo "### Criterion 4. Stacked detection and ranking, 0189 then 0190"
for dir in "$base" "$run"; do
  echo "# $(basename "$dir")"
  if [ -f "$dir/readout_log.md" ]; then
    grep -m1 -A6 -F '[stacked readout: gated_pc_stacked_nodes]' "$dir/readout_log.md" |
      cut -c1-200 || echo "WARN: stacked readout summary missing"
  else
    echo "WARN: readout log missing"
  fi
done
echo "### Criterion 4. New diagnoses 0189 (A) vs 0190 (B), paired by Mondo ID"
incident=prevalence_check_stacked_nodes.json
if [ -f "$base/$incident" ] && [ -f "$run/$incident" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$base" "$incident" "$run" "$incident" ||
    echo "WARN: incident comparison failed"
else
  echo "WARN: incident comparison needs $incident in both run directories"
fi
echo "### Paired-run document set vs 0189"
# Runs after the readouts: the test-person count comes from readout_log.md, which
# only the readout steps write. The check 0188 lacked: its ledger comparison passed while the fit had 12% more
# documents (the ledger counts before the length floor). Read the counts the fit
# and the readout actually used.
python3 scripts/jobs/paired_doc_set.py "$base" 0189 "$run" 0190 match ||
  echo "WARN: document-set comparison failed to run"
echo "### DONE 0190"
