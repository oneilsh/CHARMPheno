#!/usr/bin/env bash
# Fit the merged_con gene domain and compare pooled receipts with 0181.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
base="$RUNS_DIR/0181-aou-mondo-labels-model-of-record"
run="$RUNS_DIR/0188-gene-domain-merged-con"
RIBBON=${RIBBON:-$PWD/analysis/cloud/label_sets/dismech_ribbon.tsv}
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history"

[ -d "$base" ] || { echo "FAILED: 0181 run missing: $base" >&2; exit 1; }
[ -f "$RIBBON" ] || { echo "FAILED: ribbon missing: $RIBBON" >&2; exit 1; }
mkdir -p "$run"

echo "### Preflight gene inputs"
uris=$(python3 - <<'PY'
from pathlib import Path

from scripts.run_experiment import read_frontmatter

config = read_frontmatter(Path("docs/experiments/0188-gene-domain-merged-con.md"))
for key in ("gene_flagged_samples_uri", "gene_carriers_uri"):
    uri = config.get(key)
    if not isinstance(uri, str) or not uri.startswith("gs://") or any(c.isspace() for c in uri):
        raise SystemExit(f"FAILED: expected a GCS URI for {key} in 0188 front matter")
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

echo "### Fit 0188"
if ! make -C analysis/cloud exp ID=188 "$SPARK" > "$run/fit_job_log.md" 2>&1; then
  echo "FAILED: fit 0188. See $run/fit_job_log.md" >&2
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

echo "### Non-gene bundle vs 0181 (replaces the 0187 rebuild check)"
# Domains 0-2 (condition, measurement, drug), the label DAG and the ledger should
# match 0181 exactly: the gene domain is added beside them, at index - 1. A DIFF here
# means the corpus moved, so read 0188's results against 0181 with that in mind.
if python3 - "$base/bundle_meta.json" "$run/bundle_meta.json" <<'PY'
import json
import sys
from pathlib import Path

from charmpheno.egress import EGRESS_FLOOR

base, new = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
ok = []


def count(v):
    return f"<{EGRESS_FLOOR}" if isinstance(v, int) and 0 < v < EGRESS_FLOOR else v


def row(field, a, b, equal):
    ok.append(equal)
    print(f"{field:<42} {str(a):>12} {str(b):>12}  {'match' if equal else 'DIFF'}")


print(f"{'bundle_meta field':<42} {'0181':>12} {'0188':>12}")
a, b = base.get("ledger", {}), new.get("ledger", {})
for key in sorted(a.keys() | b.keys()):
    l, r = a.get(key), b.get(key)
    row(f"ledger.{key}", count(l) if isinstance(l, int) else ("present" if key in a else "missing"),
        count(r) if isinstance(r, int) else ("present" if key in b else "missing"), l == r)
for d, name in enumerate(("condition", "measurement", "drug")):
    l, r = base["vocab_maps"][d], new["vocab_maps"][d]
    row(f"vocab_maps.{name}", count(len(l)), count(len(r)), l == r)
row("label_dag", count(len(base["label_dag"])), count(len(new["label_dag"])),
    base["label_dag"] == new["label_dag"])
print("NON-GENE BUNDLE: " + ("MATCHES 0181" if all(ok) else "DIFFERS FROM 0181"))
PY
then :; else echo "WARN: non-gene bundle comparison failed to run"; fi

echo "### Criterion 2. Flat blocks before the drop, 0181 then 0188"
for dir in "$base" "$run"; do
  python3 - "$dir/node_statistics.tsv" <<'PY'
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
echo "### Trace 0188 (every 20)"
grep -h '^\[trace\]' "$run/fit_job_log.md" "$run/driver_log.md" "$run/summary.md" 2>/dev/null |
  sort -u | sort -t' ' -k3,3n | awk 'NR%4==1' | cut -c1-120 || true

echo "### Census 0188, summary counts for 0181 then 0188"
make -s -C analysis/cloud inspect-topics ID=188 RESOLVE_NAMES=1 \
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

echo "### Criterion 3. NPMI 0188 on the same domains as 0181 (--npmi-domains 0,2), then 0181 (A) vs 0188 (B)"
echo "Gene-domain NPMI skipped (plan O4; WP8 replaces it)."
if make -C analysis/cloud dag-gated-readout ID=188 DGR_RUN_DIR="$run" "$SPARK" \
    DGR_ARGS="--npmi --npmi-top 10 --npmi-domains 0,2 --npmi-min-pair-count 20 --acq-tag top10" \
    > "$run/npmi_job_log.md" 2>&1; then
  if [ -f "$base/npmi_top10.json" ]; then
    python3 analysis/cloud/topic_npmi.py compare "$base" "$run" top10 |
      awk '/^#|^domain/' || echo "WARN: paired NPMI comparison failed"
  else
    echo "WARN: 0181 has no npmi_top10.json to compare with"
  fi
else
  echo "WARN: NPMI 188 failed. See $run/npmi_job_log.md"
fi
echo "### Conversion sidecar"
make -C analysis/cloud build-conversion-sidecar ID=188 > "$run/sidecar_job_log.md" 2>&1 ||
  { echo "FAILED: conversion sidecar. See $run/sidecar_job_log.md" >&2; exit 1; }
echo "### Ribbon readout 0188 (stacked, top-m 100)"
make -C analysis/cloud dag-gated-readout ID=188 DGR_RUN_DIR="$run" "$SPARK" \
  DGR_ARGS="$READOUT_ARGS" > "$run/ribbon_job_log.md" 2>&1 ||
  { echo "FAILED: ribbon readout. See $run/ribbon_job_log.md" >&2; exit 1; }

echo "### Criterion 4. Stacked detection and ranking, 0181 then 0188"
for dir in "$base" "$run"; do
  echo "# $(basename "$dir")"
  if [ -f "$dir/readout_log.md" ]; then
    grep -m1 -A6 -F '[stacked readout: gated_pc_stacked_nodes]' "$dir/readout_log.md" |
      cut -c1-200 || echo "WARN: stacked readout summary missing"
  else
    echo "WARN: readout log missing"
  fi
done
echo "### Criterion 4. New diagnoses 0181 (A) vs 0188 (B), paired by Mondo ID"
incident=prevalence_check_stacked_nodes.json
if [ -f "$base/$incident" ] && [ -f "$run/$incident" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$base" "$incident" "$run" "$incident" ||
    echo "WARN: incident comparison failed"
else
  echo "WARN: incident comparison needs $incident in both run directories"
fi
echo "### DONE 0188"
