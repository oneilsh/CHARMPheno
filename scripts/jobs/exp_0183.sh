#!/usr/bin/env bash
# Exp 0183 (docs/experiments/0183-variant-token-rules.md): token-rule counts for a
# gene-level variant domain, from 0182's VAT extract and the gnomAD v4.1 constraint table.
# Local, minutes, no BigQuery and no Cloud Storage reads beyond the workspace mount.
# Run from the repo root on the workbench VM with RUNS_DIR exported.
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
SRC="$RUNS_DIR/0182-vat-lof-plp-extract/lof_plp.tsv.gz"
RUN="$RUNS_DIR/0183-variant-token-rules"
[ -e "$SRC" ] || { echo "FAILED: missing $SRC"; exit 1; }
mkdir -p "$RUN"
WORK=$(mktemp -d)
cp "$SRC" "$WORK"/
{
  echo "# 0183 run log"
  echo "- start: $(date -u +%FT%TZ)  commit: $(git rev-parse --short HEAD)"
} > "$RUN/run_log.md"
python3 scripts/jobs/exp_0183_rules.py "$WORK/lof_plp.tsv.gz" \
  analysis/cloud/reference/gnomad_v4.1_constraint_lof.tsv.gz "$WORK/genes.tsv.gz" > "$WORK/summary.md" \
  || { echo "- FAILED: rules" >> "$RUN/run_log.md"; cat "$RUN/run_log.md"; exit 1; }
cp "$WORK/summary.md" "$WORK/genes.tsv.gz" "$RUN"/
cat "$WORK/summary.md" >> "$RUN/run_log.md"
echo "- DONE: $(date -u +%FT%TZ)" >> "$RUN/run_log.md"
cat "$WORK/summary.md"
rm -rf "$WORK"
