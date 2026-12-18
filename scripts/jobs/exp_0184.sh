#!/usr/bin/env bash
# Exp 0184 (docs/experiments/0184-gene-token-positive-controls.md): go/no-go for in-model
# gene tokens, from positive-control genes. Plain workbench VM; BigQuery with a dry-run and
# a byte cap per query (CAP_GB, default 50). Run from the repo root with RUNS_DIR exported.
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
SRC="$RUNS_DIR/0182-vat-lof-plp-extract/lof_plp.tsv.gz"
RUN="$RUNS_DIR/0184-gene-token-positive-controls"
[ -e "$SRC" ] || { echo "FAILED: missing $SRC"; exit 1; }
mkdir -p "$RUN"
WORK=$(mktemp -d)
cp "$SRC" "$WORK"/
{ echo "# 0184 run log"; echo "- start: $(date -u +%FT%TZ)  commit: $(git rev-parse --short HEAD)  cap: ${CAP_GB:-50} GB"; } > "$RUN/run_log.md"
python3 scripts/jobs/exp_0184_controls.py "$WORK/lof_plp.tsv.gz" \
  analysis/cloud/reference/gnomad_v4.1_constraint_lof.tsv.gz "$WORK/summary.md" "$RUN/run_log.md" \
  || { echo "- FAILED" >> "$RUN/run_log.md"; cat "$RUN/run_log.md"; rm -rf "$WORK"; exit 1; }
cp "$WORK/summary.md" "$RUN"/
echo "- DONE: $(date -u +%FT%TZ)" >> "$RUN/run_log.md"
cat "$RUN/run_log.md"; echo; cat "$WORK/summary.md"
rm -rf "$WORK"
