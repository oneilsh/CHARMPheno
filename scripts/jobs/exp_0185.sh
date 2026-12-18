#!/usr/bin/env bash
# Exp 0185 (docs/experiments/0185-gene-carrier-cost-probe.md): cost probe for genome-wide
# gene-carrier pairs. BigQuery dry-runs only (nothing billed beyond metadata) plus, with
# HAIL=1 on a Dataproc cluster, a description of the exome MatrixTable and a timed
# genotype pass over a sample of its partitions. NO_BQ=1 skips the dry-runs.
# FILTERED=0.01 times an index-seeking read of 1% of the token variants (the extraction).
# Run from the repo root with RUNS_DIR exported.
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
SRC="$RUNS_DIR/0182-vat-lof-plp-extract/lof_plp.tsv.gz"
RUN="$RUNS_DIR/0185-gene-carrier-cost-probe"
[ -e "$SRC" ] || { echo "FAILED: missing $SRC"; exit 1; }
mkdir -p "$RUN"
WORK=$(mktemp -d); cp "$SRC" "$WORK"/
{ echo "# 0185 run log"; echo "- start: $(date -u +%FT%TZ)  commit: $(git rev-parse --short HEAD)  host: $(hostname)"; } >> "$RUN/run_log.md"
python3 scripts/jobs/exp_0185_probe.py "$WORK/lof_plp.tsv.gz" \
  analysis/cloud/reference/gnomad_v4.1_constraint_lof.tsv.gz ${HAIL:+--hail} ${NO_BQ:+--no-bq} ${FILTERED:+--filtered $FILTERED} 2>"$WORK/stderr" | tee -a "$RUN/run_log.md"
RC=${PIPESTATUS[0]}
grep -vE "WARN|^\s*$|INFO" "$WORK/stderr" | tail -20 >> "$RUN/run_log.md"
[ "$RC" -eq 0 ] && echo "- DONE: $(date -u +%FT%TZ)" >> "$RUN/run_log.md" || { echo "- FAILED rc=$RC" >> "$RUN/run_log.md"; tail -20 "$WORK/stderr"; }
rm -rf "$WORK"
