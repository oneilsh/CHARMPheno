#!/usr/bin/env bash
# Exp 0186 (docs/experiments/0186-gene-carrier-extraction.md): extract gene-token carrier
# genotypes from the WGS exome split MatrixTable with Hail. Needs a Hail-enabled Dataproc
# cluster. ~4 h on 8 n2-standard-4 workers (exp 0185). Resumable: contigs already written
# are skipped, so rerunning after a lost cluster continues where it stopped.
# Patient-level output goes to the in-boundary staging bucket only (OUT).
# Run from the repo root with RUNS_DIR exported, under nohup:
#   nohup bash scripts/jobs/exp_0186.sh > /dev/null 2>&1 &
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
OUT=${OUT:-gs://dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/gene_carriers/v9/merged_all}
SRC="$RUNS_DIR/0182-vat-lof-plp-extract/lof_plp.tsv.gz"
RUN="$RUNS_DIR/0186-gene-carrier-extraction"
[ -e "$SRC" ] || { echo "FAILED: missing $SRC"; exit 1; }
mkdir -p "$RUN"
WORK=$(mktemp -d); cp "$SRC" "$WORK"/
LOG="$RUN/run_log.md"
{ echo "# 0186 run log"; echo "- start: $(date -u +%FT%TZ)  commit: $(git rev-parse --short HEAD)  host: $(hostname)"; echo "- out: $OUT"; } >> "$LOG"
python3 scripts/jobs/exp_0186_extract.py "$WORK/lof_plp.tsv.gz" \
  analysis/cloud/reference/gnomad_v4.1_constraint_lof.tsv.gz --out "$OUT" --log "$LOG" \
  ${CONTIGS:+--contigs $CONTIGS} > "$WORK/summary.md" 2> "$WORK/stderr"
RC=$?
if [ "$RC" -eq 0 ]; then
  cp "$WORK/summary.md" "$RUN"/; cat "$WORK/summary.md" >> "$LOG"; echo "- DONE: $(date -u +%FT%TZ)" >> "$LOG"
else
  { echo "- FAILED rc=$RC: $(date -u +%FT%TZ)"; grep -vE "WARN|INFO|^\s*$" "$WORK/stderr" | tail -30; } >> "$LOG"
fi
rm -rf "$WORK"
