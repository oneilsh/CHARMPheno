#!/usr/bin/env bash
# Exp 0182 (docs/experiments/0182-vat-lof-plp-extract.md): one streaming pass over the
# v9 variant annotation table (VAT, ~175 GB bgzipped TSV) keeping candidate rows for a
# gene-level variant domain: ClinVar pathogenic / likely pathogenic at any frequency, and
# LOFTEE high-confidence loss of function with maximum subpopulation AF < 0.05.
#
# Output is variant annotation only (no person ids); it stays in the workspace.
# Runs on a plain workbench VM (no Spark, no Hail). Usage, from the repo root:
#   export RUNS_DIR=$HOME/workspace/<staging bucket>/runs
#   nohup bash scripts/jobs/exp_0182.sh > /dev/null 2>&1 &
# Work happens on local disk ($WORK, default $HOME/variant-scout/0182) and the outputs are
# copied to the run dir at the end; the log is written to the run dir as it goes.
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
: "${GOOGLE_PROJECT:?GOOGLE_PROJECT must be set (requester-pays billing)}"
VAT=${VAT:-gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/vat/vat_complete.bgz.tsv.gz}
RUN="$RUNS_DIR/0182-vat-lof-plp-extract"
WORK=${WORK:-$HOME/variant-scout/0182}
mkdir -p "$RUN" "$WORK"
LOG="$RUN/run_log.md"
HERE=$(cd "$(dirname "$0")" && pwd)

AWKBIN=$(command -v mawk || command -v awk)
DEC="gunzip -c"; command -v bgzip >/dev/null && DEC="bgzip -dc -@ 4"
{
  echo "# 0182 run log"
  echo "- start: $(date -u +%FT%TZ)  host: $(hostname)  commit: $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)"
  echo "- source: $VAT"
  echo "- decoder: $DEC  awk: $AWKBIN  work: $WORK"
} >> "$LOG"

# grep is a cheap prefilter (superset): a kept row has LoF "HC" or a ClinVar
# classification containing "pathogenic". awk then applies the real filter by column name.
gsutil -u "$GOOGLE_PROJECT" cat "$VAT" \
  | $DEC \
  | LC_ALL=C grep -aE $'^vid\t|HC|pathogenic' \
  | "$AWKBIN" -f "$HERE/exp_0182_extract.awk" > "$WORK/lof_plp.tsv"
RC=$?
echo "- extract done: $(date -u +%FT%TZ) rc=$RC rows=$(($(wc -l < "$WORK/lof_plp.tsv") - 1))" >> "$LOG"
[ "$RC" -eq 0 ] || { echo "- FAILED: extract pipeline rc=$RC" >> "$LOG"; exit 1; }

gzip -c "$WORK/lof_plp.tsv" > "$WORK/lof_plp.tsv.gz"
python3 "$HERE/exp_0182_summary.py" "$WORK/lof_plp.tsv" > "$WORK/summary.md" 2>> "$LOG" \
  || { echo "- FAILED: summary" >> "$LOG"; exit 1; }
cp "$WORK/lof_plp.tsv.gz" "$WORK/summary.md" "$RUN"/ || { echo "- FAILED: copy to run dir" >> "$LOG"; exit 1; }
cat "$WORK/summary.md" >> "$LOG"
echo "- DONE: $(date -u +%FT%TZ)" >> "$LOG"
