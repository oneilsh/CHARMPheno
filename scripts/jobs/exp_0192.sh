#!/usr/bin/env bash
# Row-meaning re-readout of 0188-0191: cross-domain NPMI per run, the pooled score,
# then paired share deltas 0189 -> 0190 and 0190 -> 0191. No fit. A missing run
# directory is skipped with a WARN. Per-topic JSON stays in the run dirs; the job log
# carries pooled counts, shares and medians only.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false spark.driver.maxResultSize=6g"
out="$RUNS_DIR/0192-row-meaning-readout"
mkdir -p "$out"

declare -a ids=(188 189 190 191)
declare -A names=(
  [188]=0188-gene-domain-merged-con
  [189]=0189-total-floor-baseline
  [190]=0190-gene-domain-total-floor
  [191]=0191-per-doc-mean-prior-k20
)

for n in "${ids[@]}"; do
  run="$RUNS_DIR/${names[$n]}"
  echo "### Row meaning ${names[$n]}"
  if [ ! -d "$run" ]; then
    echo "WARN: run directory missing, skipped: $run"
    continue
  fi
  if make -C analysis/cloud dag-gated-readout ID="$n" DGR_RUN_DIR="$run" "$SPARK" \
      DGR_ARGS="--npmi-cross --npmi-top 10 --npmi-min-pair-count 20 --acq-tag top10" \
      > "$run/npmi_cross_job_log.md" 2>&1; then
    if python3 analysis/cloud/row_meaning.py score "$run" --tag top10; then
      :   # score prints the pooled table itself
    else
      echo "WARN: row_meaning score failed for $run"
    fi
  else
    echo "WARN: cross-domain NPMI failed for $n. See $run/npmi_cross_job_log.md"
  fi
done

# Positive controls on 0190, with the data-backing and uncoupled markers. Workspace-
# internal: the per-topic view stays in the run dir; the job log names the file only
# (the pooled k/13 is counted by hand from it).
run190="$RUNS_DIR/${names[190]}"
echo "### Positive controls 0190 (row meaning; model weights, workspace-internal)"
if [ -f "$run190/npmi_cross_top10.json" ]; then
  make -s -C analysis/cloud inspect-topics ID=190 RESOLVE_NAMES=1 \
    INSPECT_ARGS="--grep 'polycystic kidney|hypercholesterol|hypertrophic cardiomyopath|dilated cardiomyopath|Marfan|hemophilia A|ovarian cancer|breast carcinoma|G6PD' --cross-tag top10" \
    > "$run190/controls_0192.md" 2>&1 &&
    echo "controls written to $run190/controls_0192.md (workspace-internal)" ||
    echo "WARN: controls inspect failed. See $run190/controls_0192.md"
else
  echo "WARN: no npmi_cross_top10.json for 0190; controls skipped"
fi

compare_pair() {
  local a="$RUNS_DIR/$1" b="$RUNS_DIR/$2"
  echo "### Compare $1 -> $2"
  if [ -f "$a/npmi_cross_top10.json" ] && [ -f "$b/npmi_cross_top10.json" ]; then
    python3 analysis/cloud/row_meaning.py compare "$a" "$b" --tag top10 ||
      echo "WARN: compare failed for $1 -> $2"
  else
    echo "WARN: compare needs npmi_cross_top10.json in both run directories"
  fi
}
compare_pair "${names[189]}" "${names[190]}"
compare_pair "${names[190]}" "${names[191]}"
echo "### DONE 0192"
