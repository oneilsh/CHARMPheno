#!/usr/bin/env bash
# Exp 0198: re-read 0190 and 0197 on the Mondo rare evaluation set (rare-tagged kept
# nodes at any depth; analysis/cloud/eval_sets.py). Readout only, no fit. Outputs are
# tagged 'nodes_rare' so the ribbon readouts in the same run directories stay put.
# The job log carries pooled counts and summary AUCs only.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
A="$RUNS_DIR/0190-gene-domain-total-floor"
B="$RUNS_DIR/0197-background-corpus-init"
run="$RUNS_DIR/0198-mondo-rare-eval-set"
SET="$run/mondo_rare_kept.tsv"
PREV=prevalence_check_stacked_nodes_rare.json
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $SET --readout-nodes-tag rare --prev-history"

for pair in "0190:$A" "0197:$B"; do
  id=${pair%%:*}; dir=${pair#*:}
  [ -f "$dir/job_log.md" ] && grep -q "^### DONE $id" "$dir/job_log.md" ||
    { echo "FAILED: $id not finished (no '### DONE $id' in $dir/job_log.md)" >&2; exit 1; }
  [ -f "$dir/conversion_sidecar.json" ] ||
    { echo "FAILED: $dir/conversion_sidecar.json missing (the new-diagnosis check needs it)" >&2; exit 1; }
done
mkdir -p "$run"

echo "### Evaluation set: rare-tagged Mondo terms kept in 0190 or 0197"
python3 analysis/cloud/eval_sets.py --write-rare "$SET" --kept-in "$A" --kept-in "$B"
head -1 "$SET"

# The new-diagnosis check reads the conversion sidecar, which lives on HDFS and dies
# with the cluster: build it first (a HIT when this cluster already has it; 0190 and
# 0197 share its key, so the second build is a HIT).
for id in 190 197; do
  echo "### Conversion sidecar 0$id"
  make -C analysis/cloud build-conversion-sidecar ID="$id" > "$run/sidecar_0${id}_job_log.md" 2>&1 ||
    { echo "FAILED: conversion sidecar 0$id. See $run/sidecar_0${id}_job_log.md" >&2; exit 1; }
done

for pair in "190:$A" "197:$B"; do
  id=${pair%%:*}; dir=${pair#*:}
  if [ -f "$dir/readout_heads_gated_pc_stacked_nodes_rare.npz" ] &&
     [ -f "$dir/results_readout_stacked_nodes_rare.json" ]; then
    # Heads already solved on this set (a re-run after the check failed): read them
    # back, test split only, no solve.
    echo "### New-diagnosis check 0$id from the saved rare-set heads (no solve)"
    make -C analysis/cloud dag-gated-readout ID="$id" DGR_RUN_DIR="$dir" "$SPARK" \
      DGR_ARGS="--prevalence-check --prev-history --readout-hierarchy mondo --readout-nodes $SET --acq-heads stacked_nodes_rare --acq-tag stacked_nodes_rare" \
      > "$run/prevalence_0${id}_job_log.md" 2>&1 ||
      { echo "FAILED: new-diagnosis check 0$id. See $run/prevalence_0${id}_job_log.md" >&2; exit 1; }
    log="$run/readout_0${id}_job_log.md"
  else
    echo "### Readout 0$id on the rare set (stacked, new diagnoses)"
    log="$run/readout_0${id}_job_log.md"
    make -C analysis/cloud dag-gated-readout ID="$id" DGR_RUN_DIR="$dir" "$SPARK" \
      DGR_ARGS="$READOUT_ARGS" > "$log" 2>&1 ||
      { echo "FAILED: readout 0$id. See $log" >&2; exit 1; }
  fi
  [ -f "$dir/$PREV" ] || { echo "FAILED: $dir/$PREV not written" >&2; exit 1; }
  grep -m1 -E '\[readout\] +node subset' "$log" 2>/dev/null | cut -c1-220 || true
  grep -m1 -A6 -F '[stacked readout:' "$log" 2>/dev/null | cut -c1-200 ||
    echo "WARN: stacked readout summary missing"
done

for dir in "$A" "$B"; do
  echo "### Set counts $(basename "$dir") (incident from $PREV)"
  python3 analysis/cloud/eval_sets.py "$dir" --prevalence "$PREV" | grep -E '^#|^rare kept |^kept  ' ||
    echo "WARN: set counts failed"
done

echo "### New diagnoses on the rare set, 0190 (A) vs 0197 (B), set members only; Genetic = a germline gene in Mondo"
if [ -f "$A/$PREV" ] && [ -f "$B/$PREV" ]; then
  python3 analysis/cloud/compare_incident_runs.py "$A" "$PREV" "$B" "$PREV" \
    --only "$SET" --by-category "$SET" || echo "WARN: incident comparison failed"
else
  echo "WARN: $PREV missing in 0190 or 0197"
fi
echo "### DONE 0198"
