#!/usr/bin/env bash
# Exp 0200: VOI ranking validation on run 0197 (spec
# docs/superpowers/specs/2026-12-29-voi-ranking-validation-design.md). Readout only, no
# fit. Step 1 (this job): the counting pass (readout --voi-eval: member x fact patient
# counts per umbrella, train sample and test split) and the model-only VOI tables. It
# stops there: the maintainer picks the worked examples from voi_model_tables.tsv, and
# only then runs `voi_eval.py score` (the line printed at the end).
# The job log carries pooled counts only; per-umbrella files stay in the 0197 run dir.
set -euo pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
# maxResultSize: the counting pass streams its counts to the driver (toLocalIterator).
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false spark.driver.maxResultSize=4g"
B="$RUNS_DIR/0197-background-corpus-init"
run="$RUNS_DIR/0200-voi-ranking-validation"

[ -f "$B/job_log.md" ] && grep -q "^### DONE 0197" "$B/job_log.md" ||
  { echo "FAILED: 0197 not finished (no '### DONE 0197' in $B/job_log.md)" >&2; exit 1; }
[ -f "$B/conversion_sidecar.json" ] ||
  { echo "FAILED: $B/conversion_sidecar.json missing (the incident split needs it)" >&2; exit 1; }
mkdir -p "$run"

# Preflight: the counting pass's Spark test on local Spark (minutes), so a Spark-side
# failure surfaces before the hours-long readout. Skipped with a WARN if pytest is absent.
echo "### Preflight: count_presence on local Spark"
if python3 -c "import pytest" 2>/dev/null; then
  python3 -m pytest tests/scripts/test_voi_eval.py -m "" -k count_presence -p no:randomly -q \
    > "$run/preflight_job_log.md" 2>&1 ||
    { echo "FAILED: count_presence preflight. See $run/preflight_job_log.md" >&2; exit 1; }
  tail -1 "$run/preflight_job_log.md"
else
  echo "WARN: pytest not importable; skipping the count_presence preflight"
fi

# The incident split reads the conversion sidecar, which lives on HDFS and dies with
# the cluster: build it first (a HIT when this cluster already has it).
echo "### Conversion sidecar 0197"
make -C analysis/cloud build-conversion-sidecar ID=197 > "$run/sidecar_0197_job_log.md" 2>&1 ||
  { echo "FAILED: conversion sidecar 0197. See $run/sidecar_0197_job_log.md" >&2; exit 1; }

echo "### Counting pass on 0197 (readout --voi-eval: train sample + test, incident)"
log="$run/readout_0197_job_log.md"
make -C analysis/cloud dag-gated-readout ID=197 DGR_RUN_DIR="$B" "$SPARK" \
  DGR_ARGS="--voi-eval" > "$log" 2>&1 ||
  { echo "FAILED: readout --voi-eval 0197. See $log" >&2; exit 1; }
for f in voi_eval_counts_train.npz voi_eval_counts_test.npz; do
  [ -f "$B/$f" ] || { echo "FAILED: $B/$f not written. See $log" >&2; exit 1; }
done
grep -F '[voi-eval]' "$log" | cut -c1-200 || echo "WARN: no [voi-eval] lines in $log"

echo "### Model-only VOI tables (train counts + test member totals; no test facts)"
python3 analysis/cloud/voi_eval.py tables "$B" ||
  { echo "FAILED: voi_eval.py tables" >&2; exit 1; }

echo "### Next (after the maintainer picks 2-3 worked examples from $B/voi_model_tables.tsv"
echo "### into a TSV with an 'umbrella' column, one of them the gene example):"
echo "PYTHONPATH=.:spark-vi:charmpheno:analysis/cloud python3 analysis/cloud/voi_eval.py score \"$B\" --examples <picked.tsv> >> \"$run/job_log.md\" 2>&1"
echo "### DONE 0200 (tables)"
