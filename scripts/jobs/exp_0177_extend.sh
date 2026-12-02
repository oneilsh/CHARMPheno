#!/usr/bin/env bash
# Exps 0177 + 0178 extension (docs/experiments/0178-*.md, run log 2026-12-02): resume
# both fits for 300 more iterations (to 600) and read the Sigma trajectory again.
# `make exp` resumes from the run dir's saved model (manifest.json) and runs max_iter
# MORE iterations, continuing the step-size schedule. Run from the repo root on the
# cluster with RUNS_DIR exported and the workspace env sourced.
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
SPARK="DGR_SPARK_CONF=spark.eventLog.enabled=false"
echo "### spark-vi vendored from: $(head -1 spark-vi/VENDORED_FROM)"

done600() {  # true once the saved model has reached 600 iterations
  python3 - "$1" <<'PY'
import json, sys
m = json.load(open(sys.argv[1] + "/manifest.json"))
sys.exit(0 if int(m.get("n_iterations", 0)) >= 600 else 1)
PY
}

for ID in 177 178; do
  R=$(ls -d "$RUNS_DIR"/0$ID-* 2>/dev/null | head -1)
  [ -n "$R" ] && [ -f "$R"/manifest.json ] || { echo "FAILED: no saved $ID model under $RUNS_DIR"; exit 1; }
  if done600 "$R"; then echo "### $ID already at 600 iterations, skipping"; continue; fi
  echo "### resume $ID (+300 iterations)"
  make -C analysis/cloud exp ID=$ID $SPARK || { echo "FAILED: resume $ID"; exit 1; }
  done600 "$R" || { echo "FAILED: $ID did not reach 600 iterations"; exit 1; }
done

echo "### Sigma trajectory (pre-registered extension criteria in docs/experiments/0178-*.md)"
python3 analysis/cloud/stm_sigma_trajectory.py "$RUNS_DIR"/0177-* "$RUNS_DIR"/0178-*
echo "### DONE 177/178 extension"
