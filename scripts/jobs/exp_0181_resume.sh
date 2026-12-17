#!/usr/bin/env bash
# Exp 0181, the steps after the fit (docs/experiments/0181-*.md, run log 2026-12-16):
# the first job's readout rebuilt the wrong corpus (the manifest read-back dropped the
# label-ladder fields) and the drift gate refused it; NPMI had run on that corpus, so it
# is redone too. Also reads out 0175 on the ribbon, which criterion 4 compares with.
# Run from the repo root on a cluster with RUNS_DIR exported (the v9 workspace's runs/).
set -o pipefail
: "${RUNS_DIR:?export RUNS_DIR=<the workspace mount>/runs first}"
export RUNS_DIR
export PYTHONPATH="$PWD:$PWD/spark-vi:$PWD/charmpheno:$PWD/analysis/cloud"
RIBBON=${RIBBON:-$PWD/analysis/cloud/label_sets/dismech_ribbon.tsv}
[ -e "$RIBBON" ] || { echo "FAILED: ribbon missing: $RIBBON"; exit 1; }
R=$(ls -d "$RUNS_DIR"/0181-* 2>/dev/null | head -1)
R175=$(ls -d "$RUNS_DIR"/0175-* 2>/dev/null | head -1)
[ -n "$R" ] && [ -n "$R175" ] || { echo "FAILED: need both the 0175 and 0181 runs under $RUNS_DIR"; exit 1; }
# EXTRA_SPARK_CONF: more space-separated k=v for the readouts, e.g. a larger
# spark.executor.memoryOverhead after executors are killed (exit 143). SKIP_NPMI=1 skips
# criterion 3 when an earlier resume already wrote it; SKIP_READOUT_181=1 skips the 0181
# ribbon readout when one already finished; FROM_SAVED_HEADS_181=1 reruns only its
# new-diagnosis check from the saved heads.
SPARKCONF="spark.eventLog.enabled=false ${EXTRA_SPARK_CONF:-}"
READOUT_ARGS="--readout-l2 100 --readout-stacked --readout-hierarchy mondo --readout-nodes $RIBBON --prev-history"

if [ -z "${SKIP_NPMI:-}" ]; then
echo "### criterion 3: npmi 181 (pair minimum 20; rebuilds the aou corpus), then 0175 (A) vs 0181 (B)"
make -C analysis/cloud dag-gated-readout ID=181 "DGR_SPARK_CONF=$SPARKCONF" DGR_ARGS="--npmi --npmi-top 10 --npmi-domains 0,2 --npmi-min-pair-count 20 --acq-tag top10" || { echo "FAILED: npmi 181"; exit 1; }
[ -f "$R175"/npmi_top10.json ] && python3 analysis/cloud/topic_npmi.py compare "$R175" "$R" top10 | grep -E "^#|^domain"
fi
echo "### conversion sidecars (a HIT if this cluster already has them; the new-diagnosis check reads them)"
make -C analysis/cloud build-conversion-sidecar ID=181 || { echo "FAILED: sidecar 181"; exit 1; }
make -C analysis/cloud build-conversion-sidecar ID=175 || { echo "FAILED: sidecar 175"; exit 1; }
if [ -n "${FROM_SAVED_HEADS_181:-}" ]; then
  # The 0181 ribbon heads were solved and saved (readout_heads_gated_pc_stacked_nodes.npz);
  # only the new-diagnosis check is missing. Score the test split and rerun the check.
  echo "### new-diagnosis check 181 from the saved stacked_nodes heads"
  make -C analysis/cloud dag-gated-readout ID=181 "DGR_SPARK_CONF=$SPARKCONF" DGR_ARGS="--prevalence-check --prev-history --readout-hierarchy mondo --readout-nodes $RIBBON --acq-heads stacked_nodes --acq-tag stacked_nodes" || { echo "FAILED: check 181"; exit 1; }
  SKIP_READOUT_181=1
fi
if [ -z "${SKIP_READOUT_181:-}" ]; then
echo "### ribbon readout 181 (stacked, top-m 100)"
make -C analysis/cloud dag-gated-readout ID=181 "DGR_SPARK_CONF=$SPARKCONF" DGR_ARGS="$READOUT_ARGS" || { echo "FAILED: readout 181"; exit 1; }
fi
if [ ! -e "$R175"/prevalence_check_stacked_nodes.json ]; then
  echo "### ribbon readout 175 (stacked, top-m 100), for criterion 4"
  make -C analysis/cloud dag-gated-readout ID=175 "DGR_SPARK_CONF=$SPARKCONF" DGR_ARGS="$READOUT_ARGS" || { echo "FAILED: readout 175"; exit 1; }
fi
echo "### criterion 4: stacked detection and ranking, 0175 then 0181"
for X in "$R175" "$R"; do echo "# $(basename "$X")"; grep -h -m1 -A6 -F "[stacked readout: gated_pc_stacked_nodes]" "$X"/readout_log.md | cut -c1-200; grep -h -m1 "ranking (within parent cohort" "$X"/readout_log.md | cut -c1-200; done
echo "### criterion 4: new diagnoses 0175 (A) vs 0181 (B), ribbon nodes by Mondo id"
python3 analysis/cloud/compare_incident_runs.py "$R175" prevalence_check_stacked_nodes.json "$R" prevalence_check_stacked_nodes.json | cut -c1-220
echo "### DONE 181 resume"
