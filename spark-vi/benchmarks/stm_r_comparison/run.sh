#!/usr/bin/env bash
# Reproduce results.md: two R fits, four spark-vi fits, and the comparisons.
#
#   bash run.sh [out_dir]
#
# out_dir defaults to the examples' download cache ($SPARK_VI_DATA, else
# ~/.cache/spark-vi) under stm_r_comparison/; nothing is written to the repository.
# Needs R with stm (see README.md), and Python with spark-vi and its examples extra.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-${SPARK_VI_DATA:-$HOME/.cache/spark-vi}/stm_r_comparison}"
R="$OUT/r_spectral"
mkdir -p "$OUT"
cmp() { python "$HERE/compare.py" "$@" | tee -a "$OUT/summary.md"; }

Rscript "$HERE/fit_r_stm.R" "$R" 20 500 Spectral
Rscript "$HERE/fit_r_stm.R" "$OUT/r_lda" 20 500 LDA

# spark-vi vs R (spectral init); each line is one spark-vi fit, saved as
# $R/sparkvi-<label>.npz
cmp "$R" --label svi                                   # the example's settings
cmp "$R" --label svi-seed1 --seed 1
cmp "$R" --label full-batch --subsample 1.0 --iters 40
cmp "$R" --label svi-global-scale --estimate-global-scale
# diagnostic, not a recommended setting: Sigma's diagonal pinned near the median of
# R's estimated diagonal (6.5), to see how much of the gap the prior's scale explains
cmp "$R" --label svi-sigma-6.5 --sigma-pin 6.5

# calibration: how far apart two fits of one implementation land
cmp "$R" --candidate "$OUT/r_lda" --label r-spectral-vs-r-lda
cmp "$R/sparkvi-svi.npz" --candidate "$R/sparkvi-svi-seed1.npz" \
    --label svi-seed0-vs-seed1

# the initial-topic-scale diagnostic (results.md)
python "$HERE/init_scale_check.py" "$R" | tee -a "$OUT/summary.md"
