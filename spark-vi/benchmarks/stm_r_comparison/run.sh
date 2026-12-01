#!/usr/bin/env bash
# Reproduce results.md: the R fits, the spark-vi fits, and the comparisons.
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
d() { python "$HERE/differences.py" "$R" "$@" | tee -a "$OUT/summary.md"; }

Rscript "$HERE/fit_r_stm.R" "$R" 20 500 Spectral
Rscript "$HERE/fit_r_stm.R" "$OUT/r_lda" 20 500 LDA

# ---- 2026-11-30: the first run --------------------------------------------------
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

# ---- 2026-12-01: after the fixes --------------------------------------------------
cmp "$R" --label svi-v2                                # the example's settings again
cmp "$R" --label svi-corpus --spectral-scale corpus
cmp "$R" --label svi-corpus-cov --spectral-scale corpus --estimate-sigma-diagonal
cmp "$R" --label svi-corpus-cov-seed1 --spectral-scale corpus --estimate-sigma-diagonal \
    --seed 1
cmp "$R" --label full-batch-corpus --spectral-scale corpus --subsample 1.0 --iters 40
cmp "$R" --label full-batch-corpus-cov --spectral-scale corpus --estimate-sigma-diagonal \
    --subsample 1.0 --iters 100
cmp "$R/sparkvi-svi-corpus-cov.npz" --candidate "$R/sparkvi-svi-corpus-cov-seed1.npz" \
    --label svi-corpus-cov-seed0-vs-seed1

# one difference at a time (full batch)
d legacy base cov pin6.5 siginit20 point df5
d huge base
d topicmass base tight siginit20 ref_last pin6.5 cov+legacyrepair cov+rrepair
d corpus base legacyrepair cov cov+legacyrepair cov+tight cov+tol5 cov+siginit20 \
    cov+ref_last cov+point cov+point+siginit20+ref_last+tight+tol5 \
    df5 df5+cov rinit rinit+cov rinit+cov+siginit20

# planted corpora, fitted by R and by spark-vi
for spec in "s1 12 D=4000 V=1500 K=12 mean_len=120 sig2=4.0 seed=0" \
            "s2 20 D=6000 V=3000 K=20 mean_len=80 sig2=2.0 seed=1"; do
  set -- $spec
  tag=$1 k=$2
  shift 2
  python "$HERE/synthetic.py" make "$OUT/$tag" "$@"
  Rscript "$HERE/fit_r_synthetic.R" "$OUT/$tag" "$k"
  python "$HERE/synthetic.py" fit "$OUT/$tag" "$k" legacy corpus legacy+cov corpus+cov \
      corpus+pin4 | tee -a "$OUT/summary.md"
done
