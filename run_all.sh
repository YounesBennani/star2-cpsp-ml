#!/bin/bash
# Runs the full primary pipeline sequentially (two-statistic parameterization,
# 64 candidate features). All steps run from the repository root: outputs are
# written to Results/ and Results_diary_only/ here, and the deidentified STAR
# data files are expected one directory above the repository root (../), see
# README. Log markers: [STEP k of 8].
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

run() {
  echo "[STEP $1 of 8] START $2 $(date '+%H:%M:%S')"
  "$PY" "$2" 2>"err_step$1.log" \
    && echo "[STEP $1 of 8] DONE  $2 $(date '+%H:%M:%S')" \
    || echo "[STEP $1 of 8] FAILED $2 (see err_step$1.log)"
}

run 1 pipeline/nested_cv_balanced.py
run 2 pipeline/nested_cv_diary_only.py
run 3 analysis/analysis_paired_comparison.py
run 4 analysis/analysis_pvalue.py
run 5 analysis/analysis_pvalue_diary_only.py
run 6 analysis/analysis_auroc_vs_day.py
run 7 analysis/analysis_auroc_vs_day_diary_only.py
run 8 pipeline/RF_fit.py
