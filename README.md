# STAR-2: Iterative machine-learning framework for early prediction of chronic post-surgical pain in adolescents

Code accompanying the manuscript **"Early prediction of chronic post-surgical pain in adolescents undergoing spinal fusion: a patient-specific, iterative machine-learning framework"** (STAR-2).

## Overview

This repository contains the full analysis pipeline used to predict chronic post-surgical pain (CPSP) at six months in adolescents undergoing posterior spinal fusion for idiopathic scoliosis. The framework combines 14 preoperative clinical and psychosocial variables with a 30-day daily postoperative pain diary, re-estimates each patient's risk daily, and commits to a confident classification at the earliest day the model reaches a fold-optimized confidence threshold.

Primary result: Random Forest reached a repeated nested cross-validated test AUROC of **0.742** (95% CI 0.719–0.765) on a cohort of N = 144 adolescents, with adequate calibration (slope 1.18, 95% CI 0.70–1.87) and 48% of patients receiving a confident early decision within seven postoperative days (one quarter on the first postoperative day).

## Repository structure

```
star2-cpsp-ml/
├── pipeline/          Main modelling pipelines (primary analysis: 64 candidate features)
│   ├── nested_cv_balanced.py         Baseline + Diary nested CV incl. early-decision rule (primary result)
│   ├── nested_cv_diary_only.py       Diary-Only nested CV (BD vs DO comparison)
│   ├── RF_fit.py                     Full-data RF refit + SHAP (BD)
│   └── RF_fit_diary_only.py          Full-data RF refit + SHAP (DO)
│
├── analysis/          Downstream statistical analyses
│   ├── analysis_paired_comparison.py       Wilcoxon signed-rank BD vs DO, fold-paired
│   │                                       (Supplementary Note 1: Table S1 + Fig. S1)
│   ├── analysis_auroc_vs_day.py            Day-by-day AUROC (BD)
│   ├── analysis_auroc_vs_day_diary_only.py Day-by-day AUROC (DO)
│   ├── analysis_pvalue.py                  Model-vs-model p-values (BD)
│   ├── analysis_pvalue_diary_only.py       Model-vs-model p-values (DO)
│   ├── analysis_shap_waterfall.py          Per-patient SHAP waterfalls (BD)
│   └── analysis_shap_waterfall_diary_only.py
│
├── figures/           Figure generation (numbering matches the manuscript)
│   ├── make_study_timeline.py           Study design and timeline        → Figure 1
│   ├── make_pipeline_schematic.py       Nested CV pipeline schematic     → Figure 2
│   ├── make_decision_rule_schematic.py  Patient-specific early-decision
│   │                                    rule flowchart                   → Figure 3
│   ├── make_fig_decisions_split.py      Cumulative early-decision rate   → Figure 4
│   │                                    Decision-day probability boxplot → Supplementary Fig. S3
│   ├── replot_auroc_vs_day_ci.py        Day-by-day AUROC with CI bands   → Figure 5
│   ├── make_figure6_combined.py         SHAP beeswarm + bar              → Figure 6
│   ├── make_figure2_combined.py         ROC / PR / Calibration           → Supplementary Fig. S2
│   ├── make_figure5_combined.py         Legacy combined early-decision panels
│   │                                    (superseded by make_fig_decisions_split.py)
│   ├── regenerate_shap_labels.py        SHAP figures with human-readable labels
│   └── regenerate_figures.py            General figure regeneration
│
├── sensitivity/       Sensitivity analysis (Supplementary Note 2)
│   └── six_statistics/                  Extended six-statistic diary parameterization
│                                        (164 candidate features; results virtually identical)
│
├── run_all.sh         Sequential run of the full primary pipeline
├── requirements.txt
└── LICENSE            MIT
```

## Figure ↔ manuscript mapping

| Manuscript item | Script |
|---|---|
| Figure 1 (study timeline) | `figures/make_study_timeline.py` |
| Figure 2 (nested CV schematic) | `figures/make_pipeline_schematic.py` |
| Figure 3 (early-decision rule flowchart) | `figures/make_decision_rule_schematic.py` |
| Figure 4 (cumulative early decisions) | `figures/make_fig_decisions_split.py` |
| Figure 5 (AUROC vs postoperative day) | `figures/replot_auroc_vs_day_ci.py` |
| Figure 6 (SHAP beeswarm + bar) | `figures/make_figure6_combined.py` |
| Supplementary Fig. S1 (Δ BD − DO) | `analysis/analysis_paired_comparison.py` |
| Supplementary Fig. S2 (ROC / PR / calibration) | `figures/make_figure2_combined.py` |
| Supplementary Fig. S3 (decision-day probabilities) | `figures/make_fig_decisions_split.py` |
| Tables 2–3, Supplementary Table S1 | computed by `pipeline/` and `analysis/` scripts (Results workbooks) |

## Feature parameterization

In the **primary analysis**, each of the 25 item-level diary variables is summarized, at every decision day d, by **two prespecified statistics** — the mean and the standard deviation over days 1 to d — yielding 50 diary features which, together with the 14 preoperative variables, form a candidate pool of **64 features**. Recursive feature elimination embedded in the inner cross-validation loop selects the final set (searched over {10, 15, 20}).

The **sensitivity analysis** (`sensitivity/six_statistics/`) uses an extended six-statistic parameterization (adding the last, minimum and maximum observed values and the least-squares slope; 164 candidate features). All conclusions are unchanged (Random Forest AUROC 0.741 vs 0.742); see Supplementary Note 2 of the manuscript.

## Reproducing the analysis

```bash
pip install -r requirements.txt
./run_all.sh          # runs the 8 primary-pipeline steps sequentially
```

All steps run from the repository root: pipeline outputs are written to `Results/` and `Results_diary_only/`, which the analysis and figure scripts then read. The deidentified STAR study data files (preoperative measures and daily-diary export) are expected one directory above the repository root (the scripts read them via `../`); these data are not distributed with this repository and are available from the corresponding author upon reasonable request, subject to institutional review board approval and data-use agreements (see the manuscript's Data Availability statement).

## License

MIT — see `LICENSE`.
