"""Split of the former combined decisions figure:
  - Figure_decisions_panelA.png : cumulative early-decision rate (main Figure 4)
  - FigureS3_decision_proba_boxplot.png : decision-day probability by true status
    (Supplementary Fig. S3)
Same styling as make_figure5_combined.py; Mann-Whitney now two-sided for
consistency with the rest of the manuscript. Reads Results/results.xlsx.
"""
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_PATH = "Results/results.xlsx"
FIGURES_DIR  = "Results/figures"
ID_COL = "studyid"
os.makedirs(FIGURES_DIR, exist_ok=True)

patients = pd.read_excel(RESULTS_PATH, sheet_name="PerPatient")
COLORS = {"LogReg_ElasticNet": "#1f77b4", "RandomForest_RFE": "#ff7f0e", "XGBoost_RFE": "#2ca02c"}
PRETTY = {"LogReg_ElasticNet": "Logistic regression", "RandomForest_RFE": "Random Forest", "XGBoost_RFE": "XGBoost"}
ORDER  = ["RandomForest_RFE", "XGBoost_RFE", "LogReg_ElasticNet"]
models = [m for m in ORDER if m in patients["Model"].unique()]
C_POS, C_NEG = "#d62728", "#1f77b4"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

# ── Figure 4 (main): cumulative early-decision rate ──────────────────────────
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for mn in models:
    sub = patients[patients["Model"] == mn]
    cum_pct = sub.groupby("decision_day").size().sort_index().cumsum() / len(sub) * 100
    ax.plot(cum_pct.index, cum_pct.values, "o-", color=COLORS[mn], lw=2.2, ms=4, label=PRETTY[mn])
ax.set_xlim(1, 30); ax.set_ylim(0, 100)
ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
ax.set_xlabel("Day post-surgery", fontsize=12)
ax.set_ylabel("Cumulative % of patients decided", fontsize=12)
ax.legend(loc="lower right", fontsize=9, frameon=False)
ax.grid(True, alpha=0.25)
fig.tight_layout()
outA = os.path.join(FIGURES_DIR, "Figure_decisions_panelA.png")
fig.savefig(outA, dpi=300, bbox_inches="tight"); plt.close(fig)

# ── Supplementary Fig. S3: decision-day probability by true status (RF) ─────
rf = patients[patients["Model"] == "RandomForest_RFE"]
pat = rf.groupby(ID_COL).agg(proba=("proba", "mean"), y_true=("y_true", "first")).reset_index()
p_pos = pat[pat["y_true"] == 1]["proba"].values
p_neg = pat[pat["y_true"] == 0]["proba"].values
U, pval = stats.mannwhitneyu(p_pos, p_neg, alternative="two-sided")
r = (2*U)/(len(p_pos)*len(p_neg)) - 1
pstr = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"

fig, ax = plt.subplots(figsize=(4.4, 4.6))
bp = ax.boxplot([p_neg, p_pos], tick_labels=["No CPSP\n(n=97)", "CPSP\n(n=47)"],
                patch_artist=True, widths=0.6, medianprops=dict(color="black", linewidth=2),
                flierprops=dict(marker="o", markersize=3, alpha=0.4))
bp["boxes"][0].set_facecolor(C_NEG); bp["boxes"][0].set_alpha(0.65)
bp["boxes"][1].set_facecolor(C_POS); bp["boxes"][1].set_alpha(0.65)
for i, vals in enumerate([p_neg, p_pos], start=1):
    x = np.random.default_rng(0).normal(i, 0.05, size=len(vals))
    ax.plot(x, vals, "o", color="gray", ms=2.5, alpha=0.35)
ax.axhline(0.5, color="gray", ls="--", lw=1, alpha=0.6)
ytop = max(p_pos.max(), p_neg.max())
ax.plot([1, 2], [ytop*1.05, ytop*1.05], color="black", lw=1.2)
ax.annotate(f"{pstr}  (r = {r:.2f})", xy=(1.5, ytop*1.08), ha="center", fontsize=10.5, fontweight="bold")
ax.set_ylim(0, 1.18)
ax.set_ylabel("Predicted CPSP probability at decision day", fontsize=12)
ax.grid(True, axis="y", alpha=0.25)
fig.tight_layout()
outB = os.path.join(FIGURES_DIR, "FigureS3_decision_proba_boxplot.png")
fig.savefig(outB, dpi=300, bbox_inches="tight"); plt.close(fig)

print(f"Saved -> {outA}")
print(f"Saved -> {outB}")
print(f"Mann-Whitney (two-sided): U={U:.0f}, {pstr}, r={r:.3f}")
