"""Flowchart of the patient-specific early-decision rule (single panel).
Output -> Figure_decision_rule_schematic.png (300 dpi)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(8.2, 7.0))
ax.set_xlim(0, 10); ax.set_ylim(-0.1, 11.3); ax.axis("off")
ax.set_title("Patient-specific early-decision rule", fontsize=14,
             fontweight="bold", pad=14)

PAD = 0.12
def box(x, y, w, h, text, fc="#f2f2f2", ec="0.35", fs=11, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={PAD}",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight)

def arrow(x1, y1, x2, y2, label="", lx=0.0, ly=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, lw=1.5, color="0.25",
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, fontsize=10,
                ha="center", va="center", color="0.25", fontweight="bold")

# ── boxes ──  (main column centred at x = 4.5, classify boxes on the right)
box(1.8, 9.45, 5.4, 1.45,
    "postoperative day $d$\nupdate  $P_d$ = P(CPSP | data up to day $d$)",
    fc="#eaeff7", fs=11, weight="bold")
box(3.0, 7.30, 3.0, 1.00, "$P_d \\geq \\tau_+$ ?", fc="#fdecea", fs=12)
box(7.0, 7.30, 2.6, 1.00, "classify\nCPSP-positive", fc="#f5b7b1", fs=10.5, weight="bold")
box(3.0, 5.15, 3.0, 1.00, "$P_d \\leq \\tau_-$ ?", fc="#eaf2fb", fs=12)
box(7.0, 5.15, 2.6, 1.00, "classify\nCPSP-negative", fc="#aed6f1", fs=10.5, weight="bold")
box(3.0, 2.95, 3.0, 1.15, "observe one more day\n$d \\rightarrow d+1$", fc="#f2f2f2", fs=10.5)
box(1.6, 0.35, 6.8, 1.50,
    "if day 30 is reached without a decision:\nfallback  →  classify by  $P_{30} \\geq 0.5$",
    fc="#fdf6e3", fs=10.5)

# ── arrows ──
arrow(4.5, 9.45 - PAD, 4.5, 8.30 + PAD)                  # top -> Q1
arrow(4.5, 7.30 - PAD, 4.5, 6.15 + PAD, "no", lx=0.42)   # Q1 -> Q2
arrow(4.5, 5.15 - PAD, 4.5, 4.10 + PAD, "no", lx=0.42)   # Q2 -> wait
arrow(4.5, 2.95 - PAD, 4.5, 1.85 + PAD)                  # wait -> fallback
arrow(6.00 + PAD, 7.80, 7.00 - PAD, 7.80, "yes", ly=0.33)
arrow(6.00 + PAD, 5.65, 7.00 - PAD, 5.65, "yes", ly=0.33)

# ── loop back: wait box -> left -> up -> into top box ──
LX = 1.0
ax.plot([3.0 - PAD, LX], [3.525, 3.525], color="0.25", lw=1.5,
        solid_capstyle="round")
ax.plot([LX, LX], [3.525, 10.175], color="0.25", lw=1.5,
        solid_capstyle="round")
ax.add_patch(FancyArrowPatch((LX, 10.175), (1.8 - PAD, 10.175),
                             arrowstyle="-|>", mutation_scale=15, lw=1.5,
                             color="0.25", shrinkA=0, shrinkB=0))

out = "Figure_decision_rule_schematic.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved:", out)
