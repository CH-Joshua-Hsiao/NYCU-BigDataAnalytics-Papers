"""Consolidated method comparison table + slide figure (empty-stockout task)."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

H = [15, 30, 60]
METHODS = ["persistence", "seasonal", "linear", "LightGBM", "ST-GNN"]
# categorical palette slots 1..5 (dataviz reference instance, light mode)
COLOR = {"persistence": "#257de0", "seasonal": "#f47230", "linear": "#00b894",
         "LightGBM": "#f2a600", "ST-GNN": "#ee7fac"}

PR = {  # PR-AUC, empty within +h
    "persistence": [0.7391, 0.7198, 0.6909],
    "seasonal":    [0.3326, 0.3504, 0.3844],
    "linear":      [0.6802, 0.6478, 0.6123],
    "LightGBM":    [0.8408, 0.8211, 0.8005],
    "ST-GNN":      [0.8403, 0.8177, 0.7936]}
F1 = {
    "persistence": [0.7421, 0.6702, 0.6155],
    "seasonal":    [0.3831, 0.4089, 0.4462],
    "linear":      [0.7010, 0.6662, 0.6321],
    "LightGBM":    [0.7658, 0.7353, 0.7059],
    "ST-GNN":      [0.7654, 0.7339, 0.7010]}
RMSE = {
    "persistence": [0.0910, 0.1259, 0.1695],
    "seasonal":    [0.2218, 0.2248, 0.2337],
    "linear":      [0.0896, 0.1221, 0.1603],
    "LightGBM":    [0.0859, 0.1143, 0.1450],
    "ST-GNN":      [0.0889, 0.1198, 0.1570]}

# ---- console table ----
print(f"\n{'EMPTY-stockout PR-AUC':<14}" + "".join(f"  +{h}m" for h in H) +
      "     |  F1 +15/+30/+60")
for m in METHODS:
    pr = "  ".join(f"{v:.3f}" for v in PR[m])
    f1 = "/".join(f"{v:.3f}" for v in F1[m])
    print(f"{m:<14} {pr}     |  {f1}")

# ---- figure ----
INK, SUB, GRID, SURF = "#222222", "#555555", "#e6e6e6", "#ffffff"
mpl.rcParams.update({"font.size": 11, "axes.edgecolor": SUB,
                     "axes.linewidth": 0.8, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB,
                     "ytick.color": SUB, "figure.facecolor": SURF,
                     "axes.facecolor": SURF})
fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.4))
fig.suptitle("Forecasting empty-station stockouts — method comparison\n"
             "Taipei YouBike, Nov 2026, strict time split (test 11-22..11-29)",
             fontsize=12.5, fontweight="bold", y=1.03, ha="center")

# Panel A: PR-AUC ranking at +30 min
order = sorted(METHODS, key=lambda m: PR[m][1])
vals = [PR[m][1] for m in order]
cols = [COLOR[m] for m in order]
y = np.arange(len(order))
axA.barh(y, vals, color=cols, height=0.62, zorder=3)
for yi, v in zip(y, vals):
    axA.text(v - 0.02, yi, f"{v:.3f}", va="center", ha="right",
             color="white", fontweight="bold", fontsize=10)
axA.set_yticks(y); axA.set_yticklabels(order)
axA.set_xlim(0, 0.9); axA.set_xlabel("PR-AUC  (higher = better)")
axA.set_title("A.  Ranking at +30 min", fontsize=11, loc="left", color=INK)
axA.grid(axis="x", color=GRID, zorder=0); axA.set_axisbelow(True)
for s in ["top", "right"]:
    axA.spines[s].set_visible(False)

# Panel B: PR-AUC vs horizon (headline methods)
LABEL_DY = {"LightGBM": 0.009, "ST-GNN": -0.009, "persistence": 0.0}
for m in ["ST-GNN", "LightGBM", "persistence"]:
    axB.plot(H, PR[m], "-o", color=COLOR[m], lw=2.2, ms=7, zorder=3)
    axB.text(H[-1] + 1.5, PR[m][-1] + LABEL_DY[m], m, color=COLOR[m], va="center",
             fontweight="bold", fontsize=10)
axB.set_xticks(H); axB.set_xlabel("horizon (minutes ahead)")
axB.set_ylabel("PR-AUC")
axB.set_title("B.  How it holds across horizon", fontsize=11, loc="left", color=INK)
axB.set_xlim(12, 78); axB.set_ylim(0.65, 0.88)
axB.grid(color=GRID, zorder=0); axB.set_axisbelow(True)
for s in ["top", "right"]:
    axB.spines[s].set_visible(False)

fig.tight_layout()
out = "compare_methods.png"
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURF)
print(f"\nsaved {out}")
