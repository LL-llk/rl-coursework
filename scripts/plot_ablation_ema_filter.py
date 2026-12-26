from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / "results/processed/ablation_filter/summary.csv")
s = s[s.measure == "last100"].set_index("variant")
z = pd.read_csv(ROOT / "results/processed/filter/summary.csv")
z = z[z.measure == "last100"].set_index("variant").loc["k0_n0_Z"]
ARMS = {"M": ("One-step predictor (M)", "#1baf7a", "v", "#1baf7a"), "Mema": ("M, averaged weights (Mema)", "#eda100", "^", "#eda100"),
        "Fnoema": ("Filter, no averaging (Fnoema)", "#7a2f86", "P", "white"), "F": ("Filter + averaging (F)", "#7a2f86", "P", "#7a2f86")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.7), sharey=False)
for ax, n, title in zip(axes, (0, 20), ("(a) No noise", "(b) 20% sensor noise")):
    for j, (arm, (label, color, marker, face)) in enumerate(ARMS.items()):
        r = s.loc[f"k4_n{n}_{arm}"]
        ax.errorbar(j, r["mean"], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], color=color, marker=marker, ms=5.5, mfc=face,
                    mew=1.2, lw=1.3, capsize=0, label=label if n == 0 else None)
    if n == 0:
        ax.axhspan(z["lo"], z["hi"], color=GRID, alpha=0.6, lw=0), ax.axhline(z["mean"], color=MUTED, lw=0.8)
        ax.text(-0.35, z["hi"] + 0.005, "PPO, no delay", fontsize=6.5, color=MUTED, va="bottom")
    ax.set_xticks(range(len(ARMS)), list(ARMS), color=INK, fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor"), ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(0.76, 1.08), axes[1].set_ylim(0.52, 0.84)
for ax in axes:
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
axes[0].set_ylabel("Normalised score at k = 4")
fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.0)
fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.14, wspace=0.38)
fig.savefig(ROOT / "figures/ablation_ema_filter.pdf"), fig.savefig(ROOT / "figures/ablation_ema_filter.png", dpi=200)
