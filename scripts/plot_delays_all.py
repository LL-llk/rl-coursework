from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
f = pd.read_csv(ROOT / "results/processed/filter/summary.csv")
u = pd.read_csv(ROOT / "results/processed/followup_k/summary.csv")
f, u = f[f.measure == "last100"].set_index("variant"), u[u.measure == "last100"].set_index("variant")
ARMS = {"P": ("No history (P)", "#e34948", "s", "--"), "H": ("Actions as inputs (H)", "#2a78d6", "o", "-."),
        "Direct": ("Direct prediction (Wang et al.)", "#52514e", "D", ":"), "M": ("One-step predictor (M)", "#1baf7a", "v", ":"),
        "Mema": ("M, averaged weights (Mema)", "#eda100", "^", "-"), "F": ("Filtered predictor (F)", "#7a2f86", "P", "-")}
DELAYS = (1, 2, 4, 8)


def row(arm, k):
    v = f"k{k}_n0_{arm}"
    return f.loc[v] if v in f.index else u.loc[v] if v in u.index else None


INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
for j, (arm, (label, color, marker, ls)) in enumerate(ARMS.items()):
    pts = [(k, r) for k in DELAYS if (r := row(arm, k)) is not None]
    ks = [k + (j - 2.5) * 0.06 for k, _ in pts]
    m = [r["mean"] for _, r in pts]
    axes[0].errorbar(ks, m, yerr=[[a - r["lo"] for a, (_, r) in zip(m, pts)], [r["hi"] - a for a, (_, r) in zip(m, pts)]],
                     color=color, marker=marker, ms=4, lw=1.3, ls=ls, capsize=0, label=label)
    axes[1].plot(ks, [r["InvertedDoublePendulum-v4"] for _, r in pts], color=color, marker=marker, ms=4, lw=1.3, ls=ls)
z = f.loc["k0_n0_Z"]
axes[0].axhspan(z["lo"], z["hi"], color="#e1e0d9", alpha=0.6, lw=0), axes[0].axhline(z["mean"], color=MUTED, lw=0.8)
axes[1].axhline(z["InvertedDoublePendulum-v4"], color=MUTED, lw=0.8)
for ax in axes:
    ax.text(5.6, (z["hi"] if ax is axes[0] else z["InvertedDoublePendulum-v4"]) + 0.01, "PPO, no delay", fontsize=6.5, color=MUTED, va="bottom")
    ax.set_xlim(0.6, 8.5)
for ax, title in zip(axes, ("(a) Mean of 7 tasks (95% bootstrap intervals)", "(b) InvertedDoublePendulum (means)")):
    ax.set_xticks(DELAYS), ax.set_xlabel("Delay k (steps)"), ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Normalised score (1 = PPO, no delay)")
axes[1].set_ylim(-0.05, 1.12)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7)
fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.16, wspace=0.22)
fig.savefig(ROOT / "figures/delays_all.pdf"), fig.savefig(ROOT / "figures/delays_all.png", dpi=200)
