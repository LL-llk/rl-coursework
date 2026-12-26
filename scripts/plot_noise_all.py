from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
f = pd.read_csv(ROOT / "results/processed/filter/summary.csv")
f = f[f.measure == "last100"].set_index("variant")
ARMS = {"k0_{}_Z": ("PPO, no delay", "#0b0b0b", "o", (0, (1, 1))), "k0_{}_ZF": ("Filter, no delay (ZF)", "#7a2f86", "P", (0, (1, 1))),
        "k4_{}_P": ("No history (P)", "#e34948", "s", "--"), "k4_{}_H": ("Actions as inputs (H)", "#2a78d6", "o", "-."),
        "k4_{}_Direct": ("Direct prediction", "#52514e", "D", ":"), "k4_{}_M": ("One-step predictor (M)", "#1baf7a", "v", ":"),
        "k4_{}_Mema": ("M, averaged weights (Mema)", "#eda100", "^", "-"), "k4_{}_F": ("Filtered predictor (F)", "#7a2f86", "P", "-")}
NOISE = (0, 10, 20)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for j, (name, (label, color, marker, ls)) in enumerate(ARMS.items()):
    pts = [(n, f.loc[v]) for n in NOISE if (v := name.format(f"n{n}")) in f.index]
    x = [n + (j - 3.5) * 0.25 for n, _ in pts]
    m = [r["mean"] for _, r in pts]
    ax.errorbar(x, m, yerr=[[a - r["lo"] for a, (_, r) in zip(m, pts)], [r["hi"] - a for a, (_, r) in zip(m, pts)]], color=color,
                marker=marker, ms=4, lw=1.2, ls=ls, capsize=0, label=label, mfc="white" if name.startswith("k0") else color)
ax.set_xticks(NOISE), ax.set_xlabel("Sensor noise (% of each observation's std)"), ax.set_ylabel("Normalised score (k = 4 unless no delay)")
ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.5, handlelength=2.2)
fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.14)
fig.savefig(ROOT / "figures/noise_all.pdf"), fig.savefig(ROOT / "figures/noise_all.png", dpi=200)
