from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw/filter_test"
SEEDS, BIN = range(40, 50), 20_000
ENVS = ("InvertedDoublePendulum-v4", "Hopper-v4", "Walker2d-v4", "HalfCheetah-v4")
ARMS = [("k0_n0_Z", "PPO, no delay (Z)", "#52514e", ":"), ("k4_n0_P", "No history (P)", "#e34948", "--"), ("k4_n0_H", "Actions as inputs (H)", "#2a78d6", "-."),
        ("k4_n0_M", "One-step predictor (M)", "#1baf7a", ":"), ("k4_n0_Mema", "M, averaged weights (Mema)", "#eda100", "-"), ("k4_n0_F", "Filtered predictor (F)", "#7a2f86", "-")]

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.3))
rng, steps = np.random.default_rng(0), np.arange(BIN, 1_000_001, BIN)
for ax, env in zip(axes, ENVS):
    for v, label, color, ls in ARMS:
        c = []
        for seed in SEEDS:
            t = pd.read_csv(RAW / f"{v}_{env}_s{seed}" / "train.csv")
            c.append(t.groupby((t.global_step - 1) // BIN * BIN + BIN).episodic_return.mean().reindex(steps).interpolate(limit_direction="both"))
        c = np.array(c)
        lo, hi = np.percentile(c[rng.integers(0, len(c), (2000, len(c)))].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(steps / 1e6, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(steps / 1e6, c.mean(0), color=color, ls=ls, lw=1.4 if v == "k0_n0_Z" else 1.2, label=label)
    ax.set_title(env[:-3], fontsize=7.5, color=INK, loc="left"), ax.set_xlim(0, 1), ax.set_xticks([0, 0.5, 1]), ax.set_xlabel("Million steps")
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(axis="y", style="plain"), ax.tick_params(axis="y", labelsize=7)
axes[0].set_ylabel("Episode return")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7, handlelength=2.6, columnspacing=2.0)
fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.185, wspace=0.36)
fig.savefig(ROOT / "figures/curves_main.pdf"), fig.savefig(ROOT / "figures/curves_main.png", dpi=200)
