import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results/raw/traces", ROOT / "results/processed/traces", ROOT / "figures"
STD = json.loads((ROOT / "configs/obs_std.json").read_text())
ENVS = ("InvertedDoublePendulum-v4", "Hopper-v4", "Walker2d-v4")
ARMS = {"P": ("No history (P)", "#e34948"), "H": ("Actions as inputs (H)", "#2a78d6"), "M": ("Predictor (M)", "#1baf7a"),
        "Mema": ("M, averaged weights", "#eda100"), "F": ("Filtered predictor (F)", "#7a2f86")}
SEEDS = range(40, 50)
EXAMPLE_SEED, DIM = 40, 2

rows = []
for env in ENVS:
    s = np.array(STD[env])
    for arm in ARMS:
        for seed in SEEDS:
            d = np.load(RAW / f"k4_n0_{arm}_{env}_s{seed}.npz")
            err = np.sqrt((((d["seen"] - d["now"]) / s) ** 2).mean(1))
            rows.append((env, arm, seed, err.mean(), len(err), d["reward"].sum()))
df = pd.DataFrame(rows, columns=["env", "arm", "seed", "seen_error", "length", "return"])
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "seen_error.csv", index=False)
summary = df.groupby(["env", "arm"], sort=False)[["seen_error", "length"]].agg(["mean", "median"])
summary.to_csv(OUT / "seen_error_summary.csv")
print(summary.round(3).to_string())

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def clean(ax):
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)


fig = plt.figure(figsize=(7.16, 2.9))
gs = fig.add_gridspec(len(ARMS), 2, width_ratios=(1.45, 1), wspace=0.33, hspace=0.25)
env, T = "InvertedDoublePendulum-v4", 120
for i, (arm, (label, color)) in enumerate(ARMS.items()):
    ax = fig.add_subplot(gs[i, 0])
    d = np.load(RAW / f"k4_n0_{arm}_{env}_s{EXAMPLE_SEED}.npz")
    t = np.arange(min(len(d["now"]), T))
    ax.plot(t, d["now"][: len(t), DIM], color=MUTED, lw=1.0, label="True current value")
    ax.plot(t, d["seen"][: len(t), DIM], color=color, lw=1.2, ls="--", label="Seen by the policy")
    if len(d["now"]) < T:
        ax.axvline(len(d["now"]) - 1, color=INK, lw=0.8, ls=":")
    ax.set_xlim(0, T), ax.set_ylim(-0.6, 0.6), clean(ax)
    ax.text(0.99, 0.92, label, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK)
    if i < len(ARMS) - 1:
        ax.set_xticklabels([])
    if i == 0:
        ax.set_title("(a) InvertedDoublePendulum, seed 40: sin of the upper hinge angle", fontsize=7.5, color=INK, loc="left")
        ax.legend(loc="lower left", bbox_to_anchor=(0.2, -0.05), frameon=False, fontsize=6.5, ncol=2, handlelength=2)
ax.set_xlabel("Step of the evaluation episode (dotted line: the pendulum falls)")

ax = fig.add_subplot(gs[:, 1])
x = np.arange(len(ENVS))
for j, (arm, (label, color)) in enumerate(ARMS.items()):
    g = df[df.arm == arm].groupby("env").seen_error
    y = np.array([g.median()[e] for e in ENVS])
    lo, hi = np.array([g.quantile(0.25)[e] for e in ENVS]), np.array([g.quantile(0.75)[e] for e in ENVS])
    ax.errorbar(x + (j - 2) * 0.13, y, yerr=[y - lo, hi - y], fmt="o", ms=3.5, lw=1.1, color=color, label=label)
ax.set_yscale("log"), ax.set_ylim(0.0012, 2), ax.set_xticks(x, ["InvDoublePend.", "Hopper", "Walker2d"], color=INK), clean(ax)
ax.set_ylabel("Error of what the policy sees\n(RMS, in observation std)")
ax.set_title("(b) Median and quartiles over seeds 40–49", fontsize=7.5, color=INK, loc="left")
ax.legend(loc="lower center", frameon=False, fontsize=7, handlelength=0.8, handletextpad=0.4, ncol=2, columnspacing=0.6, borderaxespad=0.2)
fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.14)
fig.savefig(FIG / "traces_idp.pdf"), fig.savefig(FIG / "traces_idp.png", dpi=200)
