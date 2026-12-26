import itertools
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "results/raw", ROOT / "results/processed/sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
ENVS = ["HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "Reacher-v4", "Swimmer-v4", "Walker2d-v4"]
CHANGES = [("", "main setup"), ("_eps8", "Adam epsilon 1e-8"), ("_vfclip", "clipped value loss"), ("_july", "both (July 2017 code)"),
           ("_anneal", "linear annealing")]
SEEDS = range(6)
rng = np.random.default_rng(0)

main = pd.read_csv(ROOT / "results/processed/openai_012345/mujoco_last100.csv")
table = pd.read_csv(ROOT / "results/processed/openai_012345/table1.csv", index_col=0)
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
hi = main[main.setting.isin(table.index)].groupby(["setting", "env"]).last100.mean().groupby("env").max()


def boot(m):
    idx = rng.integers(0, m.shape[1], (10_000, *m.shape))
    return np.percentile(np.take_along_axis(m[None].repeat(10_000, 0), idx, 2).mean((1, 2)), [2.5, 97.5])


runs = []
for base, (suffix, label) in itertools.product(["none", "clip_0.2"], CHANGES):
    group = "openai_sensitivity" if suffix else "openai_table1"
    for env, seed in itertools.product(ENVS, SEEDS):
        d = RAW / group / f"{base}{suffix}_{env}_s{seed}"
        assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
        ret = pd.read_csv(d / "train.csv").episodic_return
        assert np.isfinite(ret).all(), d
        kl = np.array([float(x) for x in re.findall(r"kl=(\S+)", (d / "stdout.log").read_text())])
        runs.append((base, label, env, seed, ret.tail(100).mean(), np.nanmedian(kl)))
runs = pd.DataFrame(runs, columns=["objective", "change", "env", "seed", "last100", "median_kl"])
runs["score"] = (runs.last100 - runs.env.map(lo)) / (runs.env.map(hi) - runs.env.map(lo))
runs.to_csv(OUT / "runs.csv", index=False)
rows = []
for (o, c), g in runs.groupby(["objective", "change"], sort=False):
    m = g.pivot(index="env", columns="seed", values="score")
    three = [m[list(s)].to_numpy().mean() for s in itertools.combinations(SEEDS, 3)]
    rows.append((o, c, m.to_numpy().mean(), *boot(m.to_numpy()), np.median(m), (m < 0).to_numpy().sum(), min(three), max(three),
                 m.drop("Reacher-v4").to_numpy().mean(),
                 *m.mean(axis=1)[ENVS], g.median_kl.median()))
summary = pd.DataFrame(rows, columns=["objective", "change", "score", "ci_lo", "ci_hi", "median_run", "runs_below_0", "min_of_3seed",
                                      "max_of_3seed", "without_Reacher", *ENVS, "median_kl"])
summary.to_csv(OUT / "summary.csv", index=False)
print(summary.round(2).to_string())
print(runs[(runs.env == "HalfCheetah-v4") & (runs.objective == "none")].pivot(index="change", columns="seed", values="last100").round(0))
print(runs[(runs.env == "Reacher-v4") & (runs.objective == "none")].pivot(index="change", columns="seed", values="last100").round(0))

INK, MUTED, GRID, BLUE, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#e34948"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "pdf.fonttype": 42})


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()


NAMES = {"none": "No clipping or penalty", "clip_": "Clipping, ε = ", "klada_": "Adaptive KL, target ", "klfix_": "Fixed KL, β = "}
labels = [next(v + s[len(k):] if k != "none" else v for k, v in NAMES.items() if s.startswith(k)) for s in table.index]
y = np.arange(len(table))
fig, ax = plt.subplots(figsize=(3.5, 2.9))
score = table.gaussian_raw_bestmean
ax.errorbar(score, y, xerr=[score - table.ci_lo, table.ci_hi - score], fmt="o", ms=4, color=BLUE, lw=1.2, label="Ours, 6 seeds, 95% interval")
ax.plot(table.paper, y, "D", ms=4, mfc="white", mec=RED, mew=1.2, label="Paper, 3 seeds")
ax.set_yticks(y, labels)
ax.set_xlabel("Average normalised score")
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, frameon=False, fontsize=7, handletextpad=0.4, columnspacing=1)
fig.tight_layout()
fig.savefig(ROOT / "figures/table1_vs_paper.pdf"), fig.savefig(ROOT / "figures/table1_vs_paper.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.9), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
s = summary[summary.objective == "none"].reset_index()
axes[0].errorbar(s.score, s.index, xerr=[s.score - s.ci_lo, s.ci_hi - s.score], fmt="o", ms=4, color=BLUE, lw=1.2)
axes[0].axvline(-0.39, color=RED, lw=1.2, ls="--")
axes[0].text(-0.39, -0.75, "paper", color=MUTED, fontsize=7, ha="center")
axes[0].set_yticks(s.index, s.change)
axes[0].set_xlabel("Average normalised score, 6 seeds, 95% interval")
hc = runs[(runs.objective == "none") & (runs.env == "HalfCheetah-v4")]
axes[1].plot(hc.last100, hc.change.map({c: i for i, c in enumerate(s.change)}), "o", ms=4, color=BLUE, alpha=0.6, mec="none")
axes[1].axvline(lo["HalfCheetah-v4"], color=MUTED, lw=1, ls=":")
axes[1].text(lo["HalfCheetah-v4"], -0.75, "untrained policy", color=MUTED, fontsize=7, ha="center")
axes[1].set_xlabel("HalfCheetah return of each seed")
style(axes[0])
axes[1].grid(axis="x", color=GRID, lw=0.5)
axes[1].spines[["top", "right", "left"]].set_visible(False)
axes[1].tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(ROOT / "figures/sensitivity_none.pdf"), fig.savefig(ROOT / "figures/sensitivity_none.png", dpi=200)
