import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed/delay", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
STEP_MS = {"HalfCheetah-v4": 50, "Hopper-v4": 8, "InvertedDoublePendulum-v4": 50, "InvertedPendulum-v4": 40, "Reacher-v4": 20, "Swimmer-v4": 40,
           "Walker2d-v4": 8}
ENVS, B = list(STEP_MS), 10_000

rows = []
for group in ("delay_main", "delay_ablation"):
    cfg = yaml.safe_load((ROOT / f"configs/{group}.yaml").read_text())
    for v in cfg["variants"]:
        for env in cfg["envs"]:
            for seed in cfg["seeds"]:
                d = RAW / group / f"{v}_{env}_s{seed}"
                assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
                train, ev = pd.read_csv(d / "train.csv"), pd.read_csv(d / "eval.csv")
                assert np.isfinite(train.episodic_return).all() and len(train) >= 100 and len(ev) == cfg["args"]["eval_episodes"], d
                rows.append((v, env, seed, train.episodic_return.tail(100).mean(), ev.episodic_return.mean()))
runs = pd.DataFrame(rows, columns=["variant", "env", "seed", "last100", "eval"])
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
score = {}
for m in ("last100", "eval"):
    hi = runs[runs.variant == "k0_plain"].groupby("env")[m].mean()
    runs[f"score_{m}"] = (runs[m] - runs.env.map(lo)) / (runs.env.map(hi) - runs.env.map(lo))
    score[m] = {v: g.pivot(index="env", columns="seed", values=f"score_{m}").loc[ENVS].to_numpy() for v, g in runs.groupby("variant")}
runs.to_csv(OUT / "runs.csv", index=False)


def boot(x, seed=0):
    idx = np.random.default_rng(seed).integers(0, x.shape[1], (B, *x.shape))
    return np.take_along_axis(x[None].repeat(B, 0), idx, 2).mean((1, 2))


ci = lambda b: np.percentile(b, [2.5, 97.5])
variants = list(dict.fromkeys(runs.variant))
bs = {m: {v: boot(score[m][v], i) for i, v in enumerate(variants)} for m in score}
table = pd.DataFrame([{"variant": v, **{f"{n}_{m}": x for m in score for n, x in
                       zip(("mean", "lo", "hi"), (score[m][v].mean(), *ci(bs[m][v])))}, **dict(zip(ENVS, score["last100"][v].mean(1)))}
                      for v in variants]).set_index("variant")
table.to_csv(OUT / "summary.csv")
raw = runs.pivot_table(index="variant", columns="env", values="last100", aggfunc=["mean", "std"]).loc[variants]
raw.to_csv(OUT / "returns.csv")


def diff(a, b, m="last100"):
    return (score[m][a].mean() - score[m][b].mean(), *ci(bs[m][a] - bs[m][b]))


pairs = [("k0_plain", f"k{k}_plain") for k in (1, 2, 4, 8)] + [(f"k{k}_act{k}", f"k{k}_plain") for k in (1, 2, 4, 8)]
pairs += [("k0_plain", f"k{k}_act{k}") for k in (1, 2, 4, 8)]
pairs += [("k4_act4", "k4_act1"), ("k4_act4", "k4_act2"), ("k4_act4", "k4_act8"), ("k4_act4", "k4_obs4"), ("k4_obs4", "k4_plain"), ("k0_act4", "k0_plain")]
comp = pd.DataFrame([(m, a, b, *diff(a, b, m)) for m in score for a, b in pairs], columns=["measure", "a", "b", "a_minus_b", "lo", "hi"])
comp.to_csv(OUT / "comparisons.csv", index=False)

rng = np.random.default_rng(1)
res = lambda x: rng.choice(x, (B, len(x))).mean(1)
pt = pd.DataFrame([(m, a, b, env, x.mean() - y.mean(), *ci(res(x) - res(y))) for m in score for a, b in pairs for env, x, y in zip(ENVS, score[m][a], score[m][b])],
                  columns=["measure", "a", "b", "env", "a_minus_b", "lo", "hi"])
pt.to_csv(OUT / "comparisons_per_task.csv", index=False)

rec = []
for m in score:
    for k in (1, 2, 4, 8):
        a, p, z = (bs[m][x] for x in (f"k{k}_act{k}", f"k{k}_plain", "k0_plain"))
        A, P, Z = (score[m][x].mean() for x in (f"k{k}_act{k}", f"k{k}_plain", "k0_plain"))
        rec.append((m, k, (A - P) / (Z - P), *ci((a - p) / (z - p))))
rec = pd.DataFrame(rec, columns=["measure", "k", "recovered", "lo", "hi"])
rec.to_csv(OUT / "recovered.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
print(table.round(2), "\n", comp.round(2).to_string(), "\n", rec.round(2), "\n", raw["mean"].round(0))
below = int((table.loc["k4_plain", ENVS].astype(float) < 1).sum())
print(f"prediction 1: k4_plain below PPO without delay on {below} of 7 tasks")

INK, MUTED, GRID, BLUE, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#e34948"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42})
K = [0, 1, 2, 4, 8]
LINES = [("No history", [f"k{k}_plain" for k in K], RED, "s", "--"),
         ("Last k actions", ["k0_plain"] + [f"k{k}_act{k}" for k in K[1:]], BLUE, "o", "-")]


def clean(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.8))
for ax, env in zip(axes.flat, [None] + ENVS):
    for label, names, color, marker, ls in LINES:
        if env is None:
            y, e = [score["last100"][v].mean() for v in names], np.array([ci(bs["last100"][v]) for v in names])
        else:
            r = [runs[(runs.variant == v) & (runs.env == env)].last100.to_numpy() for v in names]
            y = [x.mean() for x in r]
            e = np.array([ci(np.random.default_rng(0).choice(x, (B, len(x))).mean(1)) for x in r])
        ax.errorbar(K, y, yerr=[np.array(y) - e[:, 0], e[:, 1] - np.array(y)], color=color, marker=marker, ls=ls, ms=3.5, lw=1.3, label=label)
    ax.set_title("All tasks, normalised" if env is None else f"{env[:-3]}\n{STEP_MS[env]} ms per step", fontsize=6.5, color=INK)
    ax.set_xticks(K)
    clean(ax)
for ax in axes[1]:
    ax.set_xlabel("Delay k (steps)")
axes[0, 0].set_ylabel("Score"), axes[1, 0].set_ylabel("Return")
axes[0, 1].set_ylabel("Return")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "delay_main.pdf"), fig.savefig(FIG / "delay_main.png", dpi=200)

names = [("k0_plain", "No delay"), ("k0_act4", "No delay, 4 actions"), ("k4_plain", "Delay 4, no history"), ("k4_act1", "Delay 4, 1 action"),
         ("k4_act2", "Delay 4, 2 actions"), ("k4_act4", "Delay 4, 4 actions"), ("k4_act8", "Delay 4, 8 actions"), ("k4_obs4", "Delay 4, 4 past observations")]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for i, (v, _) in enumerate(names):
    y, (a, b) = score["last100"][v].mean(), ci(bs["last100"][v])
    ax.errorbar(y, i, xerr=[[y - a], [b - y]], fmt="o", ms=4, lw=1.2, color=BLUE)
ax.set_yticks(range(len(names)), [n for _, n in names], color=INK)
ax.invert_yaxis()
ax.set_xlabel("Normalised score (95% interval)")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "delay_ablation.pdf"), fig.savefig(FIG / "delay_ablation.png", dpi=200)
