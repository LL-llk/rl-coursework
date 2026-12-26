import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETUP = sys.argv[1] if len(sys.argv) > 1 else "cleanrl"
SEEDS = [int(c) for c in (sys.argv[2] if len(sys.argv) > 2 else "012")]
TAG = f"{SETUP}_{''.join(map(str, SEEDS))}"
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed" / TAG, ROOT / "figures"
ENVS = ["HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4",
        "Reacher-v4", "Swimmer-v4", "Walker2d-v4"]
PAPER = {"none": -0.39, "clip_0.1": 0.76, "clip_0.2": 0.82, "clip_0.3": 0.70,
         "klada_0.003": 0.68, "klada_0.01": 0.74, "klada_0.03": 0.71,
         "klfix_0.3": 0.62, "klfix_1": 0.71, "klfix_3": 0.72, "klfix_10": 0.69}
FIG3 = [("clip_0.2", "PPO (clip)", "#2a78d6", "-"), ("trpo", "TRPO", "#e34948", "--"),
        ("a2c", "A2C", "#1baf7a", "-."), ("vpg", "Vanilla PG, adaptive", "#eda100", ":"),
        ("cem", "CEM", "#7a2f86", (0, (5, 1, 1, 1, 1, 1)))]
BIN = 20_000
OAI = SETUP == "openai"
if OAI:
    FIG3.insert(3, ("a2c_tr", "A2C + Trust Region", "#0b5d3b", (0, (3, 1, 1, 1))))
    FIG3.append(("trpo_fixedstd", "TRPO, log-std frozen", "#52514e", (0, (1, 1))))
TABLE_ONLY = ["cem_b200"] if OAI else []
TABLE_GROUP = "openai_table1" if OAI else "paper_mujoco"
FIG3_GROUP = "openai_fig3" if OAI else "paper_fig3"


def load(group, setting):
    for env in ENVS:
        for seed in SEEDS:
            d = RAW / group / f"{setting}_{env}_s{seed}"
            meta = json.loads((d / "meta.json").read_text())
            df = pd.read_csv(d / "train.csv")
            problems = []
            if meta["status"] != "finished":
                problems.append("status " + meta["status"])
            if not np.isfinite(df.to_numpy(float)).all():
                problems.append("non-finite values")
            if df.global_step.max() < 990_000:
                problems.append(f"last episode at {df.global_step.max()}")
            if len(df) < 100:
                problems.append(f"only {len(df)} episodes")
            if problems:
                print("CHECK", d.name, problems)
            yield env, seed, df


rows, curves = [], []
for group, names in [(TABLE_GROUP, list(PAPER))] + [(FIG3_GROUP, [f[0] for f in FIG3[1:]] + TABLE_ONLY)]:
    for name in names:
        for env, seed, df in load(group, name):
            rows.append((name, env, seed, df.episodic_return.tail(100).mean(), len(df)))
            if name in [f[0] for f in FIG3]:
                b = df[df.global_step <= 1_000_000]
                g = b.groupby(((b.global_step - 1) // BIN + 1) * BIN).episodic_return.mean()
                curves += [(name, env, seed, s, v) for s, v in g.items()]
runs = pd.DataFrame(rows, columns=["setting", "env", "seed", "last100", "episodes"])
curves = pd.DataFrame(curves, columns=["setting", "env", "seed", "step", "ret"])
OUT.mkdir(parents=True, exist_ok=True)
runs.to_csv(OUT / "mujoco_last100.csv", index=False)
curves.to_csv(OUT / "fig3_curves.csv", index=False)

rnd = pd.concat([pd.read_csv(f) for f in RAW.glob("random_policy*.csv")]).groupby(["policy", "env"]).episodic_return.mean()
t1 = runs[runs.setting.isin(PAPER)]
table = pd.DataFrame({"paper": PAPER})
per_env = {}
MAIN = ("gaussian_raw" if OAI else "uniform") + "_bestmean"
for policy in (["gaussian_raw", "uniform"] if OAI else ["uniform", "gaussian"]):
    for best_kind in ["mean", "run"]:
        src = t1.groupby(["env", "setting"]).last100.mean() if best_kind == "mean" else t1.set_index("env").last100
        best = src.groupby("env").max()
        lo = t1.env.map(rnd[policy])
        score = (t1.last100 - lo) / (t1.env.map(best) - lo)
        col = f"{policy}_best{best_kind}"
        table[col] = score.groupby(t1.setting).mean()
        per_env[col] = score
rng = np.random.default_rng(0)
main = t1.assign(score=per_env[MAIN])
for name in PAPER:
    m = main[main.setting == name].pivot(index="env", columns="seed", values="score").to_numpy()
    idx = rng.integers(0, len(SEEDS), (10_000, *m.shape))
    b = np.take_along_axis(m[None].repeat(10_000, 0), idx, 2).mean((1, 2))
    table.loc[name, ["ci_lo", "ci_hi"]] = np.percentile(b, [2.5, 97.5])
table.to_csv(OUT / "table1.csv", index_label="setting")
pe = main.pivot_table(index="setting", columns="env", values="score").loc[list(PAPER)]
pe.to_csv(OUT / "table1_per_env.csv")
f3 = runs[runs.setting.isin([f[0] for f in FIG3] + TABLE_ONLY)].groupby(["env", "setting"]).last100.agg(["mean", "min", "max"])
f3.to_csv(OUT / "fig3_final.csv")

pd.set_option("display.width", 250, "display.max_columns", 30)
print(table.round(2))
print("Spearman with paper:\n", table.rank().corr()["paper"].round(2))
print(pe.round(2))
print(f3["mean"].unstack().round(1), "\n", rnd.unstack(0).round(1))
print(runs[runs.setting.isin([f[0] for f in FIG3])].pivot_table(index=["setting", "env"], columns="seed", values="last100").round(0))

plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.6))
for ax, env in zip(axes.flat, ENVS):
    for name, label, color, ls in FIG3:
        p = curves[(curves.setting == name) & (curves.env == env)].pivot(index="step", columns="seed", values="ret")
        x = p.index / 1e6
        ax.fill_between(x, p.min(axis=1), p.max(axis=1), color=color, alpha=0.15, lw=0)
        ax.plot(x, p.mean(axis=1), color=color, ls=ls, lw=1.4, label=label)
    ax.set_title(env, fontsize=7, color="#0b0b0b")
    ax.grid(color="#e1e0d9", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
axes[1, 0].set_ylabel("Episode return")
axes[0, 0].set_ylabel("Episode return")
for ax in axes[1, :3]:
    ax.set_xlabel("Million steps")
axes[0, 3].set_xlabel("Million steps")
axes[1, 0].set_ylim(-120, 0)
h, l = axes[0, 0].get_legend_handles_labels()
axes[1, 3].axis("off")
axes[1, 3].legend(h, l, loc="center", frameon=False, fontsize=8, handlelength=3)
fig.tight_layout()
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / f"fig3_{TAG}.pdf")
fig.savefig(FIG / f"fig3_{TAG}.png", dpi=200)
