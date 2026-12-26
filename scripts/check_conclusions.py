import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
runs = pd.read_csv(ROOT / "results/processed/openai_012345/mujoco_last100.csv")
rnd = pd.read_csv(ROOT / "results/raw/random_policy_raw.csv").groupby("env").episodic_return.mean()
rng = np.random.default_rng(0)
piv = runs.pivot_table(index=["setting", "env"], columns="seed", values="last100")
envs = list(piv.loc["none"].index)
table1 = [s for s in piv.index.get_level_values(0).unique() if s.startswith(("none", "clip", "kl"))]
best = piv.loc[table1].mean(axis=1).groupby("env").max()


def score(s):
    return piv.loc[s].sub(rnd[envs], axis=0).div((best - rnd)[envs], axis=0)


print("== 'none', raw returns per seed; untrained policy in last column")
print(piv.loc["none"].assign(untrained=rnd).round(0))
n = score("none")
print("mean", n.to_numpy().mean().round(2), "| without Reacher", n.drop("Reacher-v4").to_numpy().mean().round(2),
      "| median over 42 runs", np.median(n).round(2), "| runs below 0:", int((n < 0).to_numpy().sum()))
print("every choice of 3 seeds out of 6:", sorted(n[list(c)].to_numpy().mean().round(2) for c in itertools.combinations(range(6), 3)))

print("== clip 0.2 minus other settings, bootstrap over seeds within task (95%)")
a = score("clip_0.2").to_numpy()
for s in table1:
    if s in ("clip_0.2", "none"):
        continue
    b = score(s).to_numpy()
    i, j = rng.integers(0, 6, (2, 10_000, *a.shape))
    d = np.take_along_axis(a[None].repeat(10_000, 0), i, 2).mean((1, 2)) - np.take_along_axis(b[None].repeat(10_000, 0), j, 2).mean((1, 2))
    print(f"{s:12s} {a.mean() - b.mean():5.2f}  [{np.percentile(d, 2.5):5.2f}, {np.percentile(d, 97.5):5.2f}]")

print("== clip 0.2 against each Figure 3 method: mean difference, and share of 36 seed pairs PPO wins")
for s in ["trpo", "trpo_fixedstd", "a2c", "a2c_tr", "vpg", "cem", "cem_b200"]:
    for e in envs:
        x, y = piv.loc[("clip_0.2", e)].to_numpy(), piv.loc[(s, e)].to_numpy()
        print(f"{s:14s} {e:26s} {x.mean() - y.mean():9.1f}  {(x[:, None] > y[None]).mean():.2f}")

print("== tuning score of A2C and CEM per task (untrained = 0, PPO = 1), and the average without Swimmer")
ppo = piv.loc["clip_0.2"][[0, 1, 2]].mean(axis=1)
for algo in ["a2c", "a2ctr", "cem"]:
    cfg = yaml.safe_load((ROOT / f"configs/openai_tune_{algo}.yaml").read_text())
    t = {v: {e: np.mean([pd.read_csv(ROOT / f"results/raw/openai_tune/{v}_{e}_s{s}/train.csv").episodic_return.tail(100).mean()
                         for s in cfg["seeds"]]) for e in envs} for v in cfg["variants"]}
    t = (pd.DataFrame(t).T - rnd) / (ppo - rnd)
    t = t.assign(all=t.mean(axis=1), no_swimmer=t.drop(columns="Swimmer-v4").mean(axis=1)).sort_values("all", ascending=False)
    print(t.round(2).to_string())
