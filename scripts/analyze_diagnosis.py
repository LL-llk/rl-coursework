import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "results/raw", ROOT / "results/processed/diagnosis"
OUT.mkdir(parents=True, exist_ok=True)
main = pd.read_csv(ROOT / "results/processed/openai_012345/mujoco_last100.csv")
table1 = pd.read_csv(ROOT / "results/processed/openai_012345/table1.csv", index_col=0).index
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
hi = main[main.setting.isin(table1)].groupby(["setting", "env"]).last100.mean().groupby("env").max()
ENVS, SEEDS = list(hi.index), range(6)


def last100(group, name, env, seed):
    d = RAW / group / f"{name}_{env}_s{seed}"
    assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
    return pd.read_csv(d / "train.csv").episodic_return.tail(100).mean()


env = "HalfCheetah-v4"
hc = {}
for obj, main_name in (("none", "none"), ("clip", "clip_0.2")):
    hc[(obj, "main setup")] = [last100("openai_table1", main_name, env, s) for s in SEEDS]
    for v, label in (("mbadv", "advantages standardised per minibatch"), ("rawadv", "advantages not standardised"), ("noobsnorm", "no observation normalisation")):
        hc[(obj, label)] = [last100("openai_diagnosis", f"{obj}_{v}", env, s) for s in SEEDS]
hc = pd.DataFrame(hc, index=[f"seed{s}" for s in SEEDS]).T
hc.index.names = ["objective", "change"]
hc = hc.assign(mean=hc.mean(axis=1), median=hc.median(axis=1), below_untrained=(hc < lo[env]).sum(axis=1))
hc.to_csv(OUT / "halfcheetah.csv")

rows = [(o, c, e, s, last100(g, n, e, s)) for (o, c, g, n), e, s in itertools.product(
    [("none", "main setup", "openai_table1", "none"), ("none", "no observation normalisation", "openai_noobsnorm", "none_noobsnorm"),
     ("clip_0.2", "main setup", "openai_table1", "clip_0.2"), ("clip_0.2", "no observation normalisation", "openai_noobsnorm", "clip_0.2_noobsnorm")],
    ENVS, SEEDS)]
runs = pd.DataFrame(rows, columns=["objective", "change", "env", "seed", "last100"])
runs["score"] = (runs.last100 - runs.env.map(lo)) / (runs.env.map(hi) - runs.env.map(lo))
runs.to_csv(OUT / "noobsnorm_runs.csv", index=False)
rng, out = np.random.default_rng(0), []
for (o, c), g in runs.groupby(["objective", "change"], sort=False):
    m = g.pivot(index="env", columns="seed", values="score")
    x = m.to_numpy()
    b = np.take_along_axis(x[None].repeat(10_000, 0), rng.integers(0, 6, (10_000, *x.shape)), 2).mean((1, 2))
    three = [m[list(s)].to_numpy().mean() for s in itertools.combinations(SEEDS, 3)]
    out.append({"objective": o, "change": c, "score": x.mean(), "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5),
                "without_HalfCheetah": m.drop(env).to_numpy().mean(), "without_Reacher": m.drop("Reacher-v4").to_numpy().mean(),
                "runs_below_0": int((x < 0).sum()), "min_of_3seed": min(three), "max_of_3seed": max(three), **m.mean(axis=1)})
out = pd.DataFrame(out)
out.to_csv(OUT / "noobsnorm.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(hc.round(0).to_string(), "\nuntrained", lo[env].round(0), "\n", out.round(2).T.to_string())
print(runs[runs.change != "main setup"].pivot_table(index=["objective", "env"], columns="seed", values="last100").round(0))
