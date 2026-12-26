import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "results/raw", ROOT / "results/processed/bpql"
OUT.mkdir(parents=True, exist_ok=True)
B = 10_000
ppo = pd.read_csv(ROOT / "results/processed/filter/runs.csv")
ENVS, SEEDS = sorted(ppo.env.unique()), sorted(ppo.seed.unique())
rows = []
for v in ("SAC_k0", "BPQL_k4"):
    for env in ENVS:
        for seed in SEEDS:
            d = RAW / "sac_bpql" / f"{v}_{env}_s{seed}"
            meta = json.loads((d / "meta.json").read_text())
            train, ev = pd.read_csv(d / "train.csv").episodic_return, pd.read_csv(d / "eval.csv").episodic_return
            assert meta["status"] == "finished" and np.isfinite(train).all() and len(train) >= 100 and len(ev) == 20, d
            rows.append((v, env, seed, train.tail(100).mean(), ev.mean(), meta["wall_seconds"]))
runs = pd.concat([pd.DataFrame(rows, columns=ppo.columns), ppo[ppo.variant.isin(["k0_n0_Z", "k4_n0_P", "k4_n0_H", "k4_n0_M", "k4_n0_Mema", "k4_n0_F"])]])
runs.to_csv(OUT / "runs.csv", index=False)
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()[:, None]
kept, returns = [], []
for m in ("last100", "eval"):
    x = {v: g.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy() for v, g in runs.groupby("variant")}
    b = {v: np.take_along_axis(a[None].repeat(B, 0), np.random.default_rng(i).integers(0, a.shape[1], (B, *a.shape)), 2).mean(2) for i, (v, a) in enumerate(x.items())}
    returns += [{"measure": m, "variant": v, **dict(zip(ENVS, a.mean(1)))} for v, a in x.items()]
    for v in x:
        z = {"BPQL_k4": "SAC_k0", "SAC_k0": None, "k0_n0_Z": None}.get(v, "k0_n0_Z")
        if z:
            r, rb = (x[v].mean(1) - lo[:, 0]) / (x[z].mean(1) - lo[:, 0]), (b[v] - lo[:, 0]) / (b[z] - lo[:, 0])
            kept.append({"measure": m, "variant": v, "kept": r.mean(), **dict(zip(("lo", "hi"), np.percentile(rb.mean(1), [2.5, 97.5]))), **dict(zip(ENVS, r))})
kept, returns = pd.DataFrame(kept), pd.DataFrame(returns)
kept.to_csv(OUT / "kept.csv", index=False), returns.to_csv(OUT / "returns.csv", index=False)
runs.groupby("variant").wall_seconds.mean().to_csv(OUT / "time.csv")
pd.set_option("display.width", 250, "display.max_columns", 40)
print(kept.round(2).to_string(), "\n", returns.round(0).to_string(), "\n", runs.groupby("variant").wall_seconds.mean().round(0).to_string())
