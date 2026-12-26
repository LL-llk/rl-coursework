import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "results/raw", ROOT / "results/processed"
OUT = PROC / "followup_k"
OUT.mkdir(parents=True, exist_ok=True)
B = 10_000
ci = lambda b: np.percentile(b, [2.5, 97.5])
ENVS = ["HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "Reacher-v4", "Swimmer-v4", "Walker2d-v4"]
SEEDS = range(40, 50)
NEW = ["k2_n0_Mema", "k8_n0_Mema", "k2_n0_Direct", "k8_n0_Direct"]
OLD = [f"k{k}_n0_{a}" for k in (2, 8) for a in "PHMF"]


def final(d):
    meta = json.loads((d / "meta.json").read_text())
    assert meta["status"] == "finished", d
    train, ev = pd.read_csv(d / "train.csv").episodic_return, pd.read_csv(d / "eval.csv").episodic_return
    assert np.isfinite(train).all() and len(train) >= 100 and len(ev) == 20, d
    return train.tail(100).mean(), ev.mean(), meta["wall_seconds"]


rows = [(v, e, s, *final(RAW / g / f"{v}_{e}_s{s}")) for g, vs in (("followup_k", NEW), ("filter_test", OLD)) for v in vs for e in ENVS for s in SEEDS]
runs = pd.DataFrame(rows, columns=["variant", "env", "seed", "last100", "eval", "wall_seconds"])
runs.to_csv(OUT / "runs.csv", index=False)
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()[:, None]
old = pd.read_csv(PROC / "delay/runs.csv")
summary, comp = [], []
for m in ("last100", "eval"):
    table = lambda d: d.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy()
    hi = table(old[old.variant == "k0_plain"]).mean(1, keepdims=True)
    s = {v: (table(g) - lo) / (hi - lo) for v, g in runs.groupby("variant")}
    names = NEW + OLD
    b = {v: np.take_along_axis(s[v][None].repeat(B, 0), np.random.default_rng(100 + i).integers(0, 10, (B, *s[v].shape)), 2).mean(2) for i, v in enumerate(names)}
    summary += [{"measure": m, "variant": v, "mean": s[v].mean(), **dict(zip(("lo", "hi"), ci(b[v].mean(1)))), **dict(zip(ENVS, s[v].mean(1))),
                 "seconds": runs[runs.variant == v].wall_seconds.mean()} for v in names]
    for k in (2, 8):
        for x, y in [("Mema", "M"), ("F", "Mema"), ("Direct", "M"), ("F", "Direct"), ("Mema", "H"), ("Direct", "H"), ("Mema", "Direct")]:
            a, c = f"k{k}_n0_{x}", f"k{k}_n0_{y}"
            comp.append({"measure": m, "a": a, "b": c, "a_minus_b": s[a].mean() - s[c].mean(), **dict(zip(("lo", "hi"), ci((b[a] - b[c]).mean(1))))})
summary, comp = pd.DataFrame(summary), pd.DataFrame(comp)
summary.to_csv(OUT / "summary.csv", index=False), comp.to_csv(OUT / "comparisons.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(summary.round(2).to_string(), "\n", comp.round(3).to_string())
c = comp[comp.measure == "last100"].set_index(["a", "b"])
print("K1", bool(c.lo["k8_n0_Mema", "k8_n0_M"] > 0), "K2", bool(abs(c.a_minus_b["k8_n0_F", "k8_n0_Mema"]) <= 0.05), "K3", bool(c.hi["k2_n0_Mema", "k2_n0_M"] >= 0))
