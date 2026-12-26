import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
rows = []


def add(group, v, env, seed):
    d = RAW / group / f"{v}_{env}_s{seed}"
    assert '"status": "finished"' in (d / "meta.json").read_text(), d
    rows.append((group, v, env, seed, pd.read_csv(d / "train.csv").episodic_return.tail(100).mean(), pd.read_csv(d / "eval.csv").episodic_return.mean()))


for env in lo.index.intersection(yaml.safe_load((ROOT / "configs/delay_tune.yaml").read_text())["envs"]):
    for seed in range(10):
        add("delay_main", "k0_plain", env, seed)
for group in sys.argv[1:]:
    cfg = yaml.safe_load((ROOT / f"configs/{group}.yaml").read_text())
    for v in cfg["variants"]:
        for env in cfg["envs"]:
            for seed in cfg["seeds"]:
                add(group, v, env, seed)
r = pd.DataFrame(rows, columns=["group", "variant", "env", "seed", "last100", "eval"])
for m in ("last100", "eval"):
    hi = r[r.group == "delay_main"].groupby("env")[m].mean()
    r[m] = (r[m] - r.env.map(lo)) / (r.env.map(hi) - r.env.map(lo))
t = r.groupby(["group", "variant"])[["last100", "eval"]].mean()
t = t.join(r.pivot_table(index=["group", "variant"], columns="env", values="last100"))
t.columns = [c.replace("-v4", "").replace("Inverted", "Inv") for c in t.columns]
out = ROOT / "results/processed/dev"
out.mkdir(parents=True, exist_ok=True)
t.to_csv(out / f"{'_'.join(sys.argv[1:])}.csv")
print(t.sort_values(["group", "last100"], ascending=[True, False]).round(2).to_string())
