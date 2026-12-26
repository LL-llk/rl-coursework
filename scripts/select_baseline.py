import csv
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results/raw"


def last100(d):
    with open(d / "train.csv") as f:
        return np.mean([float(r["episodic_return"]) for r in csv.DictReader(f)][-100:])


rnd = {}
with open(RAW / "random_policy_raw.csv") as f:
    for r in csv.DictReader(f):
        rnd.setdefault(r["env"], []).append(float(r["episodic_return"]))
rnd = {k: np.mean(v) for k, v in rnd.items()}
out = None
for algo, key in (("a2c", "a2c"), ("a2c_tr", "a2ctr"), ("cem", "cem"), ("cem_b200", "cem")):
    cfg = yaml.safe_load((ROOT / f"configs/openai_tune_{key}.yaml").read_text())
    if algo == "cem_b200":
        cfg["variants"] = {v: x for v, x in cfg["variants"].items() if x["batch_size"] == 200}
    ppo = {e: np.mean([last100(RAW / f"openai_table1/clip_0.2_{e}_s{s}") for s in range(3)]) for e in cfg["envs"]}
    score = {
        v: np.mean([(last100(RAW / f"openai_tune/{v}_{e}_s{s}") - rnd[e]) / (ppo[e] - rnd[e]) for e in cfg["envs"] for s in cfg["seeds"]])
        for v in cfg["variants"]
    }
    for v, x in sorted(score.items(), key=lambda kv: -kv[1]):
        print(f"{algo:9s}{x:8.3f}  {v}")
    best = max(score, key=score.get)
    out = out or {"script": cfg["script"], "name_format": cfg["name_format"], "envs": cfg["envs"], "seeds": [0, 1, 2], "args": {}, "variants": {}}
    out["variants"][algo] = {**cfg["args"], **cfg["variants"][best]}
(ROOT / "configs/openai_a2c_cem.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
