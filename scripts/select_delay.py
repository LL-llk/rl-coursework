import csv
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results/raw"


def last100(d):
    assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
    with open(d / "train.csv") as f:
        return np.mean([float(r["episodic_return"]) for r in csv.DictReader(f)][-100:])


rnd = {}
with open(RAW / "random_policy_raw.csv") as f:
    for r in csv.DictReader(f):
        rnd.setdefault(r["env"], []).append(float(r["episodic_return"]))
rnd = {k: np.mean(v) for k, v in rnd.items()}
cfg = yaml.safe_load((ROOT / "configs/delay_tune.yaml").read_text())
one = {e: np.mean([last100(RAW / f"delay_main/k0_plain_{e}_s{s}") for s in range(10)]) for e in cfg["envs"]}
score = {v: np.mean([(last100(RAW / f"delay_tune/{v}_{e}_s{s}") - rnd[e]) / (one[e] - rnd[e]) for e in cfg["envs"] for s in cfg["seeds"]])
         for v in cfg["variants"]}
out = {}
for budget, tag in ((1_000_000, "1M"), (3_000_000, "3M")):
    names = [v for v, o in cfg["variants"].items() if o.get("total_timesteps", 1_000_000) == budget]
    for v in sorted(names, key=lambda v: -score[v]):
        print(f"{tag} {score[v]:7.3f}  {v}")
    best = lambda *arms: max((v for v in names if v.split("_")[1] in arms), key=score.get)
    pick = {"Z": best("z"), "P": best("p"), "H": best("h", "h0")}
    pick["pH"] = pick["H"].split("_")[0] + "_p"
    if pick["pH"] == pick["P"]:
        del pick["pH"]
    for role, v in pick.items():
        print(f"{tag} selected {role}: {v}")
        out[f"{role}_{tag}"] = cfg["variants"][v]
cfg.update(seeds=list(range(10, 20)), variants=out)
(ROOT / "configs/delay_confirm.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
