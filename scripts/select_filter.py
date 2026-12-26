import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "results/processed/dev/filter_dev.csv")
t = t[t.group == "filter_dev"].set_index("variant")
cfg = yaml.safe_load((ROOT / "configs/filter_dev.yaml").read_text())
names = [v[3:] for v in cfg["variants"] if v.startswith("n0_")]
out = pd.DataFrame({f"{m}_{n}": [t.loc[f"{n}_{v}", m] for v in names] for m in ("last100", "eval") for n in ("n0", "n10")}, index=names)
out["mean_train"] = (out.last100_n0 + out.last100_n10) / 2
out["mean_eval"] = (out.eval_n0 + out.eval_n10) / 2
out["model_steps"] = [cfg["variants"][f"n0_{v}"].get("model_steps", 200) if "pi_input" in cfg["variants"][f"n0_{v}"] else 0 for v in names]


def seconds(v):
    runs = [ROOT / f"results/raw/filter_dev/{n}_{v}_{e}_s{s}/meta.json" for n in ("n0", "n10") for e in cfg["envs"] for s in cfg["seeds"]]
    return sum(json.loads(p.read_text())["wall_seconds"] for p in runs) / len(runs)


out["seconds_per_run"] = [seconds(v) for v in names]
filters = out[[v.startswith("F") for v in names]]
best = filters.mean_train.idxmax()
cheaper = filters[(filters.model_steps < filters.model_steps[best]) & (filters.mean_train >= filters.mean_train[best] - 0.02)]
F = cheaper.mean_train.idxmax() if len(cheaper) else best
aug = out.loc[["Aug", "Aug1"]].mean_train.idxmax()
out.to_csv(ROOT / "results/processed/dev/filter_selection.csv", index_label="variant")
print(out.sort_values("mean_train", ascending=False).round(3).to_string())
print(f"best filter: {best}; F = {F}; Aug = {aug}")
