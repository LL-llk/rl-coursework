import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load((ROOT / "configs/openai_a2c_cem.yaml").read_text())
old = ROOT / "results/raw/openai_fig3_superseded"
for name, new in cfg["variants"].items():
    for env in cfg["envs"]:
        for d in (ROOT / "results/raw/openai_fig3").glob(f"{name}_{env}_s*"):
            was = yaml.safe_load((d / "config.yaml").read_text())
            if any(was.get(k, False) != v for k, v in new.items()):
                old.mkdir(exist_ok=True)
                shutil.move(d, old / d.name)
                print("superseded", d.name)
