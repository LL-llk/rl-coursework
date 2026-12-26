import json
from pathlib import Path

import numpy as np
import torch

ROOT, out = Path(__file__).resolve().parents[1], {}
for env in ("HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "Reacher-v4", "Swimmer-v4", "Walker2d-v4"):
    var = []
    for s in range(10):
        o = torch.load(ROOT / f"results/raw/delay_main/k0_plain_{env}_s{s}/model.pt", weights_only=False)["obs_stat"]
        var.append(o["sumsq"] / o["count"] - (o["sum"] / o["count"]) ** 2)
    out[env] = [float(f"{x:.4g}") for x in np.sqrt(np.maximum(np.mean(var, 0), 0))]
(ROOT / "configs/obs_std.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
