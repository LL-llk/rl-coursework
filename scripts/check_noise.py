from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/processed/robustness"
runs = pd.read_csv(OUT / "noise_runs.csv")
ENVS = sorted(runs.env.unique())
lo = pd.read_csv(ROOT / "results/raw/random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()[:, None]
old = pd.read_csv(ROOT / "results/processed/delay/runs.csv")
B, rng, rows = 100_000, np.random.default_rng(1), []
for m in ("last100", "eval"):
    hi = old[old.variant == "k0_plain"].groupby("env")[m].mean().loc[ENVS].to_numpy()[:, None]
    s = {v: (g.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy() - lo) / (hi - lo) for v, g in runs.groupby("variant")}
    for n in ("n10", "n20"):
        b = [np.stack([x[i][rng.integers(0, x.shape[1], (B, x.shape[1]))].mean(1) for i in range(len(ENVS))], 1) for x in (s[f"{n}_M"], s[f"{n}_H"])]
        d, db = s[f"{n}_M"].mean(1) - s[f"{n}_H"].mean(1), b[0] - b[1]
        for name in ["none", *ENVS]:
            q = np.array([e != name for e in ENVS])
            rows.append((m, n, "left out: " + name, d[q].mean(), *np.percentile(db[:, q].mean(1), [2.5, 97.5])))
        rows += [(m, n, "only: " + e, d[i], *np.percentile(db[:, i], [2.5, 97.5])) for i, e in enumerate(ENVS)]
t = pd.DataFrame(rows, columns="measure noise tasks M_minus_H lo hi".split())
t.to_csv(OUT / "check_noise.csv", index=False)
print(t.round(3).to_string())
