from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/processed"
B, CONF = 10_000, "Z_1M_"
new = pd.read_csv(P / "predict/runs.csv")
old = pd.read_csv(P / "delay/runs.csv")
ENVS = sorted(new.env.unique())
lo = pd.read_csv(ROOT / "results/raw/random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()[:, None]


def conf_z():
    rows = []
    for d in (ROOT / "results/raw/delay_confirm").glob("*"):
        if not (d / "meta.json").exists() or not d.name.startswith(CONF):
            continue
        env, seed = d.name[len(CONF):].rsplit("_s", 1)
        rows.append((env, int(seed), pd.read_csv(d / "train.csv").episodic_return.tail(100).mean(), pd.read_csv(d / "eval.csv").episodic_return.mean()))
    return pd.DataFrame(rows, columns=["env", "seed", "last100", "eval"])


z10 = conf_z()
assert len(z10) == 70
rng = np.random.default_rng(0)
out, loo = [], []
for m in ("last100", "eval"):
    t = lambda d: d.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy()
    z0, z1, z2 = t(old[old.variant == "k0_plain"]), t(z10), t(new[new.variant == "k0_Z"])
    hi = z0.mean(1, keepdims=True)
    s = lambda x: (x - lo) / (hi - lo)
    boot = lambda x: np.take_along_axis(x[None].repeat(B, 0), rng.integers(0, x.shape[1], (B, *x.shape)), 2).mean(2)
    refs = {"seeds 20-29 (planned)": s(z2), "seeds 0-9": s(z0), "seeds 10-19": s(z1), "all 30 seeds": s(np.hstack([z0, z1, z2]))}
    bz = {n: boot(z) for n, z in refs.items()}
    for k in (2, 4, 8):
        p = s(t(new[new.variant == f"k{k}_P"]))
        bp = boot(p)
        for arm in ("H", "M"):
            a = s(t(new[new.variant == f"k{k}_{arm}"]))
            ba = boot(a)
            for n, z in refs.items():
                r = (ba.mean(1) - bp.mean(1)) / (bz[n].mean(1) - bp.mean(1))
                g = bz[n].mean(1) - ba.mean(1)
                out.append((m, k, arm, n, z.mean(), a.mean(), (a.mean() - p.mean()) / (z.mean() - p.mean()), *np.percentile(r, [2.5, 97.5]), z.mean() - a.mean(), *np.percentile(g, [2.5, 97.5])))
            if k == 4 and arm == "M":
                h = s(t(new[new.variant == "k4_H"])); bh = boot(h)
                for i, e in enumerate(ENVS):
                    q = np.arange(len(ENVS)) != i
                    z = refs["all 30 seeds"]
                    loo.append((m, e, a[q].mean() - p[q].mean(), *np.percentile((ba - bp)[:, q].mean(1), [2.5, 97.5]), a[q].mean() - h[q].mean(), *np.percentile((ba - bh)[:, q].mean(1), [2.5, 97.5]),
                                (a[q].mean() - p[q].mean()) / (refs["seeds 20-29 (planned)"][q].mean() - p[q].mean()), (a[q].mean() - p[q].mean()) / (z[q].mean() - p[q].mean())))
out = pd.DataFrame(out, columns="measure k arm no_delay_runs Z arm_score recovered lo hi Z_minus_arm gap_lo gap_hi".split())
loo = pd.DataFrame(loo, columns="measure left_out M_minus_P lo hi M_minus_H h_lo h_hi recovered_planned recovered_30seeds".split())
out.to_csv(P / "predict/check_reference.csv", index=False), loo.to_csv(P / "predict/check_leave_one_out.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(2).to_string()), print(loo.round(2).to_string())
for e in ("Swimmer-v4", "Walker2d-v4", "Hopper-v4", "InvertedDoublePendulum-v4"):
    x = new[(new.env == e) & new.variant.isin(["k0_Z", "k4_P", "k4_H", "k4_M", "k4_Mpred", "k4_Mcritic"])]
    print(e, "\n", x.pivot(index="variant", columns="seed", values="last100").round(0).astype(int).to_string())
    print("no delay, seeds 0-9", np.sort(old[(old.variant == "k0_plain") & (old.env == e)].last100.to_numpy()).round(0))
