import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed/robustness", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B, MEASURES = 10_000, ("last100", "eval")
ci = lambda b: np.percentile(b, [2.5, 97.5])
cfg = yaml.safe_load((ROOT / "configs/noise_test.yaml").read_text())
ENVS, SEEDS = cfg["envs"], cfg["seeds"]
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()
old = pd.read_csv(ROOT / "results/processed/delay/runs.csv")
ref = old[old.variant == "k0_plain"].groupby("env")[list(MEASURES)].mean().loc[ENVS]


def scores(df, col, m):
    x = df.pivot(index="env", columns="seed", values=col).loc[ENVS].to_numpy()
    return (x - lo[:, None]) / (ref[m].to_numpy() - lo)[:, None]


boot = lambda x, i: np.take_along_axis(x[None].repeat(B, 0), np.random.default_rng(i).integers(0, x.shape[1], (B, *x.shape)), 2).mean((1, 2))

rows = []
for v in cfg["variants"]:
    for env in ENVS:
        for seed in SEEDS:
            d = RAW / "noise_test" / f"{v}_{env}_s{seed}"
            meta = json.loads((d / "meta.json").read_text())
            assert meta["status"] == "finished", d
            train, ev = pd.read_csv(d / "train.csv"), pd.read_csv(d / "eval.csv")
            assert np.isfinite(train.episodic_return).all() and len(train) >= 100 and len(ev) == cfg["args"]["eval_episodes"], d
            rows.append((v, env, seed, train.episodic_return.tail(100).mean(), ev.episodic_return.mean(), meta["wall_seconds"]))
runs = pd.DataFrame(rows, columns=["variant", "env", "seed", *MEASURES, "wall_seconds"])
runs.to_csv(OUT / "noise_runs.csv", index=False)
summary, comp, rec, kept = [], [], [], {}
for m in MEASURES:
    s = {v: scores(g, m, m) for v, g in runs.groupby("variant")}
    b = {v: boot(s[v], i) for i, v in enumerate(cfg["variants"])}
    kept[m] = {v: (s[v].mean(), *ci(b[v])) for v in s}
    summary += [{"measure": m, "variant": v, "mean": s[v].mean(), **dict(zip(("lo", "hi"), ci(b[v]))), **dict(zip(ENVS, s[v].mean(1)))} for v in cfg["variants"]]
    for n in ("n10", "n20"):
        for x, y in (("M", "P"), ("M", "H"), ("H", "P"), ("Z", "P"), ("Z", "M")):
            x, y = f"{n}_{x}", f"{n}_{y}"
            comp.append({"measure": m, "a": x, "b": y, "a_minus_b": s[x].mean() - s[y].mean(), **dict(zip(("lo", "hi"), ci(b[x] - b[y])))})
        Z, Pl = f"{n}_Z", f"{n}_P"
        for a in (f"{n}_H", f"{n}_M"):
            rec.append({"measure": m, "arm": a, "recovered": (s[a].mean() - s[Pl].mean()) / (s[Z].mean() - s[Pl].mean()), **dict(zip(("lo", "hi"), ci((b[a] - b[Pl]) / (b[Z] - b[Pl]))))})
summary, comp, rec = map(pd.DataFrame, (summary, comp, rec))
for n, d in dict(noise_summary=summary, noise_comparisons=comp, noise_recovered=rec).items():
    d.to_csv(OUT / f"{n}.csv", index=False)
    print(d.round(2).to_string(), "\n")
low = comp[comp.measure == "last100"].set_index(["a", "b"]).lo
print({"N1": bool(all(low[f"{n}_M", f"{n}_P"] > 0 for n in ("n10", "n20"))), "N2": bool(all(low[f"{n}_M", f"{n}_H"] > 0 for n in ("n10", "n20")))}, "\n")

cd = pd.read_csv(RAW / "changed_delay.csv")
ARMS, DELAYS = ["P", "H", "M_fixed", "M_informed"], sorted(cd.true_delay.unique())
assert len(cd) == len(ARMS) * len(ENVS) * 10 * len(DELAYS) * 20
for (arm, env, seed), g in cd[cd.true_delay == 4].groupby(["arm", "env", "seed"]):
    ev = pd.read_csv(RAW / f"predict_test/k4_{arm[0]}_{env}_s{seed}/eval.csv").episodic_return
    assert np.allclose(g.sort_values("episode").episodic_return, ev, rtol=1e-4), (arm, env, seed)
print("true delay 4 repeats the evaluation after training: ok")
mean = cd.groupby(["arm", "true_delay", "env", "seed"]).episodic_return.mean().reset_index()
s = {(a, k): scores(g, "episodic_return", "eval") for (a, k), g in mean.groupby(["arm", "true_delay"])}
OTHER = [k for k in DELAYS if k != 4]
for a in ARMS:
    s[a, "other"] = np.mean([s[a, k] for k in OTHER], 0)
idx = {"P": 0, "H": 1, "M_fixed": 2, "M_informed": 2}
b = {(a, k): boot(x, idx[a]) for (a, k), x in s.items()}
t = pd.DataFrame([{"arm": a, "true_delay": k, "mean": s[a, k].mean(), **dict(zip(("lo", "hi"), ci(b[a, k]))), **dict(zip(ENVS, s[a, k].mean(1)))} for a in ARMS for k in [*DELAYS, "other"]])
t.to_csv(OUT / "changed_delay_summary.csv", index=False)
c = pd.DataFrame([{"a": "M_informed", "b": y, "true_delay": k, "a_minus_b": s["M_informed", k].mean() - s[y, k].mean(), **dict(zip(("lo", "hi"), ci(b["M_informed", k] - b[y, k])))}
                  for y in ("M_fixed", "P", "H") for k in [*DELAYS, "other"]])
c.to_csv(OUT / "changed_delay_comparisons.csv", index=False)
print(t.round(2).to_string(), "\n\n", c.round(2).to_string(), "\n")
low = c[c.true_delay == "other"].set_index("b").lo
print({"E1": bool(low["M_fixed"] > 0), "E2": bool(low["P"] > 0 and low["H"] > 0)})

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
STYLE = {"Z": ("No delay", "#52514e", "^", ":"), "P": ("No history", "#e34948", "s", "--"), "H": ("Actions as inputs", "#2a78d6", "o", "-."),
         "M": ("Predictor + hindsight critic", "#1baf7a", "D", "-"), "M_fixed": ("Predictor, assumes 4", "#eda100", "v", "--"), "M_informed": ("Predictor, told the delay", "#1baf7a", "D", "-")}


def line(ax, x, pts, key):
    label, color, marker, ls = STYLE[key]
    y, l, h = np.array(pts).T
    ax.errorbar(x, y, yerr=[y - l, h - y], color=color, marker=marker, ls=ls, ms=3.5, lw=1.3, label=label)


def finish(fig, ax, name, xlabel):
    ax.set_xlabel(xlabel), ax.set_ylabel("Normalised score"), ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(FIG / f"{name}.pdf"), fig.savefig(FIG / f"{name}.png", dpi=200)


clean = pd.read_csv(ROOT / "results/processed/predict/summary.csv")
clean = clean[(clean.one_is == "k0_plain") & (clean.measure == "last100")].set_index("variant")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for a in "ZPHM":
    zero = clean.loc["k0_Z" if a == "Z" else f"k4_{a}", ["mean", "lo", "hi"]].astype(float).tolist()
    line(ax, [0, 10, 20], [zero, kept["last100"][f"n10_{a}"], kept["last100"][f"n20_{a}"]], a)
ax.set_xticks([0, 10, 20])
finish(fig, ax, "noise", "Sensor noise (% of observation std)")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for a in ARMS:
    line(ax, DELAYS, [(s[a, k].mean(), *ci(b[a, k])) for k in DELAYS], a)
ax.set_xticks(DELAYS)
finish(fig, ax, "changed_delay", "True delay (steps); trained with 4")
