import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed/delay_confirm", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B, MEASURES = 10_000, ("last100", "eval")
ci = lambda b: np.percentile(b, [2.5, 97.5])


def load(group):
    cfg, rows = yaml.safe_load((ROOT / f"configs/{group}.yaml").read_text()), []
    for v in cfg["variants"]:
        for env in cfg["envs"]:
            for seed in cfg["seeds"]:
                d = RAW / group / f"{v}_{env}_s{seed}"
                assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
                train, ev = pd.read_csv(d / "train.csv"), pd.read_csv(d / "eval.csv")
                assert np.isfinite(train.episodic_return).all() and len(train) >= 100 and len(ev) == cfg["args"]["eval_episodes"], d
                rows.append((v, env, seed, train.episodic_return.tail(100).mean(), ev.episodic_return.mean()))
    return pd.DataFrame(rows, columns=["variant", "env", "seed", *MEASURES]), cfg


lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
old = pd.read_csv(ROOT / "results/processed/delay/runs.csv")
ref = old[old.variant == "k0_plain"].groupby("env")[list(MEASURES)].mean()


def add_scores(runs):
    for m in MEASURES:
        runs[f"score_{m}"] = (runs[m] - runs.env.map(lo)) / (runs.env.map(ref[m]) - runs.env.map(lo))
    return runs


tune, _ = load("delay_tune")
tune = add_scores(tune)
tune.to_csv(OUT / "tune_runs.csv", index=False)
t = tune.groupby("variant")[["score_last100", "score_eval"]].mean()
t.index = pd.MultiIndex.from_tuples([tuple(v.split("_")) for v in t.index], names=["condition", "arm"])
t = t.unstack("arm")
t.columns = [f"{m[6:]}_{a}" for m, a in t.columns]
t.to_csv(OUT / "tune_summary.csv")

runs, cfg = load("delay_confirm")
runs = add_scores(runs)
runs.to_csv(OUT / "runs.csv", index=False)
ENVS, variants = cfg["envs"], list(cfg["variants"])
raw = {m: {v: g.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy() for v, g in runs.groupby("variant")} for m in MEASURES}
IDX = {v: np.random.default_rng(i).integers(0, 10, (B, len(ENVS), 10)) for i, v in enumerate(variants)}
LO = lo.loc[ENVS].to_numpy()

summary, comp, per_task, c1, kept = [], [], [], [], {}
for budget in ("1M", "3M"):
    names = [v for v in variants if v.endswith(budget)]
    for m in MEASURES:
        for scale in ("k0_plain", "Z"):
            hi = ref[m].loc[ENVS].to_numpy() if scale == "k0_plain" else raw[m][f"Z_{budget}"].mean(1)
            s = {v[:-3]: (raw[m][v] - LO[:, None]) / (hi - LO)[:, None] for v in names}
            b = {v: np.take_along_axis(x[None].repeat(B, 0), IDX[f"{v}_{budget}"], 2).mean(2) for v, x in s.items()}
            key = dict(steps=budget, measure=m, one_is=scale)
            for v in s:
                summary.append({**key, "arm": v, "mean": s[v].mean(), **dict(zip(("lo", "hi"), ci(b[v].mean(1)))), **dict(zip(ENVS, s[v].mean(1)))})
            for x, y in [("Z", "P"), ("H", "P"), ("Z", "H"), ("H", "pH"), ("P", "pH")]:
                if x in s and y in s:
                    d = b[x] - b[y]
                    comp.append({**key, "a": x, "b": y, "a_minus_b": s[x].mean() - s[y].mean(), **dict(zip(("lo", "hi"), ci(d.mean(1))))})
                    for i, env in enumerate(ENVS):
                        l, h = ci(d[:, i])
                        per_task.append({**key, "a": x, "b": y, "env": env, "a_minus_b": s[x][i].mean() - s[y][i].mean(), "lo": l, "hi": h})
            Z, P, H = (s[x].mean() for x in "ZPH")
            z, p, h = (b[x].mean(1) for x in "ZPH")
            share, gain_lo = (H - P) / (Z - P), ci(h - p)[0]
            c1.append({**key, "recovered": share, **dict(zip(("lo", "hi"), ci((h - p) / (z - p)))), "gain": H - P, "gain_lo": gain_lo,
                       "C1": bool(share >= 0.5 and gain_lo > 0)})
            if scale == "k0_plain":
                kept[budget, m] = {v: (s[v].mean(), *ci(b[v].mean(1))) for v in s}
summary, comp, per_task, c1 = map(pd.DataFrame, (summary, comp, per_task, c1))
for n, d in dict(summary=summary, comparisons=comp, comparisons_per_task=per_task, c1=c1).items():
    d.to_csv(OUT / f"{n}.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
for d in (t, summary, comp, c1):
    print(d.round(2).to_string(), "\n")

INK, MUTED, BLUE, GREY = "#0b0b0b", "#52514e", "#2a78d6", "#8a8980"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
LABEL = {"Z": "No delay", "P": "Delay 4, no history", "pH": "Delay 4, no history,\nsettings of the row below", "H": "Delay 4, 4 actions"}
fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.9), sharex=True, sharey=True)
for ax, budget in zip(axes, ("1M", "3M")):
    for i, a in enumerate(LABEL):
        if a not in kept[budget, "eval"]:
            ax.text(0.03, i, "same runs as the row above", transform=ax.get_yaxis_transform(), va="center", color=MUTED, fontsize=7)
            continue
        for m, dy, color, mk, name in (("last100", -0.13, BLUE, "o", "Training"), ("eval", 0.13, GREY, "s", "Evaluation")):
            y, l, h = kept[budget, m][a]
            ax.errorbar(y, i + dy, xerr=[[y - l], [h - y]], fmt=mk, ms=3.5, lw=1.2, color=color, label=name if i == 0 else None)
    ax.set_title(f"{budget[0]}M steps", fontsize=8, color=INK)
    ax.set_xlabel("Normalised score (95% interval)")
    ax.grid(color="#e1e0d9", lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(LABEL)), LABEL.values(), color=INK)
axes[0].invert_yaxis()
axes[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "delay_confirm.pdf"), fig.savefig(FIG / "delay_confirm.png", dpi=200)
