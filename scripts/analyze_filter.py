import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, FIG = ROOT / "results/raw", ROOT / "results/processed", ROOT / "figures"
OUT = PROC / "filter"
OUT.mkdir(parents=True, exist_ok=True)
B, MEASURES = 10_000, ("last100", "eval")
ci = lambda b: np.percentile(b, [2.5, 97.5])
cfg = yaml.safe_load((ROOT / "configs/filter_test.yaml").read_text())
ENVS, SEEDS, V = cfg["envs"], cfg["seeds"], list(cfg["variants"])
IDP = ENVS.index("InvertedDoublePendulum-v4")


def final(d):
    meta = json.loads((d / "meta.json").read_text())
    assert meta["status"] == "finished", d
    train, ev = pd.read_csv(d / "train.csv").episodic_return, pd.read_csv(d / "eval.csv").episodic_return
    assert np.isfinite(train).all() and len(train) >= 100 and len(ev) == 20, d
    return train.tail(100).mean(), ev.mean(), meta["wall_seconds"]


rows, err = [], []
for v in V:
    for env in ENVS:
        for seed in SEEDS:
            d = RAW / "filter_test" / f"{v}_{env}_s{seed}"
            rows.append((v, env, seed, *final(d)))
            e = np.array(re.findall(r"err_pred=(\S+) err_stale=(\S+)", (d / "stdout.log").read_text()), float)
            if len(e):
                err.append((v, env, *e[-49:].mean(0)))
runs = pd.DataFrame(rows, columns=["variant", "env", "seed", *MEASURES, "wall_seconds"])
runs.to_csv(OUT / "runs.csv", index=False)
runs.groupby("variant").wall_seconds.agg(["mean", "sum"]).loc[V].to_csv(OUT / "time.csv")
pd.DataFrame(err, columns=["variant", "env", "err_pred", "err_stale"]).groupby(["variant", "env"]).mean().to_csv(OUT / "prediction_error.csv")

lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()[:, None]
old, pred = pd.read_csv(PROC / "delay/runs.csv"), pd.read_csv(PROC / "predict/runs.csv")
conf = pd.DataFrame([(e, s, *final(RAW / f"delay_confirm/Z_1M_{e}_s{s}")[:2]) for e in ENVS for s in range(10, 20)], columns=["env", "seed", *MEASURES])
summary, comp, per_task, rec, kept = [], [], [], [], {}
CONDS = [(k, n) for k, n in ((4, 0), (4, 10), (4, 20), (1, 0), (2, 0), (8, 0))]
for m in MEASURES:
    table = lambda d: d.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy()
    z0 = table(old[old.variant == "k0_plain"])
    hi = z0.mean(1, keepdims=True)
    score = lambda x: (x - lo) / (hi - lo)
    s = {v: score(table(g)) for v, g in runs.groupby("variant")}
    s["Z_all"] = score(np.hstack([z0, table(conf), table(pred[pred.variant == "k0_Z"]), table(runs[runs.variant == "k0_n0_Z"])]))
    assert s["Z_all"].shape == (7, 40)
    names = V + ["Z_all"]
    b = {v: np.take_along_axis(s[v][None].repeat(B, 0), np.random.default_rng(i).integers(0, s[v].shape[1], (B, *s[v].shape)), 2).mean(2) for i, v in enumerate(names)}
    kept[m] = (s, b)
    summary += [{"measure": m, "variant": v, "mean": s[v].mean(), **dict(zip(("lo", "hi"), ci(b[v].mean(1)))), **dict(zip(ENVS, s[v].mean(1)))} for v in names]
    for k, n in CONDS:
        arms = [v for v in V if v.startswith(f"k{k}_n{n}_")]
        z = [f"k0_n{n}_Z"] + (["Z_all"] if n == 0 else [f"k0_n{n}_ZF"])
        pairs = [(x, y) for i, x in enumerate(arms) for y in arms[i + 1:]] + [(x, y) for x in z for y in arms] + ([(z[1], z[0])] if n else [])
        for x, y in pairs + [(y, x) for x, y in pairs]:
            d = b[x] - b[y]
            comp.append({"measure": m, "a": x, "b": y, "a_minus_b": s[x].mean() - s[y].mean(), **dict(zip(("lo", "hi"), ci(d.mean(1))))})
            per_task += [{"measure": m, "a": x, "b": y, "env": e, "a_minus_b": s[x][i].mean() - s[y][i].mean(), **dict(zip(("lo", "hi"), ci(d[:, i])))} for i, e in enumerate(ENVS)]
        P = f"k{k}_n{n}_P"
        for ref in z:
            for a in arms:
                if a != P:
                    q = (b[a].mean(1) - b[P].mean(1)) / (b[ref].mean(1) - b[P].mean(1))
                    rec.append({"measure": m, "arm": a, "no_delay": ref, "recovered": (s[a].mean() - s[P].mean()) / (s[ref].mean() - s[P].mean()), **dict(zip(("lo", "hi"), ci(q)))})
summary, comp, per_task, rec = map(pd.DataFrame, (summary, comp, per_task, rec))
for n, d in dict(summary=summary, comparisons=comp, comparisons_per_task=per_task, recovered=rec).items():
    d.to_csv(OUT / f"{n}.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
print(summary.round(2).to_string(), "\n", rec.round(2).to_string(), "\n")
for m in MEASURES:
    c = comp[comp.measure == m].set_index(["a", "b"])
    t = per_task[(per_task.measure == m) & (per_task.env == ENVS[IDP])].set_index(["a", "b"])
    r = rec[(rec.measure == m) & (rec.no_delay == "Z_all")].set_index("arm").recovered
    up = lambda x, y, n=0, d=c: bool(d.lo[f"k4_n{n}_{x}", f"k4_n{n}_{y}"] > 0)
    print(m, "(main)" if m == "last100" else "", {
        "G1": up("F", "M"), "G2": bool(r["k4_n0_F"] >= 0.8), "G3": up("F", "Direct") and up("F", "Aug"), "G4": all(up("F", x, n) for x in "MH" for n in (10, 20)),
        "G5": up("F", "M", d=t) and up("F", "H", d=t), "G6": up("F", "H30") and up("H", "H30")})
    show = [(f"k4_n{n}_F", f"k4_n{n}_{y}") for n in (0, 10, 20) for y in ("Mema", "M", "H", "Direct", "Aug")] + [("k4_n0_F", "k4_n0_H30"), ("k4_n0_H", "k4_n0_H30"), ("k4_n0_Mema", "k4_n0_M"), ("k4_n0_Mema50", "k4_n0_M"),
            ("k0_n10_ZF", "k0_n10_Z"), ("k0_n20_ZF", "k0_n20_Z")] + [(f"k{k}_n0_F", f"k{k}_n0_{y}") for k in (1, 2, 8) for y in "MHP"]
    print(c.loc[show].round(3).to_string(), "\n")
print(pd.read_csv(OUT / "time.csv").round(0).to_string())

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
STYLE = {"P": ("No history", "#e34948", "s", "--"), "H": ("Actions as inputs", "#2a78d6", "o", "-."), "M": ("Predictor (M)", "#1baf7a", "D", ":"), "F": ("Filtered predictor (F)", "#7a2f86", "^", "-")}


def clean(ax):
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)


def bars(y, e):
    return [np.maximum(y - e[:, 0], 0), np.maximum(e[:, 1] - y, 0)]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"), fig.savefig(FIG / f"{name}.png", dpi=200)


LABEL = {"k0_n0_Z": "No delay", "k4_n0_P": "No history", "k4_n0_H30": "Actions as inputs, 30 epochs", "k4_n0_H": "Actions as inputs (H)", "k4_n0_Aug": "H + hindsight critic", "k4_n0_Direct": "Direct prediction",
         "k4_n0_M": "One-step predictor (M)", "k4_n0_Mema50": "M, averaged, 50 steps", "k4_n0_Mema": "M, averaged weights", "k4_n0_F": "Filtered predictor (F)"}
fig, ax = plt.subplots(figsize=(3.5, 3.3))
for i, v in enumerate(LABEL):
    for m, dy, color, mk, name in (("last100", -0.14, "#2a78d6", "o", "Training"), ("eval", 0.14, "#8a8980", "s", "Evaluation")):
        y, (l, h) = kept[m][0][v].mean(), ci(kept[m][1][v].mean(1))
        ax.errorbar(y, i + dy, xerr=[[y - l], [h - y]], fmt=mk, ms=3.5, lw=1.2, color=color, label=name if i == 0 else None)
ax.set_yticks(range(len(LABEL)), LABEL.values(), color=INK), ax.invert_yaxis(), clean(ax)
ax.set_xlabel("Normalised score, k = 4")
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.95)), save(fig, "filter_methods")

s, b = kept["last100"]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for arm, (label, color, mk, ls) in {"Z": ("No delay", MUTED, "v", (0, (1, 1))), **STYLE}.items():
    names = [f"k{0 if arm == 'Z' else 4}_n{n}_{arm}" for n in (0, 10, 20)]
    y, e = np.array([s[v].mean() for v in names]), np.array([ci(b[v].mean(1)) for v in names])
    ax.errorbar([0, 10, 20], y, yerr=bars(y, e), color=color, marker=mk, ls=ls, ms=3.5, lw=1.3, label=label)
ax.set_xticks([0, 10, 20]), ax.set_xlabel("Sensor noise (% of the std)"), ax.set_ylabel("Normalised score, k = 4"), clean(ax)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.83)), save(fig, "filter_noise")

K = [0, 1, 2, 4, 8]
fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.8), sharex=True)
for ax, i in zip(axes.flat, [None, *range(len(ENVS))]):
    for arm, (label, color, mk, ls) in STYLE.items():
        names = ["k0_n0_Z"] + [f"k{k}_n0_{arm}" for k in K[1:]]
        y = np.array([s[v].mean() if i is None else s[v][i].mean() for v in names])
        e = np.array([ci(b[v].mean(1) if i is None else b[v][:, i]) for v in names])
        ax.errorbar(K, y, yerr=bars(y, e), color=color, marker=mk, ls=ls, ms=3.5, lw=1.3, label=label)
    ax.set_title("Mean of all tasks" if i is None else ENVS[i][:-3], fontsize=7, color=INK), ax.set_xticks(K), clean(ax)
for ax in axes[1]:
    ax.set_xlabel("Delay k (steps)")
axes[0, 0].set_ylabel("Normalised score"), axes[1, 0].set_ylabel("Normalised score")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95)), save(fig, "filter_delays")
