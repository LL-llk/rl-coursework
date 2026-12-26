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
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed/predict", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B, MEASURES = 10_000, ("last100", "eval")
ci = lambda b: np.percentile(b, [2.5, 97.5])

cfg = yaml.safe_load((ROOT / "configs/predict_test.yaml").read_text())
ENVS, SEEDS, variants, rows, err = cfg["envs"], cfg["seeds"], list(cfg["variants"]), [], []
for v in variants:
    for env in ENVS:
        for seed in SEEDS:
            d = RAW / "predict_test" / f"{v}_{env}_s{seed}"
            meta = json.loads((d / "meta.json").read_text())
            assert meta["status"] == "finished", d
            train, ev = pd.read_csv(d / "train.csv"), pd.read_csv(d / "eval.csv")
            assert np.isfinite(train.episodic_return).all() and len(train) >= 100 and len(ev) == cfg["args"]["eval_episodes"], d
            rows.append((v, env, seed, train.episodic_return.tail(100).mean(), ev.episodic_return.mean(), meta["wall_seconds"]))
            if cfg["variants"][v].get("pi_input") == "pred":
                e = np.array(re.findall(r"err_pred=(\S+) err_stale=(\S+)", (d / "stdout.log").read_text()), float)[-49:].mean(0)
                err.append((v, env, seed, e[0], e[1]))
runs = pd.DataFrame(rows, columns=["variant", "env", "seed", *MEASURES, "wall_seconds"])
runs.to_csv(OUT / "runs.csv", index=False)
runs.groupby("variant").wall_seconds.agg(["mean", "sum"]).loc[variants].to_csv(OUT / "time.csv")
err = pd.DataFrame(err, columns=["variant", "env", "seed", "err_pred", "err_stale"])
err.groupby(["variant", "env"])[["err_pred", "err_stale"]].mean().assign(ratio=lambda x: x.err_pred / x.err_stale).to_csv(OUT / "prediction_error.csv")

lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean().loc[ENVS].to_numpy()
old = pd.read_csv(ROOT / "results/processed/delay/runs.csv")
ref = old[old.variant == "k0_plain"].groupby("env")[list(MEASURES)].mean().loc[ENVS]
idx = {v: np.random.default_rng(i).integers(0, len(SEEDS), (B, len(ENVS), len(SEEDS))) for i, v in enumerate(variants)}
pairs = [("k4_M", "k4_H"), ("k4_Mpred", "k4_Mcritic"), ("k4_Mpred", "k4_P"), ("k4_Mcritic", "k4_P"), ("k4_M", "k4_Mpred"), ("k4_M", "k4_Mcritic")]
pairs += [p for k in (1, 2, 4, 8) for p in (("k0_Z", f"k{k}_P"), (f"k{k}_M", f"k{k}_P"), (f"k{k}_H", f"k{k}_P"), ("k0_Z", f"k{k}_M"), (f"k{k}_M", f"k{k}_H"))]
pairs = list(dict.fromkeys(pairs))
summary, comp, per_task, rec, main = [], [], [], [], {}
for scale in ("k0_plain", "Z"):
    for m in MEASURES:
        raw = {v: g.pivot(index="env", columns="seed", values=m).loc[ENVS].to_numpy() for v, g in runs.groupby("variant")}
        hi = ref[m].to_numpy() if scale == "k0_plain" else raw["k0_Z"].mean(1)
        s = {v: (x - lo[:, None]) / (hi - lo)[:, None] for v, x in raw.items()}
        b = {v: np.take_along_axis(x[None].repeat(B, 0), idx[v], 2).mean(2) for v, x in s.items()}
        key = dict(one_is=scale, measure=m)
        for v in variants:
            summary.append({**key, "variant": v, "mean": s[v].mean(), **dict(zip(("lo", "hi"), ci(b[v].mean(1)))), **dict(zip(ENVS, s[v].mean(1)))})
        for x, y in pairs:
            d = b[x] - b[y]
            comp.append({**key, "a": x, "b": y, "a_minus_b": s[x].mean() - s[y].mean(), **dict(zip(("lo", "hi"), ci(d.mean(1))))})
            per_task += [{**key, "a": x, "b": y, "env": e, "a_minus_b": s[x][i].mean() - s[y][i].mean(), **dict(zip(("lo", "hi"), ci(d[:, i])))} for i, e in enumerate(ENVS)]
        for k in (1, 2, 4, 8):
            for a in ("H", "M") + (("Mpred", "Mcritic") if k == 4 else ()):
                A, P, Z = (s[v].mean() for v in (f"k{k}_{a}", f"k{k}_P", "k0_Z"))
                ab, pb, zb = (b[v].mean(1) for v in (f"k{k}_{a}", f"k{k}_P", "k0_Z"))
                rec.append({**key, "k": k, "arm": a, "recovered": (A - P) / (Z - P), **dict(zip(("lo", "hi"), ci((ab - pb) / (zb - pb))))})
        if scale == "k0_plain":
            main[m] = (s, b)
summary, comp, per_task, rec = map(pd.DataFrame, (summary, comp, per_task, rec))
for n, d in dict(summary=summary, comparisons=comp, comparisons_per_task=per_task, recovered=rec).items():
    d.to_csv(OUT / f"{n}.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
for d in (summary, comp, rec):
    print(d[d.one_is == "k0_plain"].drop(columns="one_is").round(2).to_string(), "\n")
for m in MEASURES:
    c = comp[(comp.one_is == "k0_plain") & (comp.measure == m)].set_index(["a", "b"]).lo
    r = rec[(rec.one_is == "k0_plain") & (rec.measure == m)].set_index(["k", "arm"]).recovered
    print(m, "(main)" if m == "last100" else "", {"D1": bool(r[4, "M"] >= 0.5 and c["k4_M", "k4_P"] > 0), "D2": bool(c["k4_M", "k4_H"] > 0),
          "D3": bool(c["k4_Mpred", "k4_Mcritic"] > 0), **{f"D4 k={k}": bool(c[f"k{k}_M", f"k{k}_P"] > 0) for k in (1, 2, 8)}})

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def clean(ax):
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)


s, b = main["last100"]
K = [0, 1, 2, 4, 8]
LINES = [("No history", "P", "#e34948", "s", "--"), ("Actions as inputs", "H", "#2a78d6", "o", "-."), ("Predictor + hindsight critic", "M", "#1baf7a", "D", "-")]
fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.8), sharex=True)
for ax, i in zip(axes.flat, [None, *range(len(ENVS))]):
    for label, arm, color, marker, ls in LINES:
        names = ["k0_Z"] + [f"k{k}_{arm}" for k in K[1:]]
        y = np.array([s[v].mean() if i is None else s[v][i].mean() for v in names])
        e = np.array([ci(b[v].mean(1) if i is None else b[v][:, i]) for v in names])
        ax.errorbar(K, y, yerr=[np.maximum(y - e[:, 0], 0), np.maximum(e[:, 1] - y, 0)], color=color, marker=marker, ls=ls, ms=3.5, lw=1.3, label=label)
    ax.set_title("Mean of all tasks" if i is None else ENVS[i][:-3], fontsize=7, color=INK)
    ax.set_xticks(K), clean(ax)
for ax in axes[1]:
    ax.set_xlabel("Delay k (steps)")
axes[0, 0].set_ylabel("Normalised score"), axes[1, 0].set_ylabel("Normalised score")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "predict_delays.pdf"), fig.savefig(FIG / "predict_delays.png", dpi=200)

LABEL = {"k0_Z": "No delay", "k4_P": "No history", "k4_H": "Actions as inputs", "k4_Mcritic": "Hindsight critic only", "k4_Mpred": "Predictor only", "k4_M": "Predictor + hindsight critic"}
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for i, v in enumerate(LABEL):
    for m, dy, color, mk, name in (("last100", -0.13, "#2a78d6", "o", "Training"), ("eval", 0.13, "#8a8980", "s", "Evaluation")):
        y, (l, h) = main[m][0][v].mean(), ci(main[m][1][v].mean(1))
        ax.errorbar(y, i + dy, xerr=[[y - l], [h - y]], fmt=mk, ms=3.5, lw=1.2, color=color, label=name if i == 0 else None)
ax.set_yticks(range(len(LABEL)), LABEL.values(), color=INK)
ax.invert_yaxis(), clean(ax)
ax.set_xlabel("Normalised score at k = 4")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "predict_ablation.pdf"), fig.savefig(FIG / "predict_ablation.png", dpi=200)

BIN = 20_000
CURVES = [("k0_Z", "No delay", "#52514e", ":"), ("k4_P", "No history", "#e34948", "--"), ("k4_H", "Actions as inputs", "#2a78d6", "-."), ("k4_M", "Predictor + hindsight critic", "#1baf7a", "-")]
fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.6), sharex=True)
rng, steps = np.random.default_rng(0), np.arange(BIN, 1_000_001, BIN)
for ax, env in zip(axes.flat, ENVS):
    for v, label, color, ls in CURVES:
        c = []
        for seed in SEEDS:
            t = pd.read_csv(RAW / "predict_test" / f"{v}_{env}_s{seed}" / "train.csv")
            c.append(t.groupby((t.global_step - 1) // BIN * BIN + BIN).episodic_return.mean().reindex(steps).interpolate(limit_direction="both"))
        c = np.array(c)
        l, h = np.percentile(c[rng.integers(0, len(c), (2000, len(c)))].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(steps / 1e6, l, h, color=color, alpha=0.18, lw=0)
        ax.plot(steps / 1e6, c.mean(0), color=color, ls=ls, lw=1.3, label=label)
    ax.set_title(env[:-3], fontsize=7, color=INK), ax.set_xlim(0, 1), ax.set_xticks([0, 0.5, 1]), clean(ax)
    if env.startswith("Reacher"):
        ax.set_ylim(-60, 0)
for ax in (*axes[1, :3], axes[0, 3]):
    ax.set_xlabel("Million steps"), ax.tick_params(labelbottom=True)
axes[0, 0].set_ylabel("Episode return"), axes[1, 0].set_ylabel("Episode return")
axes[1, 3].axis("off")
axes[1, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=7.5, handlelength=3)
fig.tight_layout()
fig.savefig(FIG / "predict_curves.pdf"), fig.savefig(FIG / "predict_curves.png", dpi=200)
