import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIG = ROOT / "results/raw", ROOT / "results/processed/delay_followup", ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
B, MEASURES = 10_000, ("last100", "eval")

cfg = yaml.safe_load((ROOT / "configs/delay_followup.yaml").read_text())
ENVS, rows = sorted(cfg["envs"]), []
for v in cfg["variants"]:
    for env in ENVS:
        for seed in cfg["seeds"]:
            d = RAW / "delay_followup" / f"{v}_{env}_s{seed}"
            assert json.loads((d / "meta.json").read_text())["status"] == "finished", d
            train, ev = pd.read_csv(d / "train.csv"), pd.read_csv(d / "eval.csv")
            assert np.isfinite(train.episodic_return).all() and len(train) >= 100 and len(ev) == cfg["args"]["eval_episodes"], d
            rows.append((v, env, seed, train.episodic_return.tail(100).mean(), ev.episodic_return.mean()))
cols = ["variant", "env", "seed", *MEASURES]
old = pd.read_csv(ROOT / "results/processed/delay/runs.csv")
OLD = ["k0_plain", "k0_act4", "k4_plain", "k4_act4"]
runs = pd.concat([old.loc[old.variant.isin(OLD), cols], pd.DataFrame(rows, columns=cols)], ignore_index=True)
lo = pd.read_csv(RAW / "random_policy_raw.csv").groupby("env").episodic_return.mean()
score = {}
for m in MEASURES:
    hi = runs[runs.variant == "k0_plain"].groupby("env")[m].mean()
    runs[f"score_{m}"] = (runs[m] - runs.env.map(lo)) / (runs.env.map(hi) - runs.env.map(lo))
    score[m] = {v: g.pivot(index="env", columns="seed", values=f"score_{m}").loc[ENVS].to_numpy() for v, g in runs.groupby("variant")}
runs.to_csv(OUT / "runs.csv", index=False)

ci = lambda b: np.percentile(b, [2.5, 97.5])
variants = OLD + list(cfg["variants"])
bs = {m: {v: np.take_along_axis(score[m][v][None].repeat(B, 0), np.random.default_rng(i).integers(0, 10, (B, len(ENVS), 10)), 2).mean(2)
          for i, v in enumerate(variants)} for m in MEASURES}
summary = pd.DataFrame([{"variant": v, **{f"{n}_{m}": x for m in MEASURES for n, x in zip(("mean", "lo", "hi"), (score[m][v].mean(), *ci(bs[m][v].mean(1))))},
                         **dict(zip(ENVS, score["last100"][v].mean(1)))} for v in variants]).set_index("variant")
summary.to_csv(OUT / "summary.csv")

pairs = [("k0_plain", "k0_act4")] + [("k0_plain", f"k0_act4_{x}") for x in ("noise", "zero", "pi", "vf")]
pairs += [(f"k0_act4_{x}", "k0_act4") for x in ("noise", "zero", "pi", "vf")] + [(f"k4_act4_{x}", "k4_act4") for x in ("zero", "pi", "vf")]
pairs += [("k4_act4", "k4_plain")] + [(f"k4_act4_{x}", "k4_plain") for x in ("zero", "pi", "vf")]
pairs += [("k0_act4_vf", "k0_act4_pi"), ("k4_act4_vf", "k4_act4_pi")]
comp, per_task = [], []
for m in MEASURES:
    for a, b in pairs:
        d, s = bs[m][a] - bs[m][b], score[m][a].mean(1) - score[m][b].mean(1)
        comp.append((m, a, b, s.mean(), *ci(d.mean(1))))
        per_task += [(m, a, b, env, s[i], *ci(d[:, i])) for i, env in enumerate(ENVS)]
comp = pd.DataFrame(comp, columns=["measure", "a", "b", "a_minus_b", "lo", "hi"])
comp.to_csv(OUT / "comparisons.csv", index=False)
pd.DataFrame(per_task, columns=["measure", "a", "b", "env", "a_minus_b", "lo", "hi"]).to_csv(OUT / "comparisons_per_task.csv", index=False)

S = {"F1: share of the cost that noise has, k=0": ("k0_plain", "k0_act4_noise", "k0_plain", "k0_act4"),
     **{f"share of the cost that {x} removes, k=0": (f"k0_act4_{x}", "k0_act4", "k0_plain", "k0_act4") for x in ("zero", "pi", "vf")},
     **{f"share of the delay loss recovered by {v}": (v, "k4_plain", "k0_plain", "k4_plain") for v in variants if v.startswith("k4_act4")}}
shares = []
for m in MEASURES:
    for name, (a, b, c, d) in S.items():
        p, q = [score[m][x].mean() for x in (a, b, c, d)], [bs[m][x].mean(1) for x in (a, b, c, d)]
        shares.append((m, name, (p[0] - p[1]) / (p[2] - p[3]), *ci((q[0] - q[1]) / (q[2] - q[3]))))
shares = pd.DataFrame(shares, columns=["measure", "share", "value", "lo", "hi"])
shares.to_csv(OUT / "shares.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
print(summary.round(2).to_string(), "\n", comp.round(3).to_string(), "\n", shares.round(2).to_string())
g = comp[comp.measure == "last100"].set_index(["a", "b"])
sh = shares[shares.measure == "last100"].set_index("share").value
f1, f2 = sh["F1: share of the cost that noise has, k=0"], sh["share of the cost that zero removes, k=0"]
print("F1", bool(f1 >= 0.5 and g.lo["k0_plain", "k0_act4_noise"] > 0), "F2", bool(f2 >= 0.5 and g.lo["k0_act4_zero", "k0_act4"] > 0),
      "F3", bool(g.lo["k4_act4_zero", "k4_act4"] > 0))

INK, MUTED, BLUE, GREY = "#0b0b0b", "#52514e", "#2a78d6", "#8a8980"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
LABEL = {"plain": "No history", "act4": "4 actions", "act4_noise": "4 random inputs", "act4_zero": "4 actions, zero init",
         "act4_pi": "4 actions, policy only", "act4_vf": "4 actions, value only"}
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.0), sharex=True, sharey=True)
for ax, k in zip(axes, (0, 4)):
    for i, n in enumerate(LABEL):
        v = f"k{k}_{n}"
        if v not in variants:
            ax.text(0.02, i, "not run", transform=ax.get_yaxis_transform(), va="center", color=MUTED, fontsize=7)
            continue
        y, (a, b) = score["last100"][v].mean(), ci(bs["last100"][v].mean(1))
        ax.errorbar(y, i, xerr=[[y - a], [b - y]], fmt="o" if v not in OLD else "s", ms=4, lw=1.2, color=BLUE if v not in OLD else GREY)
    ax.set_title("No delay" if k == 0 else "Delay of 4 steps", fontsize=8, color=INK)
    ax.set_xlabel("Normalised score (95% interval)")
    ax.grid(color="#e1e0d9", lw=0.5), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(LABEL)), LABEL.values(), color=INK)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(FIG / "delay_followup.pdf"), fig.savefig(FIG / "delay_followup.png", dpi=200)
