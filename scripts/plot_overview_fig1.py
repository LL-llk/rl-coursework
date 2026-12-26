from pathlib import Path
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "results/processed"

C_Z = "#52514e"
C_P = "#e34948"
C_H = "#2a78d6"
C_M = "#1baf7a"
C_MEMA = "#eda100"
C_F = "#7a2f86"
INK = "#161616"
MUTED = "#52514e"
BORDER = "#ccc9be"
CARD_BG = "#f7f6f2"
GRID = "#e6e4dc"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
    "font.size": 7.0,
    "axes.edgecolor": "#bfbdb2",
    "axes.linewidth": 0.7,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load_summary():
    data = {}
    for rel in ("filter/summary.csv", "followup_k/summary.csv"):
        with (PROC / rel).open() as f:
            for row in csv.DictReader(f):
                if row["measure"] == "last100":
                    v = row["variant"]
                    if v not in data:
                        data[v] = (
                            float(row["mean"]),
                            float(row["lo"]),
                            float(row["hi"]),
                        )
    return data


def rounded_box(ax, x, y, w, h, fc=CARD_BG, ec=BORDER, lw=0.85, ls="-", r=0.024, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p0, p1, color=MUTED, lw=1.0, ls="-", rad=0.0, head=6.5, zorder=4):
    arr = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.33}",
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_schematic(ax):
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    rounded_box(ax, 0.034, 0.565, 0.166, 0.340, fc="#f2f1ec", ec="#b9b6aa", lw=0.85)
    ax.text(0.117, 0.785, "Environment", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=INK, zorder=5)
    ax.text(0.117, 0.665, r"Delay $k$, noise $\alpha$", ha="center", va="center",
            fontsize=5.9, color=MUTED, zorder=5)

    rounded_box(ax, 0.034, 0.295, 0.166, 0.180, fc="#ffffff", ec="#b9b6aa", lw=0.75)
    ax.text(0.117, 0.422, "Actions", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=INK, zorder=5)
    ax.text(0.117, 0.342, r"$a_{t-k:t-1}$", ha="center", va="center",
            fontsize=6.4, color=MUTED, zorder=5)

    rounded_box(ax, 0.264, 0.822, 0.510, 0.106, fc="#eef5fd", ec=C_H, lw=0.9, ls="--")
    ax.text(0.519, 0.875, r"Action concat (H):   $[o_{t-k},\, a_{t-k:t-1}]$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1b549c", zorder=5)

    rounded_box(ax, 0.264, 0.275, 0.520, 0.488, fc="#fffdf7", ec="#e4cf9c", lw=0.75, r=0.028, zorder=1)

    rounded_box(ax, 0.278, 0.542, 0.138, 0.192, fc="#f8f1fa", ec=C_F, lw=0.95, ls="--", r=0.022, zorder=3)
    ax.text(0.347, 0.678, "Filter (F)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=C_F, zorder=5)
    ax.text(0.347, 0.590, r"$\bar{G} \rightarrow \hat{x}_{t-k}$", ha="center", va="center",
            fontsize=6.4, color=INK, zorder=5)

    rounded_box(ax, 0.460, 0.538, 0.306, 0.200, fc="#fff6df", ec=C_MEMA, lw=1.45, r=0.024, zorder=3)
    ax.text(0.613, 0.680, "1-step predictor (Mema)", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color="#9c6700", zorder=5)
    ax.text(0.613, 0.588, r"$g_{\bar{\phi}}$ ($k\times$) $\rightarrow \hat{s}_t$",
            ha="center", va="center", fontsize=6.6, color=INK, zorder=5)

    rounded_box(ax, 0.278, 0.298, 0.150, 0.162, fc="#ffffff", ec=C_M, lw=0.9, r=0.022, zorder=3)
    ax.text(0.353, 0.418, r"Fit $\phi$ (M)", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color="#107853", zorder=5)
    ax.text(0.353, 0.338, r"Buffer $\mathcal{D}$", ha="center", va="center",
            fontsize=6.1, color=MUTED, zorder=5)

    rounded_box(ax, 0.476, 0.298, 0.290, 0.162, fc="#fff1c7", ec=C_MEMA, lw=1.1, r=0.022, zorder=3)
    ax.text(0.621, 0.420, r"EMA weights $\bar{\phi}$", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color="#8c5b00", zorder=5)
    ax.text(0.621, 0.336, r"$\beta_u\bar{\phi} + (1{-}\beta_u)\phi$", ha="center", va="center",
            fontsize=6.2, color=INK, zorder=5)

    rounded_box(ax, 0.834, 0.562, 0.158, 0.300, fc="#f2f1ec", ec="#3d3c3a", lw=1.1, r=0.026, zorder=3)
    ax.text(0.913, 0.774, "PPO Actor", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=INK, zorder=5)
    ax.text(0.913, 0.652, r"$\pi_\theta(a_t \mid x_t)$", ha="center", va="center",
            fontsize=7.0, color=INK, zorder=5)

    rounded_box(ax, 0.008, 0.020, 0.984, 0.194, fc="#f5f5f3", ec="#8e8c84", lw=0.85, ls=":", r=0.024, zorder=2)
    ax.text(0.240, 0.156, "Hindsight training", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=INK, zorder=5)
    ax.text(0.240, 0.074, r"$y_t \in \{o_t,\, \hat{x}_t\}$",
            ha="center", va="center", fontsize=6.4, color=MUTED, zorder=5)

    rounded_box(ax, 0.478, 0.052, 0.205, 0.132, fc="#ffffff", ec="#52514e", lw=0.85, r=0.020, zorder=3)
    ax.text(0.5805, 0.118, r"Critic $V_\psi(y_t)$", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=INK, zorder=5)

    rounded_box(ax, 0.750, 0.052, 0.222, 0.132, fc="#ffffff", ec="#52514e", lw=0.85, r=0.020, zorder=3)
    ax.text(0.861, 0.118, "PPO update", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=INK, zorder=5)

    arrow(ax, (0.200, 0.848), (0.264, 0.872), color=C_H, lw=0.9, ls="--", rad=-0.05)
    arrow(ax, (0.774, 0.872), (0.834, 0.796), color=C_H, lw=0.9, ls="--", rad=-0.06)
    arrow(ax, (0.200, 0.638), (0.278, 0.638), color=INK, lw=1.1)
    ax.text(0.232, 0.702, r"$o_{t-k}$", ha="center", va="center", fontsize=5.9, color=INK, zorder=6)
    arrow(ax, (0.416, 0.638), (0.460, 0.638), color=C_F, lw=1.05)

    ax.plot([0.200, 0.232, 0.232, 0.436, 0.436], [0.415, 0.415, 0.502, 0.502, 0.578],
            color=MUTED, lw=0.9, zorder=3)
    arrow(ax, (0.434, 0.578), (0.460, 0.578), color=MUTED, lw=0.9)

    arrow(ax, (0.766, 0.642), (0.834, 0.674), color=C_MEMA, lw=1.55)
    ax.text(0.803, 0.594, r"$\hat{s}_t$", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#9c6700", zorder=6)

    arrow(ax, (0.428, 0.379), (0.476, 0.379), color=C_M, lw=1.0)
    arrow(ax, (0.621, 0.460), (0.621, 0.538), color=C_MEMA, lw=1.3)
    arrow(ax, (0.683, 0.118), (0.750, 0.118), color=MUTED, lw=1.0)
    arrow(ax, (0.928, 0.184), (0.928, 0.562), color=MUTED, lw=0.9, ls=":")
    ax.text(0.960, 0.378, r"$\theta$", ha="center", va="center", fontsize=6.5, color=MUTED, zorder=6)

    ax.plot([0.864, 0.864, 0.013, 0.013], [0.562, 0.246, 0.246, 0.735],
            color=MUTED, lw=0.95, zorder=3)
    arrow(ax, (0.013, 0.735), (0.034, 0.735), color=MUTED, lw=0.95, head=5.8)
    ax.plot(0.117, 0.246, marker="o", markersize=2.2, color=MUTED, zorder=5)
    arrow(ax, (0.117, 0.246), (0.117, 0.295), color=MUTED, lw=0.95, head=5.8)
    ax.text(0.832, 0.405, r"$a_t$", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=INK, zorder=6)

    ax.text(0.0, 1.03, "a", transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            color=INK, ha="left", va="bottom")
    ax.text(0.028, 1.03, "Delayed PPO architecture",
            transform=ax.transAxes, fontsize=7.2, color=INK, ha="left", va="bottom")


def draw_summary(ax, data):
    regimes = [
        ("k = 4\n0% noise", "k4_n0", ("k0_n0_Z", "Z")),
        ("k = 8\n0% noise", "k8_n0", ("k0_n0_Z", "Z")),
        ("k = 4\n20% noise", "k4_n20", ("k0_n20_ZF", "ZF")),
    ]
    methods = [
        ("P", C_P, "s", 4.0, 1.05),
        ("H", C_H, "o", 4.1, 1.05),
        ("M", C_M, "v", 4.3, 1.05),
        ("Mema", C_MEMA, "*", 6.8, 1.45),
        ("F", C_F, "D", 4.2, 1.15),
    ]
    offsets = np.linspace(0.28, -0.28, len(methods))
    y_centers = [2.0, 1.0, 0.0]

    for idx, yc in enumerate(y_centers):
        if idx % 2 == 1:
            ax.axhspan(yc - 0.46, yc + 0.46, color="#f7f6f2", zorder=0)
        if idx < 2:
            ax.axhline(yc - 0.48, color="#e1e0d9", lw=0.6, zorder=1)

    for (rlabel, prefix, (ref_key, ref_txt)), yc in zip(regimes, y_centers):
        rmean, rlo, rhi = data[ref_key]
        ax.fill_betweenx([yc - 0.38, yc + 0.38], rlo, rhi, color=C_Z, alpha=0.11, lw=0, zorder=1)
        ax.plot([rmean, rmean], [yc - 0.38, yc + 0.38], color=C_Z, ls=":", lw=1.0, zorder=2)

        if prefix == "k4_n0":
            ax.text(rmean, yc + 0.415, "Z", ha="center", va="bottom",
                    fontsize=6.1, color=MUTED, zorder=5)
        elif prefix == "k4_n20":
            ax.text(rhi + 0.028, yc + 0.31, "ZF", ha="left", va="center",
                    fontsize=6.1, color=C_F, zorder=5)

        for (mcode, col, mk, ms, lw), dy in zip(methods, offsets):
            y = yc + dy
            mean, lo, hi = data[f"{prefix}_{mcode}"]
            ax.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="round", zorder=3)
            ax.plot(mean, y, marker=mk, markersize=ms, color=col,
                    markeredgecolor="#ffffff" if mcode == "Mema" else col,
                    markeredgewidth=0.35, zorder=4)

            if prefix == "k4_n0" and mcode == "Mema":
                ax.text(hi + 0.024, y, f"{mean:.2f}", ha="left", va="center",
                        fontsize=6.2, fontweight="bold", color="#9c6700", zorder=6)
            elif prefix == "k8_n0" and mcode == "Mema":
                ax.text(max(hi, rhi) + 0.026, y, f"{mean:.2f}", ha="left", va="center",
                        fontsize=6.2, fontweight="bold", color="#9c6700", zorder=6)
            elif prefix == "k4_n20" and mcode == "F":
                ax.text(mean, y - 0.105, f"{mean:.2f}", ha="center", va="top",
                        fontsize=6.2, fontweight="bold", color=C_F, zorder=6)

    ax.set_yticks(y_centers)
    ax.set_yticklabels([r[0] for r in regimes], fontsize=6.2, color=INK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0.32, 1.18)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=6.3)
    ax.set_ylim(-0.60, 2.58)
    ax.set_xlabel("Normalized score (95% CI)", fontsize=6.5, color=MUTED, labelpad=2.5)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    handles = [
        Line2D([0], [0], color=C_P, marker="s", ms=3.9, lw=1.0, label="P"),
        Line2D([0], [0], color=C_H, marker="o", ms=4.0, lw=1.0, label="H"),
        Line2D([0], [0], color=C_M, marker="v", ms=4.2, lw=1.0, label="M"),
        Line2D([0], [0], color=C_MEMA, marker="*", ms=6.2, lw=1.35, label="Mema"),
        Line2D([0], [0], color=C_F, marker="D", ms=3.9, lw=1.1, label="F"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=1, frameon=True,
              facecolor="#ffffff", edgecolor="#e1e0d9", framealpha=0.96,
              fontsize=5.9, handlelength=1.15, handletextpad=0.35, borderpad=0.30,
              labelspacing=0.20)

    ax.text(-0.23, 1.03, "b", transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            color=INK, ha="left", va="bottom")
    ax.text(-0.145, 1.03, "Score across regimes",
            transform=ax.transAxes, fontsize=7.2, color=INK, ha="left", va="bottom")


def main():
    data = load_summary()
    fig = plt.figure(figsize=(7.16, 2.56))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.96, 1.0],
                          left=0.006, right=0.990, top=0.890, bottom=0.148, wspace=0.175)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    draw_schematic(ax_a)
    draw_summary(ax_b, data)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible()]
    overlaps = []
    for i, (ta, ba) in enumerate(texts):
        for tb, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                overlaps.append((ta.get_text(), tb.get_text()))
    if overlaps:
        print("WARNING text overlaps:", overlaps)
    else:
        print("BBox check: 0 text overlaps")

    out_pdf = ROOT / "figures/overview_fig1.pdf"
    out_png = ROOT / "figures/overview_fig1.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
