"""Slide-ready figures for the presentation (white, no in-figure titles; the slide title carries it).

Run from the repo root: python -m gtsrb.slide_figures  (writes figures/slides/)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from gtsrb import analysis as A
from gtsrb import data as gd
from gtsrb.degradations import DEGRADATIONS, NAMES, SEVERITIES

OUT = Path("figures/slides")
OUT.mkdir(parents=True, exist_ok=True)
NAVY, INK, MUTED, GRID = "#0c0a9e", "#1b1b2f", "#6b6b80", "#e3e4f0"
COLORS = A.COLORS
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "figure.facecolor": "white"})
DPI = 220

df = A.load_results("results")
da = A.degraded_accuracy(df)
clean = A.clean_accuracy(df)


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- RQ1: accuracy vs severity
fig, ax = plt.subplots(figsize=(10, 5.4))
curve = A.severity_curve(df)
xs = [0, *SEVERITIES]
ends = []
for name in NAMES:
    c = curve.loc[name]
    ax.fill_between(xs, c["mean"] - c["std"], c["mean"] + c["std"], color=COLORS[name], alpha=0.13, lw=0)
    ax.plot(xs, c["mean"], color=COLORS[name], lw=2.5, marker="o", ms=7, mec="white", mew=1.5)
    ends.append([c["mean"].iloc[-1], name])
ends.sort()
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.035)
for y, name in ends:
    ax.text(5.15, y, f"{name}  {curve.loc[(name, 5), 'mean']:.0%}", color=COLORS[name], va="center",
            fontsize=14, fontweight="bold")
ax.set_xticks(xs, ["clean", *[f"severity {s}" for s in SEVERITIES]])
ax.set_xlim(-0.2, 6.1)
ax.set_ylim(0.4, 1.0)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_ylabel("baseline test accuracy")
style(ax)
ax.text(0, 0.405, "line = mean of 3 seeds, band = ±1 SD", color=MUTED, fontsize=10.5, va="bottom")
save(fig, "rq1_severity")

# ---------------------------------------------------------------- RQ1: DA / relative drop bars
rd = A.relative_drop(df)
order = rd.loc["E0"].mean().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(6, 4))
vals = rd.loc["E0"].mean()[order] * 100
errs = rd.loc["E0"].std()[order] * 100
bars = ax.barh(range(len(order)), vals, xerr=errs, color=[COLORS[n] for n in order], height=0.6,
               error_kw=dict(ecolor=MUTED, lw=1.2, capsize=4))
for i, (v, n) in enumerate(zip(vals, order)):
    ax.text(v + errs[n] + 1, i, f"{v:.0f}%", va="center", fontsize=14, color=INK, fontweight="bold")
ax.set_yticks(range(len(order)), order, fontsize=14, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 36)
ax.set_xlabel("relative drop: share of clean accuracy lost (avg over 5 severities)")
style(ax, "x")
save(fig, "rq1_relative_drop")

# ---------------------------------------------------------------- RQ2: 4x4 transfer matrix
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#b8312f", "#e34948", "#f4f4f8", "#6d6ce0", NAVY])


def heatmap(effects, row_labels, name, figsize, col_extra=None, box_seen=True, lim=None):
    m, s, sig = effects["mean"], effects["std"], effects["significant"]
    fig, ax = plt.subplots(figsize=figsize)
    lim = lim or np.nanmax(np.abs(m.values))
    ax.imshow(m.values.astype(float), cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i, exp in enumerate(m.index):
        for j, col in enumerate(m.columns):
            v = m.iloc[i, j]
            strong = abs(v) > 0.4 * lim
            color = "white" if strong else (INK if sig.iloc[i, j] else MUTED)
            ax.text(j, i - 0.1, f"{v:+.1f}", ha="center", va="center", fontsize=17,
                    color=color, fontweight="bold" if sig.iloc[i, j] else "normal")
            ax.text(j, i + 0.25, f"± {s.iloc[i, j]:.1f}", ha="center", va="center", fontsize=10.5, color=color)
            if box_seen and col in A.EXPERIMENTS[exp].train_degradations:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=2.2))
    ax.set_xticks(range(len(m.columns)), [f"tested on\n{c}" for c in m.columns], fontsize=13, color=INK)
    ax.set_yticks(range(len(m)), row_labels, fontsize=13, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(m.columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(m)), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    save(fig, name)


single = [f"E{i}" for i in range(1, 5)]
gain = A.effect_table(da, single)
heatmap(gain, [f"trained on\n{A.EXPERIMENTS[e].train_degradations[0]}" for e in single], "rq2_transfer_matrix", (8.5, 6.2))

# ---------------------------------------------------------------- RQ2: leave-one-out dumbbell
gap = A.gap_recovered(da)
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, held in enumerate(gap.index):
    r = gap.loc[held]
    b, h, d = r["baseline DA"] * 100, r["held-out DA"] * 100, r["direct DA"] * 100
    ax.plot([b, d], [i, i], color=GRID, lw=10, solid_capstyle="round", zorder=1)
    ax.plot([b, h], [i, i], color=NAVY, lw=10, solid_capstyle="round", alpha=0.3, zorder=2)
    ax.plot([d, d], [i - 0.28, i + 0.28], color=INK, lw=3, zorder=3)
    ax.scatter([b], [i], s=140, color="white", edgecolor=MUTED, lw=2, zorder=4)
    ax.scatter([h], [i], s=170, color=NAVY, edgecolor="white", lw=2, zorder=5)
    ax.text(d + 1.2, i, f"{r['gap recovered']:.0%} recovered", va="center", fontsize=14, color=INK, fontweight="bold")
ax.set_yticks(range(len(gap)), [f"{h}\n(model {gap.loc[h, 'leave-one-out model']})" for h in gap.index], fontsize=13, color=INK)
ax.invert_yaxis()
ax.set_xlim(66, 112)
ax.set_xticks(range(70, 101, 5))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlabel("degraded accuracy (DA) on the held-out degradation")
style(ax, "x")
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec=MUTED, mew=2, label="baseline (E0)"),
           Line2D([], [], marker="o", ls="", ms=12, mfc=NAVY, mec="white", label="trained on the other 3 (never saw it)"),
           Line2D([], [], marker="|", ls="", ms=16, mew=3, color=INK, label="trained on it directly (E1–E4)")]
ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=11.5)
save(fig, "rq2_leave_one_out")

# ---------------------------------------------------------------- RQ3: ablation heatmap (DA change, with clean)
abl = ["E10", "E11", "E12", "E13"]
per_seed = da.copy()
per_seed.insert(0, "clean", clean)
eff = A.effect_table(per_seed, abl)
labels = {"E10": "no dropout", "E11": "no batch norm", "E12": "no weight decay", "E13": "none of the three"}
m = eff["mean"]
fig_lim = np.nanmax(np.abs(m.values))
heatmap(eff, [f"{labels[e]}\n({e})" for e in abl], "rq3_ablation", (9.5, 5.2), box_seen=False, lim=fig_lim)

# ---------------------------------------------------------------- Failure cases: blur 5, baseline vs blur-trained
data = gd.build_data("./data")
labels_t = data.test_labels.numpy()
p0 = np.load("results/E0/seed0/preds.npz")
p1 = np.load("results/E1/seed0/preds.npz")
cases = [(1, 5), (3, 15), (14, 17), (6, 32)]  # (true, baseline prediction under blur 5)
imgs = data.test_images.float() / 255
contrast = imgs.std(dim=(1, 2, 3)).numpy()
picks = []
for t, wrong in cases:
    idx = np.where((labels_t == t) & (p0["test/blur/5"] == wrong) & (p1["test/blur/5"] == t) & (p0["test/clean"] == t))[0]
    picks.append(idx[np.argsort(contrast[idx])[len(idx) * 3 // 4]])

short = {1: "30 km/h", 5: "80 km/h", 3: "60 km/h", 15: "No vehicles", 14: "Stop", 17: "No entry",
         6: "End of 80 km/h", 32: "End of all limits"}
fig, axes = plt.subplots(2, len(picks), figsize=(11, 5.5), gridspec_kw=dict(hspace=0.12, wspace=0.25))
for col, (i, (t, wrong)) in enumerate(zip(picks, cases)):
    x = imgs[i]
    xb = gd.quantize(DEGRADATIONS["blur"](x.unsqueeze(0), 5)[0])
    for row, im in enumerate([x, xb]):
        ax = axes[row, col]
        ax.imshow(im.permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0, col].set_title(f"true: {short[t]}", fontsize=13, color=INK, fontweight="bold", pad=8)
    axes[1, col].set_xlabel(f"baseline: {short[wrong]}  ✗\nblur-trained: {short[t]}  ✓", fontsize=12,
                            color=INK, labelpad=8, linespacing=1.5)
axes[0, 0].set_ylabel("clean", fontsize=13, color=MUTED, labelpad=10)
axes[1, 0].set_ylabel("blur, severity 5", fontsize=13, color=MUTED, labelpad=10)
save(fig, "failure_cases_blur")

# confusion counts for the caption
for t, wrong in cases:
    n = sum(int(((np.load(f"results/E0/seed{s}/preds.npz")["test/blur/5"] == wrong) & (labels_t == t)).sum()) for s in range(3))
    print(f"{short[t]} -> {short[wrong]}: {n / (3 * (labels_t == t).sum()):.0%} of {short[t]} test images (E0, blur 5, avg 3 seeds)")

# ---------------------------------------------------------------- experiment design table
from matplotlib.patches import FancyBboxPatch, Rectangle

BAND, PURPLE = "#f3f3fb", "#7b4fe0"
rows = [("RQ1", "E0", "Baseline (clean only)", "")]
rows += [("RQ2", f"E{1 + i}", f"Clean + {n}", (n,)) for i, n in enumerate(NAMES)]
rows += [("RQ2", f"E{5 + i}", f"Clean + all but {n}", tuple(m for m in NAMES if m != n)) for i, n in enumerate(NAMES)]
rows += [("RQ2", "E9", "Clean + all four (upper bound)", NAMES)]
rows += [("RQ3", e, f"Baseline − {what}", "") for e, what in
         [("E10", "dropout"), ("E11", "batch norm"), ("E12", "weight decay"), ("E13", "all three")]]
W, H = 10.5, 5.9
fig = plt.figure(figsize=(W, H), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
ax.add_patch(FancyBboxPatch((0.05, 0.05), W - 0.1, H - 0.1, boxstyle="round,pad=0,rounding_size=0.18", fc="white", ec=GRID, lw=1.2))
x_rq, x_e, x_cond = 0.4, 1.9, 2.6
x_cols = [6.6, 7.55, 8.5, 9.45]
L, R = 0.3, W - 0.3
top = 0.95
rh = (H - 0.3 - top) / len(rows)
ax.text((x_cols[0] + x_cols[-1]) / 2, 0.32, "degraded images seen in training", fontsize=9.5, color=MUTED, ha="center", va="center", style="italic")
ax.plot([x_cols[0] - 0.35, x_cols[-1] + 0.35], [0.45, 0.45], color=GRID, lw=1)
hy = top - 0.2
for x, label, ha in [(x_rq, "Question", "left"), (x_e, "Exp", "left"), (x_cond, "Training condition", "left"),
                     *[(x, n.capitalize(), "center") for x, n in zip(x_cols, NAMES)]]:
    ax.text(x, hy, label, fontsize=11, color=MUTED, fontweight="bold", va="center", ha=ha)
ax.plot([L, R], [top, top], color=NAVY, lw=1.5)
groups = {}
for i, (rq, e, cond, seen) in enumerate(rows):
    y0 = top + i * rh
    yc = y0 + rh / 2
    groups.setdefault(rq, [y0, y0 + rh])[1] = y0 + rh
    if len(seen) == 3:
        ax.add_patch(Rectangle((x_e - 0.15, y0), R - (x_e - 0.15), rh, fc=BAND, ec="none"))
    ax.text(x_e, yc, e, fontsize=11.5, color=NAVY, fontweight="bold", va="center")
    ax.text(x_cond, yc, cond, fontsize=11.5, color=INK, va="center")
    for x, n in zip(x_cols, NAMES):
        if n in seen:
            ax.text(x, yc, "✓", fontsize=15, color=NAVY, ha="center", va="center", fontweight="bold")
        elif len(seen) == 3:
            ax.text(x, yc, "held out", fontsize=9, color=PURPLE, ha="center", va="center", style="italic")
        else:
            ax.text(x, yc, "·", fontsize=12, color="#c4c5d6", ha="center", va="center")
    if i < len(rows) - 1:
        if rows[i + 1][0] != rq:
            ax.plot([L, R], [y0 + rh] * 2, color=NAVY, lw=1, alpha=0.5)
        else:
            ax.plot([x_e - 0.15, R], [y0 + rh] * 2, color=GRID, lw=0.8)
for rq, (a, b) in groups.items():
    m = (a + b) / 2
    sub = {"RQ1": "Sensitivity", "RQ2": "Transfer", "RQ3": "Regularization"}[rq]
    if rq == "RQ1":
        ax.text(x_rq, m, rq, fontsize=10.5, color=NAVY, fontweight="bold", va="center")
        ax.text(x_rq + 0.42, m, sub, fontsize=9.5, color=NAVY, va="center")
    else:
        ax.text(x_rq, m - 0.12, rq, fontsize=10.5, color=NAVY, fontweight="bold", va="center")
        ax.text(x_rq, m + 0.12, sub, fontsize=9.5, color=NAVY, va="center")
fig.savefig(OUT / "experiment_design.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("done", sorted(p.name for p in OUT.iterdir()))
