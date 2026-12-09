"""Tables and figures from saved results (no retraining).

Significance rule (proposal): an effect counts only if its mean across the 3 seeds is larger than
two standard deviations of the seed-to-seed variation. Effects are computed per seed (model seed s
minus baseline seed s), then mean and sample std (ddof=1) are taken over the 3 seeds.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import data as gd
from .degradations import NAMES, SEVERITIES
from .experiments import DIRECT, EXPERIMENTS, HELD_OUT, SEEDS
from .metrics import confusion_matrix, per_class_f1
from .runner import load_results

# categorical slots in fixed order, one per degradation; diverging blue (gain) <-> red (loss)
COLORS = dict(zip(NAMES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#b8312f", "#e34948", "#f0efec", "#2a78d6", "#184f95"])
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


# ---------------------------------------------------------------- tables

def clean_accuracy(df, split="test"):
    """[exp, seed] -> clean accuracy."""
    rows = df[(df.split == split) & (df.degradation == "clean")]
    return rows.set_index(["exp_id", "seed"]).acc.sort_index()


def degraded_accuracy(df, split="test"):
    """[(exp, seed), degradation] -> DA (accuracy averaged over the 5 severities)."""
    rows = df[(df.split == split) & (df.degradation != "clean")]
    return rows.groupby(["exp_id", "seed", "degradation"]).acc.mean().unstack()[list(NAMES)]


def relative_drop(df, split="test"):
    return 1 - degraded_accuracy(df, split).div(clean_accuracy(df, split), axis=0)


def seed_effect(per_seed, exp, base="E0"):
    """Per-seed difference exp - base for each column -> (mean, std, significant)."""
    diff = per_seed.loc[exp].values - per_seed.loc[base].values
    mean, std = diff.mean(0), diff.std(0, ddof=1)
    return mean, std, np.abs(mean) > 2 * std


def effect_table(per_seed, exps, base="E0", scale=100):
    """Mean / std / significant tables (exps x columns), in percentage points by default."""
    out = {k: pd.DataFrame(index=exps, columns=per_seed.columns, dtype=float) for k in ("mean", "std")}
    out["significant"] = pd.DataFrame(index=exps, columns=per_seed.columns, dtype=bool)
    for e in exps:
        mean, std, sig = seed_effect(per_seed, e, base)
        out["mean"].loc[e], out["std"].loc[e], out["significant"].loc[e] = mean * scale, std * scale, sig
    return out


def format_effects(effects, decimals=1):
    """'+5.8 ± 2.7 *' strings; * = passes the 2-std rule."""
    m, s, sig = effects["mean"], effects["std"], effects["significant"]
    out = m.copy().astype(object)
    for e in m.index:
        for c in m.columns:
            out.loc[e, c] = f"{m.loc[e, c]:+.{decimals}f} ± {s.loc[e, c]:.{decimals}f}" + (" *" if sig.loc[e, c] else "")
    return out


def gap_recovered(da, base="E0"):
    """Leave-one-out table: how much of the direct-training gain the held-out model gets for free.
    Ratio of seed means (per-seed ratios are unstable when the direct gain is small)."""
    rows = []
    for exp, held in HELD_OUT.items():
        b, direct, loo, every = (da.loc[e][held].values for e in (base, DIRECT[held], exp, "E9"))
        gain_direct, gain_loo = direct - b, loo - b
        rows.append({
            "held-out degradation": held, "leave-one-out model": exp, "direct model": DIRECT[held],
            "baseline DA": b.mean(), "direct DA": direct.mean(), "held-out DA": loo.mean(), "E9 DA": every.mean(),
            "gap recovered": gain_loo.mean() / gain_direct.mean(),
            "gap recovered (per seed)": np.round(gain_loo / gain_direct, 2).tolist(),
            "E9 / direct": (every - b).mean() / gain_direct.mean(),
        })
    return pd.DataFrame(rows).set_index("held-out degradation")


def severity_curve(df, exp="E0", split="test"):
    """[degradation, severity] mean and std over seeds, severity 0 = clean."""
    rows = df[(df.split == split) & (df.exp_id == exp)]
    clean = rows[rows.degradation == "clean"].acc
    out = rows[rows.degradation != "clean"].groupby(["degradation", "severity"]).acc.agg(["mean", "std"])
    for name in NAMES:
        out.loc[(name, 0), :] = [clean.mean(), clean.std()]
    return out.sort_index()


# ---------------------------------------------------------------- figures

def plot_severity(df, exp="E0", split="test", ax=None):
    """Figure 1: accuracy vs severity per degradation, mean over seeds with ±1 std band."""
    curve = severity_curve(df, exp, split)
    ax = ax or plt.subplots(figsize=(7, 4.2))[1]
    xs = [0, *SEVERITIES]
    ends = []
    for name in NAMES:
        c = curve.loc[name]
        ax.fill_between(xs, c["mean"] - c["std"], c["mean"] + c["std"], color=COLORS[name], alpha=0.15, lw=0)
        ax.plot(xs, c["mean"], color=COLORS[name], lw=2, marker="o", ms=5, mec="white", mew=1, label=name)
        ends.append([c["mean"].iloc[-1], name])
    # direct labels at line ends, nudged apart
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.03)
    for y, name in ends:
        ax.text(5.15, y, f"{name} {curve.loc[(name, 5), 'mean']:.0%}", color=INK, va="center", fontsize=9)
    ax.set_xticks(xs, ["clean", *[f"sev {s}" for s in SEVERITIES]])
    ax.set_xlim(-0.2, 5.9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel(f"{split} accuracy", color=MUTED)
    ax.set_title(f"{exp}: accuracy vs. severity (mean of {len(SEEDS)} seeds, band = ±1 std)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _style(ax)
    return ax


def plot_transfer_heatmap(effects, ax=None, title="Transfer gain: DA − baseline DA (percentage points)"):
    """Figure 2: rows = training condition, columns = test degradation. Bold = passes the 2-std rule;
    boxed = degradation seen in training."""
    m, s, sig = effects["mean"], effects["std"], effects["significant"]
    ax = ax or plt.subplots(figsize=(7.5, 0.55 * len(m) + 1.2))[1]
    lim = np.nanmax(np.abs(m.values))
    ax.imshow(m.values.astype(float), cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i, exp in enumerate(m.index):
        seen = EXPERIMENTS[exp].train_degradations
        for j, name in enumerate(m.columns):
            v = m.iloc[i, j]
            dark = abs(v) > 0.55 * lim
            ax.text(j, i, f"{v:+.1f}\n± {s.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if dark else (INK if sig.iloc[i, j] else MUTED),
                    fontweight="bold" if sig.iloc[i, j] else "normal")
            if name in seen:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
    ax.set_xticks(range(len(m.columns)), [f"test: {c}" for c in m.columns])
    ax.set_yticks(range(len(m)), [f"{e}  {EXPERIMENTS[e].description}" for e in m.index], fontsize=9)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11)
    return ax


def plot_loss_curves(out_dir, exps, seed=0):
    """Train/val loss per epoch, one panel per experiment (best epoch marked)."""
    cols = min(4, len(exps))
    rows = -(-len(exps) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), sharey=True, squeeze=False)
    for ax, exp in zip(axes.flat, exps):
        h = json.loads((Path(out_dir) / exp / f"seed{seed}" / "history.json").read_text())
        best = json.loads((Path(out_dir) / exp / f"seed{seed}" / "metrics.json").read_text())["best_epoch"]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["train_loss"] for r in h], color=COLORS["blur"], lw=2, label="train")
        ax.plot(ep, [r["val_loss"] for r in h], color=COLORS["noise"], lw=2, label="val")
        ax.axvline(best, color=MUTED, lw=1, ls="--")
        ax.set_title(f"{exp} seed {seed}", fontsize=9, loc="left")
        ax.set_yscale("log")
        _style(ax)
    for ax in axes.flat[len(exps):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.supxlabel("epoch (dashed = best epoch, kept)", fontsize=9, color=MUTED)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- per-class

def load_preds(out_dir, exp, seed):
    return np.load(Path(out_dir) / exp / f"seed{seed}" / "preds.npz")


def per_class_f1_table(out_dir, exps, set_key="test/clean", seeds=SEEDS):
    """[class, exp] -> per-class F1 averaged over seeds. set_key e.g. 'test/blur/5'."""
    split = set_key.split("/")[0]
    cols = {}
    for exp in exps:
        f1 = []
        for s in seeds:
            p = load_preds(out_dir, exp, s)
            f1.append(per_class_f1(p[f"{split}/labels"], p[set_key]).numpy())
        cols[exp] = np.mean(f1, 0)
    out = pd.DataFrame(cols)
    out.index = pd.Index([gd.CLASS_NAMES[c] for c in range(gd.NUM_CLASSES)], name="class")
    return out


def top_confusions(out_dir, exp, set_key, k=8, seeds=SEEDS):
    """Most frequent (true -> predicted) mistakes, summed over seeds, with the share of the true class."""
    split = set_key.split("/")[0]
    cm = sum(confusion_matrix(load_preds(out_dir, exp, s)[f"{split}/labels"],
                              load_preds(out_dir, exp, s)[set_key]).numpy() for s in seeds)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    rows = []
    for idx in flat:
        t, p = divmod(int(idx), cm.shape[1])
        rows.append({"true": gd.CLASS_NAMES[t], "predicted": gd.CLASS_NAMES[p], "count": int(off[t, p]),
                     "share of true class": off[t, p] / cm[t].sum()})
    return pd.DataFrame(rows)


__all__ = [
    "load_results", "clean_accuracy", "degraded_accuracy", "relative_drop", "seed_effect", "effect_table",
    "format_effects", "gap_recovered", "severity_curve", "plot_severity", "plot_transfer_heatmap",
    "plot_loss_curves", "per_class_f1_table", "top_confusions",
]
