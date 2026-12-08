"""Figures for inspecting the pipeline and calibrating degradations."""
import textwrap

import matplotlib.pyplot as plt
import torch

from . import data as gd
from .degradations import DEGRADATIONS, SEVERITY_PARAMS


def _label(class_id, width=16):
    return "\n".join(textwrap.wrap(gd.CLASS_NAMES[int(class_id)], width))


def show_batch(x, y, mean, std, n=36, cols=9):
    """Grid of (normalized) images with their class names."""
    images = gd.denormalize(x[:n].cpu(), mean.cpu(), std.cpu())
    rows = -(-min(n, len(images)) // cols)
    plt.figure(figsize=(12, 1.5 * rows))
    for i, image in enumerate(images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(image.permute(1, 2, 0).numpy())
        plt.title(_label(y[i]), fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def calibration_examples(data, classes=(1, 2, 5, 14, 27), dark_class=5):
    """Val indices: a clear image of each class (75th percentile of contrast) and a very dark one."""
    images = data.val_images.float()
    contrast = images.std(dim=(1, 2, 3))
    brightness = images.mean(dim=(1, 2, 3))
    picks = []
    for c in classes:
        idx = (data.val_labels == c).nonzero().squeeze(1)
        picks.append(idx[contrast[idx].argsort()[3 * len(idx) // 4]].item())
    idx = (data.val_labels == dark_class).nonzero().squeeze(1)
    picks.append(idx[brightness[idx].argsort()[len(idx) // 10]].item())  # 10th percentile
    return picks


def show_severity_grid(data, name, picks, seed=0):
    """Rows: images; columns: clean, then severity 1-5 (degraded and 8-bit quantized)."""
    fn = DEGRADATIONS[name]
    fig, axes = plt.subplots(len(picks), 6, figsize=(9, 1.6 * len(picks)))
    for row, i in enumerate(picks):
        x = data.val_images[i].cpu().float() / 255
        for col in range(6):
            y = x if col == 0 else gd.quantize(fn(x, col, torch.Generator().manual_seed(seed + i)))
            ax = axes[row, col]
            ax.imshow(y.permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title("clean" if col == 0 else f"sev {col}\n{SEVERITY_PARAMS[name][col - 1]}", fontsize=9)
            if col == 0:
                ax.set_ylabel(_label(data.val_labels[i], 14), fontsize=8)
    fig.suptitle(name, fontsize=13)
    plt.tight_layout()
    plt.show()
