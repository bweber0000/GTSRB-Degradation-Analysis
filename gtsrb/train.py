"""Training and evaluation.

Cross-entropy, Adam (lr 1e-3, weight decay 5e-4), batch size 128, cosine learning-rate schedule,
up to 30 epochs with early stopping when validation macro-F1 has not improved for 5 epochs; the
weights from the best epoch are kept.
"""
import copy
import random
import time
from dataclasses import dataclass
from itertools import islice
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from . import data as gd
from . import metrics as M
from .degradations import NAMES, SEVERITIES


@dataclass
class TrainConfig:
    max_epochs: int = 30
    patience: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 5e-4
    degrade_p: float = 0.5
    class_weighted_loss: bool = False
    amp: bool = True  # mixed precision, CUDA only
    limit_batches: Optional[int] = None  # smoke tests only: cap batches per epoch / eval set


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict(model, batches, device, amp=True, limit_batches=None):
    """Return (preds, labels, mean cross-entropy) over an iterable of (x, y) batches."""
    model.eval()
    preds, labels, loss_sum = [], [], 0.0
    for x, y in islice(batches, limit_batches):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    preds, labels = torch.cat(preds), torch.cat(labels)
    return preds, labels, loss_sum / len(labels)


def train_model(model, data, cfg, seed, device, train_degradations=(), log=print):
    """Train in place; returns the per-epoch history and the best epoch (1-based).

    `data` should already be on `device` (data.to(device)) so batches are built there.
    """
    steps_per_epoch = -(-len(data.train_labels) // cfg.batch_size)
    if cfg.limit_batches:
        steps_per_epoch = min(steps_per_epoch, cfg.limit_batches)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs * steps_per_epoch)
    weight = data.class_weights.to(device) if cfg.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    generator = torch.Generator(device=data.train_images.device).manual_seed(seed)

    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    for epoch in range(1, cfg.max_epochs + 1):
        start = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        batches = gd.train_batches(data, cfg.batch_size, train_degradations, cfg.degrade_p, generator=generator)
        for x, y in islice(batches, steps_per_epoch):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with _autocast(device, cfg.amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        preds, labels, val_loss = predict(model, gd.eval_batches(data, "val"), device, cfg.amp, cfg.limit_batches)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_loss": val_loss,
            "val_acc": M.accuracy(labels, preds),
            "val_macro_f1": M.macro_f1(labels, preds),
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.time() - start,
        }
        history.append(row)
        improved = row["val_macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
        log(f"epoch {epoch:2d}  train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f}  "
            f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f}  "
            f"{row['seconds']:.0f}s{'  *' if improved else ''}")
        if epoch - best_epoch >= cfg.patience:
            log(f"early stop: no val macro-F1 improvement for {cfg.patience} epochs")
            break

    model.load_state_dict(best_state)
    return history, best_epoch


def evaluate_all(model, data, device, splits=("val", "test"), amp=True, limit_batches=None):
    """Score on the clean set and all 20 degraded sets (4 degradations x 5 severities) per split.

    Returns (metrics, preds): metrics[split]["clean"] = {"acc", "macro_f1"},
    metrics[split][degradation][severity] = {...}; preds holds uint8 predictions per set.
    """
    metrics, preds = {}, {}
    for split in splits:
        sets = [("clean", None, None)] + [(f"{d}/{s}", d, s) for d in NAMES for s in SEVERITIES]
        split_metrics = {}
        for key, degradation, severity in sets:
            batches = gd.eval_batches(data, split, degradation, severity)
            p, y, _ = predict(model, batches, device, amp, limit_batches)
            m = {"acc": M.accuracy(y, p), "macro_f1": M.macro_f1(y, p)}
            if degradation is None:
                split_metrics["clean"] = m
                preds[f"{split}/labels"] = y.numpy().astype(np.uint8)
            else:
                split_metrics.setdefault(degradation, {})[str(severity)] = m
            preds[f"{split}/{key}"] = p.numpy().astype(np.uint8)
        metrics[split] = split_metrics
    return metrics, preds
