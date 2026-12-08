"""Metrics from the proposal.

Per evaluation set: accuracy and macro-F1 (F1 averaged over all 43 classes).
Across sets (computed from saved results):
- Degraded accuracy (DA): accuracy on one degradation averaged over its 5 severities
- Relative drop: (clean accuracy - DA) / clean accuracy
- Transfer gain: model DA on degradation Y - baseline DA on Y
- Gap recovered: (held-out model DA - baseline DA) / (directly trained model DA - baseline DA)
"""
import torch

from .data import NUM_CLASSES


def confusion_matrix(labels, preds, num_classes=NUM_CLASSES):
    """[true, predicted] counts."""
    labels, preds = torch.as_tensor(labels).long(), torch.as_tensor(preds).long()
    flat = torch.bincount(labels * num_classes + preds, minlength=num_classes ** 2)
    return flat.view(num_classes, num_classes)


def per_class_f1(labels, preds, num_classes=NUM_CLASSES):
    cm = confusion_matrix(labels, preds, num_classes).double()
    tp = cm.diag()
    denom = cm.sum(0) + cm.sum(1)  # (tp + fp) + (tp + fn)
    return torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))


def accuracy(labels, preds):
    return (torch.as_tensor(labels) == torch.as_tensor(preds)).double().mean().item()


def macro_f1(labels, preds, num_classes=NUM_CLASSES):
    return per_class_f1(labels, preds, num_classes).mean().item()


def degraded_accuracy(set_metrics, degradation, metric="acc"):
    """`set_metrics` is one split of a run's metrics, e.g. metrics["test"]."""
    per_severity = set_metrics[degradation]
    return sum(m[metric] for m in per_severity.values()) / len(per_severity)


def relative_drop(set_metrics, degradation):
    clean = set_metrics["clean"]["acc"]
    return (clean - degraded_accuracy(set_metrics, degradation)) / clean


def transfer_gain(model_da, baseline_da):
    return model_da - baseline_da


def gap_recovered(held_out_da, baseline_da, direct_da):
    return (held_out_da - baseline_da) / (direct_da - baseline_da)
