"""Run experiments resumably.

Each (experiment, seed) run writes to {out_dir}/{exp_id}/seed{seed}/:
    config.json   experiment, training config, environment, severities, git commit
    history.json  per-epoch train/val loss, accuracy, val macro-F1, learning rate
    model.pt      weights from the best epoch
    preds.npz     predictions on every clean/degraded val and test set (+ labels)
    metrics.json  accuracy and macro-F1 on every set; written last = the run is complete
Runs whose metrics.json exists are skipped, so after a disconnect just run the queue again.

Command line:  python -m gtsrb.runner E0 E1 --seeds 0 1 2 --out results --data data
"""
import argparse
import json
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import data as gd
from .degradations import FOG_GRAY, SEVERITY_PARAMS
from .experiments import EXPERIMENTS, RUN_ORDER, SEEDS
from .model import TrafficSignCNN
from .train import TrainConfig, evaluate_all, get_device, set_seed, train_model


def run_dir(out_dir, exp_id, seed):
    return Path(out_dir) / exp_id / f"seed{seed}"


def is_done(out_dir, exp_id, seed):
    return (run_dir(out_dir, exp_id, seed) / "metrics.json").exists()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:
        return None


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1))


def run_experiment(exp_id, seed, data, out_dir, device=None, cfg=None, overwrite=False, log=print):
    """Train and evaluate one (experiment, seed); returns its metrics. `data` should be on `device`."""
    path = run_dir(out_dir, exp_id, seed)
    if is_done(out_dir, exp_id, seed) and not overwrite:
        log(f"[{exp_id} seed {seed}] already done, skipping")
        return json.loads((path / "metrics.json").read_text())

    exp = EXPERIMENTS[exp_id]
    device = device or get_device()
    cfg = cfg or TrainConfig()
    if not exp.weight_decay:
        cfg = replace(cfg, weight_decay=0.0)
    log(f"[{exp_id} seed {seed}] {exp.description} on {device}")

    set_seed(seed)
    model = TrafficSignCNN(dropout=exp.dropout, batchnorm=exp.batchnorm).to(device)
    start = time.time()
    history, best_epoch = train_model(model, data, cfg, seed, device, exp.train_degradations, log)
    train_seconds = time.time() - start
    metrics, preds = evaluate_all(model, data, device, amp=cfg.amp, limit_batches=cfg.limit_batches)

    path.mkdir(parents=True, exist_ok=True)
    _write_json(path / "config.json", {
        "experiment": asdict(exp),
        "seed": seed,
        "train_config": asdict(cfg),
        "severity_params": SEVERITY_PARAMS,
        "fog_gray": FOG_GRAY,
        "normalization": {"mean": data.mean.tolist(), "std": data.std.tolist()},
        "split_seed": gd.SPLIT_SEED,
        "eval_seed": gd.EVAL_SEED,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "git_commit": _git_commit(),
    })
    _write_json(path / "history.json", history)
    torch.save(model.state_dict(), path / "model.pt")
    np.savez_compressed(path / "preds.npz", **preds)
    summary = {"exp_id": exp_id, "seed": seed, "best_epoch": best_epoch, "epochs_trained": len(history),
               "train_seconds": train_seconds, **metrics}
    _write_json(path / "metrics.json", summary)  # last: marks the run complete
    log(f"[{exp_id} seed {seed}] done in {(time.time() - start) / 60:.1f} min: best epoch {best_epoch}, "
        f"clean test acc {metrics['test']['clean']['acc']:.4f}, F1 {metrics['test']['clean']['macro_f1']:.4f}")
    return summary


def run_all(data, out_dir, exp_ids=RUN_ORDER, seeds=SEEDS, device=None, cfg=None, log=print):
    """Run every (experiment, seed) not yet done, seeds outermost so each experiment gets a first
    result early."""
    for seed in seeds:
        for exp_id in exp_ids:
            run_experiment(exp_id, seed, data, out_dir, device, cfg, log=log)


def progress(out_dir, exp_ids=RUN_ORDER, seeds=SEEDS):
    """Table of which runs are complete."""
    done = sum(is_done(out_dir, e, s) for e in exp_ids for s in seeds)
    lines = [f"{done}/{len(exp_ids) * len(seeds)} runs complete", "       " + " ".join(f"s{s}" for s in seeds)]
    for e in exp_ids:
        lines.append(f"{e:6s} " + " ".join(" x" if is_done(out_dir, e, s) else " ." for s in seeds))
    return "\n".join(lines)


def load_results(out_dir):
    """Long-form table of every completed run: one row per (exp, seed, split, set)."""
    import pandas as pd
    rows = []
    for f in sorted(Path(out_dir).glob("*/seed*/metrics.json")):
        m = json.loads(f.read_text())
        for split in ("val", "test"):
            for degradation, entry in m[split].items():
                if degradation == "clean":
                    rows.append({"exp_id": m["exp_id"], "seed": m["seed"], "split": split,
                                 "degradation": "clean", "severity": 0, **entry})
                    continue
                for severity, values in entry.items():
                    rows.append({"exp_id": m["exp_id"], "seed": m["seed"], "split": split,
                                 "degradation": degradation, "severity": int(severity), **values})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate experiments resumably.")
    parser.add_argument("experiments", nargs="*", default=RUN_ORDER, help="e.g. E0 E1 (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", default="results")
    parser.add_argument("--data", default="data")
    parser.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    parser.add_argument("--limit-batches", type=int, default=None, help="smoke tests only")
    args = parser.parse_args()

    device = get_device()
    data = gd.build_data(args.data).to(device)
    cfg = TrainConfig(max_epochs=args.max_epochs, limit_batches=args.limit_batches)
    run_all(data, args.out, args.experiments, args.seeds, device, cfg)
    print(progress(args.out, args.experiments, args.seeds))


if __name__ == "__main__":
    main()
