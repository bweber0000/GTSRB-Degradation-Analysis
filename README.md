# Cross-Degradation Generalization in Traffic Sign CNNs

Does robustness learned for one image degradation (blur, noise, darkness, fog) carry over to degradations never seen in training? A compact CNN is trained on GTSRB under 14 training conditions × 3 seeds and scored on clean and degraded test sets. Full spec: [`docs/proposal.pdf`](docs/proposal.pdf).

## Layout

| Path | What it is |
|---|---|
| `gtsrb/data.py` | Data pipeline: cached 48×48 images, track-based train/val split, normalization, train/eval batches (GPU-friendly) |
| `gtsrb/degradations.py` | The four degradations and their five severities (`SEVERITY_PARAMS`) |
| `gtsrb/model.py` | The CNN (with switches for the RQ3 ablations) |
| `gtsrb/train.py` | Training loop (Adam, cosine schedule, early stopping on val macro-F1) and evaluation on all 42 sets |
| `gtsrb/metrics.py` | Accuracy, macro-F1, degraded accuracy, relative drop, transfer gain, gap recovered |
| `gtsrb/experiments.py` | E0–E13 definitions and seeds |
| `gtsrb/runner.py` | Resumable runner: one folder of results per (experiment, seed) |
| `gtsrb/analysis.py` | Tables and figures from saved results (transfer gain, gap recovered, 2-std rule, per-class F1, confusions) |
| `GTSRB-Degradation-Analysis.ipynb` | Walkthrough of the pipeline and degradation calibration |
| `analysis.ipynb` | Results for RQ1–RQ3: figures, tables and findings, from `results/` |
| `figures/` | Figures saved by `analysis.ipynb` |
| `figures/slides/` | Presentation figures: `python -m gtsrb.slide_figures` |
| `colab_runner.ipynb` | Runs the experiments on a Colab GPU, saving to Google Drive |
| `tests/` | Pipeline checks: `python -m pytest tests` |

## Setup (local)

```
pip install -r requirements.txt
python -m pytest tests          # first run downloads GTSRB and builds the 48x48 cache in data/
```

## Running experiments

**On Colab (GPU):** open `colab_runner.ipynb` in Colab, pick a GPU runtime, add a GitHub token with read access to this repo as a Colab secret named `GITHUB_TOKEN`, then *Run all*. Each finished run is saved to `MyDrive/gtsrb/results/`. If the session disconnects, run all again: finished runs are skipped.

**Locally / any machine:**

```
python -m gtsrb.runner E0 --seeds 0 1 2 --out results
python -m gtsrb.runner                     # everything not yet done
```

## Results format

Each run writes `results/{exp}/seed{n}/`:

- `metrics.json`: accuracy and macro-F1 on the clean set and every degraded set (4 degradations × 5 severities), for val and test. Written last, so it also marks the run complete.
- `history.json`: per-epoch train/val loss, accuracy, val macro-F1, learning rate.
- `preds.npz`: predictions on every set, for per-class F1 and confusion analysis without retraining.
- `model.pt`: weights from the best epoch (not in git; kept on Drive in `MyDrive/gtsrb/results/`).
- `config.json`: experiment, hyperparameters, severities, normalization, device, git commit.

`gtsrb.runner.load_results(out_dir)` loads every completed run into one table.
