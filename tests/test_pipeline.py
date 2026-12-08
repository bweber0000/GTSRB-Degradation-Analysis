"""Run with:  python -m pytest tests  (needs the cached data in ./data; built on first run)."""
import numpy as np
import pytest
import torch

from gtsrb import data as gd
from gtsrb import degradations as D
from gtsrb import metrics as M
from gtsrb.experiments import EXPERIMENTS, HELD_OUT, RUN_ORDER
from gtsrb.model import TrafficSignCNN


@pytest.fixture(scope="module")
def data():
    return gd.build_data("data")


def test_split_sizes_and_classes(data):
    assert len(data.train_labels) + len(data.val_labels) == 26640
    assert len(data.test_labels) == 12630
    assert (data.train_counts > 0).all() and (data.val_counts > 0).all()
    share = len(data.val_labels) / 26640
    assert 0.18 < share < 0.22


def test_no_track_in_both_train_and_val(data):
    _, labels, paths = gd.load_resized("data", "train")
    tracks = lambda inds: {gd.track_key(paths[i], int(labels[i])) for i in inds.tolist()}
    assert not tracks(data.train_inds) & tracks(data.val_inds)


def test_split_is_fixed(data):
    _, labels, paths = gd.load_resized("data", "train")
    train_inds, val_inds = gd.split_by_track(paths, labels.tolist())
    assert train_inds == data.train_inds.tolist() and val_inds == data.val_inds.tolist()


def test_train_batches(data):
    g = lambda: torch.Generator().manual_seed(0)
    x, y = next(gd.train_batches(data, 128, D.NAMES, generator=g()))
    assert x.shape == (128, 3, 48, 48) and x.dtype == torch.float32 and y.shape == (128,)
    x2, y2 = next(gd.train_batches(data, 128, D.NAMES, generator=g()))
    assert torch.equal(x, x2) and torch.equal(y, y2)  # same seed -> same batch
    raw = gd.denormalize(x, data.mean, data.std) * 255
    assert torch.allclose(raw, raw.round(), atol=1e-3)  # 8-bit values


@pytest.mark.parametrize("name", D.NAMES)
def test_eval_sets_are_reproducible(data, name):
    a, ya = next(gd.eval_batches(data, "val", name, 5))
    b, yb = next(gd.eval_batches(data, "val", name, 5))
    assert torch.equal(a, b) and torch.equal(ya, yb)
    clean, _ = next(gd.eval_batches(data, "val"))
    assert not torch.equal(a, clean)


@pytest.mark.parametrize("name", D.NAMES)
def test_severity_is_monotonic(data, name):
    x = data.val_images[:64].float() / 255
    diffs = [(gd.quantize(D.DEGRADATIONS[name](x, s, torch.Generator().manual_seed(0))) - x).abs().mean()
             for s in D.SEVERITIES]
    assert all(a < b for a, b in zip(diffs, diffs[1:]))


def test_random_degrade_probability(data):
    x = data.val_images[:256].float() / 255
    assert torch.equal(D.random_degrade(x, D.NAMES, p=0.0), x)
    changed = (D.random_degrade(x, ["darkness"], p=1.0) != x).flatten(1).any(1)
    assert changed.all()
    half = (D.random_degrade(x, ["darkness"], p=0.5, generator=torch.Generator().manual_seed(0)) != x)
    assert 0.35 < half.flatten(1).any(1).float().mean() < 0.65


def test_zero_affine_is_identity(data):
    x = data.val_images[:8].float() / 255
    assert torch.allclose(gd.random_affine(x, max_degrees=0, max_translate=0), x, atol=1e-5)


@pytest.mark.parametrize("dropout,batchnorm", [(True, True), (False, True), (True, False), (False, False)])
def test_model_variants(dropout, batchnorm):
    model = TrafficSignCNN(dropout=dropout, batchnorm=batchnorm)
    assert model(torch.randn(4, 3, 48, 48)).shape == (4, 43)
    has = lambda t: any(isinstance(m, t) for m in model.modules())
    assert has(torch.nn.Dropout) == dropout and has(torch.nn.BatchNorm2d) == batchnorm


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 43, 2000)
    p = np.where(rng.random(2000) < 0.7, y, rng.integers(0, 43, 2000))
    assert M.macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_experiments():
    assert len(EXPERIMENTS) == 14 and sorted(RUN_ORDER) == sorted(EXPERIMENTS)
    for exp_id, held_out in HELD_OUT.items():
        exp = EXPERIMENTS[exp_id]
        assert len(exp.train_degradations) == 3 and held_out not in exp.train_degradations
    assert EXPERIMENTS["E9"].train_degradations == D.NAMES
