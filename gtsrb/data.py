"""GTSRB data pipeline.

1. Every image is resized to 48x48 once and cached as a uint8 tensor ({root}/gtsrb48_{split}.pt).
2. The official training set is split into train/val by track (about 30 consecutive frames of one
   physical sign), stratified by class, with a fixed seed shared by every experiment.
3. Normalization statistics come from the training portion only.
4. Batches are built directly from the cached tensors, on whatever device they live on (GPU on
   Colab), in this order: geometric augmentation (train only) -> degradation -> 8-bit quantization
   -> normalization.
"""
import math
import random
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from . import degradations as D

NUM_CLASSES = 43
IMG_SIZE = 48
SPLIT_SEED = 42  # fixed so every experiment and training seed sees the same train/val split
EVAL_SEED = 1234  # seeds the randomness (noise) of the fixed degraded val/test sets
EVAL_BATCH_SIZE = 1000  # fixed: degraded eval sets are generated chunk by chunk with this size

CLASS_NAMES = [
    "Speed limit (20km/h)",                      # 0
    "Speed limit (30km/h)",                      # 1
    "Speed limit (50km/h)",                      # 2
    "Speed limit (60km/h)",                      # 3
    "Speed limit (70km/h)",                      # 4
    "Speed limit (80km/h)",                      # 5
    "End of speed limit (80km/h)",               # 6
    "Speed limit (100km/h)",                     # 7
    "Speed limit (120km/h)",                     # 8
    "No passing",                                # 9
    "No passing for vehicles over 3.5 tons",     # 10
    "Right-of-way at next intersection",         # 11
    "Priority road",                             # 12
    "Yield",                                     # 13
    "Stop",                                      # 14
    "No vehicles",                               # 15
    "Vehicles over 3.5 tons prohibited",         # 16
    "No entry",                                  # 17
    "General caution",                           # 18
    "Dangerous curve to the left",               # 19
    "Dangerous curve to the right",              # 20
    "Double curve",                              # 21
    "Bumpy road",                                # 22
    "Slippery road",                             # 23
    "Road narrows on the right",                 # 24
    "Road work",                                 # 25
    "Traffic signals",                           # 26
    "Pedestrians",                               # 27
    "Children crossing",                         # 28
    "Bicycles crossing",                         # 29
    "Beware of ice/snow",                        # 30
    "Wild animals crossing",                     # 31
    "End of all speed and passing limits",       # 32
    "Turn right ahead",                          # 33
    "Turn left ahead",                           # 34
    "Ahead only",                                # 35
    "Go straight or right",                      # 36
    "Go straight or left",                       # 37
    "Keep right",                                # 38
    "Keep left",                                 # 39
    "Roundabout mandatory",                      # 40
    "End of no passing",                         # 41
    "End of no passing by vehicles over 3.5 tons"  # 42
]


def load_resized(root, split, raw_root=None, size=IMG_SIZE):
    """Return (images uint8 [N, 3, size, size], labels int64 [N], paths) for a GTSRB split.

    Resizing is deterministic, so it is done once and cached in {root}/gtsrb{size}_{split}.pt.
    The raw dataset is only downloaded (into raw_root, default root) when the cache is missing.
    Paths are relative and carry the track ids: {class}/{track_id}_{frame_id}.ppm for train.
    """
    cache = Path(root) / f"gtsrb{size}_{split}.pt"
    if cache.exists():
        cached = torch.load(cache)
        if "paths" in cached:
            return cached["images"], cached["labels"], cached["paths"]

    from PIL import Image
    from torchvision import datasets, transforms

    raw_root = Path(raw_root or root)
    dataset = datasets.GTSRB(root=raw_root, split=split, download=True)
    samples = dataset._samples  # [(path, class_id), ...]
    print(f"Resizing {len(samples)} {split} images to {size}x{size} (one-time)...")
    resize = transforms.Resize((size, size))
    images = torch.stack([
        transforms.functional.pil_to_tensor(resize(Image.open(path).convert("RGB")))
        for path, _ in samples
    ])
    labels = torch.tensor([class_id for _, class_id in samples])
    paths = [Path(path).relative_to(Path(path).parents[1]).as_posix() for path, _ in samples]
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "labels": labels, "paths": paths}, cache)
    return images, labels, paths


def track_key(path, class_id):
    return class_id, Path(path).stem.split("_")[0]


#split the training data into training and validation sets based on track IDs
def split_by_track(paths, labels, val_percent=0.2, random_seed=SPLIT_SEED):
    track_indices = defaultdict(list)
    for ind, (path, class_id) in enumerate(zip(paths, labels)):
        track_indices[track_key(path, int(class_id))].append(ind)

    class_to_track = defaultdict(list)
    for key in track_indices:
        class_to_track[key[0]].append(key)

    rng = random.Random(random_seed)
    train_indices = []
    val_indices = []

    for class_id in sorted(class_to_track):
        tracks = class_to_track[class_id].copy()
        rng.shuffle(tracks)

        # round (not floor) keeps the overall split at ~20% of tracks
        n_val = max(1, round(len(tracks) * val_percent))
        val_tracks = set(tracks[:n_val])

        for track in tracks:
            if track in val_tracks:
                val_indices.extend(track_indices[track])
            else:
                train_indices.extend(track_indices[track])

    return train_indices, val_indices


@dataclass
class GTSRBData:
    train_images: torch.Tensor  # uint8 [N, 3, 48, 48]
    train_labels: torch.Tensor
    val_images: torch.Tensor
    val_labels: torch.Tensor
    test_images: torch.Tensor
    test_labels: torch.Tensor
    train_inds: torch.Tensor  # indices into the official training set
    val_inds: torch.Tensor
    mean: torch.Tensor  # [3], from the training portion only
    std: torch.Tensor
    train_counts: torch.Tensor
    val_counts: torch.Tensor
    class_weights: torch.Tensor  # inverse frequency, mean 1, for an optional class-weighted loss

    def to(self, device):
        """Move everything (~270 MB of uint8 images) to `device`, e.g. the GPU."""
        return GTSRBData(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def split(self, name):
        return {
            "train": (self.train_images, self.train_labels),
            "val": (self.val_images, self.val_labels),
            "test": (self.test_images, self.test_labels),
        }[name]


def build_data(root="./data", raw_root=None, val_percent=0.2, split_seed=SPLIT_SEED):
    images, labels, paths = load_resized(root, "train", raw_root)
    test_images, test_labels, _ = load_resized(root, "test", raw_root)

    train_inds, val_inds = split_by_track(paths, labels.tolist(), val_percent, split_seed)
    train_inds, val_inds = torch.tensor(train_inds), torch.tensor(val_inds)

    #normalization statistics from the training portion only
    pixels = images[train_inds].float().div(255).permute(1, 0, 2, 3).reshape(3, -1)

    train_counts = torch.bincount(labels[train_inds], minlength=NUM_CLASSES)
    val_counts = torch.bincount(labels[val_inds], minlength=NUM_CLASSES)

    return GTSRBData(
        train_images=images[train_inds], train_labels=labels[train_inds],
        val_images=images[val_inds], val_labels=labels[val_inds],
        test_images=test_images, test_labels=test_labels,
        train_inds=train_inds, val_inds=val_inds,
        mean=pixels.mean(dim=1), std=pixels.std(dim=1),
        train_counts=train_counts, val_counts=val_counts,
        class_weights=train_counts.sum() / (NUM_CLASSES * train_counts.float()),
    )


def random_affine(x, max_degrees=10.0, max_translate=0.1, generator=None):
    """Per-image random rotation (up to ±max_degrees) and shift (up to ±max_translate of the image
    size), batched. Uncovered corners are filled with black."""
    n = x.shape[0]
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=x.device) * 2 - 1
    angle = rand(n) * math.radians(max_degrees)
    shift = rand(n, 2) * max_translate * 2  # affine_grid coordinates span [-1, 1], i.e. 2 units
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([
        torch.stack([cos, -sin, shift[:, 0]], dim=1),
        torch.stack([sin, cos, shift[:, 1]], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def quantize(x):
    """Round to 8 bits like a real camera image, so e.g. darkening loses information."""
    return (x.clamp(0.0, 1.0) * 255).round() / 255


def normalize(x, mean, std):
    return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)


def denormalize(x, mean, std):
    return (x * std.view(1, 3, 1, 1).to(x.device) + mean.view(1, 3, 1, 1).to(x.device)).clamp(0.0, 1.0)


def train_batches(data, batch_size=128, degradations=(), p=0.5, augment=True, generator=None):
    """One epoch of shuffled training batches (x normalized float, y).

    Each image gets a random rotation/shift, then with probability p one of `degradations`
    (uniformly chosen) at a uniformly random severity. Runs on the device the data lives on;
    `generator` must live on that device too.
    """
    images, labels = data.train_images, data.train_labels
    order = torch.randperm(len(labels), generator=generator, device=images.device)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        x = images[idx].float() / 255
        if augment:
            x = random_affine(x, generator=generator)
        if degradations:
            x = D.random_degrade(x, degradations, p=p, generator=generator)
        yield normalize(quantize(x), data.mean, data.std), labels[idx]


def eval_batches(data, split="val", degradation=None, severity=None, seed=EVAL_SEED):
    """Batches of the clean (degradation=None) or a fixed degraded copy of the val or test set.

    Every image gets the same degradation and severity. Randomness (noise) is drawn on the CPU from
    a generator seeded per chunk, so the degraded set is identical on every run and every machine.
    """
    images, labels = data.split(split)
    for k, start in enumerate(range(0, len(labels), EVAL_BATCH_SIZE)):
        x = images[start:start + EVAL_BATCH_SIZE].float() / 255
        if degradation is not None:
            generator = torch.Generator().manual_seed(seed * 100_003 + k)
            x = D.DEGRADATIONS[degradation](x, severity, generator)
        yield normalize(quantize(x), data.mean, data.std), labels[start:start + EVAL_BATCH_SIZE]
