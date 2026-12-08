"""Four image degradations with five severity levels each.

Each degradation is fn(x, severity, generator) -> x, where x is a float tensor in [0, 1] of shape
[3, H, W] or [B, 3, H, W], severity is 1..5, and generator (or None = global RNG) drives any
randomness. Outputs may leave [0, 1]; the pipeline clamps and quantizes afterwards.

Calibration criterion: at severity 5 the exact class is still (just barely) legible on images that
are clear when undegraded, e.g. the digits of a 30 km/h sign. All four share that visual endpoint;
they are not matched in difficulty for the model.

LOCKED after the E0 baseline (seed 0): on validation, accuracy declines gradually with severity for
all four (clean 98.3%; severity 5: darkness 74.7%, blur 71.1%, noise 60.0%, fog 42.2%). Changing
these values invalidates every saved result.
"""
import math

import torch
import torchvision.transforms.functional as TF

#parameter value for severities 1..5 (locked, see above)
SEVERITY_PARAMS = {
    "blur":     [0.6, 0.9, 1.2, 1.6, 2.0],       # Gaussian sigma, pixels of the 48x48 image
    "noise":    [0.02, 0.04, 0.06, 0.08, 0.10],  # noise std, [0, 1] units
    "darkness": [0.6, 0.45, 0.32, 0.22, 0.15],   # brightness factor
    "fog":      [0.3, 0.45, 0.6, 0.7, 0.78],     # weight of gray in the blend
}
FOG_GRAY = 0.5
SEVERITIES = (1, 2, 3, 4, 5)
NAMES = ("blur", "noise", "darkness", "fog")


def blur(x, severity, generator=None):
    sigma = SEVERITY_PARAMS["blur"][severity - 1]
    kernel_size = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(x, kernel_size=kernel_size, sigma=sigma)


def noise(x, severity, generator=None):
    std = SEVERITY_PARAMS["noise"][severity - 1]
    device = generator.device if generator is not None else x.device
    return x + std * torch.randn(x.shape, generator=generator, device=device).to(x.device)


def darkness(x, severity, generator=None):
    return x * SEVERITY_PARAMS["darkness"][severity - 1]


def fog(x, severity, generator=None):
    a = SEVERITY_PARAMS["fog"][severity - 1]
    return (1 - a) * x + a * FOG_GRAY


DEGRADATIONS = {"blur": blur, "noise": noise, "darkness": darkness, "fog": fog}


def random_degrade(x, names, p=0.5, generator=None):
    """Training-time degradation of a batch [B, 3, H, W]: each image independently, with
    probability p, gets one of `names` (uniform) at a uniform random severity."""
    n = x.shape[0]
    kw = dict(generator=generator, device=x.device)
    hit = torch.rand(n, **kw) < p
    which = torch.randint(len(names), (n,), **kw)
    severity = torch.randint(SEVERITIES[0], SEVERITIES[-1] + 1, (n,), **kw)
    x = x.clone()
    for d, name in enumerate(names):
        for s in SEVERITIES:
            idx = (hit & (which == d) & (severity == s)).nonzero().squeeze(1)
            if len(idx):
                x[idx] = DEGRADATIONS[name](x[idx], s, generator)
    return x
