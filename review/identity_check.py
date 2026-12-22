"""Decide from the calibration images alone whether a correction is needed.

At the nominal camera even a sub-pixel warp can cost success on sensitive tasks. The
check refits the warp on bootstrap resamples of the source and reset images. If the
fitted displacement lies within the 95th percentile of the resampled fits around it, the
correction is indistinguishable from calibration noise and the identity is kept: the
policy then receives its ordinary, unwarped input. No rollout, reward or camera pose is
used.
"""
from dataclasses import dataclass, field

import numpy as np
import torch


def _crop_points(size=76):
    axis = (torch.arange(size, dtype=torch.float64) + 0.5) / (size / 2) - 1
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((xx, yy, torch.ones_like(xx)), -1).reshape(-1, 3)


def warp_distance_px(first, second, size=76):
    """RMS distance in crop pixels between two normalized homographies."""
    points, mapped = _crop_points(size), []
    for matrix in (first, second):
        matrix = torch.as_tensor(matrix, dtype=torch.float64).cpu()
        projected = points @ (matrix / matrix[2, 2]).T
        mapped.append(projected[:, :2] / projected[:, 2:])
    return float((((mapped[0] - mapped[1]) * size / 2) ** 2).sum(1).mean().sqrt())


@dataclass
class IdentityCheck:
    keep_identity: bool
    displacement_px: float
    noise_px: float
    resampled_px: list = field(default_factory=list)


def check_identity(fit, source_images, target_images, warp=None, resamples=20,
                   quantile=0.95, seed=20261107):
    """``fit(source, target)`` must return a warp with ``homography()``.

    Pass the already fitted ``warp`` to avoid one fit. Resampling is with replacement,
    independently for the source and reset images, at unchanged sample sizes.
    """
    if resamples < 2 or not 0 < quantile < 1:
        raise ValueError("expected at least two resamples and a quantile in (0, 1)")
    warp = fit(source_images, target_images) if warp is None else warp
    center = warp.homography().detach()
    rng, distances = np.random.RandomState(seed), []
    for _ in range(resamples):
        source = torch.as_tensor(rng.randint(0, len(source_images), len(source_images)))
        target = torch.as_tensor(rng.randint(0, len(target_images), len(target_images)))
        resampled = fit(source_images[source.to(source_images.device)].contiguous(),
                        target_images[target.to(target_images.device)].contiguous())
        distances.append(warp_distance_px(resampled.homography().detach(), center))
    displacement = warp_distance_px(center, torch.eye(3))
    noise = float(np.quantile(distances, quantile))
    return IdentityCheck(displacement <= noise, displacement, noise, distances)
