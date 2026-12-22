import copy

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from review import FixedHomography, GeometryBinding, check_identity, full84_to_crop_sampler, warp_distance_px
from review.baselines import (actmad_step, adapt_batchnorm, batchnorm_layers, fit_ecc,
                              normalization_layers)
from review.features import PooledFeatures, RGBFeatures
from review.warp import Warp


def textured(count, seed=0, size=84):
    noise = torch.rand(1, 3, 14, 14, generator=torch.Generator().manual_seed(seed))
    return F.interpolate(noise, size=size, mode="bicubic").clamp(0, 1).expand(count, -1, -1, -1).contiguous()


def test_identity_homography_is_the_center_crop():
    images, geometry = textured(2), GeometryBinding(2.4)
    grid = FixedHomography(torch.eye(3)).grid((1, 3, 76, 76))
    sampled = full84_to_crop_sampler(images, grid.expand(2, -1, -1, -1), geometry)
    # The perspective divide carries a small epsilon, so the crop is not bit-exact.
    assert torch.allclose(sampled, images[..., 4:80, 4:80], atol=1e-3)


def test_ecc_recovers_a_translation():
    frame = textured(16)
    source = frame[..., 4:80, 4:80].contiguous()
    target = torch.roll(frame[:4], shifts=(2, 3), dims=(-2, -1)).contiguous()
    warp, record = fit_ecc(source, target)
    assert record["valid"]
    truth = torch.eye(3)
    truth[0, 2], truth[1, 2] = 3 / 38, 2 / 38
    assert warp_distance_px(warp.homography(), truth) < 0.3


def test_textureless_registration_falls_back():
    warp, record = fit_ecc(torch.full((16, 3, 76, 76), 0.5), torch.full((4, 3, 84, 84), 0.5))
    assert warp is None and record["reason"]


def encoder():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3), nn.BatchNorm2d(8)).eval()


def test_actmad_updates_weights_but_not_statistics():
    module = encoder()
    before = copy.deepcopy(module.state_dict())
    source, target = torch.rand(16, 3, 20, 20), torch.rand(4, 3, 20, 20) * 0.5
    record = actmad_step(module, module, normalization_layers(module), source, target)
    after = module.state_dict()
    assert record["layers"] == 2 and record["relative_parameter_l2"] > 0
    assert not torch.equal(before["0.weight"], after["0.weight"])
    assert torch.equal(before["1.running_mean"], after["1.running_mean"])
    assert not module.training and not any(p.requires_grad for p in module.parameters())


def test_adabn_uses_target_moments_and_keeps_weights():
    module = encoder()
    weight, images = module[0].weight.clone(), torch.rand(4, 3, 20, 20)
    assert adapt_batchnorm(module, batchnorm_layers(module), images) == 2
    activations = module[0](images)
    assert torch.allclose(module[1].running_mean, activations.mean((0, 2, 3)), atol=1e-5)
    assert torch.allclose(module[1].running_var, activations.var((0, 2, 3)), rtol=1e-2)
    assert torch.equal(weight, module[0].weight)


def test_control_signals():
    images = torch.rand(2, 3, 76, 76)
    assert RGBFeatures((19, 19))(images).shape == (2, 3, 19, 19)
    pooled = PooledFeatures(nn.Conv2d(3, 5, 4, stride=4))(images)
    assert pooled.shape == (2, 5, 3, 3) and torch.allclose(pooled[..., 0, 0], pooled[..., 1, 1])


@pytest.mark.parametrize("shift,keep", [(0.0, True), (0.2, False)])
def test_identity_check(shift, keep):
    """The toy estimator returns a shift plus calibration noise from the resampled frames."""
    def fit(source, target):
        matrix = torch.eye(3)
        matrix[0, 2] = shift + float(target.mean() - 0.5) * 0.1
        return FixedHomography(matrix)
    target = torch.tensor([0.1, 0.9, 0.3, 0.7]).view(4, 1, 1, 1).expand(4, 3, 8, 8)
    check = check_identity(fit, torch.zeros(16, 3, 8, 8), target)
    assert check.keep_identity is keep and len(check.resampled_px) == 20


def test_warp_distance_of_a_pure_translation():
    matrix = torch.eye(3)
    matrix[0, 2] = 2 / 38
    assert np.isclose(warp_distance_px(matrix, torch.eye(3)), 2.0)
    assert isinstance(FixedHomography(matrix), Warp)
