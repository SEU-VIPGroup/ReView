import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from review.initial_spatial import (
    FullFrameCropWarpHandle, GeometryBinding, InitialSpatialConfig,
    build_reference, fit_initial_spatial, full84_to_crop_sampler,
)


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("marker", torch.tensor(1.))
    def forward(self, x):
        return F.avg_pool2d(torch.cat((x, x[:, :1]), dim=1), 4)


def frozen_encoder():
    return ToyEncoder().eval()


def geometry():
    return GeometryBinding(sensor_focal=2.4)


def source():
    torch.manual_seed(10)
    return torch.rand(16, 3, 76, 76)


def reference(encoder=None):
    encoder = encoder or frozen_encoder()
    return build_reference(encoder, source(), geometry=geometry(), source_id="demo16", model_id="toy")


def test_reference_matches_fixed_spatial_recipe():
    encoder, images = frozen_encoder(), source()
    ref = build_reference(encoder, images, geometry=geometry(), source_id="s", model_id="m")
    features = encoder(images)
    scale = features.std(dim=(0, 2, 3), unbiased=False).clamp_min(1e-3)
    assert torch.equal(ref.scale, scale)
    assert torch.equal(ref.template, (features / scale[None, :, None, None]).mean(0))
    assert torch.count_nonzero(ref.weights[0]) == torch.count_nonzero(ref.weights[-1]) == 0
    assert torch.count_nonzero(ref.weights[:, 0]) == torch.count_nonzero(ref.weights[:, -1]) == 0
    assert bool((ref.weights[1:-1, 1:-1] == 1).all())


def test_sampler_is_exact_formula():
    full = torch.arange(2 * 3 * 84 * 84, dtype=torch.float32).reshape(2, 3, 84, 84)
    theta = torch.tensor([[[1., 0., 0.], [0., 1., 0.]]]).expand(2, -1, -1)
    grid = F.affine_grid(theta, (2, 3, 76, 76), align_corners=False)
    actual = full84_to_crop_sampler(full, grid, geometry())
    expected = F.grid_sample(full, grid * (76 / 84), align_corners=False, padding_mode="border")
    assert torch.equal(actual, expected)


def test_grid_loss_ridge_and_initial_locations():
    encoder, ref = frozen_encoder(), reference()
    target = torch.rand(1, 3, 84, 84)
    result = fit_initial_spatial(encoder, ref, target, model_id="toy",
        config=InitialSpatialConfig(steps=0, target_count=1))
    assert len(result.losses["grid"]) == 49
    assert [(r["dx_px"], r["dy_px"]) for r in result.losses["grid"]] == [
        (x, y) for x in (-24, -16, -8, 0, 8, 16, 24)
        for y in (-24, -16, -8, 0, 8, 16, 24)]
    zero = next(r for r in result.losses["grid"] if (r["dx_px"], r["dy_px"]) == (0, 0))
    assert zero["ridge"] == pytest.approx(0, abs=1e-12)
    assert zero["total"] == pytest.approx(zero["data"])
    assert len(result.losses["selected_grid"]) == 2
    assert all((r["dx_px"], r["dy_px"]) != (0, 0) for r in result.losses["selected_grid"])
    for row in result.losses["grid"]:
        expected = torch.tensor([2 * row["dx_px"] / (76 * ref.geometry.crop_focal),
                                 2 * row["dy_px"] / (76 * ref.geometry.crop_focal), 0.])
        assert torch.equal(row["U"], expected)
        assert row["total"] == pytest.approx(row["data"] + row["ridge"])
    first = result.losses["grid"][0]
    warp = result.warp.__class__(ref.geometry.crop_focal, device="cpu")
    warp.restore({"W": first["W"], "U": first["U"]})
    sampled = full84_to_crop_sampler(target, warp.grid((1, 1, 76, 76)), geometry())
    features = encoder(sampled.expand(8, -1, -1, -1))[:1]
    mean = features.mean(0) / ref.scale[:, None, None]
    error = F.smooth_l1_loss(mean, ref.template, beta=.5, reduction="none").mean(0)
    expected_data = (error * ref.weights).sum() / ref.weights.sum()
    assert first["data"] == pytest.approx(float(expected_data.detach()))


class AuditCrop(nn.Module):
    input_shape = (3, 84, 84)
    crop_height = crop_width = 76
    pos_enc = False
    def forward_in(self, x): return x[..., 4:80, 4:80]


def test_fit_and_deployment_use_identical_tensor_and_handle_removes():
    encoder, ref = frozen_encoder(), reference()
    images = torch.rand(1, 3, 84, 84)
    result = fit_initial_spatial(encoder, ref, images, model_id="toy",
        config=InitialSpatialConfig(steps=1, target_count=1))
    grid = result.warp.grid((1, 1, 76, 76))
    fitted = full84_to_crop_sampler(images, grid, geometry())
    cropper = AuditCrop().eval(); original = cropper.forward_in
    handle = FullFrameCropWarpHandle(cropper, result.warp, geometry()); handle.enable()
    assert torch.equal(fitted, cropper.forward_in(images))
    handle.disable(); assert torch.equal(cropper.forward_in(images), images[..., 4:80, 4:80])
    handle.remove(); assert cropper.forward_in == original
    handle.remove(); assert cropper.forward_in == original


def test_frozen_layout_bindings_and_no_mutation():
    encoder, images = frozen_encoder(), source()
    before = images.clone()
    ref = build_reference(encoder, images, geometry=geometry(), source_id="s", model_id="m")
    assert torch.equal(images, before)
    target = torch.rand(4, 3, 84, 84); target_before = target.clone()
    result = fit_initial_spatial(encoder, ref, target, model_id="m",
        config=InitialSpatialConfig(steps=1, target_count=4))
    assert torch.equal(target, target_before)
    assert result.metadata["target_state_action_reward_used"] is False
    assert result.metadata["policy_parameters_updated"] is False
    assert result.metadata["feature_extractor_used"] is True
    assert not any(p.requires_grad for p in result.warp.parameters_list())
    assert {"full84_inbounds_coverage", "crop76_inbounds_coverage", "denominator_min",
            "determinant", "valid"} <= result.geometry.keys()
    with pytest.raises(ValueError, match="model binding"):
        fit_initial_spatial(encoder, ref, target, model_id="other",
            config=InitialSpatialConfig(steps=0, target_count=4))
    encoder.train()
    with pytest.raises(ValueError, match="eval mode"):
        build_reference(encoder, images, geometry=geometry(), source_id="s", model_id="m")
    with pytest.raises(ValueError, match="NCHW"):
        build_reference(frozen_encoder(), images.permute(0, 2, 3, 1),
                        geometry=geometry(), source_id="s", model_id="m")


def test_recursive_eval_and_encoder_digest_binding():
    class Parent(ToyEncoder):
        def __init__(self):
            super().__init__(); self.child = nn.Identity()
    encoder = Parent().eval(); encoder.child.train()
    with pytest.raises(ValueError, match="all submodules"):
        build_reference(encoder, source(), geometry=geometry(), source_id="s", model_id="m")
    encoder.child.eval()
    ref = build_reference(encoder, source(), geometry=geometry(), source_id="s", model_id="m")
    encoder.marker.add_(1)
    with pytest.raises(ValueError, match="encoder state"):
        fit_initial_spatial(encoder, ref, torch.rand(1, 3, 84, 84), model_id="m",
                            config=InitialSpatialConfig(steps=0, target_count=1))


def test_nonfinite_config_float64_and_invalid_geometry_rejected():
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError): GeometryBinding(value).validate()
        with pytest.raises(ValueError): InitialSpatialConfig(lr=value).validate()
        with pytest.raises(ValueError): InitialSpatialConfig(ridge=value).validate()
    with pytest.raises(ValueError): InitialSpatialConfig(steps=1.5).validate()
    with pytest.raises(ValueError, match="floating NCHW"):
        build_reference(frozen_encoder(), source().double(), geometry=geometry(),
                        source_id="s", model_id="m")
    from review.warp import SE3Warp
    warp = SE3Warp(geometry().crop_focal, device="cpu")
    with torch.no_grad(): warp.U[2] = -1
    with pytest.raises(ValueError, match="invalid fitted geometry"):
        FullFrameCropWarpHandle(AuditCrop().eval(), warp, geometry())


def test_tail_microbatch_is_padded_to_eight():
    class BatchRecorder(ToyEncoder):
        def __init__(self): super().__init__(); self.sizes = []
        def forward(self, x): self.sizes.append(len(x)); return super().forward(x)
    encoder = BatchRecorder().eval()
    ref = build_reference(encoder, source(), geometry=geometry(), source_id="s", model_id="m")
    encoder.sizes.clear()
    fit_initial_spatial(encoder, ref, torch.rand(1, 3, 84, 84), model_id="m",
                        config=InitialSpatialConfig(steps=0, target_count=1))
    assert encoder.sizes and set(encoder.sizes) == {8}
