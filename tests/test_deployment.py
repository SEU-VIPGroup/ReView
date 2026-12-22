import pytest
import torch
from review import SE3Warp, GeometryBinding, correct_images, save_warp, load_warp
from review import full_frame, pixel


@pytest.mark.parametrize("mode", ["crop76", "full84"])
def test_serialization_and_history_shape(tmp_path, mode):
    binding = GeometryBinding(2.4)
    warp = SE3Warp(binding.crop_focal, device="cpu")
    with torch.no_grad():
        warp.W.copy_(torch.tensor([.02, -.03, .01]))
        warp.U.copy_(torch.tensor([.03, .01, 0.]))
    path = tmp_path / "warp.pt"
    save_warp(path, warp, binding, mode)
    restored, geom, restored_mode = load_warp(path)
    images = torch.rand(2, 3, 3, 84, 84)
    assert torch.equal(correct_images(images, warp, binding, mode),
                       correct_images(images, restored, geom, restored_mode))
    assert correct_images(images, restored, geom, restored_mode).shape[-1] == (76 if mode == "crop76" else 84)
    with pytest.raises(FileExistsError):
        save_warp(path, warp, binding, mode)


@pytest.mark.parametrize("mode", ["crop76", "full84"])
def test_invalid_warp_falls_back_to_exact_nominal_preprocessing(mode):
    binding = GeometryBinding(2.4)
    warp = SE3Warp(binding.crop_focal, device="cpu")
    with torch.no_grad():
        warp.U[0] = 100
    images = torch.rand(4, 3, 84, 84)
    expected = images[..., 4:80, 4:80] if mode == "crop76" else images
    assert torch.equal(correct_images(images, warp, binding, mode), expected)


def test_pixel_rejects_textureless_reference():
    with pytest.raises(pixel.GrayVarianceError):
        pixel.fit_images(torch.zeros(16, 3, 76, 76), torch.rand(4, 3, 84, 84), 2.4, "cpu")


def test_full_frame_gradient_and_fit(monkeypatch):
    torch.manual_seed(3)
    monkeypatch.setattr(full_frame, "STEPS", 2)
    source = torch.rand(16, 3, 84, 84)
    target = torch.rand(4, 3, 84, 84)
    gray = full_frame.grayscale(source).mean(0)
    binding = GeometryBinding(2.4)
    warp = SE3Warp(binding.crop_focal, device="cpu")
    full_frame.pixel_loss(gray, warp, target).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in warp.parameters_list())
    fitted, details = full_frame.fit_method("review-pix", None, None, gray, target, binding.crop_focal)
    assert len(details["grid"]) == 49 and len(details["restarts"]) == 3
    assert not any(p.requires_grad for p in fitted.parameters_list())
    assert torch.isfinite(full_frame.sample_full84(fitted, target)).all()
