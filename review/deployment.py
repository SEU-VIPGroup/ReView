"""Save, reload and apply a fitted correction without policy updates."""
from pathlib import Path
import torch
from .warp import SE3Warp
from .initial_spatial import GeometryBinding, full84_to_crop_sampler, _geometry
from .full_frame import sample_full84, geometry as full_geometry


def geometry_report(warp, binding, mode):
    if mode == "crop76":
        return _geometry(warp, binding)
    if mode == "full84":
        return full_geometry(warp)
    raise ValueError("mode must be crop76 or full84")


def correct_images(images, warp, binding, mode="crop76"):
    """Accept (...,3,84,84) float32 RGB; invalid geometry uses the nominal input.

    crop76 returns (...,3,76,76), replacing the normal center crop.
    full84 returns (...,3,84,84), preceding policy image preprocessing.
    """
    binding.validate()
    if images.ndim < 4 or tuple(images.shape[-3:]) != (3, 84, 84):
        raise ValueError("expected (...,3,84,84) sensor frames")
    if images.dtype != torch.float32 or images.device != warp.W.device:
        raise ValueError("images must be float32 on the warp device")
    if warp.focal != binding.crop_focal:
        raise ValueError("warp and camera intrinsics differ")
    leading = images.shape[:-3]
    flat = images.reshape(-1, 3, 84, 84)
    valid = geometry_report(warp, binding, mode)["valid"]
    if mode == "crop76":
        if valid:
            grid = warp.grid((1, 1, 76, 76)).expand(len(flat), -1, -1, -1)
            output = full84_to_crop_sampler(flat, grid, binding)
        else:
            output = flat[..., 4:80, 4:80]
    else:
        output = sample_full84(warp, flat) if valid else flat
    return output.reshape(*leading, *output.shape[-3:])


def save_warp(path, warp, binding, mode="crop76"):
    """Store tensors and primitive metadata, with no encoder or policy weights."""
    binding.validate()
    if warp.focal != binding.crop_focal:
        raise ValueError("warp and camera intrinsics differ")
    payload = {
        "schema": "review.warp.v1", "mode": mode,
        "sensor_focal": float(binding.sensor_focal),
        "params": {k: v.detach().cpu() for k, v in warp.snapshot().items()},
        "geometry": geometry_report(warp, binding, mode),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)


def load_warp(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != "review.warp.v1":
        raise ValueError("unknown warp format")
    binding = GeometryBinding(payload["sensor_focal"])
    binding.validate()
    params = payload["params"]
    if set(params) != {"W", "U"} or any(v.shape != (3,) for v in params.values()):
        raise ValueError("expected two three-dimensional parameter vectors")
    warp = SE3Warp(binding.crop_focal, device=device)
    warp.restore({key: value.to(device) for key, value in params.items()})
    for value in warp.parameters_list():
        value.requires_grad_(False)
    geometry_report(warp, binding, payload["mode"])
    return warp, binding, payload["mode"]
