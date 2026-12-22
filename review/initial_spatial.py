"""Reusable RGB-only initial-frame spatial calibration.

This module intentionally has no simulator, checkpoint, or diagnostics dependency.  It
fits the existing :class:`SE3Warp` on full sensor frames and exposes the identical sampler
for deployment before the policy's centre crop.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import numbers
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp import SE3Warp

__all__ = [
    "GeometryBinding", "InitialSpatialConfig", "SpatialReference", "InitialSpatialResult",
    "build_reference", "fit_initial_spatial", "full84_to_crop_sampler",
    "FullFrameCropWarpHandle",
]


@dataclass(frozen=True)
class GeometryBinding:
    sensor_focal: float
    sensor_hw: tuple[int, int] = (84, 84)
    crop_hw: tuple[int, int] = (76, 76)

    @property
    def crop_focal(self) -> float:
        sy = self.sensor_hw[0] / self.crop_hw[0]
        sx = self.sensor_hw[1] / self.crop_hw[1]
        if sx != sy:
            raise ValueError("anisotropic crop scaling is unsupported")
        return self.sensor_focal * sx

    def validate(self) -> None:
        if (not isinstance(self.sensor_focal, numbers.Real) or
                not math.isfinite(float(self.sensor_focal)) or self.sensor_focal <= 0 or
                any(not isinstance(x, int) or isinstance(x, bool) or x <= 0
                    for x in (*self.sensor_hw, *self.crop_hw))):
            raise ValueError("focal and image sizes must be positive")
        if self.sensor_hw != (84, 84) or self.crop_hw != (76, 76):
            raise ValueError("initial spatial calibration is bound to sensor84/crop76")
        if any(c > s for c, s in zip(self.crop_hw, self.sensor_hw)):
            raise ValueError("crop must fit inside the sensor frame")
        _ = self.crop_focal


@dataclass(frozen=True)
class InitialSpatialConfig:
    steps: int = 200
    lr: float = 0.005
    ridge: float = 0.05
    target_count: int = 4
    microbatch: int = 8
    grid_pixels: tuple[int, ...] = (-24, -16, -8, 0, 8, 16, 24)

    def validate(self) -> None:
        if self.target_count not in (1, 4, 16):
            raise ValueError("target_count must be 1, 4, or 16")
        if (not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 0 or
                not isinstance(self.lr, numbers.Real) or not math.isfinite(float(self.lr)) or
                self.lr <= 0 or not isinstance(self.ridge, numbers.Real) or
                not math.isfinite(float(self.ridge)) or self.ridge < 0 or self.microbatch != 8):
            raise ValueError("invalid fixed fitting configuration")
        if self.grid_pixels != (-24, -16, -8, 0, 8, 16, 24):
            raise ValueError("the initial translation grid is fixed")


@dataclass(frozen=True)
class SpatialReference:
    scale: torch.Tensor
    template: torch.Tensor
    weights: torch.Tensor
    source_id: str
    model_id: str
    model_digest: str
    geometry: GeometryBinding
    source_count: int = 16
    source_hw: tuple[int, int] = (76, 76)
    protocol: str = "fixed_demo16_initial"


@dataclass
class InitialSpatialResult:
    warp: SE3Warp
    reference: SpatialReference
    losses: dict[str, Any]
    geometry: dict[str, Any]
    metadata: dict[str, Any]


def _check_extractor(module: nn.Module) -> None:
    if not isinstance(module, nn.Module) or any(child.training for child in module.modules()):
        raise ValueError("feature_extractor and all submodules must be in eval mode")
    if any(parameter.requires_grad for parameter in module.parameters()):
        raise ValueError("feature_extractor parameters must be frozen")


def _state_stamp(module: nn.Module) -> tuple[tuple[str, int, int], ...]:
    tensors = (*module.named_parameters(), *module.named_buffers())
    return tuple((name, id(value), value._version) for name, value in tensors)


def _state_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    digest.update(f"{type(module).__module__}.{type(module).__qualname__}".encode())
    for name, value in (*module.named_parameters(), *module.named_buffers()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _assert_unchanged(module: nn.Module, stamp: tuple[tuple[str, int, int], ...]) -> None:
    if _state_stamp(module) != stamp:
        raise RuntimeError("feature_extractor state was modified")


def _device_of(module: nn.Module, fallback: torch.device) -> torch.device:
    value = next(iter(module.parameters()), None)
    if value is None:
        value = next(iter(module.buffers()), None)
    return value.device if value is not None else fallback


def _features(module: nn.Module, images: torch.Tensor, microbatch: int = 8) -> torch.Tensor:
    chunks = []
    for chunk in images.split(microbatch):
        n = len(chunk)
        if n < microbatch:
            chunk = torch.cat((chunk, chunk[-1:].expand(microbatch - n, -1, -1, -1)))
        output = module(chunk.contiguous())
        if output.ndim != 4 or output.shape[0] != microbatch or not output.is_contiguous():
            raise ValueError("feature_extractor must return contiguous-layout N,C,H,W maps")
        chunks.append(output[:n])
    return torch.cat(chunks)


def _validate_images(images: torch.Tensor, count: int, hw: tuple[int, int], role: str) -> None:
    if (not isinstance(images, torch.Tensor) or images.ndim != 4 or
            tuple(images.shape) != (count, 3, *hw) or images.dtype != torch.float32 or
            not bool(torch.isfinite(images).all()) or float(images.min()) < 0 or
            float(images.max()) > 1):
        raise ValueError(f"{role} must be {count} finite floating NCHW RGB frames of size {hw}")


def _validate_reference(reference: SpatialReference) -> None:
    if (not isinstance(reference, SpatialReference) or reference.source_count != 16 or
            reference.source_hw != reference.geometry.crop_hw or
            reference.protocol != "fixed_demo16_initial" or
            reference.scale.ndim != 1 or reference.template.ndim != 3 or
            reference.weights.ndim != 2 or
            reference.template.shape != (len(reference.scale), *reference.weights.shape) or
            not reference.source_id or not reference.model_id or not reference.model_digest or
            any(x.requires_grad for x in (reference.scale, reference.template, reference.weights)) or
            not all(bool(torch.isfinite(x).all()) for x in
                    (reference.scale, reference.template, reference.weights)) or
            bool((reference.scale <= 0).any()) or bool((reference.weights < 0).any()) or
            float(reference.weights.sum()) <= 0):
        raise ValueError("source reference layout/count binding differs")


def build_reference(feature_extractor: nn.Module, source_images: torch.Tensor, *,
                    geometry: GeometryBinding, source_id: str, model_id: str) -> SpatialReference:
    """Build the fixed source16, 76px initial-home spatial reference."""
    geometry.validate(); _check_extractor(feature_extractor)
    _validate_images(source_images, 16, geometry.crop_hw, "source_images")
    if not source_id or not model_id:
        raise ValueError("source_id and model_id are required bindings")
    stamp, model_digest = _state_stamp(feature_extractor), _state_digest(feature_extractor)
    source_version = source_images._version
    device = _device_of(feature_extractor, source_images.device)
    with torch.no_grad():
        features = _features(feature_extractor, source_images.to(device), 8)
    if not bool(torch.isfinite(features).all()):
        raise ValueError("source features are non-finite")
    scale = features.std(dim=(0, 2, 3), unbiased=False).clamp_min(1e-3)
    template = (features / scale[None, :, None, None]).mean(0)
    weights = features.new_ones(features.shape[-2:])
    weights[[0, -1]] = 0; weights[:, [0, -1]] = 0
    if float(weights.sum()) <= 0:
        raise ValueError("feature map has no interior spatial support")
    _assert_unchanged(feature_extractor, stamp)
    if _state_digest(feature_extractor) != model_digest:
        raise RuntimeError("feature_extractor state was modified")
    if source_images._version != source_version:
        raise RuntimeError("source_images were modified")
    return SpatialReference(scale.detach().cpu(), template.detach().cpu(), weights.detach().cpu(),
                            source_id, model_id, model_digest, geometry)


def full84_to_crop_sampler(full: torch.Tensor, crop_grid: torch.Tensor,
                           geometry: GeometryBinding) -> torch.Tensor:
    """Sample a full sensor frame with a grid expressed in crop-output coordinates."""
    geometry.validate()
    if full.ndim != 4 or tuple(full.shape[-2:]) != geometry.sensor_hw or full.shape[-3] != 3:
        raise ValueError("full sensor input geometry differs")
    if crop_grid.ndim != 4 or crop_grid.shape[-1] != 2 or tuple(crop_grid.shape[1:3]) != geometry.crop_hw:
        raise ValueError("crop grid geometry differs")
    scale = full.new_tensor([
        geometry.crop_hw[1] / geometry.sensor_hw[1],
        geometry.crop_hw[0] / geometry.sensor_hw[0],
    ])
    return F.grid_sample(full, crop_grid.to(full) * scale,
                         align_corners=False, padding_mode="border")


def _translation_u(dx: int, dy: int, focal: float, output_width: int,
                   device: torch.device) -> torch.Tensor:
    return torch.tensor((2 * dx / (output_width * focal),
                         2 * dy / (output_width * focal), 0.),
                        dtype=torch.float32, device=device)


def _data_loss(feature_extractor: nn.Module, reference: SpatialReference,
               warp: SE3Warp, images: torch.Tensor) -> torch.Tensor:
    grid = warp.grid((1, 1, *reference.geometry.crop_hw)).expand(len(images), -1, -1, -1)
    sampled = full84_to_crop_sampler(images, grid, reference.geometry)
    features = _features(feature_extractor, sampled, 8)
    expected = (reference.template.shape[0], *reference.template.shape[-2:])
    if tuple(features.shape[1:]) != expected:
        raise ValueError("target feature layout differs from the bound source reference")
    mean = features.mean(0) / reference.scale.to(features)[:, None, None]
    errors = F.smooth_l1_loss(mean, reference.template.to(features), beta=.5,
                              reduction="none").mean(0)
    weights = reference.weights.to(errors)
    return (errors * weights).sum() / weights.sum()


def _geometry(warp: SE3Warp, binding: GeometryBinding) -> dict[str, Any]:
    with torch.no_grad():
        grid = warp.grid((1, 1, *binding.crop_hw))
        ratio = grid.new_tensor([binding.crop_hw[1] / binding.sensor_hw[1],
                                 binding.crop_hw[0] / binding.sensor_hw[0]])
        h = warp.homography(); h = h / h[2, 2]
        corners = h.new_tensor([[-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]])
        crop_coverage = float((grid.abs() <= 1).all(-1).float().mean())
        full_coverage = float(((grid * ratio).abs() <= 1).all(-1).float().mean())
        denominator = float((corners @ h.T)[:, 2].min())
        determinant = float(torch.linalg.det(h))
        finite = bool(torch.isfinite(grid).all() and torch.isfinite(h).all())
    valid = finite and full_coverage >= .5 and denominator >= .05 and determinant > 0
    return {"valid": valid, "finite": finite, "full84_inbounds_coverage": full_coverage,
            "crop76_inbounds_coverage": crop_coverage, "coverage_threshold": .5,
            "denominator_min": denominator, "denominator_threshold": .05,
            "determinant": determinant, "determinant_positive": determinant > 0}


def fit_initial_spatial(feature_extractor: nn.Module, reference: SpatialReference,
                        target_images: torch.Tensor, *, model_id: str,
                        config: InitialSpatialConfig = InitialSpatialConfig()) -> InitialSpatialResult:
    """Fit identity plus the best two of 48 non-identity translation starts."""
    config.validate(); reference.geometry.validate(); _check_extractor(feature_extractor)
    _validate_reference(reference)
    if model_id != reference.model_id:
        raise ValueError("model binding differs from the source reference")
    if _state_digest(feature_extractor) != reference.model_digest:
        raise ValueError("encoder state differs from the source reference")
    _validate_images(target_images, config.target_count, reference.geometry.sensor_hw, "target_images")
    stamp, target_version = _state_stamp(feature_extractor), target_images._version
    device = _device_of(feature_extractor, target_images.device)
    target = target_images.to(device)
    focal, width = reference.geometry.crop_focal, reference.geometry.crop_hw[1]
    scores = []
    for dx in config.grid_pixels:
        for dy in config.grid_pixels:
            candidate = SE3Warp(focal=focal, device=device)
            with torch.no_grad():
                candidate.U.copy_(_translation_u(dx, dy, focal, width, device))
                data = _data_loss(feature_extractor, reference, candidate, target)
                ridge = candidate.penalty(config.ridge); total = data + ridge
            if not bool(torch.isfinite(total)):
                raise RuntimeError("non-finite translation-grid objective")
            scores.append({"dx_px": dx, "dy_px": dy, "W": candidate.W.detach().cpu().clone(),
                           "U": candidate.U.detach().cpu().clone(), "data": float(data),
                           "ridge": float(ridge), "total": float(total)})
    selected = sorted((x for x in scores if (x["dx_px"], x["dy_px"]) != (0, 0)),
                      key=lambda x: (x["total"], x["dx_px"], x["dy_px"]))[:2]
    starts = [SE3Warp(focal=focal, device=device).snapshot()] + [
        {name: row[name] for name in ("W", "U")} for row in selected]
    warp = SE3Warp(focal=focal, device=device); records, snapshots = [], []
    for start in starts:
        warp.restore({name: value.to(device) for name, value in start.items()})
        optimizer = torch.optim.Adam(warp.parameters_list(), lr=config.lr)
        for _ in range(config.steps):
            optimizer.zero_grad(); data = _data_loss(feature_extractor, reference, warp, target)
            ridge = warp.penalty(config.ridge); total = data + ridge
            if not bool(torch.isfinite(total)):
                raise RuntimeError("non-finite fitting objective")
            total.backward(); optimizer.step()
        with torch.no_grad():
            data = _data_loss(feature_extractor, reference, warp, target)
            ridge = warp.penalty(config.ridge)
        records.append({"data": float(data), "ridge": float(ridge), "total": float(data + ridge)})
        snapshots.append(warp.snapshot())
    chosen = min(range(3), key=lambda i: records[i]["total"]); warp.restore(snapshots[chosen])
    for parameter in warp.parameters_list():
        parameter.requires_grad_(False)
    _assert_unchanged(feature_extractor, stamp)
    if _state_digest(feature_extractor) != reference.model_digest:
        raise RuntimeError("feature_extractor state was modified during fitting")
    if target_images._version != target_version:
        raise RuntimeError("target_images were modified")
    geometry = _geometry(warp, reference.geometry)
    losses = {"grid": scores, "selected_grid": [
        {k: row[k] for k in ("dx_px", "dy_px", "total")} for row in selected],
        "starts": records, "selected_start": chosen, "final": dict(records[chosen])}
    metadata = {"source_id": reference.source_id, "model_id": model_id,
                "source_count": reference.source_count, "target_count": config.target_count,
                "source_hw": reference.source_hw, "sensor_hw": reference.geometry.sensor_hw,
                "crop_hw": reference.geometry.crop_hw, "sensor_focal": reference.geometry.sensor_focal,
                "crop_focal": focal, "sampler": "full84_to_crop76",
                "target_inputs": "RGB_only", "target_state_action_reward_used": False,
                "policy_parameters_updated": False, "feature_extractor_used": True,
                "feature_extractor_parameters_updated": False,
                "restarts": 3, "steps": config.steps, "lr": config.lr, "ridge": config.ridge,
                "grid_coordinate_system": "crop76_output_pixels"}
    return InitialSpatialResult(warp, reference, losses, geometry, metadata)


class FullFrameCropWarpHandle:
    """Reversible replacement for a CropRandomizer-compatible ``forward_in``."""
    def __init__(self, cropper: nn.Module, warp: SE3Warp, geometry: GeometryBinding):
        geometry.validate()
        if (cropper.training or tuple(cropper.input_shape) != (3, *geometry.sensor_hw) or
                (cropper.crop_height, cropper.crop_width) != geometry.crop_hw or cropper.pos_enc):
            raise ValueError("cropper geometry/layout differs")
        if isinstance(warp, SE3Warp) and warp.focal != geometry.crop_focal:
            raise ValueError("warp focal binding differs")
        if not _geometry(warp, geometry)["valid"]:
            raise ValueError("invalid fitted geometry cannot be deployed")
        self.cropper, self.warp, self.geometry = cropper, warp, geometry
        self.original = cropper.forward_in
        self.had_override = "forward_in" in cropper.__dict__
        self.saved_override = cropper.__dict__.get("forward_in")
        self.enabled, self.installed = False, True
        cropper.forward_in = self.forward_in

    def forward_in(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.original(inputs)
        if self.cropper.training or tuple(inputs.shape[-3:]) != (3, *self.geometry.sensor_hw):
            raise RuntimeError("deployment sensor tensor differs")
        leading = inputs.shape[:-3]; full = inputs.reshape(-1, 3, *self.geometry.sensor_hw)
        grid = self.warp.grid((1, 1, *self.geometry.crop_hw)).expand(len(full), -1, -1, -1)
        output = full84_to_crop_sampler(full, grid, self.geometry)
        return output.reshape(*leading, 3, *self.geometry.crop_hw)

    def enable(self) -> None: self.enabled = True
    def disable(self) -> None: self.enabled = False

    def remove(self) -> None:
        if not self.installed:
            return
        if self.had_override: self.cropper.forward_in = self.saved_override
        else: delattr(self.cropper, "forward_in")
        self.enabled, self.installed = False, False
