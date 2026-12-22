"""Full-frame ReView / ReView-pix for policies without an image crop (SmolVLA, pi0.5).

The warp uses crop76 coordinates internally but samples the full84 output support.
"""
from __future__ import annotations
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F
from .warp import SE3Warp

GRID = (-24, -16, -8, 0, 8, 16, 24)
STEPS = 200
LR = .005
RIDGE = .05
GRAY = (.299, .587, .114)
ECC_EPSILON = 1e-8

def require(value: Any, message: str) -> None:
    if not value: raise RuntimeError(message)


def grayscale(images: torch.Tensor) -> torch.Tensor:
    require(images.ndim == 4 and images.shape[1] == 3 and images.dtype.is_floating_point,
            "grayscale input differs")
    return (images * images.new_tensor(GRAY).view(1, 3, 1, 1)).sum(1)


def normalized_correlation(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    require(source.shape == target.shape and source.ndim == 2, "correlation layout differs")
    source_zero = source - source.mean(); target_zero = target - target.mean()
    source_energy = source_zero.square().sum(); target_energy = target_zero.square().sum()
    require(float(source_energy.detach()) > ECC_EPSILON
            and float(target_energy.detach()) > ECC_EPSILON, "grayscale variance invalid")
    return (source_zero * target_zero).sum() / torch.sqrt(
        source_energy * target_energy + ECC_EPSILON)


class PatchFeatures(nn.Module):
    """SmolVLA's exact image preprocessing followed by frozen learned patch embedding."""
    def __init__(self, policy):
        super().__init__(); self.policy = policy
        vision = policy.model.vlm_with_expert.get_vlm_model().vision_model
        self.patch_embedding = vision.embeddings.patch_embedding
        self.vision_dtype = vision.dtype
        self.eval().requires_grad_(False)

    def forward(self, raw84: torch.Tensor) -> torch.Tensor:
        require(raw84.ndim == 4 and tuple(raw84.shape[1:]) == (3, 84, 84)
                and raw84.dtype == torch.float32, "Smol patch input differs")
        images, _masks = self.policy.prepare_images({"observation.images.agentview": raw84})
        value = self.patch_embedding(images[0].to(dtype=self.vision_dtype)).float()
        require(tuple(value.shape[1:]) == (768, 32, 32), "Smol patch feature grid differs")
        return value.contiguous()


def full84_grid(warp) -> torch.Tensor:
    """Sampling grid of the full 84 px frame for an SE3Warp or a FixedHomography."""
    H = warp.homography(); device = H.device; yy, xx = torch.meshgrid(
        torch.arange(84, device=device, dtype=torch.float32),
        torch.arange(84, device=device, dtype=torch.float32), indexing="ij")
    q = torch.stack(((xx + .5 - 42.) / 38., (yy + .5 - 42.) / 38., torch.ones_like(xx)), -1)
    mapped = q @ H.T
    return (mapped[..., :2] / mapped[..., 2:3] * (76. / 84.)).unsqueeze(0)


def sample_full84(warp: SE3Warp, images: torch.Tensor) -> torch.Tensor:
    grid = full84_grid(warp).expand(len(images), -1, -1, -1)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="border")


def spatial_reference(extractor: nn.Module, source: torch.Tensor):
    with torch.no_grad(): features = torch.cat([extractor(chunk) for chunk in source.split(4)])
    scale = features.std(dim=(0, 2, 3), unbiased=False).clamp_min(1e-3)
    template = (features / scale[None, :, None, None]).mean(0)
    weights = features.new_ones(features.shape[-2:]); weights[[0, -1]] = 0; weights[:, [0, -1]] = 0
    return {"scale": scale.detach(), "template": template.detach(), "weights": weights.detach(),
            "feature_shape": list(features.shape[1:])}


def spatial_loss(extractor, reference, warp, target):
    corrected = sample_full84(warp, target)
    features = extractor(corrected)
    mean = features.mean(0) / reference["scale"][:, None, None]
    error = F.smooth_l1_loss(mean, reference["template"], beta=.5, reduction="none").mean(0)
    return (error * reference["weights"]).sum() / reference["weights"].sum()


def pixel_loss(source_gray, warp, target):
    current = grayscale(sample_full84(warp, target)).mean(0)
    return 1. - normalized_correlation(source_gray.to(current), current)


def initialize(focal: float, dx: int, dy: int, device: str):
    warp = SE3Warp(focal, device)
    with torch.no_grad(): warp.U.copy_(warp.U.new_tensor([2 * dx / (76 * focal),
                                                          2 * dy / (76 * focal), 0.]))
    return warp


def geometry(warp: SE3Warp):
    with torch.no_grad():
        grid = full84_grid(warp); H = warp.homography(); H = H / H[2, 2]
        coverage = float((grid.abs() <= 1).all(-1).float().mean())
        determinant = float(torch.linalg.det(H)); denominator = float(
            torch.stack([grid.new_tensor(1.)]))
        # Denominator over the actual full84 output support.
        yy, xx = torch.meshgrid(torch.linspace(-42/38, 42/38, 9, device=H.device),
                                torch.linspace(-42/38, 42/38, 9, device=H.device), indexing="ij")
        q = torch.stack((xx, yy, torch.ones_like(xx)), -1)
        denominator = float((q @ H.T)[..., 2].min())
        finite = bool(torch.isfinite(grid).all() and torch.isfinite(H).all())
    return {"valid": finite and coverage >= .5 and denominator >= .05 and determinant > 0,
            "finite": finite, "full84_inbounds_coverage": coverage,
            "denominator_min": denominator, "determinant": determinant}


def fit_method(method, extractor, reference, source_gray, target, focal):
    """``method`` is ``"review"`` or ``"review-pix"``; ``focal`` is the crop focal length."""
    require(method in ("review", "review-pix"), "method must be review or review-pix")

    def data(warp):
        return (spatial_loss(extractor, reference, warp, target)
                if method == "review" else pixel_loss(source_gray, warp, target))
    scores=[]
    for dx in GRID:
        for dy in GRID:
            warp=initialize(focal,dx,dy,str(target.device))
            with torch.no_grad(): d=float(data(warp));r=float(warp.penalty(RIDGE))
            scores.append({"dx":dx,"dy":dy,"data":d,"ridge":r,"total":d+r})
    ranked=sorted((x for x in scores if (x["dx"],x["dy"])!=(0,0)),key=lambda x:(x["total"],x["dx"],x["dy"]))
    starts=[(0,0),*( (x["dx"],x["dy"]) for x in ranked[:2])];records=[];best=None
    for index,(dx,dy) in enumerate(starts):
        warp=initialize(focal,dx,dy,str(target.device));optimizer=torch.optim.Adam(warp.parameters_list(),lr=LR)
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True);d=data(warp);r=warp.penalty(RIDGE);loss=d+r
            require(bool(torch.isfinite(loss)),"nonfinite fit");loss.backward();optimizer.step()
        with torch.no_grad():d=float(data(warp));r=float(warp.penalty(RIDGE));total=d+r
        rec={"restart":index,"start":[dx,dy],"data":d,"ridge":r,"total":total,
             "geometry":geometry(warp)};records.append(rec)
        if best is None or total<best[0]:best=(total,warp.snapshot(),index)
    warp=initialize(focal,0,0,str(target.device));warp.restore(best[1])
    for parameter in warp.parameters_list():parameter.requires_grad_(False)
    return warp,{"grid":scores,"restarts":records,"selected_restart":best[2],
        "optimizer":{"steps":STEPS,"lr":LR,"restarts":3,"ridge":RIDGE},
        "success_used_for_selection":False}
