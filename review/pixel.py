"""ReView-pix: grayscale correlation with the same SE(3) warp and Adam budget."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import math
import torch
import torch.nn.functional as F
from .warp import SE3Warp
from .initial_spatial import GeometryBinding, full84_to_crop_sampler, _geometry

GRID_PIXELS = (-24, -16, -8, 0, 8, 16, 24)
GRAY_COEFFICIENTS = (.299, .587, .114)
ECC_EPSILON = 1e-8
PRESET = {"steps": 200, "lr": .005, "restarts": 3, "ridge": .05}

class GrayVarianceError(RuntimeError):
    def __init__(self, message: str, evidence: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.evidence = dict(evidence) if evidence is not None else None


def _require(value: Any, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def grayscale(images: torch.Tensor) -> torch.Tensor:
    _require(images.ndim == 4 and images.shape[1] == 3 and images.dtype.is_floating_point,
             "ECC6 expects floating NCHW RGB")
    coefficients = images.new_tensor(GRAY_COEFFICIENTS).view(1, 3, 1, 1)
    return (images * coefficients).sum(1)


def normalized_correlation(source: torch.Tensor, target: torch.Tensor,
                           epsilon: float = ECC_EPSILON) -> torch.Tensor:
    """Uniform-support, zero-mean normalized correlation over a full 76x76 map."""
    _require(source.shape == target.shape and source.ndim == 2,
             "ECC6 correlation layout differs")
    source_zero = source - source.mean(); target_zero = target - target.mean()
    source_energy = source_zero.square().sum(); target_energy = target_zero.square().sum()
    if (not bool(torch.isfinite(source_energy)) or not bool(torch.isfinite(target_energy))
            or float(source_energy.detach()) <= epsilon
            or float(target_energy.detach()) <= epsilon):
        raise GrayVarianceError("constant_or_invalid_grayscale_variance")
    denominator = torch.sqrt(source_energy * target_energy + epsilon)
    correlation = (source_zero * target_zero).sum() / denominator
    if not bool(torch.isfinite(correlation)):
        raise GrayVarianceError("invalid_grayscale_correlation")
    return correlation


def _grid_start(dx: int, dy: int, focal: float, device: torch.device) -> dict[str, torch.Tensor]:
    warp = SE3Warp(focal=focal, device=device)
    with torch.no_grad():
        warp.U.copy_(torch.tensor((2 * dx / (76 * focal), 2 * dy / (76 * focal), 0.),
                                  dtype=torch.float32, device=device))
    return warp.snapshot()


def extract_shared_starts(spatial: Mapping[str, Any], focal: float,
                          device: torch.device | str = "cpu"):
    """Extract identity + the actual two W/U rows selected by the sensor4 fit."""
    fit = spatial.get("fit", {})
    _require(spatial.get("variant") == "sensor4"
             and fit.get("preset") == PRESET
             and fit.get("grid_pixels") == list(GRID_PIXELS)
             and len(fit.get("grid_scores", ())) == 49
             and len(fit.get("selected_grid", ())) == 2,
             "accepted sensor4 initialization record differs")
    rows = {(int(row["dx_px"]), int(row["dy_px"])): row for row in fit["grid_scores"]}
    _require(len(rows) == 49 and set(rows) == {(x, y) for x in GRID_PIXELS for y in GRID_PIXELS},
             "sensor4 grid coverage differs")
    identity = SE3Warp(focal=focal, device=device).snapshot()
    starts, locations = [identity], [{"kind": "identity", "dx_px": 0, "dy_px": 0}]
    for selected in fit["selected_grid"]:
        key = (int(selected["dx_px"]), int(selected["dy_px"])); row = rows[key]
        expected = _grid_start(*key, focal, torch.device(device))
        _require(set(row).issuperset({"W", "U"})
                 and all(torch.equal(row[name].cpu(), expected[name].cpu()) for name in ("W", "U")),
                 "recorded sensor4 W/U start differs from its recorded grid coordinate")
        starts.append({name: row[name].detach().to(device).clone() for name in ("W", "U")})
        locations.append({"kind": "selected_by_original_spatial_grid", "dx_px": key[0],
                          "dy_px": key[1]})
    _require(all(torch.count_nonzero(starts[0][name]) == 0 for name in ("W", "U")),
             "identity initialization differs")
    return starts, locations


@dataclass(frozen=True)
class FullFrameBinding:
    sensor_focal: float
    sensor_hw: tuple[int, int] = (256, 256)
    crop_hw: tuple[int, int] = (256, 256)

    @property
    def crop_focal(self):
        return self.sensor_focal

    def validate(self):
        _require(self.sensor_hw == self.crop_hw == (256, 256)
                 and math.isfinite(float(self.sensor_focal)) and self.sensor_focal > 0,
                 "ACT full256 binding differs")


def bind_images(source, target, focal):
    _require(isinstance(source, torch.Tensor) and isinstance(target, torch.Tensor)
             and source.ndim == target.ndim == 4
             and source.shape[0] in {1, 16} and target.shape[0] in {1, 4}
             and source.shape[1] == target.shape[1] == 3, "ECC image counts/layout differ")
    for value in (source, target):
        _require(value.dtype == torch.float32 and not value.requires_grad
                 and bool(torch.isfinite(value).all()) and float(value.min()) >= 0
                 and float(value.max()) <= 1, "ECC images must be finite frozen float32 RGB in [0,1]")
    sizes = tuple(source.shape[-2:]), tuple(target.shape[-2:])
    if sizes == ((76, 76), (84, 84)):
        binding = GeometryBinding(sensor_focal=float(focal))
    elif sizes == ((256, 256), (256, 256)):
        binding = FullFrameBinding(sensor_focal=float(focal))
    else:
        raise RuntimeError("only DP84->76 and ACT256->256 are registered")
    binding.validate()
    return binding


def sample_images(images, warp, binding):
    grid = warp.grid((1, 1, *binding.crop_hw)).expand(len(images), -1, -1, -1)
    if isinstance(binding, GeometryBinding):
        return full84_to_crop_sampler(images, grid, binding)
    binding.validate()
    return F.grid_sample(images, grid, align_corners=False, padding_mode="border")


def ecc_data_loss(source_mean_gray, target_images, warp, binding):
    target_gray = grayscale(sample_images(target_images, warp, binding)).mean(0)
    return 1.0 - normalized_correlation(source_mean_gray.to(target_gray), target_gray)


def geometry_screen(warp, binding):
    if isinstance(binding, GeometryBinding):
        return _geometry(warp, binding)
    # Literal act_pilot_fit.geometry, kept free of ACT runtime/policy dependencies.
    with torch.no_grad():
        grid = warp.grid((1, 1, 256, 256))
        h = warp.homography()
        h = h / h[2, 2]
        corners = h.new_tensor([[-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]])
        coverage = float((grid.abs() <= 1).all(-1).float().mean())
        denominator = float((corners @ h.T)[:, 2].min())
        determinant = float(torch.linalg.det(h))
        valid = bool(torch.isfinite(grid).all()) and coverage >= .5 and denominator >= .05 and determinant > 0
    return dict(valid=valid, coverage=coverage, denominator_min=denominator, determinant=determinant)


def fit_images(source_images: torch.Tensor, target_images: torch.Tensor,
               sensor_focal: float, device: torch.device | str):
    binding = bind_images(source_images, target_images, sensor_focal)
    focal = binding.crop_focal
    initialization, spatial = "native_ecc", None
    source = source_images.to(device); target = target_images.to(device)
    _require(initialization in {"shared_spatial", "native_ecc"}, "ECC6 initialization differs")
    source_mean = grayscale(source).mean(0)
    # A constant source makes every NCC undefined. Target failures remain candidate-local.
    normalized_correlation(source_mean, source_mean)
    shared_starts = shared_locations = None
    if initialization == "shared_spatial":
        _require(spatial is not None, "shared spatial initialization artifact absent")
        shared_starts, shared_locations = extract_shared_starts(spatial, focal, device)
    grid_scores = []
    for dx in GRID_PIXELS:
        for dy in GRID_PIXELS:
            candidate = SE3Warp(focal=focal, device=device); candidate.restore(_grid_start(dx, dy, focal, torch.device(device)))
            row = {"dx_px": dx, "dy_px": dy}
            try:
                with torch.no_grad():
                    data = ecc_data_loss(source_mean, target, candidate, binding)
                    ridge = candidate.penalty(PRESET["ridge"]); total = data + ridge
                row.update(status="defined", data=float(data), ridge=float(ridge), total=float(total))
            except GrayVarianceError as exc:
                row.update(status="invalid", data=None, ridge=float(candidate.penalty(PRESET["ridge"])),
                           total=None, error=str(exc))
            grid_scores.append(row)
    if initialization == "shared_spatial":
        starts, locations = shared_starts, shared_locations
    else:
        ranked = sorted((row for row in grid_scores
                         if row["status"] == "defined" and (row["dx_px"], row["dy_px"]) != (0, 0)),
                        key=lambda row: (row["total"], row["dx_px"], row["dy_px"]))
        if len(ranked) < 2:
            raise GrayVarianceError("insufficient_defined_native_ecc_grid_starts",
                                    {"initialization": initialization,
                                     "ecc_grid_scores": grid_scores})
        native = ranked[:2]
        starts = [SE3Warp(focal=focal, device=device).snapshot()] + [
            _grid_start(row["dx_px"], row["dy_px"], focal, torch.device(device)) for row in native]
        locations = [{"kind": "identity", "dx_px": 0, "dy_px": 0}] + [
            {"kind": "selected_by_native_ecc_grid", "dx_px": row["dx_px"], "dy_px": row["dy_px"],
             "grid_data": row["data"], "grid_ridge": row["ridge"], "grid_total": row["total"]}
            for row in native]
    records, snapshots = [], []
    for index, start in enumerate(starts):
        warp = SE3Warp(focal=focal, device=device); warp.restore(start)
        try:
            optimizer = torch.optim.Adam(warp.parameters_list(), lr=PRESET["lr"])
            for _ in range(PRESET["steps"]):
                optimizer.zero_grad(); data = ecc_data_loss(source_mean, target, warp, binding)
                ridge = warp.penalty(PRESET["ridge"]); total = data + ridge
                if not bool(torch.isfinite(total)):
                    raise GrayVarianceError("nonfinite_ecc6_optimization_objective")
                total.backward(); optimizer.step()
            with torch.no_grad():
                data = ecc_data_loss(source_mean, target, warp, binding)
                ridge = warp.penalty(PRESET["ridge"]); total = data + ridge
            records.append({"start_index": index, "initialization": locations[index], "status": "defined",
                            "data": float(data), "ridge": float(ridge), "total": float(total)})
            snapshots.append(warp.snapshot())
        except GrayVarianceError as exc:
            records.append({"start_index": index, "initialization": locations[index], "status": "invalid",
                            "data": None, "ridge": None, "total": None, "error": str(exc),
                            "candidate_W": warp.W.detach().cpu(), "candidate_U": warp.U.detach().cpu()})
            snapshots.append(None)
    defined = [index for index, row in enumerate(records) if row["status"] == "defined"]
    if not defined:
        raise GrayVarianceError("all_ecc6_restarts_invalid",
                                {"initialization": initialization,
                                 "initialization_provenance": locations,
                                 "ecc_grid_scores": grid_scores, "starts": records})
    chosen = min(defined, key=lambda index: records[index]["total"])
    fitted = SE3Warp(focal=focal, device=device); fitted.restore(snapshots[chosen])
    for parameter in fitted.parameters_list(): parameter.requires_grad_(False)
    details = {"preset": dict(PRESET), "objective": "one_minus_zero_mean_normalized_grayscale_correlation",
        "grayscale_coefficients_rgb": list(GRAY_COEFFICIENTS), "epsilon": ECC_EPSILON,
        "support": {"kind": "uniform", "height": binding.crop_hw[0], "width": binding.crop_hw[1], "pixels": binding.crop_hw[0] * binding.crop_hw[1],
                    "differs_from_feature_map_border_mask": True,
                    "sensor4_reference_contrast": "full_image_gray_vs_encoder_spatial_features_with_border_mask"},
        "state_pairing_not_assumed": True, "source_count": len(source_images),
        "target_count": len(target_images), "no_artificial_frame_replication": True,
        "source_reduction": "grayscale_each_source_then_mean",
        "target_reduction": "warp_each_target_then_grayscale_then_mean",
        "sampling_binding": {"sensor_hw": list(binding.sensor_hw), "crop_hw": list(binding.crop_hw)},
        "grid_reference_size": 76,
        "initialization": initialization,
        "shared_initialization_from_spatial_grid": initialization == "shared_spatial",
        "policy_feature_derived_initialization_indirectly_used": initialization == "shared_spatial",
        "native_ecc_has_no_feature_selected_initialization": initialization == "native_ecc",
        "initialization_provenance": locations,
        "ecc_translation_grid_descriptive_only_for_shared_primary": initialization == "shared_spatial",
        "ecc_grid_scores": grid_scores,
        "ecc_grid_used_for_primary_selection": initialization == "native_ecc", "starts": records,
        "ridge_note": "same_numeric_lambda_as_sensor4_not_equivalent_effective_prior_strength_across_loss_units",
        "ridge_tuning_or_sr_selection": False,
        "selected_start": chosen, "final": dict(records[chosen])}
    return fitted, details, geometry_screen(fitted, binding), binding
