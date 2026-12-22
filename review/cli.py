"""Calibration from RGB tensors and a frozen TorchScript feature extractor."""
import argparse
from pathlib import Path
import torch
from . import full_frame, pixel
from .initial_spatial import GeometryBinding, build_reference, fit_initial_spatial
from .deployment import save_warp, geometry_report


def load_images(path, count, hw, device):
    value = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(value, torch.Tensor) or value.shape != (count, 3, hw, hw):
        raise ValueError(f"{path}: expected ({count},3,{hw},{hw}) tensor")
    if (value.dtype != torch.float32 or not bool(torch.isfinite(value).all())
            or float(value.min()) < 0 or float(value.max()) > 1):
        raise ValueError("images must be finite float32 RGB in [0,1]")
    return value.detach().contiguous()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="16 source frames, saved with torch.save")
    parser.add_argument("--target", required=True, help="4 full84 target reset frames")
    parser.add_argument("--encoder", help="TorchScript NCHW spatial feature extractor")
    parser.add_argument("--method", choices=("review", "review-pix"), default="review")
    parser.add_argument("--mode", choices=("crop76", "full84"), default="crop76")
    parser.add_argument("--sensor-focal", type=float, required=True,
                        help="normalized full-sensor focal length, 1/tan(vertical_FOV/2)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", required=True, help="new fitted warp .pt file")
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        parser.error("output already exists; select a new file")
    if args.method == "review" and not args.encoder:
        parser.error("ReView requires --encoder")
    torch.set_num_threads(args.threads)
    binding = GeometryBinding(args.sensor_focal)
    binding.validate()
    source = load_images(args.source, 16, 76 if args.mode == "crop76" else 84, args.device)
    target = load_images(args.target, 4, 84, args.device)
    extractor = None
    if args.method == "review":
        extractor = torch.jit.load(args.encoder, map_location=args.device).eval()
        for parameter in extractor.parameters():
            parameter.requires_grad_(False)
    if args.mode == "crop76":
        if args.method == "review":
            reference = build_reference(extractor, source, geometry=binding,
                                        source_id="source16", model_id="encoder")
            result = fit_initial_spatial(extractor, reference, target, model_id="encoder")
            warp = result.warp
        else:
            warp, _, _, _ = pixel.fit_images(source, target, args.sensor_focal, args.device)
    else:
        reference = full_frame.spatial_reference(extractor, source) if extractor is not None else None
        source_gray = full_frame.grayscale(source).mean(0)
        method = args.method
        warp, _ = full_frame.fit_method(method, extractor, reference, source_gray, target,
                                        binding.crop_focal)
    save_warp(args.output, warp, binding, args.mode)
    print(f"Saved {args.output}; geometry_valid={geometry_report(warp, binding, args.mode)['valid']}")


if __name__ == "__main__":
    main()
