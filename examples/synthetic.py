"""CPU-only API example with synthetic images; no robot assets or outputs required."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F
from review import GeometryBinding, InitialSpatialConfig, build_reference, fit_initial_spatial, correct_images


class Features(nn.Module):
    def forward(self, images):
        return F.avg_pool2d(images, 4).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5,
                        help="5 for a quick smoke check; the paper uses 200")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    encoder = Features().eval().requires_grad_(False)
    binding = GeometryBinding(sensor_focal=2.4)
    full = F.avg_pool2d(torch.rand(1, 3, 84, 84), 5, stride=1, padding=2)
    source = full[..., 4:80, 4:80].repeat(16, 1, 1, 1).contiguous()
    target = torch.roll(full, shifts=(2, -3), dims=(-2, -1)).repeat(4, 1, 1, 1)
    reference = build_reference(encoder, source, geometry=binding,
                                source_id="synthetic", model_id="pool")
    result = fit_initial_spatial(encoder, reference, target, model_id="pool",
                                 config=InitialSpatialConfig(steps=args.steps))
    corrected = correct_images(target, result.warp, binding)
    print(f"Output shape: {tuple(corrected.shape)}; geometry valid: {result.geometry['valid']}")
    print("Synthetic API check complete. This example does not evaluate a robot policy.")


if __name__ == "__main__":
    main()
