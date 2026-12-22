# Integrating a frozen policy

The calibration module takes a frozen feature extractor and RGB tensors. There is no
dependency on a simulator, policy checkpoint layout, or local asset registry.

## Python API: cropped policy inputs

```python
import torch
from review import (
    GeometryBinding, InitialSpatialConfig, build_reference,
    fit_initial_spatial, correct_images, save_warp,
)

# Load your policy using its own project; select the early visual feature map.
policy.eval().requires_grad_(False)
extractor.eval().requires_grad_(False)
binding = GeometryBinding(sensor_focal=sensor_focal)

# source_rgb: (16,3,76,76); target_rgb: (4,3,84,84), float32 RGB [0,1].
reference = build_reference(
    extractor, source_rgb, geometry=binding,
    source_id="nominal-initial-frames", model_id="frozen-policy",
)
result = fit_initial_spatial(
    extractor, reference, target_rgb, model_id="frozen-policy",
    config=InitialSpatialConfig(),
)
save_warp("outputs/warp.pt", result.warp, binding)
policy_images = correct_images(sensor_rgb, result.warp, binding)
```

Do not wrap fitting in `torch.no_grad()` or `torch.inference_mode()`: gradients through
the encoder to the input images are needed even though its weights are frozen.
Reference extraction uses no gradients internally. The cropped feature path pads
microbatches to eight; the encoder must be in evaluation mode, with fixed normalization
statistics. The source reference binds the encoder state and image geometry.

## Feature adapters

For robomimic's ResNet image module:

```python
from review.features import ResNetLayer1Features
extractor = ResNetLayer1Features(image_module).to(device)
```

Here `image_module.backbone.nets` must contain the ResNet stem and layer1 in its first
five modules. This adapter consumes RGB76 in the same convention as that image module
and returns its spatial feature map before spatial pooling.

For the paper's ACT policy wrapper:

```python
from review.features import ACTLayer1Features
extractor = ACTLayer1Features(policy).to(device)
```

This expects `policy.model.backbone.resnet` (or `policy.backbone.resnet`) and the policy's
`image_mean` and `image_std` tensors. It reproduces the policy's ImageNet normalization
before the ResNet stem and layer1. For other architectures, provide an `nn.Module`
returning a contiguous `N,C,H,W` map from the policy's early visual stage. Include all
preprocessing before that stage; do not insert a separate pretrained encoder.

`FrozenFeatures(prefix)` wraps any early convolutional prefix, as for the ManiSkill DP
encoder. `ImageNetLayer1Features` is independent of the policy and can replace its
features; `Pi05PatchFeatures` uses the patch embedding of π0.5.

## Replace a robomimic cropper

```python
from review import FullFrameCropWarpHandle

handle = None
if result.geometry["valid"]:
    handle = FullFrameCropWarpHandle(cropper, result.warp, binding)
    handle.enable()
try:
    # Run the frozen policy's normal inference path.
    action = policy(observation)
finally:
    if handle is not None:
        handle.remove()
```

The hook replaces the cropper's `forward_in` and receives the full84 sensor tensor.
Use it only with a compatible evaluation-mode cropper: RGB84 input, crop76 output, and
no positional encoding. The hook preserves leading batch/history dimensions. Alternatively,
call `correct_images` directly and pass its output to the policy immediately after the
normal crop interface. Use one integration route per camera, to avoid applying two warps.

## SmolVLA full-frame path

```python
from review import full_frame, GeometryBinding, save_warp, correct_images

policy.eval().requires_grad_(False)
extractor = full_frame.PatchFeatures(policy).to(device)
binding = GeometryBinding(sensor_focal)
# Both source and target are full84 RGB in [0,1], already on device.
reference = full_frame.spatial_reference(extractor, source_rgb)
source_gray = full_frame.grayscale(source_rgb).mean(0)
warp, details = full_frame.fit_method(
    "review", extractor, reference, source_gray, target_rgb, binding.crop_focal,
)
save_warp("outputs/full-warp.pt", warp, binding, mode="full84")
corrected_rgb = correct_images(sensor_rgb, warp, binding, mode="full84")
```

`PatchFeatures` calls the policy's native `prepare_images` for
`observation.images.agentview`, followed by its learned patch embedding. It expects the
paper's `768x32x32` feature layout and does not invoke the action expert or text model.
Use `"review-pix"` with `extractor=None` and `reference=None` for the pixel variant.
Apply the fitted full84 correction before the normal policy `prepare_images` call at
inference. Do not feed pre-normalized or resized images to this sampler.

## Images and intrinsics

Collect target frames after reset, before any action. The target camera must remain
fixed for calibration and subsequent deployment. Source and target sets represent the
same phase of the task but do not require matched states.

The current public interface supports square sensor84 images and a centered crop76,
or the full84 output used by SmolVLA. The focal length is adjusted from sensor coordinates
to crop coordinates by `84/76`. Both modes sample from the full sensor image. For a
different image size or crop, define and validate the corresponding sampling interface
instead of silently resizing inputs or reusing these intrinsics.
