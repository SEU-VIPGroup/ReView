# Command line and settings

## Calibrate from your images

Save RGB tensors using `torch.save(tensor, path)`. Tensors must be contiguous float32,
NCHW, with values in `[0,1]`:

| Input | `crop76` mode | `full84` mode |
| --- | --- | --- |
| Source | `(16,3,76,76)` nominal center crops | `(16,3,84,84)` nominal full frames |
| Target | `(4,3,84,84)` full reset frames | `(4,3,84,84)` full reset frames |
| Corrected policy input | `(N,3,76,76)` | `(N,3,84,84)` |

Take the source images from 16 training demonstrations at their initial frames and the
target images from four independent task resets with the displaced camera. Source and
target states need not be paired. Do not supply actions, rewards, or depth to calibration.

For ReView, export the frozen spatial feature extractor, including its usual image
normalization, as a TorchScript module. It must return contiguous NCHW feature maps and
retain gradients with respect to the input. The `crop76` path accepts any feature map
with an interior region, as does `full84`; the paper's SmolVLA adapter returns 768 channels
on a 32-by-32 grid. See [integration](integration.md)
for direct Python use without TorchScript.

```bash
python -m review.cli --method review --mode crop76 \
  --source source16.pt --target target4.pt --encoder features.ts \
  --sensor-focal 2.414213562373095 --device cuda:0 --output outputs/warp.pt
```

`--sensor-focal` is the normalized focal length of the **full sensor**,
`1 / tan(vertical_fov_radians / 2)`. The example value corresponds to a 45-degree FOV;
replace it with your camera's value. Crop adjustment is applied inside the package.
The command uses 200 Adam steps per restart and three restarts. CPU is also supported.

ReView-pix uses mean grayscale correlation and needs no encoder:

```bash
python -m review.cli --method review-pix --mode crop76 \
  --source source16.pt --target target4.pt \
  --sensor-focal 2.414213562373095 --device cpu --output outputs/pixel-warp.pt
```

Use `--mode full84` with full84 source images for a policy such as SmolVLA that consumes
the full frame. For ReView, its exported extractor should include the native image
preprocessing and patch embedding. Fitted files contain only the six warp parameters
and camera/mode metadata. Existing output files are not overwritten.

## Deploy

```python
from review import load_warp, correct_images

warp, binding, mode = load_warp("outputs/warp.pt", device="cuda:0")
corrected = correct_images(sensor_frames, warp, binding, mode)
# Pass corrected to the policy at the interface described below.
```

In `crop76` mode, correction **replaces** the normal center crop. Do not crop a second
time. In `full84` mode, correction precedes the policy's native image preprocessing.
Image histories with shape `(...,3,84,84)` are supported. Keep robot state, instructions,
other cameras, action normalization, and action execution unchanged.

The geometric checks require finite coordinates, at least 50% in-sensor coverage,
positive homography determinant, and a minimum projective denominator of 0.05.
`correct_images` uses the nominal center crop or full frame if the fitted geometry fails
these checks. Calibration exceptions should likewise use the unadapted policy.

## Method settings

The crop76 implementation uses population channel standard deviation, floored at
`1e-3`; normalized source mean spatial features; smooth L1 with `beta=0.5`; and a
one-cell zero-weight feature border. The regularizer is
`0.05 * ||H / H[2,2] - I||_F^2`. Initialization scores the 7-by-7 translation grid
`{-24,-16,-8,0,8,16,24}` in reference crop76 pixels. Identity and the two best nonidentity
starts receive 200 Adam steps at learning rate `0.005`. The lowest final objective wins.
Sampling is bilinear with border padding and `align_corners=False`.

The code retains the research implementation's numerical sampling conventions, including
the crop sampler's perspective-divide epsilon. Full-frame SmolVLA sampling uses its
native full84 support with the same internal crop76 coordinate system.
