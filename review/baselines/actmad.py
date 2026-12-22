"""ActMAD (Mirza et al., CVPR 2023) on the fixed source and reset images.

One SGD step updates every encoder parameter reached by the loss, matching the mean and
population variance of the selected activations at each channel and position. The
optimizer constants are ActMAD's ImageNet settings. Normalization layers stay in
evaluation mode, so this is activation matching rather than AdaBN.

Select the observed layers with ``normalization_layers`` (BatchNorm/GroupNorm encoders),
the four max-pooling layers (ManiSkill DP, whose encoder has no normalization) or all
LayerNorm layers (SmolVLA's vision tower).
"""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ActMADConfig:
    lr: float = 2.5e-4
    momentum: float = 0.9
    weight_decay: float = 5e-4
    steps: int = 1


def normalization_layers(module, types=(nn.BatchNorm2d, nn.GroupNorm)):
    layers = [child for child in module.modules() if isinstance(child, types)]
    if not layers:
        raise ValueError("the encoder has no layer of the requested types")
    return layers


class _Capture:
    """Graph-preserving output capture; cloning protects it from in-place ReLU."""

    def __init__(self, layers):
        self.outputs = []
        self.handles = [layer.register_forward_hook(self._hook) for layer in layers]

    def _hook(self, _module, _inputs, output):
        self.outputs.append(output.clone())

    def remove(self):
        for handle in self.handles:
            handle.remove()


def _statistics(values):
    return [(value.mean(0), value.var(0, unbiased=False)) for value in values]


def actmad_step(module, forward, layers, source, target, config=ActMADConfig()):
    """Update ``module`` in place and return diagnostics.

    ``forward(images)`` runs the visual encoder that contains ``layers``. ``source`` and
    ``target`` are the nominal demonstration frames and the displaced reset frames at the
    policy's normal input interface. Adapt a copy if other methods share the policy.
    """
    module.eval().requires_grad_(False)
    capture = _Capture(layers)
    try:
        with torch.no_grad():
            forward(source)
        if len(capture.outputs) != len(layers):
            raise RuntimeError("source activation capture is incomplete")
        reference = [(m.detach(), v.detach()) for m, v in _statistics(capture.outputs)]
    finally:
        capture.remove()
    before = {name: value.detach().clone() for name, value in module.named_parameters()}
    module.train().requires_grad_(True)
    for child in module.modules():
        if isinstance(child, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.LayerNorm)):
            child.eval()
    optimizer = torch.optim.SGD(module.parameters(), lr=config.lr, momentum=config.momentum,
                                weight_decay=config.weight_decay, nesterov=True)
    for _ in range(config.steps):
        capture = _Capture(layers)
        try:
            optimizer.zero_grad(set_to_none=True)
            forward(target)
            current = _statistics(capture.outputs)
            mean_loss = sum((m - rm).abs().mean() for (m, _), (rm, _) in zip(current, reference))
            variance_loss = sum((v - rv).abs().mean() for (_, v), (_, rv) in zip(current, reference))
            loss = 0.5 * (mean_loss + variance_loss)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("ActMAD loss is non-finite")
            loss.backward()
            optimizer.step()
        finally:
            capture.remove()
    module.eval().requires_grad_(False)
    with torch.no_grad():
        delta = sum(float((p - before[n]).square().sum()) for n, p in module.named_parameters())
        norm = sum(float(value.square().sum()) for value in before.values())
    return {"loss": float(loss.detach()), "mean_loss": float(mean_loss.detach()),
            "variance_loss": float(variance_loss.detach()), "layers": len(layers),
            "relative_parameter_l2": (delta / max(norm, 1e-30)) ** 0.5}
