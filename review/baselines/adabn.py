"""AdaBN (Li et al., 2018): re-estimate BatchNorm statistics on the reset images.

Running statistics are replaced by exact per-channel moments of each layer's input.
Several passes let deeper layers see already adapted upstream statistics. Only policies
with BatchNorm layers (ACT's ResNet-18) have statistics to adapt.
"""
import torch
from torch import nn


def batchnorm_layers(module, extra_types=()):
    """``extra_types`` admits variants such as DETR's FrozenBatchNorm2d."""
    return [m for m in module.modules() if isinstance(m, (nn.BatchNorm2d, *extra_types))]


@torch.no_grad()
def adapt_batchnorm(forward, layers, images, batch=4, passes=3):
    """Overwrite ``running_mean`` and ``running_var`` in place; no weight is changed."""
    for _ in range(passes):
        moments = {id(m): [None, None, 0.0] for m in layers}

        def hook_for(module):
            slot = moments[id(module)]

            def hook(_module, inputs):
                x = inputs[0].detach().float()
                total, square = x.sum((0, 2, 3)), (x * x).sum((0, 2, 3))
                slot[0] = total if slot[0] is None else slot[0] + total
                slot[1] = square if slot[1] is None else slot[1] + square
                slot[2] += float(x.shape[0] * x.shape[2] * x.shape[3])
            return hook

        handles = [m.register_forward_pre_hook(hook_for(m)) for m in layers]
        try:
            for start in range(0, len(images), batch):
                forward(images[start:start + batch])
        finally:
            for handle in handles:
                handle.remove()
        for m in layers:
            total, square, count = moments[id(m)]
            mean = total / count
            variance = (square / count - mean * mean) * (count / max(count - 1.0, 1.0))
            m.running_mean.copy_(mean)
            m.running_var.copy_(variance.clamp_min(0.0))
    return len(layers)
