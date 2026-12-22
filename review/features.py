"""Adapters to frozen features; no checkpoint or simulator dependency.

Use the policy's own early features for encoders trained on the task (DP, ACT). For
policies with a generic ViT image tower (SmolVLA, pi0.5), ImageNet ResNet-18 layer-1
features matched better than the tower's patch embedding in our experiments.
"""
import torch
from torch import nn
from torch.nn import functional as F

CROP_HW = (76, 76)

def require(value, message):
    if not value:
        raise ValueError(message)

class ResNetLayer1Features(nn.Module):
    """robomimic image_module.backbone.nets through ResNet layer1."""
    def __init__(self, image_module):
        super().__init__()
        self.prefix = nn.Sequential(*list(image_module.backbone.nets)[:5])
        self.eval().requires_grad_(False)

    def forward(self, images):
        return self.prefix(images).contiguous()

class ACTLayer1Features(nn.Module):
    """Policy's fixed ImageNet-normalized ResNet18 stem through layer1."""
    def __init__(self, policy: nn.Module):
        super().__init__()
        model = policy.model if hasattr(policy, "model") else policy
        backbone = model.backbone if hasattr(model, "backbone") else None
        require(backbone is not None and hasattr(backbone, "resnet"), "ACT backbone differs")
        children = list(backbone.resnet.children())
        require(len(children) >= 5, "ACT ResNet prefix differs")
        self.prefix = nn.Sequential(*children[:5])
        mean = getattr(policy, "image_mean", None); std = getattr(policy, "image_std", None)
        require(mean is not None and std is not None, "policy ImageNet constants absent")
        self.register_buffer("mean", mean.detach().reshape(1, 3, 1, 1).clone())
        self.register_buffer("std", std.detach().reshape(1, 3, 1, 1).clone())
        self.eval().requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        require(images.dtype == torch.float32 and tuple(images.shape[1:]) == (3, *CROP_HW),
                "feature prefix requires float32 RGB76")
        value = self.prefix((images - self.mean.to(images)) / self.std.to(images))
        require(tuple(value.shape[1:]) == (64, 19, 19), "layer1 feature map differs")
        return value.contiguous()


class FrozenFeatures(nn.Module):
    """Wrap any early convolutional prefix, e.g. ``plain_conv.cnn[:6]``."""
    def __init__(self, prefix: nn.Module):
        super().__init__()
        self.prefix = prefix
        self.eval().requires_grad_(False)

    def forward(self, images):
        return self.prefix(images).contiguous()


class ImageNetLayer1Features(nn.Module):
    """ImageNet ResNet-18 through layer1, independent of the deployed policy.

    ``state_dict_path`` loads a local torchvision checkpoint; otherwise torchvision
    downloads its ``IMAGENET1K_V1`` weights.
    """
    def __init__(self, state_dict_path=None):
        super().__init__()
        import torchvision
        if state_dict_path is None:
            model = torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = torchvision.models.resnet18(weights=None)
            model.load_state_dict(torch.load(state_dict_path, map_location="cpu", weights_only=True))
        self.prefix = nn.Sequential(*list(model.children())[:5])
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.eval().requires_grad_(False)

    def forward(self, images):
        return self.prefix((images - self.mean) / self.std).contiguous()


class Pi05PatchFeatures(nn.Module):
    """pi0.5's resize to 224 pixels followed by its SigLIP patch embedding.

    ``kernel`` (14,14,3,1152) and ``bias`` (1152,) are the arrays stored by openpi under
    ``PaliGemma/img/embedding``.
    """
    def __init__(self, kernel, bias):
        super().__init__()
        kernel = torch.as_tensor(kernel, dtype=torch.float32)
        require(tuple(kernel.shape) == (14, 14, 3, 1152), "patch kernel layout differs")
        self.register_buffer("weight", kernel.permute(3, 2, 0, 1).contiguous())
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32))
        self.eval().requires_grad_(False)

    def forward(self, raw84):
        resized = F.interpolate(raw84, size=(224, 224), mode="bilinear", align_corners=False)
        return F.conv2d(resized * 2. - 1., self.weight, self.bias, stride=14).contiguous()


class PooledFeatures(nn.Module):
    """Control: the same features averaged over interior positions, removing spatial layout.

    The 3x3 carrier leaves one interior cell after the border mask.
    """
    def __init__(self, features: nn.Module):
        super().__init__()
        self.features = features
        self.eval().requires_grad_(False)

    def forward(self, images):
        pooled = self.features(images)[..., 1:-1, 1:-1].mean(dim=(-2, -1), keepdim=True)
        return pooled.expand(-1, -1, 3, 3).contiguous()


class RGBFeatures(nn.Module):
    """Control: RGB averaged to the feature grid and matched at each cell."""
    def __init__(self, grid_hw=(19, 19)):
        super().__init__()
        self.grid_hw = tuple(grid_hw)
        self.eval()

    def forward(self, images):
        return F.adaptive_avg_pool2d(images, self.grid_hw).contiguous()
