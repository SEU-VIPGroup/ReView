"""ACT policy of the paper: a CVAE transformer with a scratch ResNet-18 image encoder.

Input is one 76x76 RGB crop and a nine-dimensional state; output is a chunk of 16
normalized actions, of which eight are executed. The Gaussian KL is evaluated in FP32,
because it is the one term that mixed-precision training makes unstable.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torchvision

from .detr_transformer import Transformer, TransformerEncoder, TransformerEncoderLayer


@dataclass(frozen=True)
class ACTConfig:
    obs_dim: int = 9
    action_dim: int = 7
    chunk_size: int = 16
    action_horizon: int = 8
    num_cameras: int = 1
    image_height: int = 76
    image_width: int = 76
    hidden_dim: int = 512
    nheads: int = 8
    ffn_dim: int = 3200
    enc_layers: int = 4
    dec_layers: int = 7
    dropout: float = 0.1
    pre_norm: bool = False
    activation: str = "relu"
    latent_dim: int = 32
    kl_weight: float = 10.0

    def as_dict(self):
        return asdict(self)


def _sine_table(length, dim):
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim, dtype=torch.float32)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


class ImageBackbone(nn.Module):
    """Randomly initialized ResNet-18 with learned positions on its feature grid."""

    def __init__(self, hidden_dim, num_cameras):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=None)
        self.resnet = nn.Sequential(*list(resnet.children())[:-2])
        self.input_proj = nn.Conv2d(512, hidden_dim, kernel_size=1)
        self.row_embed = nn.Embedding(16, hidden_dim // 2)
        self.col_embed = nn.Embedding(16, hidden_dim // 2)
        self.camera_embed = nn.Embedding(num_cameras, hidden_dim)

    def forward(self, images):
        batch, cameras = images.shape[:2]
        tokens, encodings = [], []
        for camera in range(cameras):
            feature_map = self.input_proj(self.resnet(images[:, camera]))
            _, dim, height, width = feature_map.shape
            rows = self.row_embed(torch.arange(height, device=images.device))
            columns = self.col_embed(torch.arange(width, device=images.device))
            position = torch.cat([columns.unsqueeze(0).expand(height, -1, -1),
                                  rows.unsqueeze(1).expand(-1, width, -1)], -1)
            position = position.reshape(1, height * width, dim)
            position = position + self.camera_embed.weight[camera].view(1, 1, dim)
            tokens.append(feature_map.flatten(2).transpose(1, 2))
            encodings.append(position.expand(batch, -1, -1))
        return torch.cat(tokens, 1), torch.cat(encodings, 1)


class ACTModel(nn.Module):
    """Target actions enter only the training-time posterior encoder."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = ImageBackbone(config.hidden_dim, config.num_cameras)
        self.transformer = Transformer(
            d_model=config.hidden_dim, dropout=config.dropout, nhead=config.nheads,
            ffn_dim=config.ffn_dim, num_encoder_layers=config.enc_layers,
            num_decoder_layers=config.dec_layers, normalize_before=config.pre_norm,
            return_intermediate_dec=True, norm_cls=nn.LayerNorm, activation=config.activation)
        layer = TransformerEncoderLayer(
            d_model=config.hidden_dim, nhead=config.nheads, ffn_dim=config.ffn_dim,
            dropout=config.dropout, activation=config.activation,
            normalize_before=config.pre_norm, norm_cls=nn.LayerNorm)
        norm = nn.LayerNorm(config.hidden_dim) if config.pre_norm else None
        self.posterior_encoder = TransformerEncoder(layer, config.enc_layers, norm)
        self.action_head = nn.Linear(config.hidden_dim, config.action_dim)
        self.query_embed = nn.Embedding(config.chunk_size, config.hidden_dim)
        self.current_state_proj = nn.Linear(config.obs_dim, config.hidden_dim)
        self.encoder_action_proj = nn.Linear(config.action_dim, config.hidden_dim)
        self.encoder_state_proj = nn.Linear(config.obs_dim, config.hidden_dim)
        self.latent_proj = nn.Linear(config.hidden_dim, config.latent_dim * 2)
        self.latent_out_proj = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder_special_pos = nn.Embedding(2, config.hidden_dim)  # state, latent
        self.register_buffer("posterior_pos",
                             _sine_table(config.chunk_size + 2, config.hidden_dim).unsqueeze(0))

    def forward(self, image, qpos, actions=None, is_pad=None):
        batch = len(qpos)
        if actions is not None:
            cls_token = qpos.new_zeros(batch, 1, self.config.hidden_dim)
            posterior = torch.cat([cls_token, self.encoder_state_proj(qpos).unsqueeze(1),
                                   self.encoder_action_proj(actions)], 1)
            padding = torch.cat([is_pad.new_zeros(batch, 2), is_pad], 1)
            encoded = self.posterior_encoder(posterior, src_key_padding_mask=padding,
                                             pos=self.posterior_pos.expand(batch, -1, -1))[:, 0]
            mu, logvar = self.latent_proj(encoded).chunk(2, dim=-1)
            latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            mu = logvar = None  # inference uses the mean of the N(0, I) prior
            latent = qpos.new_zeros(batch, self.config.latent_dim)
        tokens, position = self.backbone(image)
        special = torch.stack([self.current_state_proj(qpos), self.latent_out_proj(latent)], 1)
        special_position = self.decoder_special_pos.weight.unsqueeze(0).expand(batch, -1, -1)
        queries = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.transformer(src=torch.cat([tokens, special], 1), mask=None,
                                   query_embed=queries,
                                   pos_embed=torch.cat([position, special_position], 1))[-1]
        return self.action_head(decoded), mu, logvar


class ACTPolicy(nn.Module):
    """ImageNet-normalized wrapper. Images are RGB in [0,1] of shape B,3,H,W."""

    def __init__(self, config=ACTConfig()):
        super().__init__()
        self.config = config
        self.model = ACTModel(config)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def prepare_image(self, image):
        if image.ndim == 4:
            image = image.unsqueeze(1)
        expected = (self.config.num_cameras, 3, self.config.image_height, self.config.image_width)
        if tuple(image.shape[1:]) != expected:
            raise ValueError(f"expected B,{expected} images, got {tuple(image.shape)}")
        return (image - self.image_mean) / self.image_std

    def encode_image(self, images):
        """The visual encoder alone, for ActMAD and AdaBN."""
        mean, std = self.image_mean.reshape(1, 3, 1, 1), self.image_std.reshape(1, 3, 1, 1)
        return self.model.backbone.resnet((images - mean) / std)

    def forward(self, image, qpos, actions=None, is_pad=None):
        predicted, mu, logvar = self.model(self.prepare_image(image), qpos, actions, is_pad)
        if actions is None:
            return predicted
        valid = (~is_pad).unsqueeze(-1).expand_as(actions)
        l1 = (predicted.sub(actions).abs() * valid).sum() / valid.sum().clamp_min(1)
        with torch.autocast(device_type=mu.device.type, enabled=False):
            mu, logvar = mu.float(), logvar.float()
            kl = 0.5 * (mu.square() + torch.expm1(logvar) - logvar).sum(-1).mean()
        return {"loss": l1.float() + self.config.kl_weight * kl, "l1": l1, "kl": kl}
