"""RGB-only Diffusion Policy and ACT for ManiSkill, with the shared 84->76 crop interface.

Both policies expose the same deployment switch: ``crop_grid`` is ``None`` for the center
crop, or the sampling grid of a fitted warp, read from the full 84 px sensor frame.
"""
import torch
from torch import nn

from review import full84_to_crop_sampler
from review.features import ACTLayer1Features, FrozenFeatures
from review.policies.act import ACTConfig, ACTPolicy
from review.policies.conditional_unet1d import ConditionalUnet1D
from review.policies.plain_conv import PlainConv
from .tasks import CROP, SENSOR, STATE_DIM

OBS_HORIZON, PRED_HORIZON, ACT_HORIZON, DIFFUSION_STEPS = 2, 16, 8, 100


def diffusion_scheduler():
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    return DDPMScheduler(num_train_timesteps=DIFFUSION_STEPS, beta_schedule="squaredcos_cap_v2",
                         clip_sample=True, prediction_type="epsilon")


def deployed_crop(rgb, grid):
    """B,3,84,84 -> B,3,76,76 through the warp, or the center crop without one."""
    if grid is None:
        edge = (SENSOR - CROP) // 2
        return rgb[..., edge:edge + CROP, edge:edge + CROP]
    from .sim import GEOMETRY
    return full84_to_crop_sampler(rgb, grid.expand(len(rgb), -1, -1, -1), GEOMETRY)


class DiffusionPolicy(nn.Module):
    name = "dp"

    def __init__(self, action_dim, proprio=False):
        super().__init__()
        self.action_dim, self.proprio = action_dim, proprio
        self.encoder = PlainConv(in_channels=3, out_dim=256, pool_feature_map=False)
        self.encoder.fc = nn.Sequential(nn.Linear(128 * (CROP // 16) ** 2, 256), nn.ReLU())
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.unet = ConditionalUnet1D(
            input_dim=action_dim, global_cond_dim=OBS_HORIZON * (256 + STATE_DIM * proprio),
            diffusion_step_embed_dim=64, down_dims=[64, 128, 256], n_groups=8)
        self.crop_grid = None

    def crop(self, rgb):
        """float B,T,3,84,84 -> B*T,3,76,76; one random crop per training sample."""
        if not self.training or self.crop_grid is not None:
            return deployed_crop(rgb.flatten(0, 1), self.crop_grid)
        batch, frames = rgb.shape[:2]
        top, left = torch.randint(0, SENSOR - CROP + 1, (2, batch, 1), device=rgb.device)
        span = torch.arange(CROP, device=rgb.device)
        rows = (top + span)[:, None, None, :, None].expand(-1, frames, 3, -1, SENSOR)
        columns = (left + span)[:, None, None, None, :].expand(-1, frames, 3, CROP, -1)
        return rgb.gather(3, rows).gather(4, columns).flatten(0, 1)

    def condition(self, rgb, state):
        """uint8 B,T,3,84,84 and float B,T,9 -> conditioning vector of the U-Net."""
        visual = self.encoder(self.crop(rgb.float().div(255))).reshape(*rgb.shape[:2], -1)
        if self.proprio:
            visual = torch.cat([visual, (state - self.state_mean) / self.state_std], -1)
        return visual.flatten(1)

    # Interfaces used by calibration and the baselines.
    def early_features(self):
        return FrozenFeatures(self.encoder.cnn[:6])

    def visual_module(self):
        """Module, forward function and observed layers for ActMAD.

        This encoder has no normalization, so ActMAD observes its four pooling outputs.
        """
        return (self.encoder, self.encoder,
                [layer for layer in self.encoder.cnn if isinstance(layer, nn.MaxPool2d)])


class ACT(nn.Module):
    name = "act"

    def __init__(self, rgb_only=True):
        super().__init__()
        self.config = ACTConfig(obs_dim=STATE_DIM)
        self.policy = ACTPolicy(self.config)
        self.rgb_only = rgb_only
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("action_mean", torch.zeros(self.config.action_dim))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.register_buffer("action_scale", torch.ones(self.config.action_dim))
        self.crop_grid = None

    def normalize_state(self, state):
        normalized = (state - self.state_mean) / self.state_std
        return torch.zeros_like(normalized) if self.rgb_only else normalized

    def crop(self, rgb):
        """float B,3,84,84 -> B,3,76,76; one random crop per training sample."""
        if not self.training or self.crop_grid is not None:
            return deployed_crop(rgb, self.crop_grid)
        top, left = torch.randint(0, SENSOR - CROP + 1, (2, len(rgb)), device=rgb.device)
        span = torch.arange(CROP, device=rgb.device)
        rows = (top[:, None] + span)[:, None, :, None].expand(-1, 3, -1, SENSOR)
        columns = (left[:, None] + span)[:, None, None, :].expand(-1, 3, CROP, -1)
        return rgb.gather(2, rows).gather(3, columns)

    @torch.no_grad()
    def act(self, rgb, state):
        """uint8 B,3,84,84 and float B,9 -> the executed part of the action chunk."""
        predicted = self.policy(self.crop(rgb.float().div(255)), self.normalize_state(state))
        chunk = predicted[:, :self.config.action_horizon].float()
        return (chunk * self.action_scale + self.action_mean).clamp(-1, 1)

    def early_features(self):
        return ACTLayer1Features(self.policy)

    def visual_module(self):
        from review.baselines import normalization_layers
        module = self.policy.model.backbone.resnet
        return module, self.policy.encode_image, normalization_layers(module)


def load_policy(checkpoint, device="cuda:0"):
    """Return the frozen policy and its checkpoint metadata."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "ema_model" in payload:
        policy = DiffusionPolicy(len(payload["action_mean"]), payload["proprio"])
        policy.load_state_dict(payload["ema_model"])
        for name in ("action_mean", "action_scale"):
            policy.register_buffer(name, torch.as_tensor(payload[name]), persistent=False)
    else:
        policy = ACT(payload["rgb_only"])
        policy.load_state_dict(payload["model"])
    return policy.to(device).eval().requires_grad_(False), payload
