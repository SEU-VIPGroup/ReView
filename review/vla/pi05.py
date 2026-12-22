"""pi0.5 adapter (openpi): training configuration, batched inference and patch features.

    python -m review.vla.pi05 norm  maniskill --openpi OPENPI_DIR
    python -m review.vla.pi05 train maniskill --openpi OPENPI_DIR --exp-name review

Full fine-tuning from ``pi05_base``, one multi-task model per simulator: 20,000 updates on
ManiSkill and 6,500 on robomimic, batch 256 over eight devices, peak learning rate 5e-5
with cosine decay to 5e-6, EMA 0.999. The configurations are registered
at run time; the openpi checkout is not modified. Output directories come from
``REVIEW_PI05_ROOT`` (default ``runs/pi05``).
"""
import argparse
import dataclasses
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import openpi.models.pi0_config as pi0_config
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

from .prompts import CHUNK

STEPS = {"maniskill": 20_000, "robomimic": 6_500}


@dataclasses.dataclass(frozen=True)
class Inputs(_transforms.DataTransformFn):
    """One third-person 84 px image and a nine-dimensional state; wrist views are masked."""

    def __call__(self, data):
        image = np.asarray(data["observation/image"])
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(np.round(255.0 * image), 0, 255).astype(np.uint8)
        if image.shape[0] == 3:
            image = np.transpose(image, (1, 2, 0))
        blank = np.zeros_like(image)
        result = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {"base_0_rgb": image, "left_wrist_0_rgb": blank, "right_wrist_0_rgb": blank},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_,
                           "right_wrist_0_rgb": np.False_}}
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class Outputs(_transforms.DataTransformFn):
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"][:, :7])}


@dataclasses.dataclass(frozen=True)
class DataConfig(_config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "image", "observation/state": "state",
            "actions": "actions", "prompt": "prompt"})])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
            data_transforms=_transforms.Group(inputs=[Inputs()], outputs=[Outputs()]),
            model_transforms=_config.ModelTransformFactory()(model_config))


def register(simulator, steps=None):
    steps = steps or STEPS[simulator]
    root = Path(os.environ.get("REVIEW_PI05_ROOT", "runs/pi05")).resolve()
    config = _config.TrainConfig(
        name=f"review_pi05_{simulator}",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=CHUNK),
        data=DataConfig(repo_id=f"local/{simulator}_pi05",
                        base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        assets_base_dir=str(root / "assets"), checkpoint_base_dir=str(root / "checkpoints"),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=min(1_000, max(1, steps // 10)), peak_lr=5e-5, decay_steps=steps, decay_lr=5e-6),
        ema_decay=0.999, batch_size=256, fsdp_devices=8, num_train_steps=steps,
        save_interval=2_500, keep_period=5_000, num_workers=16, wandb_enabled=False)
    _config._CONFIGS_DICT[config.name] = config  # noqa: SLF001 - openpi has no public registry
    return config


class Pi05:
    name = "pi05"

    def __init__(self, checkpoint, simulator, device="cuda:0"):
        import jax
        from openpi.models import model as _model
        from openpi.policies import policy_config
        from openpi.shared import normalize
        self.jax, self.model, self.checkpoint, self.device = jax, _model, Path(checkpoint), device
        # Read the statistics stored with the weights, whatever the training dataset was called.
        stored = list((self.checkpoint / "assets").rglob("norm_stats.json"))
        if len(stored) != 1:
            raise ValueError(f"expected one norm_stats.json in {checkpoint}/assets, found {len(stored)}")
        self.policy = policy_config.create_trained_policy(
            register(simulator), self.checkpoint, norm_stats=normalize.load(stored[0].parent))
        self.batch = int(os.environ.get("PI05_INFER_BATCH", 50))

    def features(self):
        from review.features import Pi05PatchFeatures
        params = self.model.restore_params(self.checkpoint / "params", restore_type=np.ndarray)
        node = params["PaliGemma"]["img"]["embedding"]
        return Pi05PatchFeatures(np.asarray(node["kernel"], np.float32),
                                 np.asarray(node["bias"], np.float32)).to(self.device)

    def reset(self, seed):
        self.key, self.step = self.jax.random.key(seed), 0

    def act(self, images, states, prompt):
        """Same interface as SmolVLA; one sampler call per 50 steps, on 8-bit images."""
        if self.step % CHUNK == 0:
            frames = (images * 255).round().clamp(0, 255).byte().cpu().numpy()
            self.chunk = self._sample(frames, states, prompt)
        action = self.chunk[:, self.step % CHUNK]
        self.step += 1
        return action

    def _sample(self, frames, states, prompt):
        import jax.numpy as jnp
        policy, tree = self.policy, self.jax.tree
        samples = [policy._input_transform({  # noqa: SLF001
            "observation/image": np.ascontiguousarray(frame.transpose(1, 2, 0)),
            "observation/state": np.asarray(state, np.float32), "prompt": prompt})
            for frame, state in zip(frames, states)]
        result = []
        for start in range(0, len(samples), self.batch):
            batch = tree.map(lambda *x: jnp.asarray(np.stack(x)), *samples[start:start + self.batch])
            self.key, key = self.jax.random.split(self.key)
            actions = np.asarray(policy._sample_actions(  # noqa: SLF001
                key, self.model.Observation.from_dict(batch), **policy._sample_kwargs))  # noqa: SLF001
            state = np.asarray(batch["state"])
            result += [policy._output_transform({"state": s, "actions": a})["actions"]  # noqa: SLF001
                       for s, a in zip(state, actions)]
        return np.stack(result).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("norm", "train"))
    parser.add_argument("simulator", choices=("maniskill", "robomimic"))
    parser.add_argument("--openpi", type=Path, required=True, help="openpi checkout")
    parser.add_argument("--steps", type=int, help="default: the paper's schedule")
    args, extra = parser.parse_known_args(argv)
    # Register through the importable module so data-loader workers can unpickle the transforms.
    from review.vla import pi05 as module
    name = module.register(args.simulator, args.steps).name
    if args.command == "norm":
        script, sys.argv = "compute_norm_stats.py", ["compute_norm_stats.py", "--config-name", name, *extra]
    else:
        script, sys.argv = "train.py", ["train.py", name, *extra]
    runpy.run_path(str(args.openpi / "scripts" / script), run_name="__main__")


if __name__ == "__main__":
    main()
