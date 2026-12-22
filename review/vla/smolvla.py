"""SmolVLA adapter (LeRobot 0.6): inference, patch features and the ActMAD step.

    python -m review.vla.smolvla --base SMOLVLA_BASE_DIR --output weights/smolvla_base_review

The command writes the starting checkpoint for fine-tuning: ``lerobot/smolvla_base`` with
its declared inputs changed to one 84 px camera, a nine-dimensional state and seven-
dimensional actions. Weights are linked, not changed.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from review.baselines import actmad_step
from review.full_frame import PatchFeatures
from .prompts import CHUNK


class SmolVLA:
    name = "smolvla"

    def __init__(self, checkpoint, dataset_root, device="cuda"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets import LeRobotDatasetMetadata
        from lerobot.policies import make_policy, make_pre_post_processors
        config = PreTrainedConfig.from_pretrained(checkpoint)
        if (config.chunk_size, config.n_action_steps) != (CHUNK, CHUNK):
            raise ValueError("checkpoint does not predict and execute chunks of 50 actions")
        config.pretrained_path = checkpoint
        metadata = LeRobotDatasetMetadata("local/review", root=dataset_root)
        self.policy = make_policy(config, ds_meta=metadata).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg=config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}})
        self.vision = self.policy.model.vlm_with_expert.get_vlm_model().vision_model
        self.device = device

    def features(self):
        return PatchFeatures(self.policy).to(self.device).eval()

    def reset(self, seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.policy.reset()

    def act(self, images, states, prompt):
        """float N,3,84,84 in [0,1] and float N,9 -> actions N,7; the policy keeps its queue."""
        batch = {"observation.images.agentview": images,
                 "observation.state": torch.from_numpy(states).to(images.device),
                 "task": [prompt] * len(images)}
        with torch.inference_mode():
            action = self.postprocess(self.policy.select_action(self.preprocess(batch)))
        return np.asarray(action.detach().float().cpu(), dtype=np.float32)

    def snapshot(self):
        return {k: v.detach().cpu().clone() for k, v in self.vision.state_dict().items()}

    def restore(self, state):
        self.vision.load_state_dict(state)
        self.vision.eval().requires_grad_(False)

    def actmad(self, source, target, full_precision):
        """One ActMAD step on all LayerNorm outputs of the vision tower.

        The robomimic experiments took the step on an FP32 copy and cast back to the
        deployment type; the ManiSkill experiments stepped in the deployment type.
        """
        dtype = self.vision.dtype
        if full_precision:
            self.vision.float()

        def forward(images):
            prepared, _ = self.policy.prepare_images({"observation.images.agentview": images})
            return self.vision(pixel_values=prepared[0].to(next(self.vision.parameters()).dtype),
                               patch_attention_mask=None).last_hidden_state

        layers = [m for m in self.vision.modules() if isinstance(m, nn.LayerNorm)]
        record = actmad_step(self.vision, forward, layers, source, target)
        self.vision.to(dtype).eval().requires_grad_(False)
        return record


CAMERA = "observation.images.agentview"
INPUTS = {"observation.state": {"type": "STATE", "shape": [9]},
          CAMERA: {"type": "VISUAL", "shape": [3, 84, 84]}}
OUTPUTS = {"action": {"type": "ACTION", "shape": [7]}}


def prepare_base(base, output):
    """Copy the base checkpoint's configuration with this project's features."""
    base, output = Path(base).resolve(), Path(output)
    output.mkdir(parents=True)
    for path in base.iterdir():
        if path.name not in ("config.json", "policy_preprocessor.json") and path.is_file():
            (output / path.name).symlink_to(path)
    config = json.loads((base / "config.json").read_text())
    config.update(input_features=INPUTS, output_features=OUTPUTS, push_to_hub=False)
    (output / "config.json").write_text(json.dumps(config, indent=4) + "\n")
    processor = json.loads((base / "policy_preprocessor.json").read_text())
    for step in processor["steps"]:
        if "features" in step.get("config", {}):
            step["config"]["features"] = {**INPUTS, **OUTPUTS}
    (output / "policy_preprocessor.json").write_text(json.dumps(processor, indent=4) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="local copy of lerobot/smolvla_base")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    prepare_base(args.base, args.output)


if __name__ == "__main__":
    main()
