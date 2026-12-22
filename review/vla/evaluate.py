"""Calibrate and evaluate SmolVLA or pi0.5 for one camera condition on either simulator.

    python -m review.vla.evaluate --policy smolvla --simulator maniskill --task push \\
        --checkpoint runs/smolvla_maniskill/checkpoints/100000/pretrained_model \\
        --lerobot-dataset data/vla/maniskill_smolvla --demos data/maniskill/push/cache.h5 \\
        --sim-python MANISKILL_PYTHON --level L2 --camera-seed 15 --output outputs/smolvla_push_L2_c15

These policies have no crop, so the warp resamples the full 84 px frame. ``--level nominal``
evaluates the unadapted policy at the nominal camera.
"""
import argparse
import json
from pathlib import Path
import random

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from review import FixedHomography, GeometryBinding, warp_distance_px
from review import full_frame
from review.drift import CAMERA_SEEDS, LEVELS
from review.features import ImageNetLayer1Features
from .prompts import PROMPTS
from .simulator import Simulator

METHODS = ("no_adapt", "actmad", "oracle", "review-pix", "review", "review-imagenet")
# (first evaluation seed, episodes): ManiSkill resets 50 environments from one seed.
PROTOCOL = {"maniskill": dict(nominal=70500, displaced=70500, episodes=50),
            "robomimic": dict(nominal=92000, displaced=93000, episodes=25)}


def source_images(simulator, path):
    """Uncropped first frames of 16 training demonstrations, float32 in [0,1]."""
    if simulator == "maniskill":
        train = json.loads(Path(path).with_suffix(".json").read_text())["train_ids"]
        ids = sorted(random.Random(4242).sample(sorted(map(int, train)), 16))
        with h5py.File(path, "r") as stream:
            frames = np.stack([stream[f"traj_{i}"]["rgb"][0] for i in ids])
    else:
        with h5py.File(path, "r") as stream:
            names = sorted(stream["data"], key=lambda x: int(x.rsplit("_", 1)[1]))
            ids = np.random.RandomState(4242).choice(len(names), 16, replace=False).tolist()
            frames = np.stack([stream[f"data/{names[i]}/obs/agentview_image"][0] for i in ids])
        frames = frames.transpose(0, 3, 1, 2)
    return torch.from_numpy(frames.copy()).float().div(255).contiguous(), ids


def fit(method, policy, source, target, focal, imagenet_weights):
    if method == "review-pix":
        extractor = reference = None
        gray = full_frame.grayscale(source).mean(0)
    else:
        extractor = (policy.features() if method == "review"
                     else ImageNetLayer1Features(imagenet_weights).to(source.device).eval())
        reference, gray = full_frame.spatial_reference(extractor, source), None
    warp, details = full_frame.fit_method("review-pix" if method == "review-pix" else "review",
                                          extractor, reference, gray, target, focal)
    geometry = full_frame.geometry(warp)
    record = {"geometry": geometry, "theta": [*warp.W.tolist(), *warp.U.tolist()],
              "final_objective": details["restarts"][details["selected_restart"]]["total"]}
    return (warp if geometry["valid"] else None), record


def rollout(simulator, policy, prompt, seed, policy_seed, camera, grid, horizon, device):
    observation = simulator.reset(seed, camera)
    policy.reset(policy_seed)
    for _ in range(horizon):
        images = torch.from_numpy(observation["image"]).to(device).float().div(255)
        if grid is not None:
            images = F.grid_sample(images, grid.expand(len(images), -1, -1, -1),
                                   align_corners=False, padding_mode="border")
        observation = simulator.step(policy.act(images, observation["state"], prompt))
        if bool(observation["success"].all()):
            break
    return observation["success"].tolist()


def evaluate(args):
    device = "cuda:0"
    args.output.mkdir(parents=True)
    protocol, nominal = PROTOCOL[args.simulator], args.level == "nominal"
    episodes = args.episodes or protocol["episodes"]
    first = protocol["nominal" if nominal else "displaced"]
    prompt = PROMPTS[args.simulator][args.task]
    simulator = Simulator(args.sim_python, args.output, args.simulator, args.task, args.level,
                          args.camera_seed, episodes,
                          args.demos if args.simulator == "robomimic" else None)
    try:
        if args.policy == "smolvla":
            from .smolvla import SmolVLA
            policy = SmolVLA(args.checkpoint, args.lerobot_dataset)
        else:
            from .pi05 import Pi05
            policy = Pi05(args.checkpoint, args.simulator, device)
        scene = simulator.describe()
        result = {"policy": args.policy, "simulator": args.simulator, "task": args.task,
                  "level": args.level, "camera_seed": args.camera_seed, "drift": scene["drift"],
                  "episodes": episodes, "first_seed": first, "methods": {}}
        source = target = oracle = pristine = None
        if not nominal:
            source, result["source_demos"] = source_images(args.simulator, args.demos)
            target = (torch.load(args.target, map_location="cpu", weights_only=True) if args.target
                      else torch.from_numpy(simulator.target()).float().div(255))
            torch.save({"source": source, "target": target}, args.output / "calibration_images.pt")
            source, target = source.to(device), target.to(device).contiguous()
            oracle = FixedHomography(scene["plane_homography"], device)
        focal = GeometryBinding(scene["focal"]).crop_focal
        for method in ["no_adapt"] if nominal else args.methods:
            warp, record = None, {}
            if method == "actmad":
                if args.policy != "smolvla":
                    raise ValueError("ActMAD is implemented for SmolVLA only")
                pristine = policy.snapshot()
                record["actmad"] = policy.actmad(source, target, args.simulator == "robomimic")
            elif method == "oracle":
                warp = oracle
                if args.simulator == "robomimic" and not full_frame.geometry(warp)["valid"]:
                    warp = None
            elif method != "no_adapt":
                random.seed(4242); np.random.seed(4242); torch.manual_seed(4242)
                warp, details = fit(method, policy, source, target, focal, args.imagenet_weights)
                record.update(details)
            if not nominal:
                record["unadapted"] = warp is None and method != "actmad"
                record["table_plane_error_px"] = warp_distance_px(
                    torch.eye(3) if warp is None else warp.homography().detach(), oracle.homography())
            grid = None if warp is None else full_frame.full84_grid(warp).detach()
            camera = "nominal" if nominal else "displaced"
            if args.simulator == "maniskill":
                success = rollout(simulator, policy, prompt, first, first, camera, grid,
                                  scene["horizon"], device)
            else:
                success = [rollout(simulator, policy, prompt, seed, seed * 1009 + 17, camera, grid,
                                   scene["horizon"], device)[0] for seed in range(first, first + episodes)]
            if pristine is not None:
                policy.restore(pristine)
                pristine = None
            record.update(success=success, successes=sum(success))
            result["methods"][method] = record
            (args.output / "results.json").write_text(json.dumps(result, indent=1) + "\n")
            print(f"{args.policy} {args.task} {args.level} camera={args.camera_seed} {method} "
                  f"{record['successes']}/{episodes}", flush=True)
        result["complete"] = True
        (args.output / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    finally:
        simulator.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("smolvla", "pi05"), required=True)
    parser.add_argument("--simulator", choices=tuple(PROMPTS), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lerobot-dataset", type=Path, help="SmolVLA training dataset (metadata only)")
    parser.add_argument("--demos", type=Path, required=True,
                        help="ManiSkill cache.h5 or robomimic image HDF5")
    parser.add_argument("--target", type=Path,
                        help="saved 4,3,84,84 reset images; by default they are collected here")
    parser.add_argument("--sim-python", required=True, help="interpreter with the simulator installed")
    parser.add_argument("--level", choices=("nominal", *LEVELS), required=True)
    parser.add_argument("--camera-seed", type=int, default=CAMERA_SEEDS[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=["no_adapt", "oracle", "review-pix", "review", "review-imagenet"])
    parser.add_argument("--imagenet-weights", help="local torchvision resnet18 state dict")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.task not in PROMPTS[args.simulator]:
        parser.error(f"--task must be one of {tuple(PROMPTS[args.simulator])}")
    if args.policy == "smolvla" and args.lerobot_dataset is None:
        parser.error("SmolVLA needs --lerobot-dataset")
    evaluate(args)


if __name__ == "__main__":
    main()
