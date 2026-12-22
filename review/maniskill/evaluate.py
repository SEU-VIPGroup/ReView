"""Calibrate and evaluate one ManiSkill camera condition with paired initial states.

    python -m review.maniskill.evaluate --task push --checkpoint runs/push_dp/best_val.pt \\
        --cache data/maniskill/push/cache.h5 --level L2 --camera-seed 15 --output outputs/push_L2_c15

``--level nominal`` evaluates the unadapted policy at the nominal camera. Every method sees
the same 16 demonstration frames, four reset images and 50 initial states.
"""
import argparse
import copy
import json
from pathlib import Path

import torch

from review import (FixedHomography, build_reference, check_identity, fit_initial_spatial,
                    warp_distance_px)
from review.baselines import (actmad_step, adapt_batchnorm, batchnorm_layers, fit_ecc, fit_sift)
from review.drift import CAMERA_SEEDS, LEVELS, sample_drift
from review.features import ImageNetLayer1Features, PooledFeatures, RGBFeatures
from review.initial_spatial import _geometry
from review.pixel import fit_images
from .data import source_images
from .policies import (ACT_HORIZON, DIFFUSION_STEPS, OBS_HORIZON, PRED_HORIZON, deployed_crop,
                       diffusion_scheduler, load_policy)
from .sim import (DISPLACED, GEOMETRY, NOMINAL, environment, proprioception, render, reset_images,
                  table_plane_homography)
from .tasks import CROP, EPISODES, EVAL_SEED, TASKS

METHODS = ("no_adapt", "review", "review-pix", "review-imagenet", "rgb", "pooled", "ecc", "sift",
           "oracle", "actmad", "adabn")
DEFAULT_METHODS = ("no_adapt", "actmad", "ecc", "oracle", "review-pix", "review")


def rollout_dp(env, policy, horizon, camera, seed):
    scheduler = diffusion_scheduler()
    scheduler.set_timesteps(DIFFUSION_STEPS)
    env.reset(seed=seed)
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    frames = torch.stack([render(env, camera)] * OBS_HORIZON, 1)
    states = torch.stack([proprioception(env)] * OBS_HORIZON, 1)
    success = torch.zeros(len(frames), dtype=torch.bool, device=frames.device)
    steps = 0
    while steps < horizon:
        with torch.no_grad():
            condition = policy.condition(frames, states)
            sample = torch.randn((len(frames), PRED_HORIZON, policy.action_dim),
                                 generator=generator, device="cuda:0")
            for timestep in scheduler.timesteps:
                noise = policy.unet(sample, timestep, global_cond=condition)
                sample = scheduler.step(noise, timestep, sample, generator=generator).prev_sample
        chunk = sample[:, OBS_HORIZON - 1:OBS_HORIZON - 1 + ACT_HORIZON]
        for action in (chunk * policy.action_scale + policy.action_mean).clamp(-1, 1).unbind(1):
            _, _, _, _, info = env.step(action)
            steps += 1
            success |= info["success"].bool()
            frames = torch.cat([frames[:, 1:], render(env, camera)[:, None]], 1)
            states = torch.cat([states[:, 1:], proprioception(env)[:, None]], 1)
            if steps >= horizon:
                break
    return success.tolist()


def rollout_act(env, policy, horizon, camera, seed):
    env.reset(seed=seed)
    frame = render(env, camera)
    success = torch.zeros(len(frame), dtype=torch.bool, device=frame.device)
    steps = 0
    while steps < horizon:
        for action in policy.act(frame, proprioception(env)).unbind(1):
            _, _, _, _, info = env.step(action)
            steps += 1
            success |= info["success"].bool()
            frame = render(env, camera)
            if steps >= horizon:
                break
    return success.tolist()


def fit_warp(method, policy, source, target, imagenet_weights=None):
    """Return a warp and its record; ``None`` means the policy runs unadapted."""
    if method in ("ecc", "sift"):
        warp, record = (fit_ecc if method == "ecc" else fit_sift)(source, target, "cuda:0")
        return warp, record
    if method == "review-pix":
        warp, details, geometry, _ = fit_images(source, target, GEOMETRY.sensor_focal, "cuda:0")
        final = details["final"]
    else:
        if method == "review-imagenet":
            features = ImageNetLayer1Features(imagenet_weights)
        elif method == "rgb":
            features = RGBFeatures((19, 19))
        else:
            features = policy.early_features()
            if method == "pooled":
                features = PooledFeatures(features)
        features = features.to("cuda:0").eval()
        source, target = source.to("cuda:0"), target.to("cuda:0")
        reference = build_reference(features, source, geometry=GEOMETRY, source_id="demo16",
                                    model_id=method)
        result = fit_initial_spatial(features, reference, target, model_id=method)
        warp, geometry, final = result.warp, result.geometry, result.losses["final"]
    return (warp if geometry["valid"] else None), {
        **geometry, "final_objective": final, "theta": [*warp.W.tolist(), *warp.U.tolist()]}


def adapt_policy(method, policy, source, target):
    """ActMAD and AdaBN change a copy of the policy instead of the images."""
    adapted = copy.deepcopy(policy)
    target = deployed_crop(target, None).to("cuda:0")
    module, forward, layers = adapted.visual_module()
    if method == "actmad":
        record = actmad_step(module, forward, layers, source.to("cuda:0"), target)
    else:
        layers = batchnorm_layers(module)
        if not layers:
            raise ValueError("AdaBN needs an encoder with BatchNorm layers")
        record = {"layers": adapt_batchnorm(forward, layers, target)}
    return adapted.eval().requires_grad_(False), record


def evaluate(args):
    policy, payload = load_policy(args.checkpoint)
    rollout = rollout_dp if policy.name == "dp" else rollout_act
    horizon = TASKS[args.task]["horizon"]
    if payload["task"] != args.task:
        raise ValueError("checkpoint belongs to a different task")
    args.output.mkdir(parents=True)
    result = {"task": args.task, "policy": policy.name, "level": args.level,
              "episodes": args.episodes, "eval_seed": args.eval_seed, "methods": {}}
    if args.level == "nominal":
        with environment(args.task, args.episodes) as env:
            success = rollout(env, policy, horizon, NOMINAL, args.eval_seed)
        result["methods"]["no_adapt"] = {"success": success, "successes": sum(success)}
        _write(args.output, result)
        print(f"{args.task} nominal {sum(success)}/{args.episodes}", flush=True)
        return
    drift = sample_drift(args.level, args.camera_seed)
    source, source_ids = source_images(args.cache, payload["train_ids"])
    result.update(camera_seed=args.camera_seed, drift=drift.as_dict(), source_demo_ids=source_ids)
    with environment(args.task, args.episodes, drift) as env:
        env.reset(seed=args.eval_seed)
        oracle = FixedHomography(table_plane_homography(env), "cuda:0")
        target = reset_images(env).cpu()
        torch.save({"source": source, "target": target}, args.output / "calibration_images.pt")
        for method in args.methods:
            deployed, warp, record = policy, None, {}
            if method == "oracle":
                warp = oracle
            elif method in ("actmad", "adabn"):
                deployed, record = adapt_policy(method, policy, source, target)
            elif method != "no_adapt":
                warp, record = fit_warp(method, policy, source, target, args.imagenet_weights)
                if warp is not None and args.identity_check and method.startswith("review"):
                    check = check_identity(
                        lambda a, b: fit_warp(method, policy, a, b, args.imagenet_weights)[0],
                        source, target, warp=warp)
                    record.update(displacement_px=check.displacement_px, noise_px=check.noise_px,
                                  kept_identity=check.keep_identity)
                    warp = None if check.keep_identity else warp
            if warp is not None and not _geometry(warp, GEOMETRY)["valid"] and method != "oracle":
                warp = None
            record["unadapted"] = warp is None and method not in ("actmad", "adabn")
            record["table_plane_error_px"] = warp_distance_px(
                torch.eye(3) if warp is None else warp.homography().detach(), oracle.homography())
            deployed.crop_grid = None if warp is None else warp.grid((1, 1, CROP, CROP)).detach()
            record["success"] = rollout(env, deployed, horizon, DISPLACED, args.eval_seed)
            deployed.crop_grid = None
            record["successes"] = sum(record["success"])
            result["methods"][method] = record
            _write(args.output, result)
            print(f"{args.task} {args.level} camera={args.camera_seed} {method} "
                  f"{record['successes']}/{args.episodes}", flush=True)
    result["complete"] = True
    _write(args.output, result)


def _write(output, result):
    (output / "results.json").write_text(json.dumps(result, indent=1) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="rendered demonstrations used in training")
    parser.add_argument("--level", choices=("nominal", *LEVELS), required=True)
    parser.add_argument("--camera-seed", type=int, default=CAMERA_SEEDS[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    parser.add_argument("--identity-check", action="store_true",
                        help="keep the identity when the fit is within calibration noise")
    parser.add_argument("--imagenet-weights", help="local torchvision resnet18 state dict")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.level != "nominal" and args.cache is None:
        parser.error("--cache is required to calibrate")
    evaluate(args)


if __name__ == "__main__":
    main()
