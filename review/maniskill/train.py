"""Train the paper's ManiSkill policies from a rendered cache.

    python -m review.maniskill.train --policy dp  --cache data/maniskill/push/cache.h5 --output runs/push_dp
    python -m review.maniskill.train --policy act --cache data/maniskill/push/cache.h5 --output runs/push_act

Diffusion Policy uses 30,000 updates for PullCube and PushCube and 200,000 for RollBall
(``--steps 200000``). ACT uses 30,000 updates. Both receive RGB only unless ``--proprio``
is given. Select the checkpoint with nominal-camera rollouts (``review.maniskill.evaluate
--level nominal``), never with displaced-camera results.
"""
import argparse
import json
from pathlib import Path
import random
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from .data import action_statistics
from .policies import (ACT, DIFFUSION_STEPS, OBS_HORIZON, PRED_HORIZON, DiffusionPolicy,
                       diffusion_scheduler)
from .tasks import STATE_DIM  # noqa: F401  (documents the cache layout)


def _groups(cache, split):
    with h5py.File(cache, "r") as stream:
        for group in stream.values():
            if group.attrs["split"] == split:
                yield group["rgb"][:], group["state"][:], group["actions"][:]


class DiffusionWindows:
    """All two-frame, sixteen-action windows of one split, resident on the GPU."""

    def __init__(self, cache, split, mean, scale, device):
        frames, states, actions, observed, predicted, beyond = [], [], [], [], [], []
        frame_offset = action_offset = 0
        for rgb, state, action in _groups(cache, split):
            length = len(action)
            starts = np.arange(-(OBS_HORIZON - 1), length - 1)[:, None]
            observed.append(frame_offset + np.clip(starts + np.arange(OBS_HORIZON), 0, length))
            steps = starts + np.arange(PRED_HORIZON)
            predicted.append(action_offset + np.clip(steps, 0, length - 1))
            beyond.append(steps >= length)
            frames.append(rgb); states.append(state); actions.append(action)
            frame_offset += length + 1
            action_offset += length
        put = lambda values: torch.from_numpy(np.concatenate(values)).to(device)  # noqa: E731
        self.frames, self.states = put(frames), put(states)
        normalized = np.clip((np.concatenate(actions) - mean) / scale, -1., 1.).astype(np.float32)
        self.actions = torch.from_numpy(normalized).to(device)
        self.zero_delta = torch.from_numpy(np.clip(-mean / scale, -1., 1.).astype(np.float32)).to(device)
        self.observed, self.predicted, self.beyond = put(observed), put(predicted), put(beyond)

    def __len__(self):
        return len(self.observed)

    def batch(self, index):
        actions = self.actions[self.predicted[index]].clone()
        # Past the demonstration end the arm holds still and the gripper command persists.
        actions[..., :-1] = torch.where(self.beyond[index][..., None], self.zero_delta[:-1],
                                        actions[..., :-1])
        observed = self.observed[index]
        return self.frames[observed], self.states[observed], actions


class ActionChunks:
    """One frame and state with the next sixteen actions; padded actions are masked."""

    def __init__(self, cache, split, chunk, device):
        frames, states, actions, observed, predicted, padded = [], [], [], [], [], []
        offset = 0
        for rgb, state, action in _groups(cache, split):
            length = len(action)
            steps = np.arange(length)[:, None] + np.arange(chunk)
            observed.append(offset + np.arange(length))
            predicted.append(offset + np.clip(steps, 0, length - 1))
            padded.append(steps >= length)
            frames.append(rgb[:length]); states.append(state[:length]); actions.append(action)
            offset += length
        put = lambda values: torch.from_numpy(np.concatenate(values)).to(device)  # noqa: E731
        self.frames, self.states, self.actions = put(frames), put(states), put(actions)
        self.observed, self.predicted, self.padded = put(observed), put(predicted), put(padded)

    def normalize(self, mean, scale):
        self.actions = ((self.actions - mean) / scale).clamp(-1., 1.)

    def __len__(self):
        return len(self.observed)

    def batch(self, index):
        padded = self.padded[index]
        actions = self.actions[self.predicted[index]] * (~padded).unsqueeze(-1)
        observed = self.observed[index]
        return self.frames[observed].float().div(255), self.states[observed], actions, padded


def denoising_loss(model, scheduler, rgb, state, action):
    noise = torch.randn_like(action)
    timestep = torch.randint(0, DIFFUSION_STEPS, (len(action),), device=action.device)
    noisy = scheduler.add_noise(action, noise, timestep)
    return F.mse_loss(model.unet(noisy, timestep, global_cond=model.condition(rgb, state)), noise)


def train_dp(cache, output, steps, batch_size, seed, proprio, device="cuda:0"):
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import EMAModel

    manifest = json.loads(cache.with_suffix(".json").read_text())
    mean, scale = action_statistics(cache)
    data, held_out = (DiffusionWindows(cache, s, mean, scale, device) for s in ("train", "val"))
    model = DiffusionPolicy(len(mean), proprio).to(device)
    model.state_mean.copy_(data.states.mean(0))
    model.state_std.copy_(data.states.std(0).clamp_min(1e-3))
    scheduler = diffusion_scheduler()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-6)
    schedule = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=500,
                             num_training_steps=steps)
    ema = EMAModel(model, power=0.75, device=device)
    best, started = float("inf"), time.time()
    for step in range(1, steps + 1):
        model.train()
        index = torch.randint(0, len(data), (batch_size,), device=device)
        loss = denoising_loss(model, scheduler, *data.batch(index))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step(); schedule.step(); ema.step(model)
        if step % 1000 and step != steps:
            continue
        averaged = ema.averaged_model.eval()
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(seed + 1_000_000)
            validation = float(np.mean([
                float(denoising_loss(averaged, scheduler, *held_out.batch(part)))
                for part in torch.arange(len(held_out), device=device).split(1024)]))
        record = {"step": step, "train_loss": float(loss), "val_loss": validation,
                  "elapsed_s": time.time() - started}
        _log(output, record)
        payload = {"policy": "dp", "task": manifest["task"], "step": step,
                   "ema_model": averaged.state_dict(), "action_mean": mean, "action_scale": scale,
                   "train_ids": manifest["train_ids"], "val_ids": manifest["val_ids"],
                   "proprio": proprio, "seed": seed, "batch_size": batch_size, "steps": steps}
        torch.save(payload, output / "last.pt")
        if validation < best:
            best = validation
            torch.save(payload, output / "best_val.pt")


def train_act(cache, output, steps, batch_size, seed, proprio, device="cuda:0"):
    manifest = json.loads(cache.with_suffix(".json").read_text())
    model = ACT(rgb_only=not proprio).to(device)
    chunk = model.config.chunk_size
    data, held_out = (ActionChunks(cache, split, chunk, device) for split in ("train", "val"))
    # Mid-range action scaling: z-scoring the nearly constant gripper channel produced
    # non-finite gradients.
    mean, scale = (torch.as_tensor(x, device=device) for x in action_statistics(cache))
    model.action_mean.copy_(mean); model.action_scale.copy_(scale)
    model.state_mean.copy_(data.states.mean(0))
    model.state_std.copy_(data.states.std(0, unbiased=False).clamp_min(1e-3))
    data.normalize(mean, scale); held_out.normalize(mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best, skipped, started = float("inf"), 0, time.time()
    for step in range(1, steps + 1):
        model.train()
        index = torch.randint(0, len(data), (batch_size,), device=device)
        rgb, state, actions, padded = data.batch(index)
        losses = model.policy(model.crop(rgb), model.normalize_state(state), actions, padded)
        optimizer.zero_grad(set_to_none=True)
        if bool(torch.isfinite(losses["loss"])):
            losses["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(losses["loss"])) or not bool(torch.isfinite(norm)):
            skipped += 1  # isolated non-finite batches are dropped and counted
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        if step % 500 and step != steps:
            continue
        model.eval()
        total = count = 0.
        with torch.no_grad():
            for part in torch.arange(len(held_out), device=device).split(256):
                rgb, state, actions, padded = held_out.batch(part)
                predicted = model.policy(model.crop(rgb), model.normalize_state(state))
                valid = (~padded).unsqueeze(-1).expand_as(actions)
                total += float(((predicted - actions).abs() * valid).sum())
                count += float(valid.sum())
        record = {"step": step, **{k: float(v) for k, v in losses.items()},
                  "val_l1": total / count, "skipped": skipped, "elapsed_s": time.time() - started}
        _log(output, record)
        payload = {"policy": "act", "task": manifest["task"], "step": step,
                   "model": model.state_dict(), "rgb_only": not proprio,
                   "train_ids": manifest["train_ids"], "val_ids": manifest["val_ids"],
                   "seed": seed, "batch_size": batch_size, "steps": steps}
        torch.save(payload, output / "last.pt")
        if record["val_l1"] < best:
            best = record["val_l1"]
            torch.save(payload, output / "best_val.pt")
        if step % 10000 == 0:
            torch.save(payload, output / f"step_{step:07d}.pt")


def _log(output, record):
    with (output / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("dp", "act"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, help="default: 256 for DP, 128 for ACT")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--proprio", action="store_true", help="also condition on robot state")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train, batch = (train_dp, 256) if args.policy == "dp" else (train_act, 128)
    train(args.cache, args.output, args.steps, args.batch_size or batch, args.seed, args.proprio)


if __name__ == "__main__":
    main()
