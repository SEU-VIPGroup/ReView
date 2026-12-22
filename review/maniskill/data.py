"""Render demonstrations under the nominal camera into an 84 px RGB cache.

    python -m review.maniskill.data --task push --demos trajectory.h5 --output data/maniskill/push

``trajectory.h5`` and the ``trajectory.json`` next to it are ManiSkill trajectories of the
matching ``*Rand-v1`` task with ``pd_ee_delta_pose`` actions and stored environment states.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import h5py
import numpy as np
import torch

from .tasks import CONTROL_MODE, CROP, SENSOR, SOURCE_COUNT, SOURCE_SEED, TASKS

SPLIT_SEED, VALIDATION_FRACTION = 20260913, 0.1


def split_ids(ids):
    """Trajectory-level train/validation split, independent of HDF5 key order.

    The string prefix is part of the split definition; changing it changes the split.
    """
    ranked = sorted(set(map(int, ids)), key=lambda x: hashlib.sha256(
        f"viewtta-rgb-dp-split-v1:{SPLIT_SEED}:{x}".encode()).digest())
    held_out = max(1, int(round(len(ranked) * VALIDATION_FRACTION)))
    return sorted(ranked[held_out:]), sorted(ranked[:held_out])


def render_demonstrations(task, demos, output, limit=None):
    from mani_skill.trajectory.utils import dict_to_list_of_dicts
    from .sim import NOMINAL, environment, proprioception, render

    demos, output = Path(demos), Path(output)
    metadata = json.loads(demos.with_suffix(".json").read_text())
    if metadata["env_info"]["env_id"] != TASKS[task]["env_id"]:
        raise ValueError("demonstrations belong to a different task")
    if metadata["env_info"]["env_kwargs"].get("control_mode") != CONTROL_MODE:
        raise ValueError(f"demonstrations must use {CONTROL_MODE}")
    episodes = {int(row["episode_id"]): row for row in metadata["episodes"]}
    output.mkdir(parents=True)
    with h5py.File(demos, "r") as source, h5py.File(output / "cache.h5", "x") as cache, \
            environment(task, 1) as env:
        ids = sorted(int(key.split("_")[-1]) for key in source if key.startswith("traj_"))
        train, held_out = split_ids(ids)
        if limit is not None:
            ids = train[:limit] + held_out[:1]
            train, held_out = train[:limit], held_out[:1]
        for index in ids:
            reset = dict(episodes[index].get("reset_kwargs") or {})
            env.reset(seed=int(reset.get("seed", episodes[index].get("episode_seed"))),
                      options=reset.get("options"))
            group, frames, states = source[f"traj_{index}"], [], []
            for state in dict_to_list_of_dicts(group["env_states"]):
                env.unwrapped.set_state_dict(state)
                frames.append(render(env, NOMINAL)[0].cpu())
                states.append(proprioception(env)[0].cpu())
            target = cache.create_group(f"traj_{index}")
            target.create_dataset("rgb", data=torch.stack(frames).numpy(), compression="lzf")
            target.create_dataset("state", data=torch.stack(states).numpy())
            target.create_dataset("actions", data=group["actions"][:].astype(np.float32))
            target.attrs["split"] = "train" if index in set(train) else "val"
    (output / "cache.json").write_text(json.dumps(
        {"task": task, "train_ids": train, "val_ids": held_out,
         "layout": "rgb uint8 L+1,3,84,84 and state float L+1,9 observe actions[t] at index t"},
        indent=1) + "\n")


def action_statistics(cache):
    """Mid-range and half-range of the training actions."""
    with h5py.File(cache, "r") as stream:
        values = [g["actions"][:] for g in stream.values() if g.attrs["split"] == "train"]
    values = np.concatenate(values).astype(np.float32)
    low, high = values.min(0), values.max(0)
    return (low + high) / 2, np.maximum((high - low) / 2, 1e-6)


def source_images(cache, train_ids, crop=True):
    """Initial frames of 16 training demonstrations, float32 RGB in [0,1]."""
    ids = sorted(random.Random(SOURCE_SEED).sample(sorted(map(int, train_ids)), SOURCE_COUNT))
    with h5py.File(cache, "r") as stream:
        frames = torch.stack([torch.from_numpy(stream[f"traj_{i}"]["rgb"][0]) for i in ids])
    if crop:
        edge = (SENSOR - CROP) // 2
        frames = frames[..., edge:edge + CROP, edge:edge + CROP]
    return frames.float().div(255).contiguous(), ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--demos", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, help="render only this many training trajectories")
    args = parser.parse_args(argv)
    render_demonstrations(args.task, args.demos, args.output, args.limit)


if __name__ == "__main__":
    main()
