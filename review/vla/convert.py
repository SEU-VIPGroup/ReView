"""Convert demonstrations to a LeRobot dataset for fine-tuning.

    # SmolVLA, LeRobot 0.6 environment (dataset format v3)
    python -m review.vla.convert --policy smolvla --simulator maniskill --root data/vla/maniskill_smolvla \\
        --sources pull=data/maniskill/pull/cache.h5 push=data/maniskill/push/cache.h5 roll_ball=data/maniskill/roll_ball/cache.h5
    # pi0.5, openpi environment (its pinned LeRobot)
    python -m review.vla.convert --policy pi05 --simulator robomimic --repo-id local/robomimic_pi05 \\
        --sources lift=... can=... square=...

Images stay at 84 px without cropping. ManiSkill uses the training split of each cache and
the end-effector state; robomimic uses all 200 demonstrations and joint positions.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .prompts import PROMPTS


def demonstrations(simulator, path):
    with h5py.File(path, "r") as stream:
        if simulator == "maniskill":
            manifest = json.loads(Path(path).with_suffix(".json").read_text())
            for index in sorted(map(int, manifest["train_ids"])):
                group = stream[f"traj_{index}"]
                actions = group["actions"][:]
                yield group["rgb"][:len(actions)].transpose(0, 2, 3, 1), group["state"][:len(actions)], actions
        else:
            for name in sorted(stream["data"], key=lambda x: int(x.rsplit("_", 1)[1])):
                obs = stream[f"data/{name}/obs"]
                state = np.concatenate([obs["robot0_joint_pos"][:], obs["robot0_gripper_qpos"][:]], 1)
                yield obs["agentview_image"][:], state, stream[f"data/{name}/actions"][:]


def create(policy, repo_id, root):
    if policy == "smolvla":
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        keys = ("observation.images.agentview", "observation.state", "action")
    else:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        keys = ("image", "state", "actions")
    features = {
        keys[0]: {"dtype": "image", "shape": (84, 84, 3), "names": ["height", "width", "channel"]},
        keys[1]: {"dtype": "float32", "shape": (9,), "names": ["state"]},
        keys[2]: {"dtype": "float32", "shape": (7,), "names": ["actions"]},
    }
    dataset = LeRobotDataset.create(repo_id=repo_id, root=root, fps=20, robot_type="Panda",
                                    features=features, use_videos=False, image_writer_threads=8)
    return dataset, keys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("smolvla", "pi05"), required=True)
    parser.add_argument("--simulator", choices=tuple(PROMPTS), required=True)
    parser.add_argument("--sources", nargs="+", required=True, metavar="TASK=FILE")
    parser.add_argument("--repo-id", help="default: local/<simulator>_<policy>")
    parser.add_argument("--root", type=Path, help="default: the LeRobot home directory")
    args = parser.parse_args(argv)
    sources = dict(item.split("=", 1) for item in args.sources)
    if not set(sources) <= set(PROMPTS[args.simulator]):
        parser.error(f"tasks must be among {tuple(PROMPTS[args.simulator])}")
    dataset, (image_key, state_key, action_key) = create(
        args.policy, args.repo_id or f"local/{args.simulator}_{args.policy}", args.root)
    for task, path in sources.items():
        episodes = 0
        for images, states, actions in demonstrations(args.simulator, path):
            for image, state, action in zip(images, states, actions):
                dataset.add_frame({image_key: np.ascontiguousarray(image),
                                   state_key: state.astype(np.float32),
                                   action_key: action.astype(np.float32),
                                   "task": PROMPTS[args.simulator][task]})
            dataset.save_episode()
            episodes += 1
        print(f"{task}: {episodes} episodes", flush=True)
    if hasattr(dataset, "finalize"):
        dataset.finalize()


if __name__ == "__main__":
    main()
