"""Simulator process for the VLA evaluations, and the client that starts it.

The server runs in the ManiSkill or robomimic interpreter; the policy process talks to it
over a local authenticated pipe. Arrays travel as bytes because the interpreters may hold
incompatible numpy versions. Operations, one reply per request:

    describe                 -> horizon, sensor focal length, drift, table-plane homography
    target                   -> uint8 4,3,84,84 reset images of the displaced camera
    reset (seed, camera)     -> image uint8 N,3,84,84 and state float N,9
    step (action N,7)        -> the same, plus success N (latched for ManiSkill)
    close
"""
import argparse
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import secrets
import subprocess
import time

import numpy as np

from review.drift import LEVELS, sample_drift

TARGET_SEEDS = (62001, 62002, 62003, 62004)


def pack(array):
    array = np.ascontiguousarray(array)
    return {"bytes": array.tobytes(), "dtype": array.dtype.str, "shape": list(array.shape)}


def unpack(payload):
    return np.frombuffer(payload["bytes"], np.dtype(payload["dtype"])).reshape(payload["shape"]).copy()


class ManiSkillBackend:
    """``episodes`` parallel environments sharing one pair of cameras."""

    def __init__(self, task, episodes, drift, dataset=None):
        from review.maniskill import sim, tasks
        self.sim, self.horizon, self.focal = sim, tasks.TASKS[task]["horizon"], sim.GEOMETRY.sensor_focal
        self.context = sim.environment(task, episodes, drift)
        self.env = self.context.__enter__()
        self.env.reset(seed=tasks.EVAL_SEED)
        self.homography = sim.table_plane_homography(self.env)
        self.camera = sim.NOMINAL

    def target(self):
        return (self.sim.reset_images(self.env) * 255).round().byte().cpu().numpy()

    def reset(self, seed, camera):
        import torch
        self.camera = self.sim.DISPLACED if camera == "displaced" else self.sim.NOMINAL
        self.env.reset(seed=seed)
        self.success = torch.zeros(self.env.unwrapped.num_envs, dtype=torch.bool, device="cuda:0")

    def step(self, action):
        import torch
        _, _, _, _, info = self.env.step(torch.as_tensor(action, device="cuda:0"))
        self.success |= info["success"].bool()

    def observe(self):
        return {"image": pack(self.sim.render(self.env, self.camera).cpu().numpy()),
                "state": pack(self.sim.proprioception(self.env).cpu().numpy().astype(np.float32)),
                "success": pack(self.success.cpu().numpy())}

    def close(self):
        self.context.__exit__(None, None, None)


class RobomimicBackend:
    """A fresh environment for every episode, presented as a batch of one."""

    STATE_KEYS = ("robot0_joint_pos", "robot0_gripper_qpos")
    horizon = 300

    def __init__(self, task, episodes, drift, dataset=None):
        from review.robomimic import sim
        self.sim, self.task, self.drift, self.dataset = sim, task, drift, dataset
        self.episode, self.success = None, False
        self.images, self.focal, self.homography = sim.reset_images(dataset, task, drift, TARGET_SEEDS)

    def target(self):
        return (self.images * 255).round().byte().numpy()

    def reset(self, seed, camera):
        self.close()
        self.episode = self.sim.Episode(self.dataset, self.task, seed,
                                        self.drift if camera == "displaced" else None)
        self.success = False

    def step(self, action):
        self.success = self.episode.step(action[0])

    def observe(self):
        return {"image": pack(self.episode.image.transpose(2, 0, 1)[None]),
                "state": pack(self.episode.state(self.STATE_KEYS)[None]),
                "success": pack(np.array([self.success]))}

    def close(self):
        if self.episode is not None:
            self.episode.close()
            self.episode = None


def serve(args):
    drift = None if args.level == "nominal" else sample_drift(args.level, args.camera_seed)
    listener = Listener(("127.0.0.1", 0), authkey=bytes.fromhex(os.environ.pop("REVIEW_SIM_KEY")))
    partial = args.address_file.with_suffix(".partial")
    partial.write_text(json.dumps(list(listener.address)))
    partial.replace(args.address_file)
    connection = listener.accept()
    backend = (ManiSkillBackend if args.simulator == "maniskill" else RobomimicBackend)(
        args.task, args.episodes, drift, args.dataset)
    try:
        while True:
            request = connection.recv()
            operation = request["op"]
            if operation == "close":
                break
            if operation == "describe":
                reply = {"horizon": backend.horizon, "focal": backend.focal,
                         "drift": None if drift is None else drift.as_dict(),
                         "plane_homography": np.asarray(backend.homography).tolist()}
            elif operation == "target":
                reply = {"image": pack(backend.target())}
            elif operation == "reset":
                backend.reset(int(request["seed"]), request["camera"])
                reply = backend.observe()
            elif operation == "step":
                backend.step(unpack(request["action"]))
                reply = backend.observe()
            else:
                raise ValueError(f"unknown operation {operation!r}")
            connection.send(reply)
    finally:
        backend.close()
        connection.close()
        listener.close()


class Simulator:
    """Client side: start the server in ``python`` and expose its operations."""

    def __init__(self, python, log_directory, simulator, task, level, camera_seed, episodes, dataset=None):
        log_directory = Path(log_directory)
        address, key = log_directory / "simulator.address", secrets.token_hex(24)
        command = [str(python), "-u", "-m", "review.vla.simulator", "--simulator", simulator,
                   "--task", task, "--level", level, "--camera-seed", str(camera_seed),
                   "--episodes", str(episodes), "--address-file", str(address)]
        if dataset:
            command += ["--dataset", str(dataset)]
        root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ, REVIEW_SIM_KEY=key,
                   PYTHONPATH=os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))))
        self.log = (log_directory / "simulator.log").open("w")
        self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while not address.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"simulator did not start; see {self.log.name}")
            time.sleep(0.5)
        self.connection = Client(tuple(json.loads(address.read_text())), authkey=bytes.fromhex(key))
        address.unlink()

    def _request(self, **request):
        self.connection.send(request)
        try:
            return self.connection.recv()
        except EOFError:
            raise RuntimeError(f"simulator stopped; see {self.log.name}") from None

    def describe(self):
        return self._request(op="describe")

    def target(self):
        return unpack(self._request(op="target")["image"])

    def reset(self, seed, camera):
        return {k: unpack(v) for k, v in self._request(op="reset", seed=seed, camera=camera).items()}

    def step(self, action):
        reply = self._request(op="step", action=pack(np.asarray(action, dtype=np.float32)))
        return {k: unpack(v) for k, v in reply.items()}

    def close(self):
        try:
            self.connection.send({"op": "close"})
        except (OSError, EOFError):
            pass
        self.process.wait(timeout=120)
        self.log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulator", choices=("maniskill", "robomimic"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--level", choices=("nominal", *LEVELS), required=True)
    parser.add_argument("--camera-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--dataset", help="robomimic HDF5, read for its environment metadata")
    parser.add_argument("--address-file", type=Path, required=True)
    serve(parser.parse_args(argv))


if __name__ == "__main__":
    main()
