"""Simulator access: nominal and displaced cameras, reset images and table-plane geometry.

SAPIEN rasterizes without anti-aliasing, and policies trained on such frames react to the
bilinear resampling of any sub-pixel warp. Every frame is therefore rendered at 252 px and
box-filtered to the 84 px sensor, for demonstrations, calibration and rollouts alike.
"""
from contextlib import contextmanager
import importlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from review import GeometryBinding
from .tasks import (CAMERA_FOV, CONTROL_MODE, CROP, SENSOR, SUPERSAMPLE, TARGET_SEEDS, TASKS)

NOMINAL, DISPLACED = "nominal", "displaced"
GEOMETRY = GeometryBinding(sensor_focal=1.0 / math.tan(CAMERA_FOV / 2.0))


@contextmanager
def environment(task, num_envs, drift=None):
    """Parallel environments with exactly two cameras, nominal and displaced."""
    import gymnasium as gym
    import sapien
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.sapien_utils import look_at

    spec = TASKS[task]
    env_class = getattr(importlib.import_module(f"review.maniskill.envs.{spec['module']}"),
                        spec["env_class"])
    original = env_class._default_human_render_camera_configs

    def cameras(_self):
        base = look_at(list(spec["eye"]), list(spec["target"]))
        moved = base
        if drift is not None:
            half = math.radians(drift.rotation_deg) / 2.0
            quaternion = [math.cos(half), *(math.sin(half) * np.asarray(drift.rot_axis)).tolist()]
            translation = (np.asarray(drift.trans_dir) * drift.translation_m).tolist()
            moved = base * sapien.Pose(p=translation) * sapien.Pose(q=quaternion)
        size = (SENSOR * SUPERSAMPLE,) * 2
        return [CameraConfig(name, pose, *size, CAMERA_FOV, 0.01, 100.0)
                for name, pose in ((NOMINAL, base), (DISPLACED, moved))]

    env_class._default_human_render_camera_configs = property(cameras)
    env = None
    try:
        env = gym.make(spec["env_id"], obs_mode="state", control_mode=CONTROL_MODE,
                       sim_backend="physx_cuda:0", render_backend="sapien_cuda:0",
                       render_mode="rgb_array", num_envs=num_envs,
                       max_episode_steps=spec["horizon"], fixed=True)
        yield env
    finally:
        if env is not None:
            env.close()
        env_class._default_human_render_camera_configs = original


def render(env, camera):
    """uint8 N,3,84,84 frames of every parallel environment."""
    image = env.unwrapped.render_rgb_array(camera)
    return F.avg_pool2d(image.permute(0, 3, 1, 2).float(), SUPERSAMPLE).round().byte()


def proprioception(env):
    """float N,9: end-effector pose and the two gripper joints."""
    agent = env.unwrapped.agent
    return torch.cat([agent.tcp.pose.raw_pose, agent.robot.get_qpos()[:, -2:]], 1).float()


def reset_images(env, camera=DISPLACED):
    """Four ordinary resets; no action is executed."""
    frames = []
    for seed in TARGET_SEEDS:
        env.reset(seed=seed)
        frames.append(render(env, camera)[0])
    return torch.stack(frames).float().div(255)


def _camera_matrices(env, camera):
    params = env.unwrapped.scene.human_render_cameras[camera].get_params()
    return tuple(params[key][0].double().cpu().numpy() for key in ("intrinsic_cv", "extrinsic_cv"))


def table_plane_homography(env, height=0.0):
    """Ground-truth homography of the plane z=height in normalized crop coordinates.

    This privileged quantity uses both camera poses. It defines the oracle baseline and
    the reported geometric errors, and is never available to ReView.
    """
    (ks, es), (kt, et) = _camera_matrices(env, NOMINAL), _camera_matrices(env, DISPLACED)
    plane = np.array([[1, 0, 0], [0, 1, 0], [0, 0, height], [0, 0, 1.0]])
    pixel = (kt @ et[:3] @ plane) @ np.linalg.inv(ks @ es[:3] @ plane)
    size = SENSOR * SUPERSAMPLE
    normalize = np.diag([SENSOR / CROP, SENSOR / CROP, 1.0]) @ np.array(
        [[2 / size, 0, 1 / size - 1], [0, 2 / size, 1 / size - 1], [0, 0, 1]])
    homography = normalize @ pixel @ np.linalg.inv(normalize)
    return homography / homography[2, 2]
