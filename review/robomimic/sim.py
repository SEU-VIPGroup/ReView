"""One fresh robosuite environment per episode, used by the ACT and VLA evaluations.

The Diffusion Policy evaluation keeps its own runner (``runner.py``), which reuses one
environment across episodes as the main DP experiments did.
"""
import copy
import hashlib
import random

import numpy as np
import torch

from .data import TASK_ENVS
from .drift import apply_drift, audit_pose

CAMERA = 'agentview'
SENSOR, CROP = 84, 76
# Height of the supporting surface: table top, or the bottom of the source bin for Can.
SUPPORT_PLANE_Z = {'lift': 0.80, 'can': 0.82, 'square': 0.82}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find(env, attributes):
    for _ in range(8):
        if all(hasattr(env, name) for name in attributes):
            return env
        env = getattr(env, 'env', None)
        if env is None:
            break
    raise RuntimeError(f'environment does not expose {attributes}')


def _camera_matrices(sim):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
    return (get_camera_intrinsic_matrix(sim, CAMERA, SENSOR, SENSOR),
            np.linalg.inv(get_camera_extrinsic_matrix(sim, CAMERA)))


def plane_homography(source, target, height):
    """Homography of the plane z=height in normalized crop coordinates.

    robosuite's intrinsics place the principal point at SENSOR / 2, so pixel coordinates
    are measured from the image corner and the image spans [0, SENSOR].
    """
    (ks, es), (kt, et) = source, target
    plane = np.array([[1, 0, 0], [0, 1, 0], [0, 0, height], [0, 0, 1.]])
    pixel = (kt @ et[:3] @ plane) @ np.linalg.inv(ks @ es[:3] @ plane)
    normalize = np.diag([SENSOR / CROP, SENSOR / CROP, 1.]) @ np.array(
        [[2 / SENSOR, 0, -1], [0, 2 / SENSOR, -1], [0, 0, 1]])
    homography = normalize @ pixel @ np.linalg.inv(normalize)
    return homography / homography[2, 2]


class Episode:
    """A seeded environment whose camera may be displaced before the first observation."""

    def __init__(self, dataset, task, seed, drift=None):
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.file_utils as FileUtils

        seed_everything(seed)
        metadata = copy.deepcopy(FileUtils.get_env_metadata_from_dataset(str(dataset)))
        if metadata['env_name'] != TASK_ENVS[task]:
            raise ValueError('dataset belongs to a different task')
        self.env = EnvUtils.create_env_for_data_processing(
            env_meta=metadata, camera_names=[CAMERA], camera_height=SENSOR, camera_width=SENSOR,
            reward_shaping=False, render=False, render_offscreen=True, use_image_obs=True,
            use_depth_obs=False)
        try:
            seed_everything(seed)
            self.observation = self.env.reset()
            self.base = _find(self.env, ('sim', '_check_success'))
            self.low, self.high = (np.asarray(x, dtype=np.float32)
                                   for x in _find(self.env, ('action_spec',)).action_spec)
            fovy = self.base.sim.model.cam_fovy[self.base.sim.model.camera_name2id(CAMERA)]
            self.focal = float(1 / np.tan(np.deg2rad(fovy) / 2))
            self.plane_homography = np.eye(3)
            if drift is not None:
                self._displace(drift, SUPPORT_PLANE_Z[task])
            state = np.ascontiguousarray(self.base.sim.get_state().flatten())
            self.state_sha256 = hashlib.sha256(state.tobytes()).hexdigest()
        except BaseException:
            self.close()
            raise

    def _displace(self, drift, height):
        from robosuite.utils.camera_utils import CameraMover
        state = np.asarray(self.base.sim.get_state().flatten()).copy()
        source = _camera_matrices(self.base.sim)
        mover = CameraMover(env=self.base, camera=CAMERA)
        position, quaternion = (np.asarray(x).copy() for x in mover.get_camera_pose())
        mover.set_camera_pose(pos=position.copy(), quat=quaternion.copy())
        apply_drift(mover, drift)
        audit_pose((position, quaternion), tuple(np.asarray(x) for x in mover.get_camera_pose()), drift)
        if not np.array_equal(state, np.asarray(self.base.sim.get_state().flatten())):
            raise RuntimeError('moving the camera changed the physical state')
        self.plane_homography = plane_homography(source, _camera_matrices(self.base.sim), height)
        self.observation = self.env.get_observation()

    @property
    def image(self):
        """uint8 84,84,3 agent-view RGB."""
        return np.ascontiguousarray(self.observation['agentview_image'], dtype=np.uint8)

    def state(self, keys):
        return np.concatenate([np.asarray(self.observation[key], dtype=np.float32) for key in keys])

    def step(self, action):
        """Clip to the controller bounds, step, and return task success."""
        action = np.clip(np.asarray(action, dtype=np.float32), self.low, self.high)
        self.observation, _, _, _ = self.env.step(action)
        return bool(self.env.is_success()['task'])

    def close(self):
        _find(self.env, ('close',)).close()


def reset_images(dataset, task, drift, seeds):
    """Unpaired reset frames of the displaced camera; no action is executed."""
    frames, focal = [], None
    for seed in seeds:
        episode = Episode(dataset, task, seed, drift)
        try:
            frames.append(torch.from_numpy(episode.image.copy()).permute(2, 0, 1))
            focal, homography = episode.focal, episode.plane_homography
        finally:
            episode.close()
    return torch.stack(frames).float().div(255).contiguous(), focal, homography
