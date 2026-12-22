"""Camera-aware DP resets and paired rollouts, without calibration actions."""
import copy
from contextlib import contextmanager
import random
import xml.etree.ElementTree as ET
import numpy as np
import torch
from .policy import load_policy
from .drift import apply_drift, audit_pose
from .common import seed_episode, array_hash
from .sim import SUPPORT_PLANE_Z, _camera_matrices, plane_homography


@contextmanager
def preserve_rng(device):
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    device = torch.device(device)
    gpu = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.random.set_rng_state(cpu)
        if gpu is not None:
            torch.cuda.set_rng_state(gpu, device)


class DPRunner:
    def __init__(self, checkpoint, device='cuda:0', render_device=0):
        from robomimic.utils import file_utils as FileUtils
        from robosuite.utils.camera_utils import CameraMover
        self.device = torch.device(device)
        (self.policy, self.package, self.features, self.cropper,
         self.image_module) = load_policy(checkpoint, device)
        # Modify a private metadata copy; checkpoint files remain unchanged.
        metadata = {key: copy.deepcopy(self.package[key])
                    for key in ('env_metadata', 'shape_metadata', 'config', 'algo_name')}
        metadata['env_metadata']['env_kwargs']['render_gpu_device_id'] = render_device
        self.env, _ = FileUtils.env_from_checkpoint(ckpt_dict=metadata, render=False,
                                                   render_offscreen=True, verbose=False)
        del metadata
        self.base = self.env
        for _ in range(8):
            if hasattr(self.base, 'sim') and 'robosuite' in type(self.base).__module__:
                break
            self.base = self.base.env
        else:
            raise RuntimeError('robosuite environment not found')
        self.camera = 'agentview'
        self.env.reset()
        mover = CameraMover(env=self.base, camera=self.camera)
        p, q = mover.get_camera_pose()
        self.source_pose = (np.asarray(p).copy(), np.asarray(q).copy())
        cid = self.base.sim.model.camera_name2id(self.camera)
        self.focal = float(1. / np.tan(np.radians(self.base.sim.model.cam_fovy[cid]) / 2.))

    def _reference_camera(self):
        """Retain the main evaluation's fixed-camera XML/reset construction.

        This camera is never rendered or exposed to the policy or fitting objective.
        Keeping its construction preserves the reset path of the original evaluation.
        """
        sim = self.base.sim
        state = sim.get_state().flatten().copy()
        dims = (sim.model.nq, sim.model.nv, sim.model.na)
        xml = ET.fromstring(sim.model.get_xml())
        world = xml.find('worldbody')
        camera = next(c for c in world.findall('camera') if c.get('name') == self.camera)
        clone = copy.deepcopy(camera)
        clone.set('name', self.camera + '_review_reference')
        world.append(clone)
        with preserve_rng(self.device):
            self.base.reset_from_xml_string(ET.tostring(xml, encoding='unicode'))
            self.base.sim.reset()
            self.base.sim.set_state_from_flattened(state)
            self.base.sim.forward()
        current = self.base.sim.model
        if dims != (current.nq, current.nv, current.na):
            raise RuntimeError('reference camera changed physical state dimensions')

    def reset(self, drift, seed_base, episode):
        from robosuite.utils.camera_utils import CameraMover
        seed_episode(seed_base, episode)
        self.env.reset()
        self._reference_camera()
        mover = CameraMover(env=self.base, camera=self.camera)
        mover.set_camera_pose(pos=self.source_pose[0].copy(), quat=self.source_pose[1].copy())
        nominal = _camera_matrices(self.base.sim)
        apply_drift(mover, drift)
        self.camera_matrices = nominal, _camera_matrices(self.base.sim)
        p, q = mover.get_camera_pose()
        pose = audit_pose(self.source_pose, (np.asarray(p), np.asarray(q)), drift)
        # CameraMover reloads the simulation. Rebuild all history entries from fresh RGB.
        fresh = self.env.env.get_observation()
        self.env.timestep = 0
        self.env.update_obs(fresh, reset=True)
        self.env.obs_history = self.env._get_initial_obs_history(fresh)
        observation = self.env._get_stacked_obs_from_history()
        self.policy.start_episode()
        initial = {'episode': episode, 'numpy_seed': seed_base + episode,
                   'policy_seed': seed_base * 100003 + episode,
                   'state_sha256': array_hash(self.base.sim.get_state().flatten()),
                   'image_sha256': array_hash(observation['agentview_image']), 'pose': pose}
        return observation, initial

    def table_plane_homography(self, task):
        """Privileged oracle for the camera of the latest reset; only evaluation may use it."""
        return plane_homography(*self.camera_matrices, SUPPORT_PLANE_Z[task])

    def sensor_frame(self, observation):
        prepared = self.policy._prepare_observation(observation)['agentview_image']
        frame = prepared.reshape(-1, 3, 84, 84)[-1].detach().cpu().contiguous()
        if float(frame.min()) < 0 or float(frame.max()) > 1:
            raise ValueError('policy sensor preprocessing is not RGB in [0,1]')
        return frame

    def collect_target(self, drift, seed_base=62000):
        frames, records = [], []
        for episode in range(1, 5):
            observation, initial = self.reset(drift, seed_base, episode)
            frames.append(self.sensor_frame(observation))
            records.append(initial)
        return torch.stack(frames), records

    def rollout(self, drift, episode, seed_base=70100, horizon=300):
        observation, initial = self.reset(drift, seed_base, episode)
        succeeded = False
        actions = []
        for step in range(horizon):
            with torch.no_grad():
                action = self.policy(ob=observation)
            actions.append(np.asarray(action).copy())
            observation, _, done, _ = self.env.step(action)
            succeeded = bool(self.env.is_success()['task'])
            if succeeded or done:
                break
        return {**initial, 'success': succeeded, 'steps': step + 1,
                'actions_sha256': array_hash(np.stack(actions))}

    def close(self):
        self.base.close()
