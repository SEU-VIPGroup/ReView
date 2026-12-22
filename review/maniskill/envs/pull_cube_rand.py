# Derived from ManiSkill3 (https://github.com/haosulab/ManiSkill), Apache-2.0, through
# CamPoseOpensource (https://github.com/ripl/CamPoseOpensource), MIT. See THIRD_PARTY_NOTICES.md.
"""PullCube with the decoupled-table visual scaffolding and cameras of PushCubeRand-v1."""

from typing import Any, Dict, Union
from pathlib import Path
import os.path as osp

import numpy as np
import sapien
import torch
import torch.random
from transforms3d.euler import euler2quat

from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.building.ground import build_ground
from mani_skill.utils.scene_builder.table import scene_builder as table_scene_builder_module
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import Array, GPUMemoryConfig, SimConfig
from mani_skill.utils.sapien_utils import look_at


class DecoupledTableSceneBuilder(TableSceneBuilder):
    def build(self):
        model_dir = Path(osp.dirname(table_scene_builder_module.__file__)) / "assets"
        table_model_file = str(model_dir / "table.glb")
        # Use base table dimensions from table scene builder
        visual_scale_x = 1.75
        visual_scale_y = 1.75
        visual_scale_z = 1.75
        base_pose = sapien.Pose(p=[-0.12, 0, -0.9196429], q=euler2quat(0, 0, np.pi / 2))

        # Collision-only actor (fixed)
        col_builder = self.scene.create_actor_builder()
        col_builder.add_box_collision(
            pose=sapien.Pose(p=[0, 0, 0.9196429 / 2]),
            half_size=(2.418 / 2, 1.209 / 2, 0.9196429 / 2),
        )
        col_builder.initial_pose = base_pose
        table_collision = col_builder.build_kinematic(name="table-collision")

        # Visual fixed
        vis_fixed_builder = self.scene.create_actor_builder()
        vis_fixed_builder.add_visual_from_file(
            filename=table_model_file, scale=[visual_scale_x, visual_scale_y, visual_scale_z], pose=sapien.Pose(q=euler2quat(0, 0, np.pi / 2))
        )
        vis_fixed_builder.initial_pose = base_pose
        table_vis_fixed = vis_fixed_builder.build_kinematic(name="table-visual-fixed")

        # Visual randomized
        vis_rand_builder = self.scene.create_actor_builder()
        vis_rand_builder.add_visual_from_file(
            filename=table_model_file, scale=[visual_scale_x, visual_scale_y, visual_scale_z], pose=sapien.Pose(q=euler2quat(0, 0, np.pi / 2))
        )
        vis_rand_builder.initial_pose = base_pose
        table_vis_rand = vis_rand_builder.build_kinematic(name="table-visual-rand")

        # Build ground (textured by default)
        floor_width = 100
        if self.scene.parallel_in_single_scene:
            floor_width = 500
        self.ground = build_ground(self.scene, floor_width=floor_width, altitude=-0.9196429)

        # Expose references
        self.table = table_collision
        self.table_collision = table_collision
        self.table_vis_fixed = table_vis_fixed
        self.table_vis_rand = table_vis_rand


@register_env("PullCubeRand-v1", max_episode_steps=50, override=True)
class PullCubeRandEnv(BaseEnv):
    """
    **Task Description:**
    A simple task where the objective is to pull a cube onto a target that sits between the
    cube and the robot arm.

    **Randomizations:**
    - the cube's xy position is randomized on top of a table in the region [0.1, 0.1] x [-0.1, -0.1].
    - the target goal region is marked by a red/white target, fixed at the cube xy position - [0.1 + goal_radius, 0] (toward the arm).
    - the randomized-visual table is rotated/shifted per episode; the image is rendered from a camera drawn from a 600-camera pool.

    **Success Conditions:**
    - the cube's xy position is within goal_radius (default 0.1) of the target's xy position by euclidean distance.
    """

    _sample_video_link = "https://github.com/haosulab/ManiSkill/raw/main/figures/environment_demos/PullCube-v1_rt.mp4"

    SUPPORTED_ROBOTS = ["panda", "fetch"]

    agent: Union[Panda, Fetch]

    goal_radius = 0.1
    cube_half_size = 0.02

    def __init__(
        self,
        *args,
        robot_uids="panda",
        robot_init_qpos_noise=0.02,
        fixed: bool = False,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.fixed = fixed
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18
            )
        )

    @property
    def _default_sensor_configs(self):
        # fixed source camera with the same pose as PushCubeRand
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [
            CameraConfig(
                "base_camera",
                pose=pose,
                width=128,
                height=128,
                fov=np.pi / 2,
                near=0.01,
                far=100,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = look_at([0.5, 0, 0.4], [-0.1, 0, 0.1])
        cam_configs = [CameraConfig("render_camera", pose, 256, 256, 1, 0.01, 100)]

        target_bounds = [[-0.2, 0], [-0.1, 0.1], [-0.2, 0]]
        for i in range(600):
            azumith = np.random.uniform(-90, 90) / 180 * np.pi
            elevation = np.random.uniform(30, 60) / 180 * np.pi
            distance = np.random.uniform(0.45, .7)
            xyz = np.array([np.cos(azumith) * np.cos(elevation), np.sin(azumith) * np.cos(elevation), np.sin(elevation)]) * distance
            center = [np.random.uniform(target_bounds[0][0], target_bounds[0][1]),
                    np.random.uniform(target_bounds[1][0], target_bounds[1][1]),
                    np.random.uniform(target_bounds[2][0], target_bounds[2][1])]
            pose = look_at(xyz, center)
            cam_configs.append(CameraConfig(f"cam_{i}", pose, 256, 256, 1, 0.01, 100))

        return cam_configs

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = DecoupledTableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        def _set_alpha(actor, alpha: float):
            for part in actor._objs:
                comp = part.find_component_by_type(sapien.render.RenderBodyComponent)
                if comp is None:
                    continue
                for shape in comp.render_shapes:
                    for tri in shape.parts:
                        c = np.array([1.0, 1.0, 1.0, alpha], dtype=np.float32)
                        tri.material.set_base_color(c)

        if self.fixed:
            _set_alpha(self.table_scene.table_vis_fixed, 1.0)
            _set_alpha(self.table_scene.table_vis_rand, 0.0)
        else:
            _set_alpha(self.table_scene.table_vis_fixed, 0.0)
            _set_alpha(self.table_scene.table_vis_rand, 1.0)

        if not self.fixed:
            for part in self.table_scene.ground._objs:
                comp = part.find_component_by_type(sapien.render.RenderBodyComponent)
                if comp is None:
                    continue
                for shape in comp.render_shapes:
                    for triangle in shape.parts:
                        triangle.material.set_base_color(np.array([1.0, 1.0, 1.0, 1.0]))
                        triangle.material.set_base_color_texture(None)
                        triangle.material.set_normal_texture(None)
                        triangle.material.set_emission_texture(None)
                        triangle.material.set_transmission_texture(None)
                        triangle.material.set_metallic_texture(None)
                        triangle.material.set_roughness_texture(None)

        self.obj = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=np.array([12, 42, 160, 255]) / 255,
            name="cube",
            body_type="dynamic",
            initial_pose=sapien.Pose(p=[0, 0, self.cube_half_size]),
        )

        self.goal_region = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Randomize the randomized-visual table pose (collision stays at base pose)
            angles = torch.rand((b,), device=self.device) * (2 * torch.pi) + np.pi / 2
            q = torch.zeros((b, 4), device=self.device)
            q[:, 0] = (angles / 2).cos()
            q[:, 3] = (angles / 2).sin()
            table_xy_shift = torch.rand((b, 2), device=self.device) * 0.4 - 0.2
            p = torch.zeros((b, 3), device=self.device)
            p[:, 0] = -0.12 + table_xy_shift[:, 0]
            p[:, 1] = table_xy_shift[:, 1]
            p[:, 2] = -0.9196429
            self.table_scene.table_vis_rand.set_pose(Pose.create_from_pq(p=p, q=q))

            # PullCube task layout: cube random in [-0.1,0.1]^2, target 0.2m toward the arm (-x)
            xyz = torch.zeros((b, 3))
            xyz[..., :2] = torch.rand((b, 2)) * 0.2 - 0.1
            xyz[..., 2] = self.cube_half_size
            q_cube = [1, 0, 0, 0]

            obj_pose = Pose.create_from_pq(p=xyz, q=q_cube)
            self.obj.set_pose(obj_pose)

            target_region_xyz = xyz - torch.tensor([0.1 + self.goal_radius, 0, 0])
            target_region_xyz[..., 2] = 1e-3
            self.goal_region.set_pose(
                Pose.create_from_pq(
                    p=target_region_xyz,
                    q=euler2quat(0, np.pi / 2, 0),
                )
            )

    def evaluate(self):
        is_obj_placed = (
            torch.linalg.norm(
                self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1
            )
            < self.goal_radius
        )
        return {
            "success": is_obj_placed,
        }

    def _get_obs_extra(self, info: Dict):
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            goal_pos=self.goal_region.pose.p,
        )
        if self.obs_mode_struct.use_state:
            obs.update(
                obj_pose=self.obj.pose.raw_pose,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: Dict):
        tcp_pull_pos = self.obj.pose.p + torch.tensor(
            [self.cube_half_size + 2 * 0.005, 0, 0], device=self.device
        )
        tcp_to_pull_pose = tcp_pull_pos - self.agent.tcp.pose.p
        tcp_to_pull_pose_dist = torch.linalg.norm(tcp_to_pull_pose, axis=1)
        reaching_reward = 1 - torch.tanh(5 * tcp_to_pull_pose_dist)
        reward = reaching_reward

        reached = tcp_to_pull_pose_dist < 0.01
        obj_to_goal_dist = torch.linalg.norm(
            self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1
        )
        place_reward = 1 - torch.tanh(5 * obj_to_goal_dist)
        reward += place_reward * reached

        reward[info["success"]] = 3
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        max_reward = 3.0
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward
