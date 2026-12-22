"""Task table and evaluation protocol.

The tasks are the decoupled-table variants in ``review.maniskill.envs`` with
``fixed=True``, which keeps the visual table in place. ``eye`` and ``target`` define the
nominal camera; displacements are applied relative to that pose.
"""
TASKS = {
    "pull": dict(env_id="PullCubeRand-v1", env_class="PullCubeRandEnv", module="pull_cube_rand",
                 eye=(0.5, 0.0, 0.4), target=(-0.1, 0.0, 0.1), horizon=150,
                 prompt="Pull the cube to the goal region."),
    "push": dict(env_id="PushCubeRand-v1", env_class="PushCubeRandEnv", module="push_cube_rand",
                 eye=(0.5, 0.0, 0.4), target=(-0.1, 0.0, 0.1), horizon=150,
                 prompt="Push the cube to the goal region."),
    "roll_ball": dict(env_id="RollBallRand-v1", env_class="RollBallRandEnv", module="roll_ball_rand",
                      eye=(-0.6, 1.3, 0.8), target=(-0.1, 0.5, 0.0), horizon=400,
                      prompt="Roll the ball to the goal region."),
}
CONTROL_MODE = "pd_ee_delta_pose"
CAMERA_FOV = 1.0              # radians
SENSOR, CROP = 84, 76
SUPERSAMPLE = 3               # rendered at 252 px, box-filtered to 84 px
STATE_DIM = 9                 # end-effector pose (7) and gripper fingers (2)
SOURCE_SEED, SOURCE_COUNT = 4242, 16
TARGET_SEEDS = (62001, 62002, 62003, 62004)
EVAL_SEED, EPISODES = 70500, 50
