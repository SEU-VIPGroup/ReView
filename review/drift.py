"""Camera-displacement protocol shared by both simulators.

Rotation and translation magnitudes are drawn independently and uniformly from a level's
interval, in degrees and centimeters, about independent random directions. L0-L3 form the
main evaluation; L4 and L5 are the severe levels.
"""
from dataclasses import asdict, dataclass

import numpy as np

LEVELS = {"L0": (0., 3.), "L1": (3., 5.), "L2": (5., 7.), "L3": (7., 10.),
          "L4": (10., 14.), "L5": (14., 18.)}
MAIN_LEVELS = ("L0", "L1", "L2", "L3")
CAMERA_SEEDS = (15, 16, 17, 18, 19)  # robomimic ACT uses 110-114, see robomimic/act.py


@dataclass(frozen=True)
class CameraDrift:
    level: str
    seed: int
    translation_m: float
    rotation_deg: float
    trans_dir: tuple
    rot_axis: tuple

    def as_dict(self):
        return asdict(self)


def sample_drift(level, seed):
    if level == "clean":
        return CameraDrift(level, seed, 0., 0., (0., 0., 1.), (0., 0., 1.))
    lo, hi = LEVELS[level]
    rng = np.random.RandomState(seed * 101 + 7)
    direction = rng.randn(3)
    direction /= np.linalg.norm(direction) + 1e-9
    axis = rng.randn(3)
    axis /= np.linalg.norm(axis) + 1e-9
    translation = float(rng.uniform(lo, hi)) / 100.
    rotation = float(np.random.RandomState(seed * 101 + 29).uniform(lo, hi))
    return CameraDrift(level, seed, translation, rotation, tuple(direction), tuple(axis))
