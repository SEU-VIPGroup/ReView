from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from review.drift import sample_drift
from review.maniskill.data import split_ids
from review.vla.prompts import PROMPTS
from review.vla.simulator import pack, unpack

ROOT = Path(__file__).resolve().parents[1]


def test_published_tables_follow_from_the_cell_counts():
    done = subprocess.run([sys.executable, str(ROOT / "results/tables.py"), "--check"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr


def test_camera_draw_is_the_published_one():
    drift = sample_drift("L2", 15)
    assert np.isclose(drift.translation_m, 0.053608256739971764, atol=1e-12)
    assert np.isclose(drift.rotation_deg, 5.900440540673537, atol=1e-12)


def test_split_is_independent_of_order():
    train, held_out = split_ids(range(50))
    assert (train, held_out) == split_ids(reversed(range(50)))
    assert len(held_out) == 5 and not set(train) & set(held_out)


def test_simulator_payload_roundtrip():
    array = np.random.rand(2, 3, 4).astype(np.float32)
    assert np.array_equal(unpack(pack(array)), array)


def test_every_task_has_a_prompt():
    assert set(PROMPTS["robomimic"]) == {"lift", "can", "square"}
    assert set(PROMPTS["maniskill"]) == {"pull", "push", "roll_ball"}


@pytest.mark.parametrize("name", ["dp", "act"])
def test_maniskill_policies_run_on_warped_and_plain_frames(name):
    pytest.importorskip("diffusers")
    from review import FixedHomography
    from review.maniskill.policies import ACT, DiffusionPolicy, deployed_crop
    rgb = torch.rand(2, 3, 84, 84)
    identity = FixedHomography(torch.eye(3)).grid((1, 3, 76, 76))
    assert torch.allclose(deployed_crop(rgb, identity), deployed_crop(rgb, None), atol=1e-3)
    policy = (DiffusionPolicy(8) if name == "dp" else ACT()).eval()
    frames = policy.crop(rgb) if name == "act" else deployed_crop(rgb, None)
    assert policy.early_features()(frames).ndim == 4
