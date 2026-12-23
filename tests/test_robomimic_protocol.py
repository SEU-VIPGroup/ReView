import json
from pathlib import Path
import h5py
import numpy as np
import pytest
from review.robomimic.data import source_frames
from review.robomimic.drift import sample_drift, LEVELS
from review.robomimic.benchmark import validate_pairing
from review.robomimic.select_checkpoint import select_checkpoint
from review.robomimic.train import resolve_config


@pytest.mark.parametrize('level', LEVELS)
def test_independent_drift_and_rng_isolation(level):
    np.random.seed(42)
    before = np.random.get_state()
    lo, hi = LEVELS[level]
    for seed in range(15, 20):
        drift = sample_drift(level, seed)
        assert lo <= drift.translation_m * 100 < hi
        assert lo <= drift.rotation_deg < hi
        assert not np.isclose(drift.translation_m * 100, drift.rotation_deg)
        assert np.isclose(np.linalg.norm(drift.rot_axis), 1)
        assert sample_drift(level, seed) == drift
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_source_uses_only_training_initial_frames(tmp_path):
    path = tmp_path / 'demo.hdf5'
    with h5py.File(path, 'w') as data:
        data.create_dataset('mask/train', data=np.asarray([f'demo_{i}'.encode() for i in range(20)]))
        data.create_dataset('mask/valid', data=np.asarray([b'demo_20']))
        for i in range(21):
            frames = np.full((2,84,84,3), i, dtype=np.uint8)
            frames[1] = 255
            data.create_dataset(f'data/demo_{i}/obs/agentview_image', data=frames)
    source, metadata = source_frames(path)
    assert source.shape == (16,3,76,76)
    assert 'demo_20' not in metadata['demo_names']
    expected = np.random.RandomState(4242).choice(20, 16, replace=False)
    assert metadata['demo_names'] == [f'demo_{i}' for i in expected]
    np.testing.assert_allclose(source[:,0,0,0].numpy(), expected / 255., atol=1e-8)


def test_pairing_rejects_different_resets():
    base = {'episode': 0, 'method': 'no_adapt', 'state_sha256': 'a', 'image_sha256': 'b',
            'numpy_seed': 70100, 'policy_seed': 70100 * 100003}
    row = dict(base, method='review')
    validate_pairing([base, row])
    row['state_sha256'] = 'different'
    with pytest.raises(RuntimeError, match='state_sha256'):
        validate_pairing([base, row])


def test_checkpoint_selection_uses_nominal_success_then_earlier_epoch(tmp_path):
    for name in ('model_epoch_50_image_success_0.6.pth', 'model_epoch_100_image_success_0.8.pth',
                 'model_epoch_150_image_success_0.8.pth', 'model_epoch_200.pth'):
        (tmp_path/name).touch()
    assert select_checkpoint(tmp_path).name == 'model_epoch_100_image_success_0.8.pth'


@pytest.mark.parametrize('task', ['lift', 'can', 'square'])
def test_training_configs_match_dp_interfaces(task, tmp_path):
    config = Path(__file__).parents[1] / f'configs/robomimic/dp_{task}.json'
    resolved = resolve_config(config, tmp_path/'image.hdf5', tmp_path/'training', 'run', 'cpu')
    assert resolved['algo']['ddpm']['num_inference_timesteps'] == 100
    assert resolved['train']['frame_stack'] == 2
    assert resolved['train']['seq_length'] == 16
    assert resolved['algo']['horizon']['action_horizon'] == 8
    assert resolved['experiment']['save']['on_best_rollout_success_rate']
    assert resolved['train']['data'][0]['path'] == str(tmp_path/'image.hdf5')
    assert not resolved['train']['cuda']


def test_summary_rejects_duplicates_and_aggregates_camera_levels(tmp_path):
    from review.robomimic.summarize import summarize
    for level in ('L0', 'L1', 'L2', 'L3'):
        directory = tmp_path / level
        directory.mkdir()
        run = {'schema': 'review.robomimic.run.v1', 'status': 'complete', 'task': 'lift',
               'level': level, 'camera_seed': 15, 'checkpoint_sha256': 'synthetic',
               'episodes': 1, 'horizon': 8, 'fit_steps': 2, 'eval_seed_base': 70100,
               'methods': ['no_adapt', 'review']}
        base = {'episode': 0, 'method': 'no_adapt', 'success': False,
                'state_sha256': 'state', 'image_sha256': 'image', 'numpy_seed': 70100, 'policy_seed': 1}
        (directory/'run.json').write_text(json.dumps(run))
        (directory/'episodes.json').write_text(json.dumps([base, dict(base, method='review', success=True)]))
    rows = summarize(tmp_path)
    overall = next(row for row in rows if row['level'] == 'all' and row['method'] == 'review')
    assert overall['mean_success_percent'] == 100 and overall['paired_gain_points'] == 100
    assert not overall['complete_five_camera_set']
    duplicate = tmp_path/'duplicate'
    duplicate.mkdir()
    (duplicate/'run.json').write_text((tmp_path/'L0/run.json').read_text())
    (duplicate/'episodes.json').write_text((tmp_path/'L0/episodes.json').read_text())
    with pytest.raises(ValueError, match='duplicate condition'):
        summarize(tmp_path)


def test_support_plane_homography_matches_a_stored_camera():
    """Can, level L2, camera seed 15; the pixel-origin convention is easy to get wrong."""
    from review.robomimic.sim import SUPPORT_PLANE_Z, plane_homography
    intrinsics = np.array([[101.39696961966999, 0, 42], [0, 101.39696961966999, 42], [0, 0, 1]])
    nominal = np.array([[0.0, 0.706147235326, -0.708065026704, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, -0.708065026704, -0.706147235326, 1.75], [0.0, 0.0, 0.0, 1.0]])
    displaced = np.array([[-0.094295527763, 0.682561361647, -0.724719491273, 0.985079659044], [0.995069169475, 0.087106403832, -0.047432292498, -0.009751288179], [0.030752258518, -0.725618675337, -0.687409511571, 1.800558295745], [0.0, 0.0, 0.0, 1.0]])
    expected = np.array([[0.979024756825, -0.081886444584, 0.131713616658], [0.08570190741, 1.015464161476, 0.171509641029], [-0.01748932869, -0.002637213326, 1.0]])
    result = plane_homography((intrinsics, np.linalg.inv(nominal)), (intrinsics, np.linalg.inv(displaced)),
                              SUPPORT_PLANE_Z["can"])
    np.testing.assert_allclose(result, expected, atol=1e-7)


def test_pose_audit_accepts_nominal_camera_and_rejects_wrong_rotation():
    pytest.importorskip('robosuite')
    from review.robomimic.drift import audit_pose
    # Renormalizing this pose once gives rounding errors that arccos turns into 0.03 degrees.
    pose = np.zeros(3), np.array([.5, -.5, .5, .5])
    assert audit_pose(pose, pose, sample_drift('clean', 0))['rotation_deg'] < 1e-3
    drift = sample_drift('L2', 15)
    moved = drift.translation_m * np.asarray(drift.trans_dir), pose[1]
    with pytest.raises(RuntimeError, match='rotation'):
        audit_pose(pose, moved, drift)
