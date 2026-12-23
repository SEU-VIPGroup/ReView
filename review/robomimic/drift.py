"""Apply and audit a sampled camera displacement in robosuite."""
import numpy as np

from review.drift import CAMERA_SEEDS, LEVELS, MAIN_LEVELS, CameraDrift, sample_drift  # noqa: F401


def apply_drift(mover, drift):
    mover.rotate_camera(point=None, axis=list(drift.rot_axis), angle=drift.rotation_deg)
    mover.move_camera(direction=list(drift.trans_dir), scale=drift.translation_m)


def audit_pose(source, target, drift):
    from robosuite.utils.transform_utils import quat2mat
    p0, q0 = source
    p1, q1 = target
    distance = float(np.linalg.norm(p1 - p0))
    relative = quat2mat(q0).T @ quat2mat(q1)
    # atan2 stays accurate at zero rotation, where arccos amplifies rounding errors.
    sine = np.linalg.norm([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                           relative[1, 0] - relative[0, 1]]) / 2.
    angle = float(np.degrees(np.arctan2(sine, (np.trace(relative) - 1.) / 2.)))
    if not np.isclose(distance, drift.translation_m, atol=2e-6, rtol=1e-5):
        raise RuntimeError('actual camera translation differs from requested drift')
    if not np.isclose(angle, drift.rotation_deg, atol=2e-3, rtol=1e-4):
        raise RuntimeError('actual camera rotation differs from requested drift')
    return {'translation_m': distance, 'rotation_deg': angle,
            'source_position': p0.tolist(), 'target_position': p1.tolist(), 'passed': True}
