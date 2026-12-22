"""ECC and SIFT+RANSAC registration with eight-parameter homographies.

Both methods register the mean grayscale 76x76 nominal crop to the mean grayscale 84x84
displaced sensor frame with OpenCV, and deploy through the same full-sensor sampler as
ReView. A failed registration returns ``None``; the policy then runs unadapted.
"""
import numpy as np
import torch

from ..homography import FixedHomography

SOURCE_HW, TARGET_HW = (76, 76), (84, 84)
TRANSLATIONS = (-24, -16, -8, 0, 8, 16, 24)
ECC_SCALES = (0.25, 0.5, 1.0)
ECC_ITERATIONS, ECC_EPSILON, ECC_GAUSSIAN = 300, 1e-6, 5
SIFT_UPSAMPLE, SIFT_RATIO = 4, 0.75
RANSAC_THRESHOLD_PX, RANSAC_ITERATIONS, RANSAC_CONFIDENCE = 3.0, 5000, 0.995
MIN_MATCHES, MIN_INLIERS, MIN_INLIER_FRACTION, MIN_HULL_FRACTION = 8, 6, 0.35, 0.03
MIN_DETERMINANT, MIN_DENOMINATOR, MIN_COVERAGE = 1e-8, 1e-6, 0.5
SEED = 4242


# ------------------------------------------------------------------- images and coordinates
def mean_gray_u8(images):
    values = images.detach().cpu().numpy().astype(np.float32, copy=False)
    weights = np.asarray([0.299, 0.587, 0.114], np.float32)
    gray = np.einsum("nchw,c->nhw", values, weights, optimize=True).mean(0)
    return np.rint(np.clip(gray, 0, 1) * 255).astype(np.uint8)


def pixel_to_normalized(matrix):
    """source76 pixel -> target84 pixel homography in the deployed crop coordinates."""
    source = np.asarray([[38., 0., 37.5], [0., 38., 37.5], [0., 0., 1.]])
    target = np.asarray([[38., 0., 41.5], [0., 38., 41.5], [0., 0., 1.]])
    result = np.linalg.inv(target) @ (matrix / matrix[2, 2]) @ source
    return result / result[2, 2]


def _centered(dx=0., dy=0.):
    matrix = np.eye(3)
    matrix[0, 2], matrix[1, 2] = 4. + dx, 4. + dy
    return matrix


def _resize_matrix(scale):
    """Full-resolution pixel -> resized pixel under OpenCV's half-pixel convention."""
    offset = (scale - 1.) / 2.
    return np.asarray([[scale, 0., offset], [0., scale, offset], [0., 0., 1.]])


def _change_scale(matrix, old, new):
    a, b = _resize_matrix(old), _resize_matrix(new)
    result = b @ (np.linalg.inv(a) @ np.asarray(matrix, np.float64) @ a) @ np.linalg.inv(b)
    return result / result[2, 2]


def _coverage(normalized):
    axis = (2. * np.arange(76) + 1.) / 76 - 1.
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    projected = np.stack((xx, yy, np.ones_like(xx)), -1) @ normalized.T
    mapped = projected[..., :2] / projected[..., 2:]
    finite = np.isfinite(mapped).all(-1)
    return float(finite.mean()), float((finite & (np.abs(mapped) <= 1.).all(-1)).mean())


def _rejection(matrix):
    """Reason to reject a source76->target84 pixel homography, or None."""
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        return "nonfinite_homography"
    matrix = matrix / matrix[2, 2]
    determinant = np.linalg.det(matrix)
    if not np.isfinite(determinant) or abs(determinant) < MIN_DETERMINANT:
        return "singular_homography"
    corners = np.asarray([[0., 0., 1.], [75., 0., 1.], [0., 75., 1.], [75., 75., 1.]])
    denominator = (matrix @ corners.T)[2]
    if not (np.all(denominator > 0) or np.all(denominator < 0)) \
            or np.min(np.abs(denominator)) < MIN_DENOMINATOR:
        return "projective_pole_in_source_rectangle"
    finite, inside = _coverage(pixel_to_normalized(matrix))
    x, y, w = matrix @ np.asarray([37.5, 37.5, 1.])
    (a, b, _), (d, e, _), (g, h, _) = matrix
    jacobian = np.asarray([[a * w - g * x, b * w - h * x], [d * w - g * y, e * w - h * y]]) / w ** 2
    if finite < 1.:
        return "nonfinite_sampling_grid"
    if np.linalg.det(jacobian) <= 0:
        return "orientation_reversing"
    if inside < MIN_COVERAGE:
        return "low_coverage"
    return None


def _correlation(source, target, matrix):
    import cv2
    sampled = cv2.warpPerspective(target, np.asarray(matrix, np.float64), SOURCE_HW[::-1],
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
    left, right = source.astype(np.float64).ravel(), sampled.astype(np.float64).ravel()
    left -= left.mean()
    right -= right.mean()
    scale = float(np.linalg.norm(left) * np.linalg.norm(right))
    return -1. if scale == 0 else float(np.dot(left, right) / scale)


# ------------------------------------------------------------------------------------- ECC
def _ecc_from_start(source, target, start):
    import cv2
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, ECC_ITERATIONS, ECC_EPSILON)
    matrix, previous = np.asarray(start, np.float64), 1.
    for scale in ECC_SCALES:
        matrix = _change_scale(matrix, previous, scale).astype(np.float32)
        size = int(round(76 * scale)), int(round(84 * scale))
        template = cv2.resize(source, (size[0],) * 2, interpolation=cv2.INTER_AREA)
        image = cv2.resize(target, (size[1],) * 2, interpolation=cv2.INTER_AREA)
        try:
            _, matrix = cv2.findTransformECC(template, image, matrix, cv2.MOTION_HOMOGRAPHY,
                                             criteria, None, ECC_GAUSSIAN)
        except cv2.error:
            return None, "ecc_nonconvergence"
        matrix = np.asarray(matrix, np.float64)
        if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
            return None, "ecc_nonfinite"
        matrix, previous = matrix / matrix[2, 2], scale
    matrix = _change_scale(matrix, previous, 1.)
    return matrix, _rejection(matrix)


def ecc_homography(source, target):
    """Pyramid ECC from the identity and the two best offsets of a 49-translation grid."""
    grid = [(-_correlation(source, target, _centered(dx, dy)), dy, dx)
            for dy in TRANSLATIONS for dx in TRANSLATIONS if (dx, dy) != (0, 0)]
    starts = [(0, 0), *((dx, dy) for _, dy, dx in sorted(grid)[:2])]
    results = [_ecc_from_start(source, target, _centered(dx, dy)) for dx, dy in starts]
    accepted = [(_correlation(source, target, m), -i, m)
                for i, (m, reason) in enumerate(results) if reason is None]
    if not accepted:
        return None, "all_ecc_starts_failed"
    return max(accepted, key=lambda row: row[:2])[2], None


# ---------------------------------------------------------------------------- SIFT + RANSAC
def _hull(points, hw):
    import cv2
    if len(points) < 3:
        return 0.
    return float(cv2.contourArea(cv2.convexHull(np.asarray(points, np.float32)))) / (hw[0] * hw[1])


def _matches(source, target):
    import cv2
    up = [cv2.resize(x, None, fx=SIFT_UPSAMPLE, fy=SIFT_UPSAMPLE, interpolation=cv2.INTER_LINEAR)
          for x in (source, target)]
    sift = cv2.SIFT_create()
    (ks, ds), (kt, dt) = (sift.detectAndCompute(x, None) for x in up)
    if ds is None or dt is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def good(a, b):
        return {p[0].queryIdx: p[0].trainIdx for p in matcher.knnMatch(a, b, k=2)
                if len(p) == 2 and p[0].distance < SIFT_RATIO * p[1].distance}

    forward, reverse = good(ds, dt), good(dt, ds)
    mutual = sorted((i, j) for i, j in forward.items() if reverse.get(j) == i)

    def original(keypoints, index):
        points = np.asarray([keypoints[i].pt for i in index], np.float64).reshape(-1, 2)
        return (points + 0.5) / SIFT_UPSAMPLE - 0.5

    return original(ks, [i for i, _ in mutual]), original(kt, [j for _, j in mutual])


def sift_homography(source, target):
    """Mutual ratio-tested SIFT matches followed by a RANSAC homography."""
    import cv2
    a, b = _matches(source, target)
    if len(a) < MIN_MATCHES:
        return None, "insufficient_matches"
    cv2.setRNGSeed(SEED)
    matrix, mask = cv2.findHomography(a, b, cv2.RANSAC, RANSAC_THRESHOLD_PX,
                                      maxIters=RANSAC_ITERATIONS, confidence=RANSAC_CONFIDENCE)
    if matrix is None or mask is None:
        return None, "ransac_no_model"
    inliers = mask.reshape(-1).astype(bool)
    if inliers.sum() < MIN_INLIERS or inliers.mean() < MIN_INLIER_FRACTION:
        return None, "insufficient_inliers"
    if min(_hull(a[inliers], SOURCE_HW), _hull(b[inliers], TARGET_HW)) < MIN_HULL_FRACTION:
        return None, "low_spatial_coverage"
    return matrix / matrix[2, 2], _rejection(matrix)


# -------------------------------------------------------------------------------- interface
def _fit(solver, source_images, target_images, device):
    import cv2
    if tuple(source_images.shape[1:]) != (3, *SOURCE_HW) or tuple(target_images.shape[1:]) != (3, *TARGET_HW):
        raise ValueError("expected N,3,76,76 source crops and M,3,84,84 target frames")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    matrix, reason = solver(mean_gray_u8(source_images), mean_gray_u8(target_images))
    if reason is not None:
        return None, {"valid": False, "reason": reason}
    normalized = pixel_to_normalized(matrix)
    return FixedHomography(torch.from_numpy(normalized), device), {
        "valid": True, "reason": None, "homography": normalized.tolist()}


def fit_ecc(source_images, target_images, device="cpu"):
    """Return ``(FixedHomography or None, record)``."""
    return _fit(ecc_homography, source_images, target_images, device)


def fit_sift(source_images, target_images, device="cpu"):
    """Return ``(FixedHomography or None, record)``."""
    return _fit(sift_homography, source_images, target_images, device)
