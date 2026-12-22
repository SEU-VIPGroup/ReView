"""A fixed eight-parameter homography deployed through the ReView sampler.

Classical registration (ECC, SIFT+RANSAC) and the table-plane oracle produce a
homography instead of the six-parameter warp. Coordinates are the normalized crop
coordinates used everywhere in this package: an output pixel of the nominal crop maps
to its sampling location in the displaced sensor frame.
"""
import torch

from .warp import Warp, _homography_grid


class FixedHomography(Warp):
    param_names = ("P",)

    def __init__(self, matrix, device="cpu"):
        super().__init__()
        matrix = torch.as_tensor(matrix, dtype=torch.float64)
        if tuple(matrix.shape) != (3, 3) or not bool(torch.isfinite(matrix).all()):
            raise ValueError("expected a finite 3x3 homography")
        if abs(float(matrix[2, 2])) < 1e-12:
            raise ValueError("homography cannot be normalized by its last entry")
        self.device_ = device
        self.P = (matrix / matrix[2, 2]).reshape(-1)[:8].to(device=device, dtype=torch.float32)

    def homography(self):
        return torch.cat((self.P, self.P.new_ones(1))).reshape(3, 3)

    def grid(self, size):
        return _homography_grid(self.homography(), size, self.device_)
