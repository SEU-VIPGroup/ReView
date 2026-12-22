"""Six-parameter plane-induced homography and differentiable sampling.

W is the rotation vector; U is translation divided by plane depth.
The identity regularizer acts on the normalized homography.
"""
import torch
from torch import nn
from torch.nn import functional as F

def focal_from_fov(fov_rad: float) -> float:
    return float(1.0 / torch.tan(torch.tensor(fov_rad) / 2.0))

def _identity_affine(device, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device, dtype=dtype)

def _homography_grid(H: torch.Tensor, size, device) -> torch.Tensor:
    base = F.affine_grid(_identity_affine(device).unsqueeze(0), size, align_corners=False)
    (x, y) = (base[..., 0], base[..., 1])
    pts = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    Hn = H / (H[2, 2] + 1e-08)
    warped = torch.einsum('bhwj,ij->bhwi', pts, Hn)
    denom = warped[..., 2:3] + 1e-06
    return warped[..., :2] / denom

class Warp(nn.Module):
    param_names: tuple = ()

    def grid(self, size):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid((1, 1, x.shape[-2], x.shape[-1])).expand(x.shape[0], -1, -1, -1)
        return F.grid_sample(x, grid, align_corners=False, padding_mode='border')

    def parameters_list(self):
        return [getattr(self, n) for n in self.param_names]

    def penalty(self) -> torch.Tensor:
        raise NotImplementedError

    def norm(self) -> float:
        raise NotImplementedError

    def perturb_(self, scale: float, seed: int) -> None:
        torch.manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters_list():
                p.add_(scale * torch.randn_like(p))

    def snapshot(self):
        return {n: getattr(self, n).detach().clone() for n in self.param_names}

    def restore(self, snap):
        with torch.no_grad():
            for (n, v) in snap.items():
                getattr(self, n).copy_(v)

class SE3Warp(Warp):
    param_names = ('W', 'U')

    def __init__(self, focal: float, device='cuda', dtype=torch.float32):
        super().__init__()
        self.focal = float(focal)
        self.device_ = device
        self.dtype_ = dtype
        self.W = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)
        self.U = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)

    def homography(self) -> torch.Tensor:
        (w, u) = (self.W, self.U)
        dev = self.device_
        eye = torch.eye(3, device=dev, dtype=self.dtype_)
        th = w.norm() + 1e-08
        k = w / th
        z = torch.zeros((), device=dev, dtype=self.dtype_)
        Kx = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
        R = eye + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)
        f = self.focal
        Kc = torch.diag(torch.tensor([f, f, 1.0], device=dev, dtype=self.dtype_))
        Ki = torch.diag(torch.tensor([1.0 / f, 1.0 / f, 1.0], device=dev, dtype=self.dtype_))
        n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=self.dtype_)
        return Kc @ (R + torch.outer(u, n)) @ Ki

    def grid(self, size):
        return _homography_grid(self.homography(), size, self.device_)

    def penalty(self, ridge: float) -> torch.Tensor:
        H = self.homography()
        eye = torch.eye(3, device=self.device_, dtype=self.dtype_)
        return ridge * ((H / (H[2, 2] + 1e-08) - eye) ** 2).sum()

    def norm(self) -> float:
        with torch.no_grad():
            H = self.homography()
            eye = torch.eye(3, device=self.device_, dtype=self.dtype_)
            return float(((H / (H[2, 2] + 1e-08) - eye) ** 2).sum().sqrt().item())
