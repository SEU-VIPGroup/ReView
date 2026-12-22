"""ReView: reference-based input alignment for frozen visuomotor policies."""
from .warp import SE3Warp, focal_from_fov
from .initial_spatial import (
    GeometryBinding, InitialSpatialConfig, SpatialReference, InitialSpatialResult,
    build_reference, fit_initial_spatial, full84_to_crop_sampler, FullFrameCropWarpHandle,
)
from .homography import FixedHomography
from .deployment import correct_images, save_warp, load_warp
from .identity_check import IdentityCheck, check_identity, warp_distance_px

__version__ = "1.0.0"
