"""Stage B (Pricing Kernel) Public API."""

from .data_loader import load_and_align_data
from .hj_bounds import compute_hj_bound, compute_rolling_hj_bound
from .affine_sdf import AffineSDFModel
from .gmm_sdf import StructuralGMM
from .projections import (
    test_regime_sign_flip,
    decompose_wealth_variance,
)

__all__ = [
    "load_and_align_data",
    "compute_hj_bound",
    "compute_rolling_hj_bound",
    "AffineSDFModel",
    "StructuralGMM",
    "test_regime_sign_flip",
    "decompose_wealth_variance",
]
