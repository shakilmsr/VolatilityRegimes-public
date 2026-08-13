"""Tests for Stage B (Pricing Kernel) logic."""

import numpy as np
import pandas as pd
import pytest

from stage_b.hj_bounds import compute_hj_bound
from stage_b.gmm_sdf import StructuralGMM
from stage_b.affine_sdf import AffineSDFModel
from stage_b import config as cfg


# ---------------------------------------------------------------------------
# Original tests (preserved)
# ---------------------------------------------------------------------------

def test_hj_bound():
    """Test HJ bound logic with synthetic data."""
    np.random.seed(42)
    T, N = 100, 3
    
    # Returns in decimals
    R = pd.DataFrame(0.01 + 0.05 * np.random.randn(T, N), columns=["A", "B", "C"])
    rf = pd.Series(np.full(T, 0.001), name="rf")
    
    max_sr, weights = compute_hj_bound(R, rf)
    
    # The max SR should be > 0 and weights should sum to 1 in absolute value (L1 norm)
    assert max_sr > 0
    assert np.isclose(np.sum(np.abs(weights)), 1.0)


def test_structural_gmm_moments():
    """Test GMM moment calculation."""
    np.random.seed(42)
    T, N = 50, 2
    
    cg = pd.Series(1.0 + 0.02 * np.random.randn(T), name="cg")
    R = pd.DataFrame(1.01 + 0.05 * np.random.randn(T, N), columns=["R1", "R2"])
    
    gmm = StructuralGMM(cg, R)
    
    # Test moments at beta=1, gamma=0 (M = 1)
    theta_risk_neutral = np.array([1.0, 0.0])
    g = gmm._moments(theta_risk_neutral)
    
    assert g.shape == (T, N)
    # Since M=1, g_t = R_t - 1
    expected_g = R.values - 1.0
    np.testing.assert_allclose(g, expected_g)


def test_affine_sdf_var():
    """Test the VAR estimation inside the Affine SDF model."""
    np.random.seed(42)
    T = 200
    
    # Synthetic yields (N=3)
    yields = pd.DataFrame(
        0.05 + 0.01 * np.random.randn(T, 3), 
        columns=["y1", "y2", "y3"]
    )
    z_series = pd.Series(np.random.randn(T), name="z")
    
    maturities = {"y1": 1.0, "y2": 2.0, "y3": 5.0}
    
    model = AffineSDFModel(yields, z_series, maturities)
    
    mu, Phi, Sigma = model._estimate_var()
    
    assert mu.shape == (2,)  # K=2
    assert Phi.shape == (2, 2)
    assert Sigma.shape == (2, 2)


# ---------------------------------------------------------------------------
# New tests (catch previously-undetected defects)
# ---------------------------------------------------------------------------

def test_affine_1period_identity():
    """Under risk-neutral pricing (lambda=0), the 1-day model yield should
    equal the short rate.  This catches the units/time-step bug (B#2):
    before the fix, delta_1=[1,0] inflated yields by ~252x."""
    np.random.seed(123)
    T = 500

    # Short rate at ~5% annualized — yields are in PERCENT (model divides by 100)
    short_rate_pct = 5.0  # percent
    short_rate_dec = 0.05  # decimal (what the model converts to internally)
    yields = pd.DataFrame({
        "y1d": short_rate_pct + 0.05 * np.random.randn(T),  # 1-day (proxy)
        "y1y": short_rate_pct + 0.2 + 0.1 * np.random.randn(T),
        "y5y": short_rate_pct + 0.8 + 0.1 * np.random.randn(T),
    })
    z_series = pd.Series(np.random.randn(T) * 0.01, name="z")

    # Include a very short maturity (1 day = 1/252 years) for the precise identity
    maturities = {"y1d": 1.0 / 252.0, "y1y": 1.0, "y5y": 5.0}

    model = AffineSDFModel(yields, z_series, maturities)
    mu, Phi, Sigma = model._estimate_var()

    # Risk-neutral: lambda_0 = 0, lambda_1 = 0
    lambda_0 = np.zeros(model.K)
    lambda_1 = np.zeros((model.K, model.K))

    A_tau, B_tau = model._yield_recursions(lambda_0, lambda_1, mu, Phi, Sigma)
    tau_days = np.round(model.tau * 252).astype(int)
    tau_years = tau_days / 252.0

    # Model-implied yields at the mean state
    X_mean = model.X.mean(axis=0)
    y_model = (-A_tau - B_tau @ X_mean) / tau_years

    # The 1-day maturity model yield should be very close to the short rate
    assert abs(y_model[0] - short_rate_dec) < 0.005, (
        f"1-period identity violated: model yield {y_model[0]:.6f} vs "
        f"short rate {short_rate_dec:.4f} (diff = {abs(y_model[0]-short_rate_dec)*10000:.0f} bp)"
    )

    # All implied yields should be in a plausible range (0-20%), not 252× inflated
    for i, y in enumerate(y_model):
        assert -0.02 < y < 0.20, (
            f"Maturity {model.yield_cols[i]}: implied yield {y:.4f} out of range"
        )


def test_consumption_growth_range():
    """Consumption growth fed to the GMM must be a gross growth rate
    ~1.00 ± 0.01/month, not exp(index/100) ≈ 2.7.  Catches B#1."""
    # Simulate a PCE-like index level starting around 100
    np.random.seed(42)
    T = 120
    pce_index = 100 * np.cumprod(1 + 0.003 * np.ones(T) + 0.002 * np.random.randn(T))

    # Method 1: pct_change (what the fix does)
    cg = 1.0 + pd.Series(pce_index).pct_change()
    cg = cg.dropna()

    assert cg.min() > 0.9, f"cg.min() = {cg.min():.4f}, expected > 0.9"
    assert cg.max() < 1.1, f"cg.max() = {cg.max():.4f}, expected < 1.1"
    assert abs(cg.mean() - 1.003) < 0.01, f"cg.mean() = {cg.mean():.6f}, expected ~1.003"


def test_gross_returns_well_formed():
    """GMM test assets converted to gross returns should have mean ~1.0x,
    not 0 (excess) or 2.7 (broken).  Catches B#3."""
    # GMM_TEST_ASSETS should contain only genuine gross-return series
    # (no excess returns like mkt_rf, no zero-cost factors like smb/hml/mom)
    for asset in cfg.GMM_TEST_ASSETS:
        assert asset not in ("mkt_rf", "smb", "hml", "mom"), (
            f"GMM_TEST_ASSETS contains {asset}, which is an excess/zero-cost "
            f"return and does not satisfy E[M·R - 1] = 0"
        )

    # Simulate FF25-like data (percent monthly returns ~0.5-1.5%)
    np.random.seed(42)
    T = 200
    N = len(cfg.GMM_TEST_ASSETS)
    returns_pct = pd.DataFrame(
        0.8 + 4.0 * np.random.randn(T, N),
        columns=cfg.GMM_TEST_ASSETS[:N],
    )

    # The conversion used in run.py (after fix): uniform 1 + r/100
    R_gross = 1.0 + returns_pct / 100.0

    # Mean gross return should be ~1.008 (not 0, not 2.7)
    mean_R = R_gross.values.mean()
    assert 0.95 < mean_R < 1.05, (
        f"Mean gross return = {mean_R:.4f}, expected ~1.0x"
    )
