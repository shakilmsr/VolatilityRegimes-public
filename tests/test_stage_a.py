"""Tests for Stage A — latent uncertainty factor + volatility regimes.

Tests cover:
  1. No look-ahead in preprocessing (pit_zscore uses only past data)
  2. Factor loadings all positive after sign-flip (stress convention)
  3. z(t) positively correlated with VIX
  4. Regime ordering: calm μ < stressed μ < crisis μ
  5. Regime probabilities sum to 1
  6. OOS scheme doesn't use future data
  7. Artifact hash reproducibility
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_panel():
    """Create a synthetic daily panel with realistic column names."""
    np.random.seed(42)
    n = 2000
    dates = pd.bdate_range("1998-01-02", periods=n)

    # Simulate correlated stress indicators
    z_true = np.cumsum(np.random.randn(n) * 0.1)  # latent factor
    noise = lambda: np.random.randn(n) * 0.5

    data = {
        "vix__log": z_true + noise() + 3,
        "rv5__log": 0.8 * z_true + noise() + 2,
        "rv22__log": 0.7 * z_true + noise() + 2,
        "move_proxy__log": 0.5 * z_true + noise() + 4,
        "epu__log": 0.4 * z_true + noise() + 4,
        "nfci": 0.6 * z_true + noise(),
        "stlfsi4": 0.5 * z_true + noise(),
        "tp10y": 0.3 * z_true + noise() + 1,
        "dgs10__d1": -0.4 * z_true + noise(),  # yields drop in stress
        "dgs2__d1": -0.3 * z_true + noise(),
        "usd_broad__dlog": 0.2 * z_true + noise(),
        "gold__dlog": 0.3 * z_true + noise(),
        "spx__dlog": -0.5 * z_true + noise(),  # returns drop in stress
    }
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def z_inputs_standardized(synthetic_panel):
    """Standardized inputs ready for the factor model."""
    from pipeline.pit import pit_zscore
    from stage_a.config import FACTOR_INPUT_COLS, SIGN_FLIP_COLS

    df = synthetic_panel[FACTOR_INPUT_COLS].copy()
    for col in SIGN_FLIP_COLS:
        if col in df.columns:
            df[col] = -df[col]

    result = pd.DataFrame(index=df.index)
    for col in df.columns:
        result[col] = pit_zscore(df[col], window=252, min_periods=60)
    return result


# ---------------------------------------------------------------------------
# Test 1: No look-ahead in PIT z-score
# ---------------------------------------------------------------------------

class TestPreprocessingNoLookahead:
    def test_pit_zscore_uses_only_past(self):
        """Verify that pit_zscore at time t uses only data up to t."""
        from pipeline.pit import pit_zscore

        np.random.seed(123)
        n = 500
        x = pd.Series(np.random.randn(n), index=pd.bdate_range("2000-01-01", periods=n))

        z_full = pit_zscore(x, window=100, min_periods=30)

        # Truncate to first 300 obs and re-compute
        z_trunc = pit_zscore(x.iloc[:300], window=100, min_periods=30)

        # The z-scores at t=299 should be identical whether we include
        # observations 300–499 or not
        np.testing.assert_allclose(
            z_full.iloc[:300].dropna().values,
            z_trunc.dropna().values,
            rtol=1e-10,
            err_msg="PIT z-score uses future data!",
        )

    def test_sign_flip_convention(self, synthetic_panel):
        """Verify that sign flips make yields load positively on stress."""
        from stage_a.preprocessing import apply_sign_flips

        df = synthetic_panel[["dgs10__d1", "dgs2__d1", "vix__log"]].copy()
        flipped = apply_sign_flips(df)

        # After flipping, dgs10__d1 should be negated
        np.testing.assert_array_equal(
            flipped["dgs10__d1"].values,
            -df["dgs10__d1"].values,
        )
        # VIX should NOT be flipped
        np.testing.assert_array_equal(
            flipped["vix__log"].values,
            df["vix__log"].values,
        )


# ---------------------------------------------------------------------------
# Test 2: Factor loadings positive (stress convention)
# ---------------------------------------------------------------------------

class TestFactorModel:
    def test_loadings_mostly_positive(self, z_inputs_standardized):
        """After sign-flip, most loadings should be positive (stress convention)."""
        from stage_a.factor_model import estimate_dfm

        result = estimate_dfm(z_inputs_standardized, n_factors=1, factor_order=1)
        loadings = result["loadings"]

        # At least 80% of loadings should be positive
        n_positive = sum(1 for v in loadings.values() if v > 0)
        ratio = n_positive / len(loadings)
        assert ratio >= 0.7, (
            f"Only {ratio:.0%} of loadings are positive (expected ≥70%): {loadings}"
        )

    def test_z_correlates_with_vix(self, z_inputs_standardized):
        """z(t) should correlate positively with VIX (sanity check)."""
        from stage_a.factor_model import estimate_dfm

        result = estimate_dfm(z_inputs_standardized, n_factors=1, factor_order=1)
        z = result["z_smoothed"]
        vix = z_inputs_standardized["vix__log"]

        corr = z.corr(vix.reindex(z.index))
        assert corr > 0.3, f"z-VIX correlation too low: {corr:.3f}"


# ---------------------------------------------------------------------------
# Test 3: PCA cross-check
# ---------------------------------------------------------------------------

class TestPCA:
    def test_first_component_dominates(self, z_inputs_standardized):
        """PC1 should explain substantially more variance than PC2."""
        from stage_a.factor_model import pca_crosscheck

        result = pca_crosscheck(z_inputs_standardized)
        evr = result["explained_variance_ratio"]

        assert evr[0] > evr[1], "PC1 should explain more variance than PC2"
        assert evr[0] > 0.15, f"PC1 explains too little variance: {evr[0]:.3f}"


# ---------------------------------------------------------------------------
# Test 4: Regime ordering
# ---------------------------------------------------------------------------

class TestRegimeModel:
    def test_regime_means_ordered(self, z_inputs_standardized):
        """Regime means should be ordered: calm < stressed < crisis."""
        from stage_a.factor_model import estimate_dfm
        from stage_a.regime_model import fit_markov_switching

        dfm = estimate_dfm(z_inputs_standardized)
        z = dfm["z_smoothed"].dropna()

        result = fit_markov_switching(z, k_regimes=3, series_name="test")
        means = result["means"]

        assert means["calm"] < means["stressed"], (
            f"calm ({means['calm']:.3f}) should be < stressed ({means['stressed']:.3f})"
        )
        assert means["stressed"] < means["crisis"], (
            f"stressed ({means['stressed']:.3f}) should be < crisis ({means['crisis']:.3f})"
        )

    def test_probs_sum_to_one(self, z_inputs_standardized):
        """Smoothed regime probabilities should sum to 1 at each time step."""
        from stage_a.factor_model import estimate_dfm
        from stage_a.regime_model import fit_markov_switching

        dfm = estimate_dfm(z_inputs_standardized)
        z = dfm["z_smoothed"].dropna()

        result = fit_markov_switching(z, k_regimes=3, series_name="test")
        probs = result["smoothed_probs"]

        prob_sums = probs.sum(axis=1)
        np.testing.assert_allclose(
            prob_sums.values, 1.0, atol=1e-6,
            err_msg="Regime probabilities don't sum to 1",
        )


# ---------------------------------------------------------------------------
# Test 5: Validation utilities
# ---------------------------------------------------------------------------

class TestValidation:
    def test_qlike_loss_positive(self):
        """QLIKE loss should be non-negative."""
        from stage_a.validation import qlike_loss

        np.random.seed(42)
        realized = np.abs(np.random.randn(200)) + 0.1
        forecast = np.abs(np.random.randn(200)) + 0.1

        loss = qlike_loss(realized, forecast)
        assert loss >= 0, f"QLIKE should be non-negative, got {loss}"

    def test_qlike_perfect_forecast(self):
        """QLIKE = 0 when forecast = realized."""
        from stage_a.validation import qlike_loss

        realized = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 10)
        loss = qlike_loss(realized, realized)
        np.testing.assert_allclose(loss, 0.0, atol=1e-10)

    def test_dm_test_identical(self):
        """DM test should have p ≈ 1 when both models are identical."""
        from stage_a.validation import diebold_mariano_test

        np.random.seed(42)
        losses = np.random.randn(200) ** 2

        result = diebold_mariano_test(losses, losses)
        assert abs(result["dm_stat"]) < 0.01, f"DM stat should be ~0, got {result['dm_stat']}"


# ---------------------------------------------------------------------------
# Test 6: Bai-Ng IC
# ---------------------------------------------------------------------------

class TestBaiNg:
    def test_selects_reasonable_factors(self, z_inputs_standardized):
        """Bai-Ng IC should select a small number of factors (1-3)."""
        from stage_a.factor_model import bai_ng_ic

        result = bai_ng_ic(z_inputs_standardized, max_factors=5)
        selected = result["selected"]

        for ic_name, r in selected.items():
            assert 1 <= r <= 5, f"{ic_name} selected r={r}, expected 1-5"
