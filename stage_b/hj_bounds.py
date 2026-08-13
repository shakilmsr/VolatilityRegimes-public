"""Hansen-Jagannathan Bounds calculation.

Computes the minimum volatility of the SDF required to price a cross-section
of test assets (the maximal Sharpe ratio of the test assets).
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_hj_bound(
    returns: pd.DataFrame, 
    risk_free: pd.Series
) -> Tuple[float, np.ndarray]:
    """Compute the Hansen-Jagannathan bound (max Sharpe ratio).

    Parameters
    ----------
    returns : pd.DataFrame
        Matrix of test asset gross or net returns (if net, must be same units as rf).
    risk_free : pd.Series
        Risk-free rate.

    Returns
    -------
    max_sr : float
        The maximal Sharpe ratio (which equals min sigma(M)/E[M]).
    weights : np.ndarray
        The tangency portfolio weights.
    """
    # Align and drop NaNs
    df = returns.join(risk_free, how="inner").dropna()
    if len(df) < returns.shape[1] + 10:
        logger.warning("Insufficient data for HJ bound: %d obs vs %d assets", len(df), returns.shape[1])
        return np.nan, np.array([])
    
    rf = df[risk_free.name]
    R = df.drop(columns=[risk_free.name])
    
    # Ensure inputs are decimals, not percentages. 
    # French data is often in percent. We assume it's percent if mean > 0.1
    # Actually, let's just divide by 100 if mean > 0.1 as a heuristic, or assume
    # caller pre-scaled. Let's assume caller pre-scaled to decimals.
    
    # Compute excess returns
    R_e = R.sub(rf, axis=0)
    
    mu_e = R_e.mean().values
    Sigma = R_e.cov().values
    
    try:
        inv_Sigma = np.linalg.pinv(Sigma)
        # Max squared Sharpe ratio = mu_e' * Sigma^-1 * mu_e
        sr_sq = mu_e.T @ inv_Sigma @ mu_e
        max_sr = np.sqrt(max(sr_sq, 0.0))
        
        # Tangency portfolio weights (unscaled)
        weights = inv_Sigma @ mu_e
        weights = weights / np.sum(np.abs(weights)) # L1 normalize for interpretability
        
        return max_sr, weights
    except np.linalg.LinAlgError:
        logger.error("HJ Bound: Covariance matrix inversion failed.")
        return np.nan, np.array([])


def compute_rolling_hj_bound(
    returns: pd.DataFrame, 
    risk_free: pd.Series, 
    window: int = 120
) -> pd.Series:
    """Compute rolling HJ bound through time.
    
    Parameters
    ----------
    returns : pd.DataFrame
    risk_free : pd.Series
    window : int
        Rolling window size in months (default 120 = 10 years).
        
    Returns
    -------
    pd.Series
        Time series of rolling maximal Sharpe ratios.
    """
    df = returns.join(risk_free, how="inner").dropna()
    rf = df[risk_free.name]
    R = df.drop(columns=[risk_free.name])
    R_e = R.sub(rf, axis=0)
    
    times = []
    bounds = []
    
    for i in range(window, len(df)):
        window_data = R_e.iloc[i-window:i]
        mu = window_data.mean().values
        cov = window_data.cov().values
        
        try:
            inv_cov = np.linalg.pinv(cov)
            sr_sq = mu.T @ inv_cov @ mu
            bounds.append(np.sqrt(max(sr_sq, 0.0)))
        except np.linalg.LinAlgError:
            bounds.append(np.nan)
        times.append(window_data.index[-1])
        
    return pd.Series(bounds, index=times, name="hj_bound")
