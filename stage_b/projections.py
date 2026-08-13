"""Projections from the Pricing Kernel.

1. Regime-conditional sign flips in the uncertainty-rate relationship.
2. Wealth variance decomposition (cash-flow vs discount-rate).
"""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def test_regime_sign_flip(daily_merged: pd.DataFrame) -> Dict[str, dict]:
    """Test if cov(z, Delta_rate) flips sign across regimes.
    
    Flight-to-quality means higher z (stress) -> lower safe rates, higher risky rates.
    But this might only hold in certain regimes (e.g., the 'crisis' or 'stressed' regime).
    
    Parameters
    ----------
    daily_merged : pd.DataFrame
        Daily panel containing yields (dgs3mo, dgs10, etc.), z(t), and regime labels.
        
    Returns
    -------
    dict
        Covariances and correlations across regimes.
    """
    out = {}
    
    # Identify the risk-free proxy (e.g., dgs3mo or dgs10) and risky proxy (e.g., ig_oas or hy_oas if available, else just use equity return proxy)
    # We will look at dgs10 (safe yield)
    safe_col = "dgs10"
    
    # For risky, if credit spreads aren't available for the full sample, we can use 
    # the yield + spread, or just look at dgs10__d1 vs spx__dlog (risky return).
    # Wait, the prompt says "show cov(z, \Delta r_f) and cov(z, \Delta risky-yield) have opposite signs"
    # We have hy_oas and ig_oas, but they are sparsely populated. Let's use BAA10Y if we had it, but we don't.
    # What about dgs2 vs dgs10? No.
    # Let's check if hy_oas is in columns.
    # Prefer credit-spread changes (hy_oas, ig_oas) as risky-yield proxy;
    # fall back to negative equity return with honest label.
    risky_col = None
    risky_label = None
    for candidate in ["hy_oas", "ig_oas"]:
        if candidate in daily_merged.columns and daily_merged[candidate].notna().sum() > 250:
            risky_col = candidate
            risky_label = candidate
            break

    # The yields in the daily panel might be differenced (dgs10__d1).
    # We need differences of levels for the covariance test.
    if safe_col in daily_merged.columns:
        d_safe = daily_merged[safe_col].diff()
    elif "dgs10__d1" in daily_merged.columns:
        d_safe = daily_merged["dgs10__d1"]
    else:
        return {"error": "Safe yield column not found"}

    d_z = daily_merged["z"].diff()

    # Risky yield changes
    if risky_col is not None:
        d_risky = daily_merged[risky_col].diff()
    elif "spx" in daily_merged.columns:
        # Fallback: negative equity log return as risky-yield proxy
        d_risky = -np.log(daily_merged["spx"] / daily_merged["spx"].shift(1))
        risky_label = "neg_spx_logret (proxy)"
    else:
        d_risky = None
        risky_label = None

    regime_col = "regime_label"
    if regime_col not in daily_merged.columns:
        return {"error": "Regime labels not found"}

    regimes = daily_merged[regime_col].dropna().unique()
    out["_risky_proxy"] = risky_label  # record what was used

    for r in regimes:
        mask = (daily_merged[regime_col] == r)

        valid_safe = (mask & d_safe.notna() & d_z.notna())
        cov_safe = float(np.cov(d_z[valid_safe], d_safe[valid_safe])[0, 1]) if valid_safe.sum() > 10 else np.nan

        res = {"cov_z_dSafe": cov_safe}

        if d_risky is not None:
            valid_risky = (mask & d_risky.notna() & d_z.notna())
            if valid_risky.sum() > 10:
                res["cov_z_dRisky"] = float(np.cov(d_z[valid_risky], d_risky[valid_risky])[0, 1])

        out[r] = res

    return out


def decompose_wealth_variance(monthly_df: pd.DataFrame) -> Dict[str, float]:
    """Decompose wealth variance into cash-flow vs discount-rate channels.
    
    Uses a VAR(1) on [r_t, Delta d_t, dp_t, z_t]' (Campbell-Shiller).
    r_t = equity log return
    Delta d_t = log dividend growth
    dp_t = log dividend-price ratio
    
    Returns
    -------
    dict
        Fractions of variance driven by CF vs DR.
    """
    req_cols = ["spx", "shiller_d", "z"] # spx is log_diff return in monthly panel, wait no.
    # In DATA_DICTIONARY, 'spx' is log_diff (return). 'shiller_d' is log_diff (dividend growth).
    # Wait, 'spx' is log_diff in monthly? "S&P 500 price index close ... log_diff". Yes.
    # But we need dp_t (dividend price ratio). 
    # To get dp_t, we need the raw price and dividend, or we can approximate it.
    # We can reconstruct log price from spx log returns, and log div from shiller_d log growth.
    # Let's just use the fact that dp_t \approx dp_{t-1} + r_t - \Delta d_t
    
    if not all(c in monthly_df.columns for c in ["spx", "shiller_d", "z"]):
        return {"error": "Missing required columns for VAR"}
        
    # spx and shiller_d are in raw levels in the panel.
    r = np.log(monthly_df["spx"] / monthly_df["spx"].shift(1))
    dd = np.log(monthly_df["shiller_d"] / monthly_df["shiller_d"].shift(1))
    dp = np.log(monthly_df["shiller_d"] / monthly_df["spx"])
    z = monthly_df["z"]
    
    df_var = pd.DataFrame({"r": r, "dd": dd, "dp": dp, "z": z}).dropna()
    if len(df_var) < 60:
        return {"error": "Not enough data for VAR"}
        
    # Estimate VAR(1)
    Y = df_var.values
    Y_t = Y[1:]
    Y_t1 = Y[:-1]
    
    # Demean
    Y_t = Y_t - Y_t.mean(axis=0)
    Y_t1 = Y_t1 - Y_t1.mean(axis=0)
    
    try:
        Phi = np.linalg.lstsq(Y_t1, Y_t, rcond=None)[0].T # (4, 4)
    except np.linalg.LinAlgError:
        return {"error": "VAR estimation failed"}
        
    # Discount factor rho = 1 / (1 + exp(mean(dp))) -> typically ~0.96 annualized, ~0.99 monthly
    rho = 0.99
    
    # Basis vectors
    e_r = np.array([1, 0, 0, 0])
    e_dd = np.array([0, 1, 0, 0])
    e_dp = np.array([0, 0, 1, 0])
    
    try:
        I_rho_Phi_inv = np.linalg.inv(np.eye(4) - rho * Phi)
    except np.linalg.LinAlgError:
        return {"error": "VAR companion matrix not invertible"}
        
    # DR variance fraction: Cov(dp, E[sum rho^j r]) / Var(dp)
    # CF variance fraction: Cov(dp, E[sum rho^j dd]) / Var(dp)
    
    # E_t \sum rho^j r_{t+1+j} = e_r' Phi (I - rho Phi)^-1 Y_t
    DR_multiplier = e_r @ Phi @ I_rho_Phi_inv
    CF_multiplier = e_dd @ Phi @ I_rho_Phi_inv
    
    # Covariances with dp_t = e_dp' Y_t
    Cov_Y = np.cov(Y_t.T)
    var_dp = e_dp @ Cov_Y @ e_dp
    
    cov_dp_DR = DR_multiplier @ Cov_Y @ e_dp
    cov_dp_CF = CF_multiplier @ Cov_Y @ e_dp
    
    frac_DR = cov_dp_DR / var_dp
    frac_CF = cov_dp_CF / var_dp
    
    # Campbell-Shiller: dp = Σρʲr − ΣρʲΔd  →  frac_DR − frac_CF ≈ 1
    return {
        "fraction_discount_rate": float(frac_DR),
        "fraction_cash_flow": float(frac_CF),
        "unexplained": float(1.0 - (frac_DR - frac_CF)),
        "n_obs": len(df_var)
    }
