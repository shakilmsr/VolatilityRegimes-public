"""Stage A Model 1 — Dynamic Factor Model + PCA cross-check + Bai-Ng IC.

Extracts a single latent uncertainty factor z(t) from the standardized
panel of risk gauges using a state-space dynamic factor model:

    y(t) = Λ z(t) + ε(t),   ε ~ N(0, R)     (observation)
    z(t) = φ z(t-1) + η(t), η ~ N(0, Q)     (state, AR(1))

Primary estimator: statsmodels DynamicFactor (Kalman + MLE).
Cross-check: static PCA and Bai-Ng information criteria.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config as cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model 1: Dynamic Factor Model
# ---------------------------------------------------------------------------

def estimate_dfm(
    z_inputs: pd.DataFrame,
    n_factors: int = cfg.N_FACTORS,
    factor_order: int = cfg.FACTOR_AR_ORDER,
) -> Dict[str, Any]:
    """Estimate a dynamic factor model via statsmodels state-space MLE.

    Parameters
    ----------
    z_inputs : DataFrame
        PIT z-scored input panel (may contain NaN — the Kalman filter handles it).
    n_factors : int
        Number of latent factors.
    factor_order : int
        AR order of the factor dynamics.

    Returns
    -------
    dict with keys:
        z_smoothed : pd.Series — smoothed latent factor
        loadings : dict — {series_name: loading}
        ar_coeff : float — φ (AR(1) coefficient)
        obs_noise : dict — {series_name: σ²_ε}
        state_var : float — Q (state innovation variance)
        log_likelihood : float
        aic, bic : float
        variance_explained : float — fraction of total variance explained
        model : the fitted statsmodels result object
    """
    import statsmodels.api as sm

    # Drop columns that are entirely NaN
    valid_cols = z_inputs.columns[z_inputs.notna().any()]
    data = z_inputs[valid_cols].copy()

    logger.info(
        "Estimating DFM: %d series × %d obs, %d factor(s), AR(%d)",
        len(valid_cols), len(data), n_factors, factor_order,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.tsa.DynamicFactor(
            data,
            k_factors=n_factors,
            factor_order=factor_order,
        )
        # Use method='powell' first for robustness, then refine with LBFGS
        try:
            result = model.fit(method="powell", maxiter=500, disp=False)
            result = model.fit(
                start_params=result.params,
                method="lbfgs", maxiter=500, disp=False,
            )
        except Exception as e:
            logger.warning("Powell+LBFGS failed (%s), trying EM init...", e)
            result = model.fit(method="em", maxiter=100, disp=False)
            result = model.fit(
                start_params=result.params,
                method="lbfgs", maxiter=500, disp=False,
            )

    # Extract smoothed factor
    smoothed = result.factors.smoothed
    if isinstance(smoothed, np.ndarray):
        # statsmodels returns ndarray of shape (k_factors, nobs)
        if smoothed.ndim == 2:
            z_values = smoothed[0, :] if smoothed.shape[0] < smoothed.shape[1] else smoothed[:, 0]
        else:
            z_values = smoothed
        z_smoothed = pd.Series(z_values, index=data.index, name="z")
    else:
        z_smoothed = smoothed.iloc[:, 0].copy()
        z_smoothed.name = "z"

    # Ensure z is oriented so that higher z = more stress.
    # Convention: z should correlate positively with VIX.
    corr_vix = 1.0  # default: no flip
    if "vix__log" in data.columns:
        vix_aligned = data["vix__log"].reindex(z_smoothed.index)
        valid_mask = z_smoothed.notna() & vix_aligned.notna()
        if valid_mask.sum() > 30:
            corr_vix = float(z_smoothed[valid_mask].corr(vix_aligned[valid_mask]))
        if corr_vix < 0:
            z_smoothed = -z_smoothed
            logger.info("Flipped z orientation (was anti-correlated with VIX)")

    # Extract loadings
    loading_params = {}
    for i, col in enumerate(valid_cols):
        param_name = f"loading.f1.{col}"
        if param_name in result.params.index:
            loading_params[col] = float(result.params[param_name])
        else:
            # Fallback: correlation-based proxy
            col_aligned = data[col].reindex(z_smoothed.index)
            valid_mask = z_smoothed.notna() & col_aligned.notna()
            if valid_mask.sum() > 30:
                loading_params[col] = float(z_smoothed[valid_mask].corr(col_aligned[valid_mask]))
            else:
                loading_params[col] = 0.0

    # Correct loading signs if z was flipped
    if "vix__log" in data.columns and corr_vix < 0:
        loading_params = {k: -v for k, v in loading_params.items()}

    # AR coefficient
    ar_param_name = "L1.f1.f1"
    ar_coeff = float(result.params.get(ar_param_name, np.nan))

    # Observation noise (error variances)
    obs_noise = {}
    for col in valid_cols:
        param_name = f"sigma2.{col}"
        if param_name in result.params.index:
            obs_noise[col] = float(result.params[param_name])

    # State innovation variance
    state_var_name = "sigma2.f1"
    state_var = float(result.params.get(state_var_name, np.nan))

    # Variance explained: 1 - Σ(obs_noise) / Σ(total_var)
    total_var = data.var().sum()
    explained_var = 1.0 - sum(obs_noise.values()) / total_var if total_var > 0 else np.nan

    out = {
        "z_smoothed": z_smoothed,
        "loadings": loading_params,
        "ar_coeff": ar_coeff,
        "obs_noise": obs_noise,
        "state_var": state_var,
        "log_likelihood": float(result.llf),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "variance_explained": explained_var,
        "model": result,
        "columns_used": list(valid_cols),
    }

    logger.info(
        "DFM fitted: AR(1) φ=%.4f, var_explained=%.1f%%, AIC=%.1f, BIC=%.1f",
        ar_coeff, explained_var * 100, result.aic, result.bic,
    )
    for col, lam in sorted(loading_params.items(), key=lambda x: -abs(x[1])):
        logger.info("  Λ[%s] = %+.4f", col, lam)

    return out


# ---------------------------------------------------------------------------
# PCA cross-check
# ---------------------------------------------------------------------------

def pca_crosscheck(
    z_inputs: pd.DataFrame,
    n_components: int = 5,
) -> Dict[str, Any]:
    """Static PCA on the standardized panel for cross-checking the DFM.

    Uses pairwise-complete observations for the correlation matrix to
    handle NaN gracefully.

    Returns
    -------
    dict with keys:
        eigenvalues : array
        explained_variance_ratio : array
        pc1 : pd.Series — first principal component
        loadings_pc1 : dict — {series: loading on PC1}
    """
    # For PCA, we need complete cases or imputation.
    # Use forward-fill + drop remaining NaN (conservative).
    data = z_inputs.ffill().dropna()

    if len(data) < 60:
        logger.warning("PCA: only %d complete rows, results may be unreliable", len(data))

    n_components = min(n_components, len(data.columns), len(data))
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(data.values)

    pc1 = pd.Series(scores[:, 0], index=data.index, name="PC1")

    # Orient PC1 same as z (positive = stress)
    if "vix__log" in data.columns:
        if pc1.corr(data["vix__log"]) < 0:
            pc1 = -pc1

    loadings_pc1 = {
        col: float(pca.components_[0, i])
        for i, col in enumerate(data.columns)
    }

    out = {
        "eigenvalues": pca.singular_values_ ** 2 / (len(data) - 1),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pc1": pc1,
        "loadings_pc1": loadings_pc1,
        "n_obs": len(data),
    }

    logger.info(
        "PCA: top-5 explained variance ratios = %s",
        [f"{v:.3f}" for v in pca.explained_variance_ratio_[:5]],
    )
    return out


# ---------------------------------------------------------------------------
# Bai-Ng information criteria
# ---------------------------------------------------------------------------

def bai_ng_ic(
    z_inputs: pd.DataFrame,
    max_factors: int = cfg.MAX_BAI_NG_FACTORS,
) -> Dict[str, Any]:
    """Bai-Ng (2002) information criteria for selecting the number of factors.

    IC_p1, IC_p2, IC_p3 for r = 1, ..., max_factors.

    Returns
    -------
    dict with keys:
        ic_table : dict of {r: {IC_p1, IC_p2, IC_p3}}
        selected : dict of {IC_p1: r*, IC_p2: r*, IC_p3: r*}
    """
    data = z_inputs.ffill().dropna()
    T, N = data.shape
    X = data.values

    # Demean
    X = X - X.mean(axis=0)

    # Eigendecomposition of (1/T) X'X
    cov = X.T @ X / T
    eigenvalues = np.linalg.eigvalsh(cov)[::-1]  # descending

    ic_table = {}
    for r in range(1, max_factors + 1):
        # Residual variance: V(r) = (1/NT) Σ_{i=r+1}^{N} eigenvalue_i
        # Actually, reconstruct residuals from PCA
        pca = PCA(n_components=r)
        scores = pca.fit_transform(X)
        reconstructed = scores @ pca.components_
        resid = X - reconstructed
        V_r = np.mean(resid ** 2)

        # Penalty terms (Bai-Ng 2002, eq. 9-11)
        C_NT2 = min(N, T)

        p1 = r * (N + T) / (N * T) * np.log(N * T / (N + T))  # IC_p1
        p2 = r * (N + T) / (N * T) * np.log(C_NT2)            # IC_p2
        p3 = r * np.log(C_NT2) / C_NT2                         # IC_p3

        ic_table[r] = {
            "V_r": float(V_r),
            "IC_p1": float(np.log(V_r) + p1),
            "IC_p2": float(np.log(V_r) + p2),
            "IC_p3": float(np.log(V_r) + p3),
        }

    selected = {}
    for ic_name in ["IC_p1", "IC_p2", "IC_p3"]:
        best_r = min(ic_table.keys(), key=lambda r: ic_table[r][ic_name])
        selected[ic_name] = best_r

    logger.info("Bai-Ng IC selected factors: %s", selected)
    for r, vals in ic_table.items():
        logger.info(
            "  r=%d: IC_p1=%.4f  IC_p2=%.4f  IC_p3=%.4f",
            r, vals["IC_p1"], vals["IC_p2"], vals["IC_p3"],
        )

    return {"ic_table": ic_table, "selected": selected, "T": T, "N": N}
