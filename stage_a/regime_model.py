"""Stage A Model 2 — Markov-Switching Regime Model.

Fits a Hamilton (1989) Markov-switching model on z(t) (and separately on
S&P returns) with 2 and 3 states, state-dependent mean and variance:

    z(t) | s(t)=k  ~ N(μ_k, σ²_k),   P(s(t)=j | s(t-1)=i) = p_ij

Regime labels are assigned by ordering μ_k (lowest → calm, highest → crisis).
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as cfg

logger = logging.getLogger(__name__)


def fit_markov_switching(
    series: pd.Series,
    k_regimes: int,
    series_name: str = "z",
) -> Dict[str, Any]:
    """Fit a Markov-switching model with state-dependent mean and variance.

    Parameters
    ----------
    series : pd.Series
        The time series to model (z(t) or S&P returns).
    k_regimes : int
        Number of regimes (2 or 3).
    series_name : str
        Label for logging.

    Returns
    -------
    dict with keys:
        transition_matrix : np.ndarray (k×k)
        means : dict — {regime_label: μ_k}
        variances : dict — {regime_label: σ²_k}
        durations : dict — {regime_label: expected duration}
        smoothed_probs : pd.DataFrame — columns = regime labels
        regime_labels : pd.Series — hard classification
        bic : float
        aic : float
        log_likelihood : float
        model : the fitted result object
    """
    import statsmodels.api as sm

    # Drop NaN
    y = series.dropna()
    if len(y) < 100:
        raise ValueError(f"Too few observations ({len(y)}) for {k_regimes}-state MS model")

    labels = cfg.REGIME_LABELS[k_regimes]

    logger.info(
        "Fitting %d-state Markov-switching on %s: %d observations",
        k_regimes, series_name, len(y),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.tsa.MarkovRegression(
            y,
            k_regimes=k_regimes,
            trend="c",           # constant (state-dependent mean)
            switching_variance=True,
        )
        try:
            result = model.fit(maxiter=500, disp=False)
        except Exception as e:
            logger.warning("MS fit failed with default: %s. Retrying with search_reps.", e)
            result = model.fit(
                maxiter=500, disp=False,
                search_reps=20, search_iter=30,
            )

    # Extract parameters
    # Means and variances per regime
    raw_means = {}
    raw_variances = {}
    for k in range(k_regimes):
        param_name_const = f"const[{k}]"
        if param_name_const in result.params.index:
            raw_means[k] = float(result.params[param_name_const])

        param_name_var = f"sigma2[{k}]"
        if param_name_var in result.params.index:
            raw_variances[k] = float(result.params[param_name_var])

    # Order regimes by mean: lowest mean → calm, highest → crisis
    sorted_regimes = sorted(raw_means.keys(), key=lambda k: raw_means[k])
    regime_map = {old: new for new, old in enumerate(sorted_regimes)}

    means = {labels[regime_map[k]]: raw_means[k] for k in sorted_regimes}
    variances = {labels[regime_map[k]]: raw_variances.get(k, np.nan) for k in sorted_regimes}

    # Transition matrix (reordered)
    # Try to extract from named parameters first
    raw_transition = np.zeros((k_regimes, k_regimes))
    for i in range(k_regimes):
        for j in range(k_regimes):
            param_name = f"p[{i}->{j}]"
            if param_name in result.params.index:
                raw_transition[i, j] = result.params[param_name]

    # If params not found by name, use the regime_transition attribute
    if raw_transition.sum() < 0.5:
        rt = result.regime_transition.copy()
        # statsmodels may return (k, k) or (k, k, nobs); take last slice if 3-D
        if rt.ndim == 3:
            rt = rt[:, :, -1]
        # statsmodels stores this as columns = regime at t-1, rows = regime at t
        # so rt[j, i] = P(s_t=j | s_{t-1}=i)
        # We want transition_matrix[i, j] = P(s_t=j | s_{t-1}=i)
        raw_transition = rt.T

    # Reorder transition matrix
    reorder = [sorted_regimes[i] for i in range(k_regimes)]
    transition_matrix = np.zeros((k_regimes, k_regimes))
    for i_new in range(k_regimes):
        for j_new in range(k_regimes):
            i_old = reorder[i_new]
            j_old = reorder[j_new]
            transition_matrix[i_new, j_new] = raw_transition[i_old, j_old]

    # Expected durations: 1 / (1 - p_ii)
    durations = {}
    for i, label in enumerate(labels):
        p_ii = transition_matrix[i, i]
        dur = 1.0 / (1.0 - p_ii) if p_ii < 1.0 else np.inf
        durations[label] = dur

    # Smoothed probabilities (reordered)
    raw_smoothed = result.smoothed_marginal_probabilities
    smoothed_probs = pd.DataFrame(index=y.index)
    for i_new, label in enumerate(labels):
        i_old = reorder[i_new]
        smoothed_probs[label] = raw_smoothed.iloc[:, i_old].values

    # Hard regime labels (argmax of smoothed prob)
    regime_labels = smoothed_probs.idxmax(axis=1)
    regime_labels.name = "regime"

    # Crisis-onset hazard: P(transition into crisis from non-crisis)
    crisis_onset_hazard = {}
    if k_regimes == 3:
        crisis_idx = labels.index("crisis")
        for i, label in enumerate(labels):
            if label != "crisis":
                crisis_onset_hazard[f"{label}->crisis"] = float(
                    transition_matrix[i, crisis_idx]
                )

    out = {
        "transition_matrix": transition_matrix,
        "means": means,
        "variances": variances,
        "durations": durations,
        "smoothed_probs": smoothed_probs,
        "regime_labels": regime_labels,
        "crisis_onset_hazard": crisis_onset_hazard,
        "bic": float(result.bic),
        "aic": float(result.aic),
        "log_likelihood": float(result.llf),
        "k_regimes": k_regimes,
        "labels": labels,
        "model": result,
    }

    logger.info("MS(%d) on %s: BIC=%.1f, AIC=%.1f", k_regimes, series_name, result.bic, result.aic)
    for label in labels:
        logger.info(
            "  %s: μ=%+.4f, σ²=%.4f, E[duration]=%.1f days",
            label, means[label], variances.get(label, np.nan), durations[label],
        )
    logger.info("  Transition matrix:\n%s", np.array2string(transition_matrix, precision=4))

    return out


def fit_all_regimes(
    z_smoothed: pd.Series,
    spx_returns: pd.Series,
) -> Dict[str, Any]:
    """Fit 2-state and 3-state MS models on z(t) and S&P returns.

    Returns
    -------
    dict with all fitted models, BIC comparison, recommended model.
    """
    results = {}

    # Fit on z(t)
    for k in cfg.REGIME_STATES:
        key = f"z_{k}state"
        try:
            results[key] = fit_markov_switching(z_smoothed, k, series_name=f"z(t)")
        except Exception as e:
            logger.error("Failed to fit %d-state MS on z(t): %s", k, e)
            results[key] = {"error": str(e)}

    # Fit on S&P returns (cross-check)
    for k in cfg.REGIME_STATES:
        key = f"spx_{k}state"
        try:
            results[key] = fit_markov_switching(spx_returns, k, series_name="S&P returns")
        except Exception as e:
            logger.error("Failed to fit %d-state MS on S&P: %s", k, e)
            results[key] = {"error": str(e)}

    # BIC comparison for z-based models
    z_bics = {}
    for k in cfg.REGIME_STATES:
        key = f"z_{k}state"
        if "bic" in results.get(key, {}):
            z_bics[k] = results[key]["bic"]

    if z_bics:
        best_k = min(z_bics, key=z_bics.get)
        results["bic_comparison"] = z_bics
        results["bic_selected"] = best_k
        logger.info(
            "BIC selects %d-state model on z(t): %s",
            best_k, {k: f"{v:.1f}" for k, v in z_bics.items()},
        )

    # Primary model (per spec: 3-state preferred, but override if 2-state wins BIC by large margin)
    primary_key = f"z_{cfg.PRIMARY_N_STATES}state"
    results["primary_model_key"] = primary_key

    return results


def build_regime_probs_df(
    regime_result: Dict[str, Any],
) -> pd.DataFrame:
    """Build the regime_probs.csv output from a fitted MS result."""
    probs = regime_result["smoothed_probs"].copy()
    probs["regime_label"] = regime_result["regime_labels"]
    probs.index.name = "date"
    return probs
