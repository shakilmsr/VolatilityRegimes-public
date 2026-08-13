"""Stage A Validation — OOS evaluation, loss functions, DM tests, Brier, events.

This module implements the validation deliverables specified in Prompt A:
  1. Vol-forecast loss: QLIKE and MSE vs. realized variance, DM tests
  2. Regime quality: event overlays, lead/lag, Brier score, false-positive rate
  3. Stability: sub-sample parameter drift
  4. Signal decay: in-sample vs. OOS QLIKE comparison
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def qlike_loss(realized: np.ndarray, forecast: np.ndarray) -> float:
    """QLIKE loss: E[σ²/h - log(σ²/h) - 1].

    Robust to the noisy variance proxy (Patton 2011).
    """
    ratio = realized / forecast
    valid = np.isfinite(ratio) & (ratio > 0) & (forecast > 0)
    if valid.sum() < 10:
        return np.nan
    r = ratio[valid]
    return float(np.mean(r - np.log(r) - 1))


def mse_loss(realized: np.ndarray, forecast: np.ndarray) -> float:
    """Mean squared error of variance forecasts."""
    valid = np.isfinite(realized) & np.isfinite(forecast)
    if valid.sum() < 10:
        return np.nan
    return float(np.mean((realized[valid] - forecast[valid]) ** 2))


def diebold_mariano_test(
    loss1: np.ndarray,
    loss2: np.ndarray,
    h: int = 1,
) -> Dict[str, float]:
    """Diebold-Mariano test for equal predictive accuracy.

    H0: E[d_t] = 0 where d_t = L(e1_t) - L(e2_t).
    Negative DM stat → model 1 is better.

    Uses Newey-West HAC standard errors with bandwidth h-1.
    """
    d = loss1 - loss2
    valid = np.isfinite(d)
    d = d[valid]
    n = len(d)
    if n < 20:
        return {"dm_stat": np.nan, "p_value": np.nan, "n": n}

    d_bar = np.mean(d)

    # Newey-West variance with bandwidth h-1
    gamma_0 = np.mean((d - d_bar) ** 2)
    nw_var = gamma_0
    for k in range(1, h):
        gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        weight = 1 - k / h
        nw_var += 2 * weight * gamma_k

    nw_var = max(nw_var, 1e-10)  # floor
    dm_stat = d_bar / np.sqrt(nw_var / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {"dm_stat": float(dm_stat), "p_value": float(p_value), "n": n}


# ---------------------------------------------------------------------------
# Random-walk volatility benchmark
# ---------------------------------------------------------------------------

def rw_vol_forecast(returns: pd.Series, h: int = 1) -> pd.Series:
    """Random-walk volatility benchmark: σ²_{t+h|t} = r²_t.

    For h > 1, use the trailing h-day average squared return.
    """
    r2 = (returns * 100) ** 2  # percent squared, consistent with GARCH output
    if h == 1:
        return r2.shift(1)  # yesterday's squared return
    else:
        return r2.rolling(h).mean().shift(1)


# ---------------------------------------------------------------------------
# Vol-forecast evaluation
# ---------------------------------------------------------------------------

def evaluate_vol_forecasts(
    oos_forecasts: Dict[int, pd.DataFrame],
    returns: pd.Series,
    model_name: str = "",
) -> Dict[str, Any]:
    """Evaluate OOS variance forecasts against RW benchmark.

    Returns loss metrics and DM test results for each horizon.
    """
    eval_results = {}

    for h, df in oos_forecasts.items():
        if df.empty:
            continue

        forecast = df["forecast_var"].values
        realized = df["realized_var"].values

        # Losses for the model
        model_qlike = qlike_loss(realized, forecast)
        model_mse = mse_loss(realized, forecast)

        # RW benchmark
        rw = rw_vol_forecast(returns, h)
        rw_aligned = rw.reindex(df.index).values

        rw_qlike = qlike_loss(realized, rw_aligned)
        rw_mse = mse_loss(realized, rw_aligned)

        # DM tests (model vs RW)
        model_qlike_losses = realized / forecast - np.log(realized / forecast) - 1
        rw_qlike_losses = realized / rw_aligned - np.log(realized / rw_aligned) - 1

        valid = np.isfinite(model_qlike_losses) & np.isfinite(rw_qlike_losses)
        dm_qlike = diebold_mariano_test(
            model_qlike_losses[valid], rw_qlike_losses[valid], h=max(h, 1),
        )

        model_mse_losses = (realized - forecast) ** 2
        rw_mse_losses = (realized - rw_aligned) ** 2
        valid_mse = np.isfinite(model_mse_losses) & np.isfinite(rw_mse_losses)
        dm_mse = diebold_mariano_test(
            model_mse_losses[valid_mse], rw_mse_losses[valid_mse], h=max(h, 1),
        )

        eval_results[h] = {
            "model_QLIKE": model_qlike,
            "model_MSE": model_mse,
            "RW_QLIKE": rw_qlike,
            "RW_MSE": rw_mse,
            "DM_QLIKE": dm_qlike,
            "DM_MSE": dm_mse,
            "n_forecasts": len(df),
            "beats_RW_QLIKE": model_qlike < rw_qlike if np.isfinite(model_qlike) and np.isfinite(rw_qlike) else None,
        }

        logger.info(
            "h=%d: %s QLIKE=%.4f (RW=%.4f), DM_stat=%.3f (p=%.4f), beats_RW=%s",
            h, model_name, model_qlike, rw_qlike,
            dm_qlike["dm_stat"], dm_qlike["p_value"],
            eval_results[h]["beats_RW_QLIKE"],
        )

    return eval_results


# ---------------------------------------------------------------------------
# Regime quality: event overlay, Brier, false-positive rate
# ---------------------------------------------------------------------------

def event_overlay(
    smoothed_probs: pd.DataFrame,
    crisis_col: str = "crisis",
    events: List[Tuple[str, str]] = cfg.CRISIS_EVENTS,
    window_days: int = 60,
) -> List[Dict[str, Any]]:
    """Overlay crisis probability against dated events.

    For each event, report:
      - P(crisis) at the event date
      - Peak P(crisis) in the ±window_days around the event
      - Lead/lag: how many days before/after the event P(crisis) first > 0.5
    """
    results = []
    for name, date_str in events:
        event_date = pd.Timestamp(date_str)

        # Find nearest available date
        if event_date not in smoothed_probs.index:
            mask = smoothed_probs.index >= event_date
            if mask.any():
                event_date = smoothed_probs.index[mask][0]
            else:
                results.append({"event": name, "date": date_str, "status": "OUT_OF_SAMPLE"})
                continue

        # Window around event
        start = event_date - pd.Timedelta(days=window_days)
        end = event_date + pd.Timedelta(days=window_days)
        window = smoothed_probs.loc[start:end]

        if crisis_col not in window.columns:
            # For 2-state model, use "stressed"
            crisis_col_actual = window.columns[-1]  # highest-stress regime
        else:
            crisis_col_actual = crisis_col

        p_at_event = float(smoothed_probs.loc[event_date, crisis_col_actual]) if event_date in smoothed_probs.index else np.nan
        peak_p = float(window[crisis_col_actual].max()) if len(window) > 0 else np.nan
        peak_date = window[crisis_col_actual].idxmax() if len(window) > 0 else None

        # Lead/lag: first date where P(crisis) > 0.5 relative to event
        above_threshold = window[window[crisis_col_actual] > 0.5]
        if len(above_threshold) > 0:
            first_above = above_threshold.index[0]
            lead_lag_days = (first_above - event_date).days
        else:
            lead_lag_days = None

        results.append({
            "event": name,
            "date": date_str,
            "P_crisis_at_event": p_at_event,
            "peak_P_crisis": peak_p,
            "peak_date": str(peak_date.date()) if peak_date is not None else None,
            "lead_lag_days": lead_lag_days,
            "status": "OK",
        })

        logger.info(
            "Event %s: P(crisis)=%.3f at event, peak=%.3f, lead/lag=%s days",
            name, p_at_event, peak_p,
            lead_lag_days if lead_lag_days is not None else "never>0.5",
        )

    return results


def brier_score(
    crisis_probs: pd.Series,
    spx_returns: pd.Series,
    threshold_drawdown: float = 0.20,
    horizon_days: int = 22,
) -> Dict[str, float]:
    """Brier score of the crisis probability.

    Binary outcome: did a cumulative drawdown >= threshold occur within
    `horizon_days` of each date?

    Returns Brier score and climatological base rate for comparison.
    """
    # Compute forward-looking cumulative log return over horizon_days.
    # spx_returns is already in log-return form; no need for np.log(1+...).
    cum_h = spx_returns.rolling(horizon_days).sum().shift(-horizon_days)
    # Binary outcome: cumulative drop exceeds the threshold
    crisis_occurred = (cum_h < np.log(1 - threshold_drawdown)).astype(float)

    # Align
    common = crisis_probs.index.intersection(crisis_occurred.dropna().index)
    p = crisis_probs.loc[common].values
    y = crisis_occurred.loc[common].values

    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]

    if len(p) < 50:
        return {"brier_score": np.nan, "base_rate": np.nan, "n": len(p)}

    bs = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    # Climatological Brier score (always predict the base rate)
    bs_clim = float(base_rate * (1 - base_rate))

    brier_skill = 1 - bs / bs_clim if bs_clim > 0 else np.nan

    logger.info(
        "Brier score: %.4f (climatological: %.4f, skill: %.4f, base_rate: %.4f, n=%d)",
        bs, bs_clim, brier_skill, base_rate, len(p),
    )

    return {
        "brier_score": bs,
        "brier_climatological": bs_clim,
        "brier_skill_score": brier_skill,
        "base_rate": base_rate,
        "n": int(len(p)),
    }


def false_positive_rate(
    regime_labels: pd.Series,
    spx_returns: pd.Series,
    crisis_label: str = "crisis",
    stress_threshold: float = -0.02,
    window: int = 5,
) -> Dict[str, float]:
    """False-positive rate: fraction of 'crisis' calls where the market
    did NOT drop by more than stress_threshold in the next `window` days."""
    fwd_ret = spx_returns.rolling(window).sum().shift(-window)

    common = regime_labels.index.intersection(fwd_ret.dropna().index)
    labels = regime_labels.loc[common]
    fwd = fwd_ret.loc[common]

    crisis_calls = labels == crisis_label
    n_crisis = int(crisis_calls.sum())
    if n_crisis == 0:
        return {"fpr": np.nan, "n_crisis_calls": 0}

    # False positive: called crisis but no significant drop
    no_drop = fwd.loc[crisis_calls] > stress_threshold
    fpr = float(no_drop.sum()) / n_crisis

    logger.info(
        "False positive rate: %.3f (%d crisis calls, %d false positives)",
        fpr, n_crisis, int(no_drop.sum()),
    )

    return {"fpr": fpr, "n_crisis_calls": n_crisis, "n_false_positive": int(no_drop.sum())}


# ---------------------------------------------------------------------------
# Sub-sample stability
# ---------------------------------------------------------------------------

def subsample_stability(
    z_inputs: pd.DataFrame,
    z_smoothed: pd.Series,
    fit_dfm_func,
    fit_ms_func,
    split_date: str = cfg.STABILITY_SPLIT,
) -> Dict[str, Any]:
    """Re-estimate on pre/post sub-samples and report parameter drift.

    Parameters
    ----------
    z_inputs : DataFrame
        The standardized input panel.
    z_smoothed : pd.Series
        Full-sample z(t) for comparison.
    fit_dfm_func : callable
        factor_model.estimate_dfm
    fit_ms_func : callable
        regime_model.fit_markov_switching
    split_date : str
        Date to split the sample.

    Returns
    -------
    dict with pre/post loadings, AR coefficients, transition matrices.
    """
    split = pd.Timestamp(split_date)
    pre = z_inputs.loc[:split]
    post = z_inputs.loc[split:]

    results = {"split_date": split_date}

    # DFM sub-samples
    for label, subset in [("pre", pre), ("post", post)]:
        try:
            dfm_result = fit_dfm_func(subset)
            z_sub = dfm_result["z_smoothed"]
            results[f"dfm_{label}"] = {
                "loadings": dfm_result["loadings"],
                "ar_coeff": dfm_result["ar_coeff"],
                "variance_explained": dfm_result["variance_explained"],
                "n_obs": len(subset),
            }

            # MS on sub-sample z
            try:
                ms_result = fit_ms_func(z_sub, k_regimes=3, series_name=f"z_{label}")
                results[f"ms_{label}"] = {
                    "transition_matrix": ms_result["transition_matrix"].tolist(),
                    "means": ms_result["means"],
                    "variances": ms_result["variances"],
                    "durations": ms_result["durations"],
                }
            except Exception as e:
                logger.warning("MS sub-sample %s failed: %s", label, e)
                results[f"ms_{label}"] = {"error": str(e)}

        except Exception as e:
            logger.warning("DFM sub-sample %s failed: %s", label, e)
            results[f"dfm_{label}"] = {"error": str(e)}

    # Loading drift
    if "loadings" in results.get("dfm_pre", {}) and "loadings" in results.get("dfm_post", {}):
        pre_loadings = results["dfm_pre"]["loadings"]
        post_loadings = results["dfm_post"]["loadings"]
        common = set(pre_loadings) & set(post_loadings)
        drift = {
            col: {
                "pre": pre_loadings[col],
                "post": post_loadings[col],
                "change": post_loadings[col] - pre_loadings[col],
            }
            for col in common
        }
        results["loading_drift"] = drift
        logger.info("Loading drift (pre→post %s):", split_date)
        for col, d in sorted(drift.items(), key=lambda x: -abs(x[1]["change"])):
            logger.info("  %s: %.4f → %.4f (Δ=%+.4f)", col, d["pre"], d["post"], d["change"])

    return results


# ---------------------------------------------------------------------------
# Signal decay (in-sample vs OOS QLIKE)
# ---------------------------------------------------------------------------

def signal_decay_report(
    in_sample_qlike: float,
    oos_qlike: float,
) -> Dict[str, float]:
    """Compare in-sample vs OOS QLIKE to quantify signal decay (Lucas critique)."""
    decay = oos_qlike / in_sample_qlike - 1 if in_sample_qlike > 0 else np.nan
    return {
        "in_sample_QLIKE": in_sample_qlike,
        "oos_QLIKE": oos_qlike,
        "decay_pct": decay * 100 if np.isfinite(decay) else np.nan,
        "interpretation": (
            "Signal shows minimal decay" if abs(decay) < 0.1 else
            "Moderate signal decay — OOS is notably worse" if decay > 0 else
            "OOS is better than in-sample (possible in short samples)"
        ) if np.isfinite(decay) else "Cannot compute",
    }
