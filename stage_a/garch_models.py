"""Stage A Model 3 — GARCH-family conditional-volatility models.

Estimates GARCH(1,1), GJR-GARCH, EGARCH on S&P 500 daily log returns
and 10y yield daily changes.  Then tests GARCH-X (adding z(t) as an
exogenous regressor in the variance equation).

Uses the `arch` package for all GARCH estimation.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as cfg

logger = logging.getLogger(__name__)


def _fit_single_garch(
    returns: pd.Series,
    vol_model: str = "GARCH",
    p: int = cfg.GARCH_P,
    q: int = cfg.GARCH_Q,
    x: Optional[pd.Series] = None,
    model_label: str = "",
) -> Dict[str, Any]:
    """Fit a single GARCH-type model.

    Parameters
    ----------
    returns : pd.Series
        Return series (daily log returns or yield changes).
    vol_model : str
        "GARCH", "GJR-GARCH", or "EGARCH".
    p, q : int
        GARCH order.
    x : pd.Series, optional
        Exogenous regressor for GARCH-X (z(t)).
    model_label : str
        Label for logging.

    Returns
    -------
    dict with model parameters, persistence, etc.
    """
    from arch import arch_model
    from arch.univariate import ARX, ConstantMean, GARCH, EGARCH, Normal

    y = returns.dropna() * 100  # arch expects percent returns

    # Map model names to arch package conventions
    arch_vol_map = {
        "GARCH": "GARCH",
        "GJR-GARCH": "GARCH",   # with o=1 for the leverage term
        "EGARCH": "EGARCH",
    }
    arch_vol = arch_vol_map.get(vol_model, "GARCH")

    # GJR-GARCH uses the 'o' parameter for the asymmetric term
    o = 1 if vol_model == "GJR-GARCH" else 0

    if x is not None:
        # --- Variance-equation test (the spec's actual question) -----------
        # The arch package has no native GARCHX class for exogenous variance
        # regressors.  We approximate: fit a base GARCH, then regress
        # log(σ²_t) on lagged z_{t-1} to test whether z carries information
        # about conditional variance beyond the GARCH dynamics.
        x_aligned = x.reindex(y.index).dropna()
        common = y.index.intersection(x_aligned.index)
        y_common = y.loc[common]

        # 1. Fit base GARCH (no exogenous)
        base_kwargs = {
            "vol": arch_vol, "p": p, "q": q,
            "mean": "Constant", "dist": "normal",
        }
        if vol_model == "GJR-GARCH":
            base_kwargs["o"] = o
        am_base = arch_model(y_common, **base_kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                base_result = am_base.fit(disp="off", show_warning=False)
            except Exception as e:
                logger.warning("%s base fit failed: %s", model_label, e)
                return {"error": str(e), "model_label": model_label}

        # 2. Variance regression: log(σ²_t) ~ α + π·z_{t-1}
        log_cv2 = np.log(base_result.conditional_volatility ** 2)
        z_lagged = x_aligned.loc[common].shift(1)
        valid = log_cv2.notna() & z_lagged.notna()
        log_cv2_v = log_cv2[valid].values
        z_lag_v = z_lagged[valid].values

        if len(z_lag_v) > 30:
            X_reg = np.column_stack([np.ones(len(z_lag_v)), z_lag_v])
            beta_hat = np.linalg.lstsq(X_reg, log_cv2_v, rcond=None)[0]
            resid_reg = log_cv2_v - X_reg @ beta_hat
            ss_res = np.sum(resid_reg ** 2)
            ss_tot = np.sum((log_cv2_v - log_cv2_v.mean()) ** 2)
            r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            n_reg = len(z_lag_v)
            se_beta = np.sqrt(ss_res / (n_reg - 2) / np.sum((z_lag_v - z_lag_v.mean()) ** 2))
            t_stat = beta_hat[1] / se_beta if se_beta > 0 else np.nan
        else:
            beta_hat = np.array([np.nan, np.nan])
            r_squared = np.nan
            t_stat = np.nan

        var_reg_info = {
            "z_coeff": float(beta_hat[1]),
            "z_tstat": float(t_stat),
            "r_squared": float(r_squared),
        }

        # 3. Also fit ARX (z in mean equation) — honestly labeled
        x_df = pd.DataFrame({"z": x_aligned.loc[common].values}, index=common)
        am = ARX(y_common, x=x_df, lags=0)
        if vol_model == "EGARCH":
            am.volatility = EGARCH(p=p, q=q)
        else:
            am.volatility = GARCH(p=p, o=o, q=q)
        am.distribution = Normal()
    else:
        var_reg_info = None
        kwargs = {
            "vol": arch_vol,
            "p": p,
            "q": q,
            "mean": "Constant",
            "dist": "normal",
        }
        if vol_model == "GJR-GARCH":
            kwargs["o"] = o
        am = arch_model(y, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = am.fit(disp="off", show_warning=False)
        except Exception as e:
            logger.warning("%s fit failed: %s", model_label, e)
            return {"error": str(e), "model_label": model_label}

    # Extract parameters
    params = result.params.to_dict()
    cond_vol = result.conditional_volatility
    resid = result.resid

    # Persistence: α + β (for GARCH/GJR); for EGARCH it's β
    if vol_model in ("GARCH", "GJR-GARCH"):
        alpha = params.get("alpha[1]", 0)
        beta = params.get("beta[1]", 0)
        gamma = params.get("gamma[1]", 0) if vol_model == "GJR-GARCH" else 0
        persistence = alpha + beta + 0.5 * gamma
    elif vol_model == "EGARCH":
        beta = params.get("beta[1]", 0)
        persistence = abs(beta)
    else:
        persistence = np.nan

    # Label honestly: if z was in the mean equation, say so
    if x is not None:
        actual_label = (model_label or f"{vol_model}({p},{q})") + " [ARX-mean + var-regression]"
    else:
        actual_label = model_label or f"{vol_model}({p},{q})"

    out = {
        "model_label": actual_label,
        "vol_model": vol_model,
        "params": params,
        "persistence": persistence,
        "log_likelihood": float(result.loglikelihood),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "conditional_volatility": cond_vol,
        "residuals": resid,
        "result": result,
        "nobs": int(result.nobs),
    }

    # Attach variance-equation regression results when available
    if var_reg_info is not None:
        out["variance_regression"] = var_reg_info
        logger.info(
            "%s variance-eq regression: z_coeff=%.4f, t=%.2f, R²=%.4f",
            model_label, var_reg_info["z_coeff"],
            var_reg_info["z_tstat"], var_reg_info["r_squared"],
        )

    logger.info(
        "%s: persistence=%.4f, AIC=%.1f, BIC=%.1f, nobs=%d",
        out["model_label"], persistence, result.aic, result.bic, result.nobs,
    )
    for k, v in params.items():
        logger.info("  %s = %.6f", k, v)

    return out


def fit_garch_suite(
    spx_returns: pd.Series,
    dgs10_changes: pd.Series,
    z_smoothed: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Fit the full GARCH suite: GARCH, GJR-GARCH, EGARCH (± X) on both series.

    Returns
    -------
    dict with all fitted models keyed by descriptive names.
    """
    results = {}

    for series, series_name in [
        (spx_returns, "SPX"),
        (dgs10_changes, "DGS10"),
    ]:
        for vol_model in cfg.GARCH_MODELS:
            key = f"{series_name}_{vol_model}"
            label = f"{vol_model}({cfg.GARCH_P},{cfg.GARCH_Q}) on {series_name}"
            results[key] = _fit_single_garch(
                series, vol_model=vol_model, model_label=label,
            )

            # GARCH-X variant (with z(t) as exogenous)
            if z_smoothed is not None:
                key_x = f"{series_name}_{vol_model}_X"
                label_x = f"{vol_model}-X({cfg.GARCH_P},{cfg.GARCH_Q}) on {series_name}"
                results[key_x] = _fit_single_garch(
                    series, vol_model=vol_model, x=z_smoothed, model_label=label_x,
                )

    # Summary table
    summary_rows = []
    for key, res in results.items():
        if "error" not in res:
            summary_rows.append({
                "model": res["model_label"],
                "persistence": res["persistence"],
                "AIC": res["aic"],
                "BIC": res["bic"],
                "nobs": res["nobs"],
            })
    if summary_rows:
        summary = pd.DataFrame(summary_rows).set_index("model")
        results["summary_table"] = summary
        logger.info("GARCH suite summary:\n%s", summary.to_string())

    return results


def produce_oos_forecasts(
    returns: pd.Series,
    vol_model: str,
    z_smoothed: Optional[pd.Series],
    horizons: List[int] = cfg.FORECAST_HORIZONS,
    initial_train: int = cfg.OOS_INITIAL_TRAIN_YEARS * 252,
    refit_every: int = cfg.OOS_REFIT_EVERY,
) -> Dict[str, pd.DataFrame]:
    """Produce rolling/expanding OOS variance forecasts for given horizons.

    Uses an expanding-window refit scheme: train on [0, t], forecast
    h-steps ahead, re-estimate every `refit_every` observations.

    Returns
    -------
    dict of {h: DataFrame with columns [date, forecast_var, realized_var]}
    """
    from arch import arch_model

    y = returns.dropna() * 100  # percent

    if len(y) <= initial_train:
        logger.warning("Not enough data for OOS forecasts: %d <= %d", len(y), initial_train)
        return {}

    arch_vol_map = {
        "GARCH": "GARCH",
        "GJR-GARCH": "GARCH",
        "EGARCH": "EGARCH",
    }
    arch_vol = arch_vol_map.get(vol_model, "GARCH")
    o = 1 if vol_model == "GJR-GARCH" else 0

    forecast_results = {h: [] for h in horizons}
    last_fit_idx = initial_train
    result = None

    for t in range(initial_train, len(y)):
        # Refit if needed
        if result is None or (t - last_fit_idx) >= refit_every:
            train = y.iloc[:t]
            kwargs = {
                "vol": arch_vol,
                "p": cfg.GARCH_P,
                "q": cfg.GARCH_Q,
                "mean": "Constant",
                "dist": "normal",
            }
            if vol_model == "GJR-GARCH":
                kwargs["o"] = o
            am = arch_model(train, **kwargs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    result = am.fit(disp="off", show_warning=False, last_obs=t)
                    last_fit_idx = t
                except Exception:
                    continue

        # Forecast from t
        for h in horizons:
            if t + h <= len(y):
                try:
                    fcast = result.forecast(horizon=h, start=t - 1, reindex=False)
                    forecast_var = fcast.variance.iloc[-1, -1]  # h-step variance
                except Exception:
                    forecast_var = np.nan

                # Realized variance: sum of squared returns over [t, t+h)
                realized_window = y.iloc[t:t + h]
                realized_var = float((realized_window ** 2).mean())

                forecast_results[h].append({
                    "date": y.index[t],
                    "forecast_var": forecast_var,
                    "realized_var": realized_var,
                })

    out = {}
    for h in horizons:
        if forecast_results[h]:
            out[h] = pd.DataFrame(forecast_results[h]).set_index("date")

    logger.info(
        "OOS forecasts produced: %s",
        {h: len(df) for h, df in out.items()},
    )
    return out
