"""Deterministic per-series transforms + stationarity reporting.

Transforms are computed on the PANEL grid after alignment/aggregation, so
'diff' means one panel period (daily panel: 1 trading day; monthly panel:
1 month). The raw column is always retained; standardization is NEVER baked
in here - models call pipeline.pit.pit_zscore at train time.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

SUFFIX = {
    "level": None,
    "log": "__log",
    "diff": "__d1",
    "log_diff": "__dlog",
    "pct_change": "__ret",
}


def apply_transform(raw: pd.Series, kind: str) -> pd.Series | None:
    """Return the transformed series (or None for 'level')."""
    if kind == "level":
        return None
    if kind == "log":
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.log(raw.where(raw > 0))
    elif kind == "diff":
        out = raw.diff()
    elif kind == "log_diff":
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.log(raw.where(raw > 0)).diff()
    elif kind == "pct_change":
        out = raw.pct_change(fill_method=None)
    else:
        raise ValueError(f"unknown transform '{kind}'")
    return out.astype(float)


def transformed_column(col_id: str, kind: str) -> str:
    sfx = SUFFIX[kind]
    return col_id if sfx is None else f"{col_id}{sfx}"


def stationarity_report(panel: pd.DataFrame, columns: list) -> pd.DataFrame:
    """ADF + KPSS per column. Requires statsmodels (lazy import); a column with
    too few observations is reported, not skipped silently."""
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = []
    for col in columns:
        x = panel[col].dropna()
        rec = {"column": col, "n_obs": len(x)}
        if len(x) < 50:
            rec.update({"adf_p": np.nan, "kpss_p": np.nan,
                        "verdict": "insufficient data"})
            rows.append(rec)
            continue
        try:
            adf_p = adfuller(x, autolag="AIC")[1]
        except Exception as e:  # noqa: BLE001
            adf_p, rec["adf_error"] = np.nan, str(e)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            try:
                kpss_p = kpss(x, regression="c", nlags="auto")[1]
            except Exception as e:  # noqa: BLE001
                kpss_p, rec["kpss_error"] = np.nan, str(e)
        # ADF H0 = unit root; KPSS H0 = stationary
        if np.isnan(adf_p) or np.isnan(kpss_p):
            verdict = "test failed"
        elif adf_p < 0.05 and kpss_p > 0.05:
            verdict = "stationary"
        elif adf_p >= 0.05 and kpss_p <= 0.05:
            verdict = "NON-STATIONARY"
        else:
            verdict = "ambiguous"
        rec.update({"adf_p": adf_p, "kpss_p": kpss_p, "verdict": verdict})
        rows.append(rec)
    return pd.DataFrame(rows).set_index("column")
