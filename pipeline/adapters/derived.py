"""Derivation functions for registry entries with source: derived.

Daily-stage derivations receive raw daily input Series (native grid) and
return a daily Series. Monthly-stage derivations receive the assembled
monthly panel columns and return a monthly Series.

These formulas are the single code path for these quantities - Models A and B
must import from here (or read the panel) rather than re-implement them, per
the train/serve-parity rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def realized_vol(inputs: dict, window: int) -> pd.Series:
    """Annualized realized vol (percent) of log returns of a price series."""
    px = inputs_first(inputs).dropna()
    r = np.log(px).diff()
    return r.rolling(window, min_periods=window).std() * np.sqrt(TRADING_DAYS) * 100.0


def yield_vol_bp(inputs: dict, window: int) -> pd.Series:
    """Annualized realized vol (bp) of daily changes of a yield in percent."""
    y = inputs_first(inputs).dropna()
    d_bp = y.diff() * 100.0
    return d_bp.rolling(window, min_periods=window).std() * np.sqrt(TRADING_DAYS)


def bond_return_from_yield(inputs: dict, maturity_years: int = 10) -> pd.Series:
    """Monthly total-return proxy for a constant-maturity par bond.

    r_m = y_{t-1}/12 - MD_{t-1} * (y_t - y_{t-1}), percent per month.
    MD = (1/y) * (1 - (1 + y/2)^(-2n)) - modified duration of a par bond with
    semiannual coupons (yield y in decimal). Ignores convexity and roll-down.
    """
    y = inputs_first(inputs) / 100.0  # decimal
    n2 = 2 * maturity_years
    md = (1.0 / y) * (1.0 - (1.0 + y / 2.0) ** (-n2))
    y_prev, md_prev = y.shift(1), md.shift(1)
    ret = y_prev / 12.0 - md_prev * (y - y_prev)
    return ret * 100.0


def total_return_from_price_div(inputs: dict) -> pd.Series:
    """Monthly total return (percent): (P_t + D_t/12) / P_{t-1} - 1.

    P = month-end price level, D = trailing 12m dividend rate (same units as P).
    """
    px = inputs["spx"] if "spx" in inputs else inputs_first(inputs)
    d = inputs["shiller_d"] if "shiller_d" in inputs else list(inputs.values())[1]
    tr = (px + d / 12.0) / px.shift(1) - 1.0
    return tr * 100.0


def inputs_first(inputs: dict) -> pd.Series:
    return next(iter(inputs.values()))


DERIVATIONS = {
    "realized_vol": realized_vol,
    "yield_vol_bp": yield_vol_bp,
    "bond_return_from_yield": bond_return_from_yield,
    "total_return_from_price_div": total_return_from_price_div,
}


def compute(derivation: str, inputs: dict, params: dict) -> pd.Series:
    if derivation not in DERIVATIONS:
        raise KeyError(f"unknown derivation '{derivation}'")
    out = DERIVATIONS[derivation](inputs, **params)
    return out.astype(float)
