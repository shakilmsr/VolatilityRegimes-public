"""Point-in-time utilities.

pit_zscore is the ONE standardization code path Models A and B must use at
train time - the cached panels store raw + transformed only, never scaled
values, so no full-sample moment can leak into a forecast.
"""
from __future__ import annotations

import pandas as pd


def pit_zscore(x: pd.Series | pd.DataFrame, window: int = 252,
               min_periods: int = 60, mode: str = "rolling",
               include_current: bool = True):
    """Z-score using only information available at each timestamp.

    mode='rolling'  : moments over the trailing `window` observations.
    mode='expanding': moments over all observations up to t.
    include_current=False excludes the observation at t itself from the
    moments (strictly-past scaling).
    """
    if mode not in {"rolling", "expanding"}:
        raise ValueError("mode must be 'rolling' or 'expanding'")
    src = x.shift(1) if not include_current else x
    if mode == "rolling":
        mu = src.rolling(window, min_periods=min_periods).mean()
        sd = src.rolling(window, min_periods=min_periods).std()
    else:
        mu = src.expanding(min_periods=min_periods).mean()
        sd = src.expanding(min_periods=min_periods).std()
    return (x - mu) / sd


def shift_business_days(idx: pd.DatetimeIndex, lag_bdays: int) -> pd.DatetimeIndex:
    """Availability shift: reference date -> first date the value is public."""
    if lag_bdays <= 0:
        return idx
    return idx + pd.offsets.BDay(lag_bdays)


def asof_join(target_index: pd.DatetimeIndex, s: pd.Series,
              lag_bdays: int = 0, tolerance_days: int | None = None) -> tuple:
    """Join a (possibly lower-frequency, possibly release-lagged) series onto a
    target grid using only observations publicly available at each grid date.

    Returns (values, ref_dates): the joined value and the reference date of the
    observation each value came from (for the __ref companion column).
    """
    avail = pd.DataFrame({
        "avail": shift_business_days(s.index, lag_bdays),
        "value": s.values,
        "ref": s.index,
    }).dropna(subset=["value"]).sort_values("avail")
    grid = pd.DataFrame({"date": target_index}).sort_values("date")
    tol = pd.Timedelta(days=tolerance_days) if tolerance_days else None
    merged = pd.merge_asof(grid, avail, left_on="date", right_on="avail",
                           tolerance=tol, direction="backward")
    values = pd.Series(merged["value"].values, index=target_index, dtype=float)
    refs = pd.Series(merged["ref"].values, index=target_index)
    return values, refs
