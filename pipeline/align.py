"""Panel assembly: master calendar, joins, aggregation, transforms.

Rules (documented in DATA_DICTIONARY.md):
- Master daily calendar = S&P 500 trading days (actual NYSE sessions from the
  spx series itself), clipped to [start, end].
- Daily-native series: reindexed to the calendar; gaps forward-filled at most
  2 business days; longer gaps stay NaN and are logged. No back-fill, ever.
- Weekly-native series on the daily grid: as-of join of the last PUBLICLY
  AVAILABLE observation (reference date + publication lag), max staleness 14
  calendar days; a companion '<id>__ref' column records the reference date.
- Monthly grid = calendar month-ends; only months fully covered by the raw
  daily data are included (no partial final month).
- Daily -> monthly aggregation: 'last' = last valid obs in the month,
  'mean' = mean of obs in the month, computed from cleaned raw series.
- Monthly/quarterly-native series: as-of join on availability, with '__ref'.
- Release-lagged series are CURRENT-vintage values shifted to their release
  date - not true ALFRED vintages (tagged in the dictionary).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pit import asof_join
from .transforms import apply_transform, transformed_column

ASOF_TOLERANCE_DAYS = {"weekly": 14, "monthly": 45, "quarterly": 200}


def master_daily_calendar(spx_raw: pd.Series, start: str, end: str) -> pd.DatetimeIndex:
    cal = spx_raw.dropna().index
    cal = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    return pd.DatetimeIndex(cal, name="date")


def clean_raw(spec, s: pd.Series, log: list) -> pd.Series:
    """Apply sanity bounds; quarantine (NaN + log) violations, never drop rows."""
    s = s.astype(float)
    if spec.bounds is None:
        return s
    lo, hi = spec.bounds
    bad = s.notna() & ((s < lo) | (s > hi))
    if bad.any():
        for dt, v in s[bad].items():
            log.append({"series": spec.id, "date": str(dt.date()), "value": v,
                        "bounds": f"[{lo},{hi}]"})
        s = s.mask(bad)
    return s


def gap_report(spec, s: pd.Series, filled: pd.Series) -> list:
    """Log gaps longer than the 2-day ffill limit (left as NaN)."""
    out = []
    isna = filled.isna() & (filled.index >= s.first_valid_index()) \
        if s.first_valid_index() is not None else filled.isna()
    if isna.any():
        grp = (isna != isna.shift()).cumsum()
        for _, seg in filled[isna].groupby(grp[isna]):
            out.append({"series": spec.id, "gap_start": str(seg.index[0].date()),
                        "gap_end": str(seg.index[-1].date()), "length": len(seg)})
    return out


def join_daily(spec, s: pd.Series, cal: pd.DatetimeIndex):
    """Join one cleaned raw series onto the daily calendar.

    Returns (values, ref_dates_or_None, gap_log)."""
    if spec.native_frequency == "daily":
        if spec.publication_lag_bdays > 0:
            vals, refs = asof_join(cal, s.dropna(), spec.publication_lag_bdays,
                                   tolerance_days=7)
            return vals, refs, []
        on_cal = s.reindex(cal)
        filled = on_cal.ffill(limit=2)
        # never fill before the series exists
        fv = s.first_valid_index()
        if fv is not None:
            filled[filled.index < fv] = np.nan
        gaps = gap_report(spec, s, filled)
        return filled, None, gaps
    tol = ASOF_TOLERANCE_DAYS[spec.native_frequency]
    vals, refs = asof_join(cal, s.dropna(), spec.publication_lag_bdays, tol)
    return vals, refs, []


def month_end_grid(raw_daily_max: pd.Timestamp, start: str, end: str) -> pd.DatetimeIndex:
    """Calendar month-ends; drop any month the raw daily data does not fully
    cover (deterministic: month-end must be <= last raw daily observation)."""
    grid = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="ME")
    grid = grid[grid <= raw_daily_max]
    return pd.DatetimeIndex(grid, name="date")


def aggregate_daily_to_monthly(spec, s: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Aggregate a cleaned raw daily/weekly series to calendar months."""
    s = s.dropna()
    g = s.groupby(s.index.to_period("M"))
    agg = g.last() if spec.monthly_agg == "last" else g.mean()
    agg.index = agg.index.to_timestamp("M")
    # weekly series values inside month m are public by month-end m + lag;
    # for lag <= ~5bd the month-end convention holds for 'last' of prior weeks,
    # except the final week: shift weekly 'last' availability conservatively.
    if spec.native_frequency == "weekly" and spec.publication_lag_bdays > 0:
        vals, _ = asof_join(grid, agg, lag_bdays=spec.publication_lag_bdays,
                            tolerance_days=45)
        return vals
    return agg.reindex(grid)


def add_transform_columns(panel: pd.DataFrame, specs: list) -> pd.DataFrame:
    cols = {}
    for spec in specs:
        base_cols = [c for c in panel.columns
                     if c == spec.id or (spec.multi and c.startswith(spec.id + "_")
                                         and not c.endswith("__ref"))]
        for c in base_cols:
            t = apply_transform(panel[c], spec.transform)
            if t is not None:
                cols[transformed_column(c, spec.transform)] = t
    if cols:
        panel = pd.concat([panel, pd.DataFrame(cols, index=panel.index)], axis=1)
    return panel
