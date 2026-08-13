"""Alignment rules: master calendar, ffill limit, gap logging, weekly as-of
join with publication lag, monthly aggregation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline import align


def test_master_calendar_is_spx_trading_days(pipeline):
    cal = align.master_daily_calendar(pipeline._raw["spx"], "2004-01-02", "2006-12-29")
    assert pd.Timestamp("2004-11-25") not in cal  # synthetic holiday excluded
    assert cal.is_monotonic_increasing and cal.is_unique


def test_daily_panel_ffill_and_gaps(pipeline):
    panel, report = pipeline.build("daily", write=False)
    yld_raw = pipeline._raw["yld"]
    # 1-bday hole gets forward-filled with the previous value
    one_day_hole = yld_raw.index[550]
    assert not np.isnan(panel.loc[one_day_hole, "yld"])
    assert panel.loc[one_day_hole, "yld"] == yld_raw.iloc[549]
    # 5-bday hole: first 2 days filled, remainder stays NaN and is logged
    hole = yld_raw.index[400:405]
    assert not np.isnan(panel.loc[hole[0], "yld"])
    assert not np.isnan(panel.loc[hole[1], "yld"])
    assert np.isnan(panel.loc[hole[2], "yld"])
    assert any(g["series"] == "yld" for g in pipeline.gap_log)


def test_no_backfill_before_series_start(pipeline):
    panel, _ = pipeline.build("daily", write=False)
    # rv5 needs a 5-obs window; its first panel dates must not be back-filled
    assert panel["rv5"].first_valid_index() >= panel.index[0]
    first_spx = pipeline._raw["spx"].first_valid_index()
    assert panel["spx"].first_valid_index() >= first_spx


def test_weekly_series_respects_publication_lag(pipeline):
    panel, _ = pipeline.build("daily", write=False)
    wk_raw = pipeline._raw["wk"].dropna()
    lag = 5  # per mini registry
    for t in panel.index[::97]:
        avail = wk_raw.index + pd.offsets.BDay(lag)
        allowed = wk_raw[avail <= t]
        got = panel.loc[t, "wk"]
        if len(allowed) == 0 or (t - allowed.index[-1]).days > 14:
            assert np.isnan(got)
        else:
            assert got == allowed.iloc[-1], f"look-ahead at {t}"
    # companion __ref column exists and never exceeds the panel date
    refs = pd.to_datetime(panel["wk__ref"].dropna())
    assert (refs <= refs.index).all()


def test_monthly_aggregation_rules(pipeline):
    monthly, _ = pipeline.build("monthly", write=False)
    daily_spx = pipeline._raw["spx"]
    # 'last' = last valid obs of the month
    m = pd.Timestamp("2005-06-30")
    in_month = daily_spx[daily_spx.index.to_period("M") == m.to_period("M")]
    assert monthly.loc[m, "spx"] == in_month.dropna().iloc[-1]
    # 'mean' for rv5
    rv5 = pipeline._raw["rv5"]
    in_month_rv = rv5[rv5.index.to_period("M") == m.to_period("M")]
    assert monthly.loc[m, "rv5"] == pytest.approx(in_month_rv.mean())


def test_monthly_macro_release_lag(pipeline):
    monthly, _ = pipeline.build("monthly", write=False)
    macro = pipeline._raw["macro_m"].dropna()
    # at month-end t, the May reference value (released ~21bd later, late June)
    # should be the newest available; June's own value must NOT be present yet
    t = pd.Timestamp("2005-06-30")
    ref = pd.Timestamp(monthly.loc[t, "macro_m__ref"])
    assert ref == pd.Timestamp("2005-05-31")
    assert monthly.loc[t, "macro_m"] == macro.loc["2005-05-31"]


def test_transform_columns_present(pipeline):
    daily, _ = pipeline.build("daily", write=False)
    assert "spx__dlog" in daily.columns
    assert "yld__d1" in daily.columns
    assert "rv5__log" in daily.columns
    assert "wk" in daily.columns and "wk__log" not in daily.columns  # level
    # transformed = declared function of raw, on the panel grid
    x = np.log(daily["spx"]).diff()
    pd.testing.assert_series_equal(daily["spx__dlog"], x, check_names=False)
