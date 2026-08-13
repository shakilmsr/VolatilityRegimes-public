"""Shared fixtures: a synthetic mini-registry + synthetic raw data injected
straight into the Pipeline (no network anywhere in the test suite)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.registry import load_registry  # noqa: E402

MINI_REGISTRY = """
defaults:
  daily_panel_start: "2004-01-02"
  monthly_panel_start: "2004-01-31"
  fetch_start: "2003-01-01"

series:
  - id: spx
    source: yahoo
    source_ticker: "^GSPC"
    native_frequency: daily
    category: equity
    units: pts
    transform: log_diff
    monthly_agg: last
    panels: [daily, monthly]
    bounds: [1, 100000]
    expected_start: "2004-01-02"
    min_coverage: 0.9

  - id: yld
    source: fred
    source_ticker: YLD
    native_frequency: daily
    category: rates
    units: percent
    transform: diff
    monthly_agg: last
    panels: [daily, monthly]
    bounds: [-2, 25]
    expected_start: "2004-01-02"
    min_coverage: 0.5

  - id: wk
    source: fred
    source_ticker: WK
    native_frequency: weekly
    category: vol
    units: index
    transform: level
    monthly_agg: last
    panels: [daily, monthly]
    revised: true
    publication_lag_bdays: 5
    bounds: [-10, 10]
    expected_start: "2004-01-02"
    min_coverage: 0.5

  - id: macro_m
    source: fred
    source_ticker: MACRO
    native_frequency: monthly
    category: macro
    units: bn
    transform: log_diff
    monthly_agg: none
    panels: [monthly]
    revised: true
    publication_lag_bdays: 21
    bounds: [0, 100000]
    expected_start: "2004-01-31"
    min_coverage: 0.5

  - id: rv5
    source: derived
    derivation: realized_vol
    inputs: [spx]
    params: {window: 5}
    derive_stage: daily
    native_frequency: daily
    category: vol
    units: pct ann
    transform: log
    monthly_agg: mean
    panels: [daily, monthly]
    bounds: [0.01, 500]
    expected_start: "2004-01-02"
    min_coverage: 0.5
"""


@pytest.fixture()
def mini_registry(tmp_path):
    p = tmp_path / "registry.yaml"
    p.write_text(MINI_REGISTRY, encoding="utf-8")
    return load_registry(p)


def synthetic_raw(seed: int = 7) -> dict:
    """Deterministic synthetic raw series on realistic grids, 2003-2006."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2003-01-02", "2006-12-29")
    # drop some fake holidays so the calendar is not pure bdate_range
    holidays = {pd.Timestamp(d) for d in
                ["2003-07-04", "2004-11-25", "2005-12-26", "2006-01-02"]}
    cal = pd.DatetimeIndex([d for d in bdays if d not in holidays])

    spx = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(cal)))),
                    index=cal, name="spx")
    yld = pd.Series(4 + np.cumsum(rng.normal(0, 0.03, len(cal))).clip(-3, 3),
                    index=cal, name="yld")
    # yld has a known 5-bday hole and a 1-bday hole (inside the 2004+ panel window)
    yld.iloc[400:405] = np.nan
    yld.iloc[550] = np.nan
    fridays = pd.date_range("2003-01-03", "2006-12-29", freq="W-FRI")
    wk = pd.Series(rng.normal(0, 1, len(fridays)), index=fridays, name="wk")
    months = pd.date_range("2003-01-31", "2006-12-31", freq="ME")
    macro = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.002, 0.003, len(months)))),
                      index=months, name="macro_m")
    return {"spx": spx, "yld": yld, "wk": wk, "macro_m": macro}


@pytest.fixture()
def raw_data():
    return synthetic_raw()


def make_pipeline(mini_registry, raw, tmp_path):
    """Build a Pipeline with synthetic raw data injected (no fetching)."""
    from pipeline.align import clean_raw
    from pipeline.orchestrate import Pipeline

    pipe = Pipeline(mini_registry, data_dir=tmp_path / "data")
    for sid in ("spx", "yld", "wk", "macro_m"):
        spec = mini_registry.get(sid)
        pipe._raw[sid] = clean_raw(spec, raw[sid], pipe.quarantine_log)
        pipe.fetch_meta[sid] = {"rows": int(raw[sid].notna().sum()),
                                "fetch_utc": "test"}
    pipe._compute_derived_daily()
    return pipe


@pytest.fixture()
def pipeline(mini_registry, raw_data, tmp_path):
    return make_pipeline(mini_registry, raw_data, tmp_path)
