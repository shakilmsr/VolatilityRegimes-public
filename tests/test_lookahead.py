"""The anti-look-ahead gate: an as-of slice of the panel must be identical to
a panel rebuilt with data truncated at that date, and no release-lagged value
may appear before its release date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tests.conftest import make_pipeline


def test_truncated_rebuild_equals_slice_daily(mini_registry, raw_data, tmp_path):
    """Rebuild the daily panel as if 'today' were 2005-06-30: every value in
    the truncated build must equal the full build's slice. Any difference
    means future information leaked into the past."""
    cutoff = "2005-06-30"
    full = make_pipeline(mini_registry, raw_data, tmp_path / "full")
    panel_full, _ = full.build("daily", write=False)

    truncated_raw = {k: v.loc[:cutoff] for k, v in raw_data.items()}
    trunc = make_pipeline(mini_registry, truncated_raw, tmp_path / "trunc")
    panel_trunc, _ = trunc.build("daily", end=cutoff, write=False)

    sliced = panel_full.loc[:cutoff]
    assert panel_trunc.index.equals(sliced.index)
    for col in panel_trunc.columns:
        a, b = panel_trunc[col], sliced[col]
        if col.endswith("__ref"):
            assert (a.dropna() == b.dropna()).all(), f"ref mismatch in {col}"
        else:
            assert np.allclose(a, b, equal_nan=True), f"look-ahead leak in {col}"


def test_truncated_rebuild_equals_slice_monthly(mini_registry, raw_data, tmp_path):
    cutoff = "2005-06-30"
    full = make_pipeline(mini_registry, raw_data, tmp_path / "full")
    panel_full, _ = full.build("monthly", write=False)

    truncated_raw = {k: v.loc[:cutoff] for k, v in raw_data.items()}
    trunc = make_pipeline(mini_registry, truncated_raw, tmp_path / "trunc")
    panel_trunc, _ = trunc.build("monthly", end=cutoff, write=False)

    sliced = panel_full.loc[:cutoff]
    assert panel_trunc.index.equals(sliced.index)
    for col in panel_trunc.columns:
        a, b = panel_trunc[col], sliced[col]
        if col.endswith("__ref"):
            assert (a.dropna() == b.dropna()).all(), f"ref mismatch in {col}"
        else:
            assert np.allclose(a, b, equal_nan=True), f"look-ahead leak in {col}"


def test_lagged_value_never_visible_before_release(pipeline):
    """Direct check: for every row, the reference date of a release-lagged
    series must be at least its publication lag behind the panel date."""
    monthly, _ = pipeline.build("monthly", write=False)
    refs = pd.to_datetime(monthly["macro_m__ref"].dropna())
    for t, ref in refs.items():
        release = ref + pd.offsets.BDay(21)
        assert release <= t, (f"macro_m value referenced {ref} visible at {t}, "
                              f"before release {release}")


def test_pit_zscore_uses_no_future_data():
    from pipeline.pit import pit_zscore
    idx = pd.date_range("2020-01-01", periods=300, freq="D")
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0, 1, 300), index=idx)
    z_full = pit_zscore(x, window=60, min_periods=30)
    # perturb the FUTURE: z-scores up to t must not change
    x2 = x.copy()
    x2.iloc[200:] += 100.0
    z_trunc = pit_zscore(x2, window=60, min_periods=30)
    pd.testing.assert_series_equal(z_full.iloc[:200], z_trunc.iloc[:200])
