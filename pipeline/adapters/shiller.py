"""Shiller ie_data.xls adapter (S&P composite price, dividends, earnings, CAPE).

Gotcha handled here: the Date column encodes months as year.fraction where
1871.1 means OCTOBER (month 10) and 1871.01 means January - parse via a fixed
2-decimal string, never as a float fraction.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from .base import AdapterError, make_session

URLS = [
    # wsimg (shillerdata.com) mirror is kept current; Yale URL is stale (ends 2023-09)
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
    "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
]

COLUMNS = {"P": 1, "D": 2, "E": 3, "CPI": 4, "GS10": 6}  # positional fallback

# Words that disqualify a header cell from being the true CAPE column
_CAPE_EXCLUDE = {"TR", "Excess", "Yield"}


def _parse_date(v) -> pd.Timestamp | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    year, month = f"{f:.2f}".split(".")
    y, m = int(year), int(month)
    if not (1800 < y < 2200 and 1 <= m <= 12):
        return None
    return pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)


def parse_shiller_xls(content: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(content), sheet_name="Data", header=None)
    # first data row = first row whose col0 parses as a plausible year.month
    data_start = None
    for i in range(min(len(raw), 15)):
        if _parse_date(raw.iat[i, 0]) is not None:
            data_start = i
            break
    if data_start is None:
        raise AdapterError("Shiller: could not locate first data row")

    # locate the CAPE column from the header rows above the data
    # Exclude cells containing "TR", "Excess", or "Yield" — those match the
    # Excess CAPE Yield column (values ~0.02), not the CAPE ratio (~5–45).
    cape_col = None
    for i in range(data_start):
        for j in range(raw.shape[1]):
            cell = str(raw.iat[i, j]).strip()
            if cell == "CAPE" and not any(w in str(raw.iat[i, j]) for w in _CAPE_EXCLUDE):
                # Double-check: also scan other header rows in this column for
                # disqualifying words (multi-row headers)
                col_headers = [str(raw.iat[r, j]).strip() for r in range(data_start)]
                if not any(w in h for h in col_headers for w in _CAPE_EXCLUDE):
                    cape_col = j
                    break
        if cape_col is not None:
            break
    if cape_col is None:
        cape_col = 12  # long-standing position in ie_data.xls

    body = raw.iloc[data_start:]
    dates = body[0].map(_parse_date)
    out = pd.DataFrame({
        "P": pd.to_numeric(body[COLUMNS["P"]], errors="coerce").values,
        "D": pd.to_numeric(body[COLUMNS["D"]], errors="coerce").values,
        "E": pd.to_numeric(body[COLUMNS["E"]], errors="coerce").values,
        "CPI": pd.to_numeric(body[COLUMNS["CPI"]], errors="coerce").values,
        "GS10": pd.to_numeric(body[COLUMNS["GS10"]], errors="coerce").values,
        "CAPE": pd.to_numeric(body[cape_col], errors="coerce").values,
    }, index=pd.DatetimeIndex(dates.values, name="date"))
    out = out[out.index.notna()].sort_index()
    out = out.dropna(subset=["P"])

    # Sanity-check: CAPE should be in [3, 60] where finite
    cape_valid = out["CAPE"].dropna()
    if len(cape_valid) and not ((cape_valid >= 3) & (cape_valid <= 60)).all():
        bad = cape_valid[(cape_valid < 3) | (cape_valid > 60)]
        raise AdapterError(
            f"Shiller: parsed CAPE values outside [3, 60] — likely wrong column "
            f"(col {cape_col}). Sample bad values: {bad.head(5).to_dict()}")

    return out


class ShillerAdapter:
    source = "shiller"

    def __init__(self, session=None):
        self.session = session or make_session()

    def fetch(self, dataset: str, start: str, end: str) -> pd.DataFrame:
        last_err = None
        for url in URLS:
            try:
                r = self.session.get(url, timeout=120)
                if r.status_code == 200 and r.content[:2] == b"\xd0\xcf":
                    return parse_shiller_xls(r.content).loc[start:end]
                last_err = AdapterError(f"Shiller: HTTP {r.status_code} from {url}")
            except Exception as e:  # noqa: BLE001 - try the mirror
                last_err = e
        raise AdapterError(f"Shiller: all mirrors failed ({last_err})")
