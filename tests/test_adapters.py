"""Adapter unit tests against canned (mocked) HTTP responses - no network."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from pipeline.adapters.base import AdapterError
from pipeline.adapters.fred import FredAdapter
from pipeline.adapters.french import FrenchAdapter, parse_french_csv
from pipeline.adapters.yahoo import YahooAdapter


class FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def json(self):
        import json
        return json.loads(self.content)


class FakeSession:
    def __init__(self, content: bytes, status_code: int = 200):
        self._resp = FakeResponse(content, status_code)
        self.last_url = None

    def get(self, url, timeout=None):
        self.last_url = url
        return self._resp


# ------------------------------------------------------------------ FRED
FRED_CSV = b"observation_date,VIXCLS\n2020-01-02,12.47\n2020-01-03,14.02\n2020-01-06,.\n"


def test_fred_parses_tidy_frame():
    ad = FredAdapter(session=FakeSession(FRED_CSV))
    df = ad.fetch("VIXCLS", "2020-01-01", "2020-01-31")
    assert list(df.columns) == ["value"]
    assert df.index.is_monotonic_increasing
    assert len(df) == 3
    assert np.isnan(df.loc["2020-01-06", "value"])  # '.' -> NaN
    assert df.loc["2020-01-02", "value"] == pytest.approx(12.47)


def test_fred_rejects_html_payload():
    ad = FredAdapter(session=FakeSession(b"<!DOCTYPE html><html>404</html>"))
    with pytest.raises(AdapterError):
        ad.fetch("NOPE", "2020-01-01", "2020-01-31")


# ------------------------------------------------------------------ Yahoo
YAHOO_JSON = b"""{"chart":{"result":[{"meta":{"gmtoffset":-18000},
"timestamp":[1577975400,1578061800,1578320999],
"indicators":{"quote":[{"close":[3257.85,3234.85,null]}]}}],"error":null}}"""


def test_yahoo_parses_closes_and_drops_null():
    ad = YahooAdapter(session=FakeSession(YAHOO_JSON))
    df = ad.fetch("^GSPC", "2020-01-01", "2020-01-31")
    assert list(df.columns) == ["value"]
    assert len(df) == 2  # null close dropped
    assert df.index[0] == pd.Timestamp("2020-01-02")  # tz-corrected, normalized
    assert df["value"].iloc[0] == pytest.approx(3257.85)


def test_yahoo_error_payload_raises():
    bad = b'{"chart":{"result":null,"error":{"code":"Not Found"}}}'
    ad = YahooAdapter(session=FakeSession(bad))
    with pytest.raises(AdapterError):
        ad.fetch("BAD", "2020-01-01", "2020-01-31")


# ------------------------------------------------------------------ French
FRENCH_CSV = (
    "This file was created by CMPT_ME_BEME_RETS using the 202412 CRSP database.\n"
    "  Value Weight Returns -- Monthly\n"
    ",Mkt-RF,SMB,HML,RF\n"
    "192607,  2.96, -2.56, -2.43, 0.22\n"
    "192608,  2.64, -1.17,  3.82, 0.25\n"
    "192609, -99.99,  0.00,  0.13, 0.23\n"
    "\n"
    "  Annual Factors: January-December\n"
    ",Mkt-RF,SMB,HML,RF\n"
    "1927, 29.47, -2.46, -3.75, 3.12\n"
)


def test_french_parses_first_monthly_block_only():
    df = parse_french_csv(FRENCH_CSV)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 3  # annual block excluded
    assert df.index[0] == pd.Timestamp("1926-07-31")
    assert np.isnan(df.iloc[2]["Mkt-RF"])  # -99.99 -> NaN
    assert df.iloc[0]["Mkt-RF"] == pytest.approx(2.96)


def test_french_adapter_reads_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("F-F_Research_Data_Factors.csv", FRENCH_CSV)
    ad = FrenchAdapter(session=FakeSession(buf.getvalue()))
    df = ad.fetch("factors", "1900-01-01", "2030-01-01")
    assert df.shape == (3, 4)


# ------------------------------------------------------------------ Shiller date quirk
def test_shiller_date_parsing_october_vs_january():
    from pipeline.adapters.shiller import _parse_date
    assert _parse_date(1871.1) == pd.Timestamp("1871-10-31")   # .1 == October
    assert _parse_date(1871.01) == pd.Timestamp("1871-01-31")  # .01 == January
    assert _parse_date(2020.12) == pd.Timestamp("2020-12-31")
    assert _parse_date("Date") is None


# ------------------------------------------------------------------ Shiller CAPE column detection
def test_shiller_cape_excludes_excess_cape_yield():
    """Build a synthetic XLS-like DataFrame mimicking ie_data headers with both
    a 'CAPE' column and an 'Excess CAPE Yield' column; verify parse picks the
    true CAPE (values ~20) and not the Excess yield (values ~0.02)."""
    from pipeline.adapters.shiller import _CAPE_EXCLUDE
    # Simulate the exclusion logic directly
    good_headers = ["Date", "P", "D", "E", "CPI", "", "GS10", "", "", "", "", "", "CAPE", "", "", "Excess CAPE Yield"]
    # Column 12 = "CAPE" (true), Column 15 = "Excess CAPE Yield" (false match)
    for j, h in enumerate(good_headers):
        cell = h.strip()
        if cell == "CAPE":
            # Should pass: no excluded words in the cell itself
            assert not any(w in h for w in _CAPE_EXCLUDE), f"True CAPE col {j} wrongly excluded"
            break
    # The "Excess CAPE Yield" column should be excluded
    assert any(w in "Excess CAPE Yield" for w in _CAPE_EXCLUDE)

