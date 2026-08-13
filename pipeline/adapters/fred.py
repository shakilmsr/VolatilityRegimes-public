"""FRED adapter via the keyless fredgraph.csv endpoint.

NOTE: this endpoint serves the CURRENT vintage only. True point-in-time
vintages need ALFRED (api.stlouisfed.org, API key required). Revised series
are therefore release-lagged downstream and tagged 'release-lagged, not true
vintage' in the data dictionary.
"""
from __future__ import annotations

import io

import pandas as pd

from .base import AdapterError, make_session

BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"


class FredAdapter:
    source = "fred"

    def __init__(self, session=None):
        self.session = session or make_session()

    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Return tidy DataFrame indexed by date with one 'value' column."""
        url = f"{BASE}?id={ticker}&cosd={start}&coed={end}"
        r = self.session.get(url, timeout=60)
        if r.status_code != 200:
            raise AdapterError(f"FRED {ticker}: HTTP {r.status_code}")
        text = r.content.decode("utf-8-sig", errors="replace")
        if not text.lstrip().lower().startswith("observation_date"):
            raise AdapterError(f"FRED {ticker}: unexpected payload (not CSV)")
        df = pd.read_csv(io.StringIO(text), na_values=["."])
        if df.shape[1] != 2:
            raise AdapterError(f"FRED {ticker}: expected 2 columns, got {df.shape[1]}")
        df.columns = ["date", "value"]
        df["date"] = pd.to_datetime(df["date"])
        df = df.dropna(subset=["date"]).set_index("date").sort_index()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df[["value"]]
