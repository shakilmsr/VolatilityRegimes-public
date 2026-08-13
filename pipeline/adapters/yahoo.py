"""Yahoo Finance chart-API adapter (daily closes). Fallback source per registry:
used for S&P 500 price history and gold front futures (Stooq blocks scripted
clients with a JS challenge)."""
from __future__ import annotations

from urllib.parse import quote

import pandas as pd

from .base import AdapterError, make_session

BASE = "https://query1.finance.yahoo.com/v8/finance/chart/"
_EPOCH = pd.Timestamp("1970-01-01")


def _epoch_s(ts: str) -> int:
    return int((pd.Timestamp(ts) - _EPOCH) / pd.Timedelta("1s"))


class YahooAdapter:
    source = "yahoo"

    def __init__(self, session=None):
        self.session = session or make_session()

    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        p1 = _epoch_s(start)
        p2 = _epoch_s(end) + 86400
        url = (f"{BASE}{quote(ticker, safe='')}?period1={p1}&period2={p2}"
               f"&interval=1d&includeAdjustedClose=true")
        r = self.session.get(url, timeout=60)
        if r.status_code != 200:
            raise AdapterError(f"Yahoo {ticker}: HTTP {r.status_code}")
        payload = r.json()
        result = (payload.get("chart") or {}).get("result")
        if not result:
            err = (payload.get("chart") or {}).get("error")
            raise AdapterError(f"Yahoo {ticker}: {err}")
        res = result[0]
        ts = res.get("timestamp") or []
        closes = res["indicators"]["quote"][0].get("close") or []
        if not ts:
            raise AdapterError(f"Yahoo {ticker}: empty series")
        offset = res.get("meta", {}).get("gmtoffset", 0)
        idx = (pd.to_datetime(ts, unit="s", utc=True) + pd.Timedelta(seconds=offset)) \
            .tz_localize(None).normalize()
        df = pd.DataFrame({"value": pd.to_numeric(pd.Series(closes), errors="coerce").values},
                          index=idx)
        df.index.name = "date"
        df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
        return df
