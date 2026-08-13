"""Raw-pull parquet cache keyed by (source, ticker), with fetch metadata sidecar."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


class RawCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, source: str, ticker: str):
        stem = f"{_safe(source)}__{_safe(ticker)}"
        return self.root / f"{stem}.parquet", self.root / f"{stem}.meta.json"

    def get(self, source: str, ticker: str):
        """Return (DataFrame, meta) or None if not cached."""
        pq, mj = self._paths(source, ticker)
        if not (pq.exists() and mj.exists()):
            return None
        df = pd.read_parquet(pq)
        meta = json.loads(mj.read_text(encoding="utf-8"))
        return df, meta

    def put(self, source: str, ticker: str, df: pd.DataFrame, extra_meta: dict | None = None) -> dict:
        pq, mj = self._paths(source, ticker)
        df.to_parquet(pq)
        meta = {
            "source": source,
            "ticker": ticker,
            "fetch_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(df)),
            "first": str(df.index.min()) if len(df) else None,
            "last": str(df.index.max()) if len(df) else None,
            "cache_file": pq.name,
        }
        if extra_meta:
            meta.update(extra_meta)
        mj.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta
