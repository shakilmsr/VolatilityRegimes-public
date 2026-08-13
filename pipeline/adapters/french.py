"""Ken French Data Library adapter: downloads a CSV zip and parses the FIRST
data block (value-weighted monthly returns). Values are percent per month;
-99.99 / -999 missing codes become NaN."""
from __future__ import annotations

import io
import re
import zipfile

import pandas as pd

from .base import AdapterError, make_session

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

DATASETS = {
    "factors": "F-F_Research_Data_Factors_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
    "ff25": "25_Portfolios_5x5_CSV.zip",
}

_MISSING = {-99.99, -999.0, -9999.0}
_DATE_RE = re.compile(r"^\s*(\d{6})\s*$")


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse the first monthly block of a French-library CSV into a wide
    DataFrame indexed by month-end Timestamp."""
    lines = text.splitlines()
    first = last = None
    for i, ln in enumerate(lines):
        if _DATE_RE.match(ln.split(",")[0] or ""):
            first = i
            break
    if first is None:
        raise AdapterError("French CSV: no YYYYMM data rows found")
    for j in range(first, len(lines)):
        if not _DATE_RE.match(lines[j].split(",")[0] or ""):
            break
        last = j

    header = [h.strip() for h in lines[first - 1].split(",")]
    ncols = len(lines[first].split(","))
    if len(header) < ncols:  # header row often omits the date column name
        header = ["date"] + header[-(ncols - 1):] if len(header) == ncols - 1 else \
            ["date"] + [f"col{k}" for k in range(1, ncols)]
    else:
        header = ["date"] + header[1:ncols]

    block = "\n".join(lines[first:last + 1])
    df = pd.read_csv(io.StringIO(block), header=None, names=header,
                     skipinitialspace=True)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m") \
        + pd.offsets.MonthEnd(0)
    df = df.set_index("date").sort_index().astype(float)
    df = df.mask(df.isin(_MISSING))
    return df


class FrenchAdapter:
    source = "french"

    def __init__(self, session=None):
        self.session = session or make_session()

    def fetch(self, dataset: str, start: str, end: str) -> pd.DataFrame:
        if dataset not in DATASETS:
            raise AdapterError(f"French: unknown dataset '{dataset}'")
        url = BASE + DATASETS[dataset]
        r = self.session.get(url, timeout=120)
        if r.status_code != 200:
            raise AdapterError(f"French {dataset}: HTTP {r.status_code}")
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            text = zf.read(name).decode("cp1252", errors="replace")
        df = parse_french_csv(text)
        return df.loc[start:end]
