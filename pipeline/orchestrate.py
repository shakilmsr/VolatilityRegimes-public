"""Orchestrator: registry -> fetch (cached) -> clean -> align -> transform ->
validate -> write panels + manifest. The only module with side effects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import align
from .adapters import ADAPTERS
from .adapters import derived as derived_mod
from .cache import RawCache
from .manifest import update_manifest
from .registry import Registry, load_registry
from .validate import raise_on_failure, reconcile_sources, validate_panel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = PROJECT_ROOT / "config" / "series_registry.yaml"
DATA_DIR = PROJECT_ROOT / "data"


def _ff25_rename(cols: list) -> dict:
    """Positional rename of the 25 size x BM portfolio columns to s{i}bm{j}."""
    return {c: f"s{k // 5 + 1}bm{k % 5 + 1}" for k, c in enumerate(cols)}


class Pipeline:
    def __init__(self, registry: Registry | str | Path = DEFAULT_REGISTRY,
                 data_dir: str | Path = DATA_DIR):
        self.registry = registry if isinstance(registry, Registry) else load_registry(registry)
        self.data_dir = Path(data_dir)
        self.panels_dir = self.data_dir / "panels"
        self.panels_dir.mkdir(parents=True, exist_ok=True)
        self.cache = RawCache(self.data_dir / "raw_cache")
        self.adapters = {name: cls() for name, cls in ADAPTERS.items()}
        self.fetch_meta: dict = {}
        self._raw: dict = {}          # id -> cleaned raw Series (native grid)
        self._raw_wide: dict = {}     # id -> cleaned raw DataFrame (multi)
        self.quarantine_log: list = []
        self.gap_log: list = []

    # ------------------------------------------------------------- fetching
    def _dataset_key(self, spec):
        if spec.source in ("french", "shiller"):
            return spec.source, spec.source_ticker.split(":")[0]
        return spec.source, spec.source_ticker

    def fetch_all(self, refresh: bool = False) -> None:
        fetch_start = self.registry.defaults.get("fetch_start", "1968-01-01")
        fetch_end = str(pd.Timestamp.now().date())
        wide_cache: dict = {}
        for spec in self.registry:
            if spec.source == "derived":
                continue
            source, dataset = self._dataset_key(spec)
            key = (source, dataset)
            if key not in wide_cache:
                cached = None if refresh else self.cache.get(source, dataset)
                if cached is None:
                    df = self.adapters[source].fetch(dataset, fetch_start, fetch_end)
                    meta = self.cache.put(source, dataset, df)
                else:
                    df, meta = cached
                wide_cache[key] = (df, meta)
            df, meta = wide_cache[key]
            self.fetch_meta[spec.id] = meta
            self._extract(spec, df)
        self._compute_derived_daily()

    def _extract(self, spec, df: pd.DataFrame) -> None:
        if spec.source in ("fred", "yahoo"):
            s = df["value"]
        else:
            col = spec.source_ticker.split(":", 1)[1]
            if col == "*":
                wide = df.rename(columns=_ff25_rename(list(df.columns)))
                wide = wide.rename(columns=lambda c: f"{spec.id}_{c}")
                cleaned = {}
                for c in wide.columns:
                    cleaned[c] = align.clean_raw(spec, wide[c], self.quarantine_log)
                self._raw_wide[spec.id] = pd.DataFrame(cleaned, index=wide.index)
                return
            if col not in df.columns:
                raise KeyError(f"{spec.id}: column '{col}' not in {spec.source} payload "
                               f"(have {list(df.columns)})")
            s = df[col]
        self._raw[spec.id] = align.clean_raw(spec, s.rename(spec.id), self.quarantine_log)

    def _compute_derived_daily(self) -> None:
        for spec in self.registry:
            if spec.source == "derived" and spec.derive_stage == "daily":
                inputs = {i: self._raw[i] for i in spec.inputs}
                out = derived_mod.compute(spec.derivation, inputs, spec.params)
                self._raw[spec.id] = align.clean_raw(spec, out.rename(spec.id),
                                                     self.quarantine_log)
                self.fetch_meta[spec.id] = {"source": "derived",
                                            "derivation": spec.derivation,
                                            "inputs": spec.inputs,
                                            "rows": int(out.notna().sum())}

    # ------------------------------------------------------------- building
    def build(self, freq: str, start: str | None = None, end: str | None = None,
              write: bool = True) -> tuple:
        if not self._raw:
            self.fetch_all()
        end = end or str(pd.Timestamp.now().date())
        if freq == "daily":
            start = start or self.registry.defaults.get("daily_panel_start", "1997-01-02")
            panel = self._assemble_daily(start, end)
        elif freq == "monthly":
            start = start or self.registry.defaults.get("monthly_panel_start", "1970-01-31")
            panel = self._assemble_monthly(start, end)
        else:
            raise ValueError("freq must be 'daily' or 'monthly'")

        specs = self.registry.for_panel(freq)
        panel = align.add_transform_columns(panel, specs)
        report = validate_panel(panel, specs, freq, start)
        recon = self._reconcile(freq)
        if write:
            self._write_outputs(freq, panel, report, recon)
        raise_on_failure(report)
        return panel, report

    def _assemble_daily(self, start: str, end: str) -> pd.DataFrame:
        cal = align.master_daily_calendar(self._raw["spx"], start, end)
        cols, refs = {}, {}
        for spec in self.registry.for_panel("daily"):
            vals, ref, gaps = align.join_daily(spec, self._raw[spec.id], cal)
            cols[spec.id] = vals
            self.gap_log.extend(gaps)
            if ref is not None and spec.publication_lag_bdays > 0:
                refs[f"{spec.id}__ref"] = ref
        panel = pd.DataFrame({**cols, **refs}, index=cal)
        return panel

    def _assemble_monthly(self, start: str, end: str) -> pd.DataFrame:
        raw_max = self._raw["spx"].dropna().index.max()
        grid = align.month_end_grid(min(raw_max, pd.Timestamp(end)), start, end)
        cols, refs = {}, {}
        for spec in self.registry.for_panel("monthly"):
            if spec.source == "derived" and spec.derive_stage == "monthly":
                continue  # second pass
            if spec.multi:
                wide = self._raw_wide[spec.id]
                for c in wide.columns:
                    vals, _ = align_asof_monthly(wide[c], spec, grid)
                    cols[c] = vals
                continue
            if spec.native_frequency in ("daily", "weekly"):
                cols[spec.id] = align.aggregate_daily_to_monthly(
                    spec, self._raw[spec.id], grid)
            else:
                vals, ref = align_asof_monthly(self._raw[spec.id], spec, grid)
                cols[spec.id] = vals
                if spec.publication_lag_bdays > 0:
                    refs[f"{spec.id}__ref"] = ref
        panel = pd.DataFrame({**cols, **refs}, index=grid)

        # second pass: monthly-stage derivations on assembled columns
        for spec in self.registry.for_panel("monthly"):
            if spec.source == "derived" and spec.derive_stage == "monthly":
                inputs = {i: panel[i] for i in spec.inputs}
                out = derived_mod.compute(spec.derivation, inputs, spec.params)
                panel[spec.id] = align.clean_raw(spec, out.rename(spec.id),
                                                 self.quarantine_log)
                self.fetch_meta[spec.id] = {"source": "derived",
                                            "derivation": spec.derivation,
                                            "inputs": spec.inputs,
                                            "rows": int(out.notna().sum())}
        return panel

    # ------------------------------------------------------------- extras
    def _reconcile(self, freq: str) -> list:
        out = []
        if freq == "daily" and "sp500_fred" in self._raw and "spx" in self._raw:
            out.append(reconcile_sources(self._raw["spx"], self._raw["sp500_fred"],
                                         "spx(yahoo) vs SP500(fred)"))
        if freq == "monthly" and "shiller_p" in self._raw and "spx" in self._raw:
            spx = self._raw["spx"].dropna()
            spx_m_avg = spx.groupby(spx.index.to_period("M")).mean()
            spx_m_avg.index = spx_m_avg.index.to_timestamp("M")
            out.append(reconcile_sources(spx_m_avg, self._raw["shiller_p"],
                                         "spx monthly-avg (yahoo) vs Shiller P"))
        return out

    def _write_outputs(self, freq: str, panel: pd.DataFrame, report: dict,
                       recon: list) -> None:
        panel_path = self.panels_dir / f"panel_{freq}.parquet"
        panel.to_parquet(panel_path)
        if self.quarantine_log:
            pd.DataFrame(self.quarantine_log).to_csv(
                self.panels_dir / f"quarantine_{freq}.csv", index=False)
        if freq == "daily" and self.gap_log:
            pd.DataFrame(self.gap_log).to_csv(
                self.panels_dir / "gaps_daily.csv", index=False)
        (self.panels_dir / f"validation_{freq}.json").write_text(
            json.dumps(report, indent=1, default=str), encoding="utf-8")
        series_meta = {}
        for spec in self.registry.for_panel(freq):
            fm = self.fetch_meta.get(spec.id, {})
            series_meta[spec.id] = {
                "source": spec.source, "source_ticker": spec.source_ticker,
                "native_frequency": spec.native_frequency,
                "transform": spec.transform, "monthly_agg": spec.monthly_agg,
                "proxy_for": spec.proxy_for, "proprietary": spec.proprietary,
                "revised": spec.revised,
                "publication_lag_bdays": spec.publication_lag_bdays,
                "fetch_utc": fm.get("fetch_utc"),
                "raw_rows": fm.get("rows"),
                "derivation": spec.derivation,
            }
        update_manifest(self.panels_dir / "MANIFEST.json", freq, panel,
                        panel_path, self.registry, series_meta, report,
                        quarantine_rows=len(self.quarantine_log),
                        gaps=len(self.gap_log), recon=recon)


def align_asof_monthly(s: pd.Series, spec, grid: pd.DatetimeIndex):
    """As-of join a monthly/quarterly-native series onto the month-end grid,
    respecting the publication lag."""
    from .pit import asof_join
    tol = align.ASOF_TOLERANCE_DAYS.get(spec.native_frequency, 45)
    return asof_join(grid, s.dropna(), spec.publication_lag_bdays, tol)
