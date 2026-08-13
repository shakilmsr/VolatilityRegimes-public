"""Load and validate the series registry (config/series_registry.yaml)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

VALID_SOURCES = {"fred", "yahoo", "french", "shiller", "derived"}
VALID_FREQS = {"daily", "weekly", "monthly", "quarterly"}
VALID_TRANSFORMS = {"level", "log", "diff", "log_diff", "pct_change"}
VALID_AGGS = {"last", "mean", "none"}
VALID_PANELS = {"daily", "monthly"}


@dataclass
class SeriesSpec:
    id: str
    source: str
    native_frequency: str
    category: str
    units: str
    transform: str
    monthly_agg: str
    panels: list
    source_ticker: str = ""
    proxy_for: str | None = None
    proprietary: bool = False
    revised: bool = False
    publication_lag_bdays: int = 0
    bounds: tuple | None = None
    expected_start: str | None = None
    min_coverage: float = 0.9
    multi: bool = False
    notes: str = ""
    # derived-only
    derivation: str | None = None
    inputs: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    derive_stage: str | None = None

    @property
    def is_proxy(self) -> bool:
        return self.proxy_for is not None


@dataclass
class Registry:
    specs: list  # list[SeriesSpec]
    defaults: dict
    sha256: str
    path: str

    def __iter__(self):
        return iter(self.specs)

    def get(self, sid: str) -> SeriesSpec:
        for s in self.specs:
            if s.id == sid:
                return s
        raise KeyError(f"series id not in registry: {sid}")

    def for_panel(self, freq: str) -> list:
        return [s for s in self.specs if freq in s.panels]


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    raw = path.read_bytes()
    doc = yaml.safe_load(raw)
    if not isinstance(doc, dict) or "series" not in doc:
        raise ValueError(f"registry file malformed: {path}")

    specs, seen = [], set()
    for entry in doc["series"]:
        spec = SeriesSpec(**{k: v for k, v in entry.items()})
        _validate_spec(spec)
        if spec.id in seen:
            raise ValueError(f"duplicate series id: {spec.id}")
        seen.add(spec.id)
        if spec.bounds is not None:
            spec.bounds = (float(spec.bounds[0]), float(spec.bounds[1]))
        specs.append(spec)

    for spec in specs:
        for dep in spec.inputs:
            if dep not in seen:
                raise ValueError(f"{spec.id}: unknown input series '{dep}'")

    return Registry(
        specs=specs,
        defaults=doc.get("defaults", {}),
        sha256=hashlib.sha256(raw).hexdigest(),
        path=str(path),
    )


def _validate_spec(s: SeriesSpec) -> None:
    if s.source not in VALID_SOURCES:
        raise ValueError(f"{s.id}: bad source '{s.source}'")
    if s.native_frequency not in VALID_FREQS:
        raise ValueError(f"{s.id}: bad native_frequency '{s.native_frequency}'")
    if s.transform not in VALID_TRANSFORMS:
        raise ValueError(f"{s.id}: bad transform '{s.transform}'")
    if s.monthly_agg not in VALID_AGGS:
        raise ValueError(f"{s.id}: bad monthly_agg '{s.monthly_agg}'")
    if not set(s.panels) <= VALID_PANELS:
        raise ValueError(f"{s.id}: bad panels {s.panels}")
    if s.source == "derived":
        if not s.derivation or s.derive_stage not in {"daily", "monthly"}:
            raise ValueError(f"{s.id}: derived series needs derivation + derive_stage")
        if not s.inputs:
            raise ValueError(f"{s.id}: derived series needs inputs")
    else:
        if not s.source_ticker:
            raise ValueError(f"{s.id}: source series needs source_ticker")
    if s.publication_lag_bdays < 0:
        raise ValueError(f"{s.id}: negative publication lag")
