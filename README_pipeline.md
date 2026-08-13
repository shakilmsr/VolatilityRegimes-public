# Pipeline — Data Layer for Stages A and B

The `pipeline` package is the single data-ingestion layer for the uncertainty-regimes /
pricing-kernel project. It fetches, caches, aligns, validates, and writes the canonical
daily and monthly panels that Stages A (regimes) and B (kernel) consume.

**Nothing downstream re-derives an upstream artifact.** Both models load panels through
this package and nowhere else.

## Quick start

```python
from pipeline import load_panel, pit_zscore

# Load — hash is verified against MANIFEST.json automatically
daily   = load_panel("daily")
monthly = load_panel("monthly")

# Scale at train time — the one standardization code path
z = pit_zscore(daily["vix__log"], window=252)
```

`load_panel` reads the parquet from `data/panels/`, computes the content hash, and
checks it against `data/panels/MANIFEST.json`. If the hash doesn't match, it raises
`PanelIntegrityError` — the downstream stage must not proceed with corrupted data.

### `pit_zscore` modes

| Argument | Default | Meaning |
|---|---|---|
| `window` | 252 | Rolling window size (obs, not calendar days) |
| `min_periods` | 60 | Minimum non-null observations before first output |
| `mode` | `"rolling"` | `"rolling"` or `"expanding"` |
| `include_current` | `True` | `False` = strictly-past moments (excludes t from µ/σ) |

Both modes are point-in-time by construction: moments use only data available at each
timestamp. Verify with the `test_pit_zscore_uses_no_future_data` test.

## Rebuilding panels

```bash
python build_panel.py --freq both              # cache-first (normal)
python build_panel.py --freq daily --refresh   # bypass cache, refetch everything
python build_panel.py --freq monthly --no-stationarity  # skip ADF/KPSS report
```

The CLI entry point is [`build_panel.py`](build_panel.py) → `pipeline.cli.main()`.

### What the build does

1. **Loads** `config/series_registry.yaml` (single source of truth for all 37 series).
2. **Fetches** raw data via source adapters (FRED, Yahoo, Ken French, Shiller) with a
   parquet/JSON sidecar cache under `data/raw_cache/`.
3. **Cleans** (sanity bounds → quarantine), **aligns** (master calendar, ffill, as-of
   joins with publication-lag shifts), and **transforms** (log, diff, log_diff, pct_change).
4. **Validates** — schema, coverage, event-date gates, return-magnitude sanity.
5. **Writes** panels (parquet), validation reports (JSON), stationarity reports (CSV),
   quarantine/gap logs, `MANIFEST.json` (content hashes), `DATA_DICTIONARY.md`.

### Reproducibility guarantee

Two builds from the same registry config + same raw-cache vintage produce **identical**
content hashes. This is tested in `test_manifest_repro.py` and was verified live (two
consecutive runs produced identical sha256).

## Adding a new series

1. **Add an entry** to `config/series_registry.yaml`:
   ```yaml
   - id: my_series           # panel column name
     source: fred             # fred | yahoo | french | shiller | derived
     source_ticker: MYSERIES  # adapter-specific identifier
     native_frequency: daily  # daily | weekly | monthly | quarterly
     category: vol            # documentation tag
     units: percent           # documentation only
     transform: log           # level | log | diff | log_diff | pct_change
     monthly_agg: mean        # last | mean | none
     panels: [daily, monthly] # which panels include this series
     bounds: [0, 200]         # sanity bounds on RAW values
     expected_start: "1990-01-02"
     min_coverage: 0.90
   ```
2. **If a new source** is needed, implement an adapter in `pipeline/adapters/` matching
   the `fetch(ticker, start, end) -> DataFrame` interface.
3. **If a new derivation** is needed, add a function to `pipeline/adapters/derived.py`
   and register it in `DERIVATIONS`. Set `source: derived` with `derivation`, `inputs`,
   `params`, and `derive_stage` in the registry entry.
4. **Rebuild**: `python build_panel.py --freq both`
5. **Verify**: `python -m pytest tests/ -v` — all tests must pass.

No code change is needed if the source adapter and derivation function already exist.

## Panel conventions

- Panels store **raw + transformed** columns only. Standardization is never baked in.
- Transform suffixes: `__log`, `__d1`, `__dlog`, `__ret`. `level` keeps only the raw column.
- `<id>__ref` companion columns hold the reference date of the value (for release-lagged
  series — the value at row t is the latest release publicly available at t).
- Release-lagged series are current-vintage values shifted by their publication delay —
  **not true ALFRED vintages** (no FRED API key configured). Tagged in the data dictionary.
- Master daily calendar = actual S&P 500 trading sessions.
- Daily gaps: forward-filled at most 2 business days; longer gaps left NaN + logged.
- Monthly grid = calendar month-ends fully covered by daily data (no partial months).
- Sanity-bound violations are quarantined (set NaN + logged), never silently dropped.

## Known data limitations (honest disclosure)

- **BAML credit series** (hy_oas, ig_oas, hy_tri, ig_tri): the keyless FRED endpoint
  returns only ~3 years of ICE BofA data. Full history requires a `FRED_API_KEY`.
  The event gate correctly reports these as "DATA UNAVAILABLE" at pre-2023 stress events.
- **Shiller CAPE**: lagged one quarter in the panel (release-lagged, not true vintage).
- **Stationarity**: several transformed series are flagged non-stationary (dff, tp10y,
  nfci, etc.). This is surfaced, not over-differenced — per the project spec, models
  handle stationarity at train time.

## Project structure

```
pipeline/
├── __init__.py         # load_panel(), pit_zscore (public API)
├── adapters/
│   ├── base.py         # shared HTTP session, retry, AdapterError
│   ├── fred.py         # FRED fredgraph.csv (keyless)
│   ├── yahoo.py        # Yahoo Finance v8 chart API
│   ├── french.py       # Ken French Data Library
│   ├── shiller.py      # Shiller ie_data.xls
│   └── derived.py      # derivation functions (realized_vol, yield_vol_bp, etc.)
├── registry.py         # SeriesSpec, Registry, load_registry
├── cache.py            # RawCache (parquet + meta.json sidecars)
├── align.py            # master calendar, joins, aggregation, transforms
├── pit.py              # pit_zscore, asof_join (point-in-time utilities)
├── transforms.py       # per-series transforms + stationarity report
├── validate.py         # panel validation (schema, coverage, events)
├── manifest.py         # content hashing + MANIFEST.json
├── orchestrate.py      # Pipeline class (the main build orchestrator)
├── docs.py             # DATA_DICTIONARY.md generator
└── cli.py              # CLI entry point (argparse)

config/
└── series_registry.yaml   # 37 series, single source of truth

data/
├── raw_cache/             # cached raw pulls (parquet + meta.json)
└── panels/                # built panels + validation + manifest

tests/
├── conftest.py            # synthetic mini-registry + deterministic raw data
├── test_adapters.py       # mocked HTTP adapter tests
├── test_alignment.py      # calendar, ffill, joins, aggregation
├── test_lookahead.py      # truncated-rebuild look-ahead gates
└── test_manifest_repro.py # hash reproducibility + integrity
```
