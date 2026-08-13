"""Stage A configuration — series selection, window parameters, constants.

All tunable parameters for the factor model, regime model, and GARCH
estimation live here.  Nothing in this file touches data; it is pure config.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ------------------------------------------------------------------ panel hashes
# From Stage C HANDOFF.md — cite these in every Stage A run log.
PANEL_DAILY_HASH = (
    "f057870dbdd66774365cf4998a2621ee9d45f77dc2c9e4a29ab66b5a15d049ed"
)
PANEL_MONTHLY_HASH = (
    "fded8fa51cf484a4d809d6ac05e433a205a8c56cf16c6c2ced7a042bb86cfabe"
)

# ------------------------------------------------------------------ input series
# These are the *transformed* column names in panel_daily.parquet that
# enter the factor model.  Each loads positively on "stress" after the
# sign-flip below.
#
# Selection rationale:
#   - ≥95% coverage on the daily panel from 1998 onward
#   - Exclude BAML credit (hy_oas, ig_oas, hy_tri, ig_tri): only ~10% coverage
#   - Stationary or near-stationary transforms per DATA_DICTIONARY.md

FACTOR_INPUT_COLS: List[str] = [
    "vix__log",          # Equity implied vol (log VIX)
    "rv5__log",          # 5-day S&P realized vol (log)
    "rv22__log",         # 22-day S&P realized vol (log)
    "move_proxy__log",   # Rates vol proxy (log, realized 22d DGS10 vol)
    "epu__log",          # Economic Policy Uncertainty (log)
    "nfci",              # Chicago Fed financial conditions (level, higher=tighter)
    "stlfsi4",           # St. Louis financial stress (level, higher=stress)
    "tp10y",             # 10y term premium (level, higher=risk)
    "dgs10__d1",         # 10y yield daily change (positive = rates rising)
    "dgs2__d1",          # 2y yield daily change
    "usd_broad__dlog",   # USD log return (positive = USD strengthens)
    "gold__dlog",        # Gold log return (positive = gold rises)
]

# Series where POSITIVE values = LESS stress.  We flip the sign so
# all inputs load positively on the latent "stress" factor.
#
# gold__dlog: gold is a safe haven — it RISES in stress, so positive
#   gold return = stress.  However, in normal times gold can rise for
#   other reasons.  Sign convention: keep as-is (positive = gold up = stress).
#   Actually, gold rising IS stress, so no flip needed.
#
# usd_broad__dlog: USD typically strengthens in global stress (flight to
#   USD), so positive = stress.  Keep as-is.
#
# dgs10__d1, dgs2__d1: in a flight-to-quality, yields DROP (negative change).
#   So positive yield change = risk-on, negative = stress.  FLIP.
SIGN_FLIP_COLS: List[str] = [
    "dgs10__d1",   # Yields drop in stress → flip
    "dgs2__d1",    # Yields drop in stress → flip
]

# ------------------------------------------------------------------ return series
# For GARCH estimation and regime-switching cross-check
SPX_RETURN_COL = "spx__dlog"        # S&P 500 daily log return
DGS10_CHANGE_COL = "dgs10__d1"      # 10y yield daily change (bp)

# ------------------------------------------------------------------ estimation window
ESTIMATION_START = "1998-01-02"      # Include LTCM; warm-up for z-scores
ESTIMATION_END = None                # Use all available data

# ------------------------------------------------------------------ pit_zscore params
ZSCORE_WINDOW = 252                  # ~1 trading year
ZSCORE_MIN_PERIODS = 60              # ~3 months minimum
ZSCORE_MODE = "rolling"              # rolling (not expanding) for the input standardization

# ------------------------------------------------------------------ OOS scheme
OOS_INITIAL_TRAIN_YEARS = 5          # 1998–2002 inclusive
OOS_REFIT_EVERY = 252                # Re-estimate every ~1 year
OOS_START = "2003-01-02"             # First OOS forecast origin

# ------------------------------------------------------------------ factor model
N_FACTORS = 1                        # Single latent factor (justified by Bai-Ng IC)
FACTOR_AR_ORDER = 1                  # AR(1) state dynamics
MAX_BAI_NG_FACTORS = 5               # Test r = 1..5 for IC comparison

# ------------------------------------------------------------------ regime model
REGIME_STATES = [2, 3]               # Fit both, select by BIC + economics
PRIMARY_N_STATES = 3                 # Preferred: calm / stressed / crisis
REGIME_LABELS = {
    2: ["calm", "stressed"],
    3: ["calm", "stressed", "crisis"],
}

# ------------------------------------------------------------------ GARCH
GARCH_MODELS = ["GARCH", "GJR-GARCH", "EGARCH"]
GARCH_P, GARCH_Q = 1, 1             # GARCH(1,1) throughout
FORECAST_HORIZONS = [1, 5, 22]       # h-step-ahead (days)

# ------------------------------------------------------------------ validation events
# (name, approximate peak-stress date for regime overlay)
CRISIS_EVENTS: List[Tuple[str, str]] = [
    ("LTCM 1998",      "1998-09-10"),
    ("GFC 2008",       "2008-10-10"),
    ("Aug 2011",       "2011-08-08"),
    ("COVID 2020",     "2020-03-16"),
    ("Hiking 2022",    "2022-06-13"),
]

# ------------------------------------------------------------------ sub-sample stability
STABILITY_SPLIT = "2012-01-01"       # pre-2012 / post-2012

# ------------------------------------------------------------------ output paths
STAGE_A_OUTPUT_DIR = "data/stage_a"
