"""Configuration for Stage B — Pricing Kernel and Projections."""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Directories and Files
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.path.abspath(__file__)).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

PIPELINE_DIR = DATA_DIR / "panels"
STAGE_A_DIR = DATA_DIR / "stage_a"
STAGE_B_DIR = DATA_DIR / "stage_b"

PANEL_DAILY = PIPELINE_DIR / "panel_daily.parquet"
PANEL_MONTHLY = PIPELINE_DIR / "panel_monthly.parquet"

Z_SERIES_FILE = STAGE_A_DIR / "z_series.csv"
REGIME_PROBS_FILE = STAGE_A_DIR / "regime_probs.csv"
Z_LOADINGS_FILE = STAGE_A_DIR / "z_loadings.json"

# ---------------------------------------------------------------------------
# Modeling Configurations
# ---------------------------------------------------------------------------

# Affine Yield Curve Model (Daily)
# z(t) is available from 1998 onwards.
AFFINE_START_DATE = "1998-01-02"
YIELD_MATURITIES = {
    "dgs3mo": 0.25,
    "dgs1": 1.0,
    "dgs2": 2.0,
    "dgs5": 5.0,
    "dgs10": 10.0,
    "dgs30": 30.0,
}

# GMM Structural Model & HJ Bounds (Monthly)
# Long history (1970 onwards)
GMM_START_DATE = "1970-01-31"

# Fama-French 25 size/value portfolios
FF25_ASSETS = [
    f"ff25_s{s}bm{bm}" for s in range(1, 6) for bm in range(1, 6)
]

# Base test assets for GMM and HJ Bounds
# Only genuine gross-return assets belong here (Euler equation E[M·R - 1] = 0).
# Excess returns (mkt_rf) and zero-cost factors (smb, hml, mom) satisfy
# E[M·R^e] = 0, not E[M·R - 1] = 0, and would need separate moment handling.
# hy_tri and ig_tri have too short a history (start 2023) for long-run GMM.
GMM_TEST_ASSETS = FF25_ASSETS + ["gov10_ret"]
GMM_RISK_FREE_RATE = "rf"

# Structural SDF components
CONSUMPTION_COL = "pce_real"

# Wealth Projections
WEALTH_EQUITY_PRICE = "spx"
WEALTH_EQUITY_DIV = "shiller_d"
WEALTH_BENCHMARK = "networth"
