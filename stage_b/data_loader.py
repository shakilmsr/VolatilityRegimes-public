"""Data loading and alignment for Stage B."""

import logging
from typing import Tuple

import pandas as pd

from . import config as cfg

logger = logging.getLogger(__name__)


def load_and_align_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load canonical panels and merge with Stage A artifacts.

    Returns
    -------
    monthly_panel : pd.DataFrame
        Monthly data aligned with z(t) and regimes for HJ bounds / GMM.
    daily_yields : pd.DataFrame
        Daily yield curve data aligned with z(t) for affine SDF.
    z_df : pd.DataFrame
        The raw z(t) and regime probabilities.
    """
    logger.info("Loading canonical panels and Stage A artifacts...")

    # Load canonical panels
    panel_daily = pd.read_parquet(cfg.PANEL_DAILY)
    panel_monthly = pd.read_parquet(cfg.PANEL_MONTHLY)

    # Load Stage A artifacts
    z_series = pd.read_csv(cfg.Z_SERIES_FILE, index_col="date", parse_dates=True)
    regimes = pd.read_csv(cfg.REGIME_PROBS_FILE, index_col="date", parse_dates=True)
    z_df = z_series.join(regimes, how="inner")

    # -------------------------------------------------------------------
    # Align Daily Yields (for Affine SDF)
    # -------------------------------------------------------------------
    yield_cols = list(cfg.YIELD_MATURITIES.keys())
    # Daily panel has yields as differences (dgs10__d1). 
    # For ATSM, we typically model the levels, so let's try to reconstruct them or use the levels.
    # Actually, let's load levels if they are in the daily panel. 
    # Wait, the DATA_DICTIONARY says dgs10 is in the panel as 'diff' (dgs10__d1).
    # But often we can get the level if we just cumsum, or if the original is available.
    # The dictionary says: "Panels store raw + transformed columns only... level keeps only the raw column"
    # So the raw levels are just named 'dgs10', 'dgs2', etc. Let's extract those.
    
    daily_raw_yields = panel_daily[yield_cols + ["spx"]].copy() if "spx" in panel_daily.columns else panel_daily[yield_cols].copy()
    
    # Merge with z_df on daily frequency
    daily_merged = daily_raw_yields.join(z_df, how="inner")
    
    # Restrict to affine start date
    daily_merged = daily_merged.loc[cfg.AFFINE_START_DATE:]
    
    # Drop rows with missing yields
    daily_merged = daily_merged.dropna(subset=yield_cols)

    logger.info(
        "Aligned daily yields + z(t) for Affine SDF: %d observations (%s to %s)",
        len(daily_merged), daily_merged.index.min().date(), daily_merged.index.max().date()
    )

    # -------------------------------------------------------------------
    # Align Monthly Data (for HJ Bounds and GMM)
    # -------------------------------------------------------------------
    # The test assets are in the monthly panel (e.g., ff25_*, spx, pce_real)
    cols_to_keep = cfg.GMM_TEST_ASSETS + [
        cfg.GMM_RISK_FREE_RATE, cfg.CONSUMPTION_COL, 
        cfg.WEALTH_EQUITY_PRICE, cfg.WEALTH_EQUITY_DIV, cfg.WEALTH_BENCHMARK
    ]
    # Filter to existing columns to avoid errors if some are missing
    cols_to_keep = [c for c in cols_to_keep if c in panel_monthly.columns]
    
    monthly_subset = panel_monthly[cols_to_keep].copy()

    # We need z(t) and regimes at a monthly frequency.
    # z(t) is daily. We resample to monthly (last business day of the month)
    z_monthly = z_df.resample("ME").last()
    
    # Join z(t) onto monthly panel
    monthly_merged = monthly_subset.join(z_monthly, how="left")
    
    # Restrict to GMM start date
    monthly_merged = monthly_merged.loc[cfg.GMM_START_DATE:]

    logger.info(
        "Aligned monthly panel for GMM/HJ Bounds: %d observations (%s to %s)",
        len(monthly_merged), monthly_merged.index.min().date(), monthly_merged.index.max().date()
    )

    return monthly_merged, daily_merged, z_df
