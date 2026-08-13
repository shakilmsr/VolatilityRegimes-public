"""Stage A preprocessing — load panel, select columns, sign-flip, standardize.

All standardization uses pipeline.pit.pit_zscore (the ONE scaling code path)
so no full-sample moments ever leak into a forecast.
"""
from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from pipeline import load_panel, pit_zscore
from . import config as cfg

logger = logging.getLogger(__name__)


def load_and_verify_panel() -> pd.DataFrame:
    """Load the daily panel, verify hash, and log citation."""
    daily = load_panel("daily", verify_hash=True)
    logger.info(
        "Loaded panel_daily: %d rows × %d cols, span %s to %s, "
        "hash verified against MANIFEST.json",
        len(daily), len(daily.columns),
        daily.index.min().date(), daily.index.max().date(),
    )
    return daily


def select_and_trim(daily: pd.DataFrame) -> pd.DataFrame:
    """Select factor-model input columns and trim to estimation window."""
    missing = [c for c in cfg.FACTOR_INPUT_COLS if c not in daily.columns]
    if missing:
        raise KeyError(f"Missing columns in daily panel: {missing}")

    df = daily[cfg.FACTOR_INPUT_COLS].copy()

    # Trim to estimation window
    start = pd.Timestamp(cfg.ESTIMATION_START)
    if cfg.ESTIMATION_END:
        end = pd.Timestamp(cfg.ESTIMATION_END)
        df = df.loc[start:end]
    else:
        df = df.loc[start:]

    logger.info(
        "Selected %d columns, trimmed to %s–%s: %d rows",
        len(cfg.FACTOR_INPUT_COLS), df.index.min().date(),
        df.index.max().date(), len(df),
    )
    return df


def apply_sign_flips(df: pd.DataFrame) -> pd.DataFrame:
    """Flip signs so ALL series load positively on stress.

    After flipping, a positive value in every column means
    'higher uncertainty / tighter conditions / more stress'.
    """
    df = df.copy()
    for col in cfg.SIGN_FLIP_COLS:
        if col in df.columns:
            df[col] = -df[col]
            logger.info("Sign-flipped %s (positive now = stress)", col)
    return df


def standardize_pit(df: pd.DataFrame) -> pd.DataFrame:
    """Apply point-in-time z-scoring to each series.

    Uses pipeline.pit.pit_zscore with the configured rolling window.
    The first min_periods rows will be NaN by construction.
    """
    result = pd.DataFrame(index=df.index)
    for col in df.columns:
        result[col] = pit_zscore(
            df[col],
            window=cfg.ZSCORE_WINDOW,
            min_periods=cfg.ZSCORE_MIN_PERIODS,
            mode=cfg.ZSCORE_MODE,
        )
    n_valid = result.dropna(how="all").shape[0]
    logger.info(
        "PIT z-scored %d series (window=%d, min_periods=%d, mode=%s). "
        "Effective sample: %d rows with at least one valid obs",
        len(df.columns), cfg.ZSCORE_WINDOW, cfg.ZSCORE_MIN_PERIODS,
        cfg.ZSCORE_MODE, n_valid,
    )
    return result


def preprocess(daily: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Full preprocessing pipeline.

    Returns:
        z_inputs: standardized (pit z-scored) input matrix for the factor model
        raw_trimmed: the raw (sign-flipped but not z-scored) values, for diagnostics
        info: dict with coverage stats, effective sample size, etc.
    """
    if daily is None:
        daily = load_and_verify_panel()

    df = select_and_trim(daily)
    df = apply_sign_flips(df)

    # Record raw (sign-flipped) for diagnostics before z-scoring
    raw_trimmed = df.copy()

    # Standardize
    z_inputs = standardize_pit(df)

    # Coverage report
    coverage = z_inputs.notna().mean()
    effective_rows = z_inputs.dropna(how="all").shape[0]
    complete_rows = z_inputs.dropna(how="any").shape[0]

    info = {
        "n_series": len(z_inputs.columns),
        "n_rows_total": len(z_inputs),
        "n_rows_effective": effective_rows,
        "n_rows_complete": complete_rows,
        "coverage_per_series": coverage.to_dict(),
        "sign_flipped": cfg.SIGN_FLIP_COLS,
        "estimation_start": str(z_inputs.index.min().date()),
        "estimation_end": str(z_inputs.index.max().date()),
    }

    logger.info(
        "Preprocessing complete: %d series, %d effective rows, %d complete rows",
        info["n_series"], effective_rows, complete_rows,
    )
    return z_inputs, raw_trimmed, info
