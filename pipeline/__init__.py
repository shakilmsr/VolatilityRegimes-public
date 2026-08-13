"""Canonical data layer for the uncertainty-regimes / pricing-kernel project.

Models A and B load panels through here and nowhere else:

    from pipeline import load_panel, pit_zscore
    daily = load_panel("daily")      # verifies content hash vs MANIFEST.json
    z = pit_zscore(daily["vix__log"], window=252)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .pit import pit_zscore  # noqa: F401  (re-export: the one scaling code path)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANELS_DIR = PROJECT_ROOT / "data" / "panels"


class PanelIntegrityError(RuntimeError):
    pass


def load_manifest(panels_dir: Path = PANELS_DIR) -> dict:
    return json.loads((panels_dir / "MANIFEST.json").read_text(encoding="utf-8"))


def load_panel(freq: str, panels_dir: Path = PANELS_DIR,
               verify_hash: bool = True) -> pd.DataFrame:
    """Load a canonical panel; by default verify its content hash against the
    manifest so downstream stages can cite exactly what they consumed."""
    if freq not in ("daily", "monthly"):
        raise ValueError("freq must be 'daily' or 'monthly'")
    panel = pd.read_parquet(panels_dir / f"panel_{freq}.parquet")
    if verify_hash:
        from .manifest import content_hash
        m = load_manifest(panels_dir)
        expected = m["panels"][freq]["content_sha256"]
        actual = content_hash(panel)
        if actual != expected:
            raise PanelIntegrityError(
                f"panel_{freq} hash mismatch: manifest {expected[:12]}... "
                f"vs file {actual[:12]}... - rebuild or investigate")
    return panel
