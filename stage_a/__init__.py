"""Stage A — Latent Uncertainty Factor + Volatility-Regime Model.

Consumes the canonical panels from Stage C (pipeline) and produces:
  - z_series.csv: timestamped latent uncertainty state z(t)
  - z_loadings.json: Λ loadings + transform that define z
  - regime_probs.csv: smoothed P(s(t)=k) and hard label s(t)
  - A_model_card.json: window scheme, params, OOS QLIKE, Brier score

Usage:
    python -m stage_a.run
"""
from __future__ import annotations
