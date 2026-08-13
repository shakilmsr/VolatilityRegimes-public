"""Stage A artifacts — write frozen hand-off files + content hashes.

Produces the files that Stage B will consume:
  - z_series.csv
  - z_loadings.json
  - regime_probs.csv
  - A_model_card.json
  - A_validation_report.md (human-readable)
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from . import config as cfg

logger = logging.getLogger(__name__)


def _content_hash_csv(path: Path) -> str:
    """SHA-256 of a CSV file's contents (byte-level)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_serializable(obj: Any) -> Any:
    """Convert numpy types to Python native for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_serializable(x) for x in obj]
    return obj


def ensure_output_dir() -> Path:
    """Create the output directory if it doesn't exist."""
    out_dir = Path(cfg.STAGE_A_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_z_series(z_smoothed: pd.Series, out_dir: Path) -> str:
    """Write z_series.csv and return its content hash."""
    path = out_dir / "z_series.csv"
    df = pd.DataFrame({"z": z_smoothed})
    df.index.name = "date"
    # Use consistent float formatting for reproducible hashes
    df.to_csv(path, float_format="%.10g")
    h = _content_hash_csv(path)
    logger.info("Wrote %s (%d rows, sha256: %s)", path, len(df), h)
    return h


def write_z_loadings(
    dfm_result: Dict[str, Any],
    preprocessing_info: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Write z_loadings.json — everything needed to reconstruct z."""
    loadings = {
        "description": (
            "Factor loadings Λ and transforms that define z(t). "
            "z is estimated by a Dynamic Factor Model (Kalman + MLE) on the "
            "PIT z-scored panel of risk gauges. Higher z = more stress."
        ),
        "columns_used": dfm_result["columns_used"],
        "loadings_lambda": dfm_result["loadings"],
        "ar_coefficient_phi": dfm_result["ar_coeff"],
        "observation_noise_R": dfm_result.get("obs_noise", {}),
        "state_variance_Q": dfm_result.get("state_var"),
        "variance_explained": dfm_result["variance_explained"],
        "log_likelihood": dfm_result["log_likelihood"],
        "aic": dfm_result["aic"],
        "bic": dfm_result["bic"],
        "sign_flips": preprocessing_info["sign_flipped"],
        "zscore_window": cfg.ZSCORE_WINDOW,
        "zscore_min_periods": cfg.ZSCORE_MIN_PERIODS,
        "zscore_mode": cfg.ZSCORE_MODE,
        "estimation_start": preprocessing_info["estimation_start"],
        "estimation_end": preprocessing_info["estimation_end"],
        "n_observations": preprocessing_info["n_rows_effective"],
        "panel_daily_hash_consumed": cfg.PANEL_DAILY_HASH,
    }
    path = out_dir / "z_loadings.json"
    path.write_text(
        json.dumps(_json_serializable(loadings), indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote %s", path)


def write_regime_probs(regime_probs_df: pd.DataFrame, out_dir: Path) -> str:
    """Write regime_probs.csv and return its content hash."""
    path = out_dir / "regime_probs.csv"
    regime_probs_df.to_csv(path, float_format="%.10g")
    h = _content_hash_csv(path)
    logger.info("Wrote %s (%d rows, sha256: %s)", path, len(regime_probs_df), h)
    return h


def write_model_card(
    dfm_result: Dict[str, Any],
    regime_results: Dict[str, Any],
    garch_results: Dict[str, Any],
    validation_results: Dict[str, Any],
    z_hash: str,
    regime_hash: str,
    preprocessing_info: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Write A_model_card.json — summary for Stage B."""
    # Find best GARCH model (lowest OOS QLIKE at h=1)
    best_garch = None
    best_qlike = np.inf
    vol_eval = validation_results.get("vol_evaluation", {})
    for model_key, eval_data in vol_eval.items():
        if isinstance(eval_data, dict) and 1 in eval_data:
            q = eval_data[1].get("model_QLIKE", np.inf)
            if np.isfinite(q) and q < best_qlike:
                best_qlike = q
                best_garch = model_key

    # Primary regime model info
    primary_key = regime_results.get("primary_model_key", "z_3state")
    primary = regime_results.get(primary_key, {})

    card = {
        "stage": "A",
        "description": "Latent uncertainty factor z(t) + volatility regime model",
        "panel_consumed": {
            "daily_hash": cfg.PANEL_DAILY_HASH,
        },
        "z_series_hash": z_hash,
        "regime_probs_hash": regime_hash,
        "factor_model": {
            "type": "DynamicFactor (Kalman + MLE)",
            "n_factors": cfg.N_FACTORS,
            "ar_order": cfg.FACTOR_AR_ORDER,
            "n_input_series": preprocessing_info["n_series"],
            "n_observations": preprocessing_info["n_rows_effective"],
            "variance_explained": dfm_result.get("variance_explained"),
            "ar_coefficient": dfm_result.get("ar_coeff"),
        },
        "regime_model": {
            "type": "MarkovRegression (Hamilton 1989)",
            "k_regimes": primary.get("k_regimes"),
            "bic": primary.get("bic"),
            "transition_matrix": primary.get("transition_matrix", np.array([])).tolist() if isinstance(primary.get("transition_matrix"), np.ndarray) else primary.get("transition_matrix"),
            "expected_durations": primary.get("durations"),
            "crisis_onset_hazard": primary.get("crisis_onset_hazard"),
        },
        "oos_window_scheme": {
            "initial_train_years": cfg.OOS_INITIAL_TRAIN_YEARS,
            "refit_every_obs": cfg.OOS_REFIT_EVERY,
            "oos_start": cfg.OOS_START,
            "type": "expanding",
        },
        "best_garch_model": best_garch,
        "oos_QLIKE_h1": best_qlike if np.isfinite(best_qlike) else None,
        "brier_score": validation_results.get("brier", {}).get("brier_score"),
        "event_overlay": validation_results.get("event_overlay"),
        "signal_decay": validation_results.get("signal_decay"),
    }

    path = out_dir / "A_model_card.json"
    path.write_text(
        json.dumps(_json_serializable(card), indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote %s", path)


def write_validation_report(
    dfm_result: Dict[str, Any],
    pca_result: Dict[str, Any],
    bai_ng_result: Dict[str, Any],
    regime_results: Dict[str, Any],
    garch_results: Dict[str, Any],
    validation_results: Dict[str, Any],
    preprocessing_info: Dict[str, Any],
    z_hash: str,
    regime_hash: str,
    out_dir: Path,
) -> None:
    """Write A_validation_report.md — the full human-readable report."""
    lines = []
    lines.append("# Stage A — Validation Report\n")
    lines.append(f"Generated by `stage_a.run` on the daily panel.\n")
    lines.append(f"Panel hash consumed: `{cfg.PANEL_DAILY_HASH[:16]}...`\n")
    lines.append(f"z_series hash: `{z_hash}`\n")
    lines.append(f"regime_probs hash: `{regime_hash}`\n")

    # --- Factor model ---
    lines.append("\n## 1. Dynamic Factor Model\n")
    lines.append(f"- Input series: {preprocessing_info['n_series']}")
    lines.append(f"- Effective observations: {preprocessing_info['n_rows_effective']}")
    lines.append(f"- AR(1) coefficient φ: {dfm_result.get('ar_coeff', 'N/A'):.4f}")
    lines.append(f"- Variance explained: {dfm_result.get('variance_explained', 0):.1%}")
    lines.append(f"- Sign-flipped series: {preprocessing_info['sign_flipped']}\n")

    lines.append("### Factor Loadings Λ\n")
    lines.append("| Series | Loading |")
    lines.append("|--------|---------|")
    for col, lam in sorted(dfm_result.get("loadings", {}).items(), key=lambda x: -abs(x[1])):
        lines.append(f"| {col} | {lam:+.4f} |")

    # --- PCA cross-check ---
    lines.append("\n### PCA Cross-Check\n")
    evr = pca_result.get("explained_variance_ratio", [])
    lines.append(f"- Explained variance ratios (top-5): {[f'{v:.3f}' for v in evr[:5]]}")
    lines.append(f"- PC1 observations: {pca_result.get('n_obs', 'N/A')}")

    # --- Bai-Ng IC ---
    lines.append("\n### Bai-Ng Information Criteria\n")
    lines.append(f"- Selected factors: {bai_ng_result.get('selected', {})}")
    lines.append(f"- T={bai_ng_result.get('T')}, N={bai_ng_result.get('N')}\n")
    ic_table = bai_ng_result.get("ic_table", {})
    if ic_table:
        lines.append("| r | IC_p1 | IC_p2 | IC_p3 |")
        lines.append("|---|-------|-------|-------|")
        for r in sorted(ic_table.keys()):
            v = ic_table[r]
            lines.append(f"| {r} | {v['IC_p1']:.4f} | {v['IC_p2']:.4f} | {v['IC_p3']:.4f} |")

    # --- Regime model ---
    lines.append("\n## 2. Markov-Switching Regime Model\n")
    for k in cfg.REGIME_STATES:
        key = f"z_{k}state"
        res = regime_results.get(key, {})
        if "error" in res:
            lines.append(f"\n### {k}-State Model: FAILED ({res['error']})\n")
            continue
        lines.append(f"\n### {k}-State Model (BIC={res.get('bic', 'N/A'):.1f})\n")
        lines.append(f"**Means:** {res.get('means', {})}\n")
        lines.append(f"**Variances:** {res.get('variances', {})}\n")
        lines.append(f"**Expected durations:** {res.get('durations', {})}\n")
        P = res.get("transition_matrix")
        if P is not None:
            lines.append("**Transition matrix:**\n```")
            lines.append(np.array2string(P if isinstance(P, np.ndarray) else np.array(P), precision=4))
            lines.append("```\n")
        if res.get("crisis_onset_hazard"):
            lines.append(f"**Crisis-onset hazard:** {res['crisis_onset_hazard']}\n")

    bic_comp = regime_results.get("bic_comparison", {})
    if bic_comp:
        lines.append(f"\n**BIC comparison:** {bic_comp}")
        lines.append(f"**BIC selected:** {regime_results.get('bic_selected', 'N/A')}-state\n")

    # --- GARCH ---
    lines.append("\n## 3. GARCH-Family Models\n")
    summary = garch_results.get("summary_table")
    if summary is not None:
        lines.append("| Model | Persistence | AIC | BIC | N |")
        lines.append("|-------|------------|-----|-----|---|")
        for idx, row in summary.iterrows():
            lines.append(f"| {idx} | {row['persistence']:.4f} | {row['AIC']:.1f} | {row['BIC']:.1f} | {int(row['nobs'])} |")

    # --- Vol forecast evaluation ---
    lines.append("\n## 4. Out-of-Sample Volatility Forecasts\n")
    vol_eval = validation_results.get("vol_evaluation", {})
    for model_key, eval_data in vol_eval.items():
        if not isinstance(eval_data, dict):
            continue
        lines.append(f"\n### {model_key}\n")
        lines.append("| h | Model QLIKE | RW QLIKE | DM stat | DM p-val | Beats RW |")
        lines.append("|---|------------|----------|---------|----------|----------|")
        for h in sorted(eval_data.keys()):
            if not isinstance(h, int):
                continue
            e = eval_data[h]
            lines.append(
                f"| {h} | {e.get('model_QLIKE', np.nan):.4f} | "
                f"{e.get('RW_QLIKE', np.nan):.4f} | "
                f"{e.get('DM_QLIKE', {}).get('dm_stat', np.nan):.3f} | "
                f"{e.get('DM_QLIKE', {}).get('p_value', np.nan):.4f} | "
                f"{e.get('beats_RW_QLIKE', 'N/A')} |"
            )

    # --- Event overlay ---
    lines.append("\n## 5. Event Overlay\n")
    events = validation_results.get("event_overlay", [])
    if events:
        lines.append("| Event | P(crisis) | Peak P | Lead/Lag (days) | Status |")
        lines.append("|-------|-----------|--------|-----------------|--------|")
        for ev in events:
            lines.append(
                f"| {ev.get('event', '')} | "
                f"{ev.get('P_crisis_at_event', 'N/A'):.3f} | "
                f"{ev.get('peak_P_crisis', 'N/A'):.3f} | "
                f"{ev.get('lead_lag_days', 'N/A')} | "
                f"{ev.get('status', '')} |"
            ) if isinstance(ev.get('P_crisis_at_event'), float) else lines.append(
                f"| {ev.get('event', '')} | N/A | N/A | N/A | {ev.get('status', '')} |"
            )

    # --- Brier score ---
    lines.append("\n## 6. Brier Score\n")
    brier = validation_results.get("brier", {})
    lines.append(f"- Brier score: {brier.get('brier_score', 'N/A')}")
    lines.append(f"- Climatological: {brier.get('brier_climatological', 'N/A')}")
    lines.append(f"- Brier skill score: {brier.get('brier_skill_score', 'N/A')}")
    lines.append(f"- Base rate: {brier.get('base_rate', 'N/A')}")
    lines.append(f"- N: {brier.get('n', 'N/A')}")

    # --- Signal decay ---
    lines.append("\n## 7. Signal Decay (Reflexivity / Lucas Critique)\n")
    decay = validation_results.get("signal_decay", {})
    lines.append(f"- In-sample QLIKE: {decay.get('in_sample_QLIKE', 'N/A')}")
    lines.append(f"- OOS QLIKE: {decay.get('oos_QLIKE', 'N/A')}")
    lines.append(f"- Decay: {decay.get('decay_pct', 'N/A')}%")
    lines.append(f"- Interpretation: {decay.get('interpretation', 'N/A')}")

    # --- Sub-sample stability ---
    lines.append("\n## 8. Sub-Sample Stability\n")
    stability = validation_results.get("stability", {})
    lines.append(f"Split date: {stability.get('split_date', cfg.STABILITY_SPLIT)}\n")
    drift = stability.get("loading_drift", {})
    if drift:
        lines.append("| Series | Pre | Post | Δ |")
        lines.append("|--------|-----|------|---|")
        for col, d in sorted(drift.items(), key=lambda x: -abs(x[1].get("change", 0))):
            lines.append(f"| {col} | {d.get('pre', 0):.4f} | {d.get('post', 0):.4f} | {d.get('change', 0):+.4f} |")

    # --- Guardrails ---
    lines.append("\n## 9. Honest Limitations (Guardrails)\n")
    lines.append("""
**Reflexivity / Lucas critique:** A broadcast regime signal is arbitraged and shifts
the regime. All skill reported here is *regime-conditional* and decaying. The signal-
decay metric (Section 7) quantifies the in-sample to OOS degradation.

**Marked-to-market bias:** These gauges are liquid, listed, US-centric. z(t) is a proxy
for *listed-risk* uncertainty, not global-wealth uncertainty. Illiquid and private wealth
is unobserved.

**Credit data limitation:** BAML credit spreads (hy_oas, ig_oas) were excluded from the
factor model inputs due to only ~3 years of coverage on the keyless FRED endpoint (10%).
This means z(t) does not incorporate credit-spread information for most of its history.
Full BAML history requires a FRED_API_KEY.

**Proxy disclosures:**
- `move_proxy__log`: realized vol of DGS10, not MOVE (ICE BofA implied vol). Dynamics correlate; levels do not.
- `tp10y`: Kim-Wright 10y term premium (THREEFYTP10), proxy for ACM (ACMTP10).
""")

    # Write
    path = out_dir / "A_validation_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)
