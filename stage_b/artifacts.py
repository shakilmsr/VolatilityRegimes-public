"""Stage B artifacts — write model cards and validation reports."""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from . import config as cfg

logger = logging.getLogger(__name__)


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
    out_dir = Path(cfg.STAGE_B_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_model_card(
    hj_max_sr: float,
    affine_res: Dict[str, Any],
    gmm_res: Dict[str, Any],
    proj_res: Dict[str, Any],
    out_dir: Path
) -> None:
    """Write B_model_card.json."""
    card = {
        "stage": "B",
        "description": "Pricing Kernel and Projections driven by z(t)",
        "hj_bound": {
            "max_sharpe_ratio": hj_max_sr,
        },
        "affine_sdf": {
            "rmse_overall_bp": affine_res.get("rmse_overall_bp"),
            "lambda_0": affine_res.get("lambda_0"),
            "lambda_1": affine_res.get("lambda_1"),
            "n_obs": affine_res.get("n_obs")
        },
        "gmm_structural": {
            "beta": gmm_res.get("beta"),
            "gamma": gmm_res.get("gamma"),
            "J_pval": gmm_res.get("J_pval"),
            "hj_ratio": gmm_res.get("hj_ratio"),
            "n_obs": gmm_res.get("n_obs")
        },
        "projections": {
            "wealth_discount_rate_frac": proj_res.get("wealth_var", {}).get("fraction_discount_rate"),
            "wealth_cash_flow_frac": proj_res.get("wealth_var", {}).get("fraction_cash_flow"),
            "sign_flip": proj_res.get("sign_flip")
        }
    }
    
    path = out_dir / "B_model_card.json"
    path.write_text(json.dumps(_json_serializable(card), indent=2), encoding="utf-8")
    logger.info("Wrote %s", path)


def write_validation_report(
    hj_max_sr: float,
    affine_res: Dict[str, Any],
    gmm_res: Dict[str, Any],
    proj_res: Dict[str, Any],
    out_dir: Path
) -> None:
    """Write B_validation_report.md."""
    lines = []
    lines.append("# Stage B — Validation Report (Pricing Kernel)\n")
    
    lines.append("## 1. Hansen-Jagannathan Bounds")
    lines.append(f"- Maximal Sharpe Ratio (min $\\sigma(M)/E[M]$): **{hj_max_sr:.4f}**")
    lines.append("- Test assets: Fama-French 25 portfolios, Mkt-RF, SMB, HML, Mom, Gov10")
    lines.append("- Note: Any valid SDF must exceed this volatility ratio.\n")
    
    lines.append("## 2. Reduced-Form Affine SDF")
    lines.append("- State vector: $X_t = [r_t, z_t]'$")
    lines.append(f"- Overall Yield RMSE: {affine_res.get('rmse_overall_bp', np.nan):.2f} bp")
    for k, v in affine_res.items():
        if k.startswith("rmse_") and k != "rmse_overall_bp":
            lines.append(f"  - {k.replace('rmse_', '').replace('_bp', '')}: {v:.2f} bp")
    lines.append("\n**Market Prices of Risk ($\\lambda_0, \\lambda_1$)**:")
    l0 = affine_res.get("lambda_0", [])
    l1 = affine_res.get("lambda_1", [])
    if l0 and l1:
        lines.append(f"- $\\lambda_0 = [{l0[0]:.4f}, {l0[1]:.4f}]$")
        lines.append(f"- $\\lambda_1$ row 1 = $[{l1[0][0]:.4f}, {l1[0][1]:.4f}]$")
        lines.append(f"- $\\lambda_1$ row 2 = $[{l1[1][0]:.4f}, {l1[1][1]:.4f}]$\n")
    
    lines.append("## 3. Structural GMM Cross-Check")
    if "error" in gmm_res:
        lines.append(f"**FAILED**: {gmm_res['error']}\n")
    else:
        lines.append(f"- $\\beta$: {gmm_res.get('beta'):.4f} (SE: {gmm_res.get('beta_se'):.4f})")
        lines.append(f"- $\\gamma$: {gmm_res.get('gamma'):.4f} (SE: {gmm_res.get('gamma_se'):.4f})")
        lines.append(f"- Hansen J-statistic: {gmm_res.get('J_stat'):.2f} (p-value: {gmm_res.get('J_pval'):.4f})")
        lines.append(f"- Mean Absolute Pricing Error: {gmm_res.get('mape'):.4f}")
        lines.append(f"- Structural SDF $\\sigma(M)/E[M]$: {gmm_res.get('hj_ratio'):.4f}")
        
        hj_diff = hj_max_sr - gmm_res.get("hj_ratio", 0)
        lines.append(f"\n**Verdict**: CRRA Consumption model ")
        if hj_diff > 0:
            lines.append(f"**FAILS** the HJ bound by {hj_diff:.4f}. It is rejected by the J-test (p < 0.05)." if gmm_res.get('J_pval', 1) < 0.05 else f"**FAILS** the HJ bound but is not rejected by J-test.")
        else:
            lines.append(f"**PASSES** the HJ bound.")
        lines.append("\n")

    lines.append("## 4. Projections")
    lines.append("### Regime-Conditional Sign Flips")
    flips = proj_res.get("sign_flip", {})
    if "error" in flips:
        lines.append(f"Error: {flips['error']}")
    else:
        for r, covs in flips.items():
            lines.append(f"- **{r} regime**: cov(z, $\\Delta r_{{safe}}$) = {covs.get('cov_z_dSafe', np.nan):.4g}, cov(z, $\\Delta r_{{risky}}$) = {covs.get('cov_z_dRisky', 'N/A')}")
            
    lines.append("\n### Wealth Variance Decomposition (Campbell-Shiller)")
    w_var = proj_res.get("wealth_var", {})
    if "error" in w_var:
        lines.append(f"Error: {w_var['error']}")
    else:
        lines.append(f"- Fraction driven by Discount Rates: {w_var.get('fraction_discount_rate', 0)*100:.1f}%")
        lines.append(f"- Fraction driven by Cash Flows: {w_var.get('fraction_cash_flow', 0)*100:.1f}%")
        lines.append(f"- Unexplained: {w_var.get('unexplained', 0)*100:.1f}%")
    
    path = out_dir / "B_validation_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)
