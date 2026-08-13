"""Stage B Runner — Orchestrator for Pricing Kernel and Projections."""

import argparse
import logging
import sys
import time

import numpy as np

from .data_loader import load_and_align_data
from .hj_bounds import compute_hj_bound
from .affine_sdf import AffineSDFModel
from .gmm_sdf import StructuralGMM
from .projections import test_regime_sign_flip, decompose_wealth_variance
from .artifacts import ensure_output_dir, write_model_card, write_validation_report
from . import config as cfg

logger = logging.getLogger("stage_b")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in ("scipy",):
        logging.getLogger(name).setLevel(logging.WARNING)


def run_stage_b(verbose: bool = False) -> dict:
    """Execute the full Stage B pipeline."""
    setup_logging(verbose)
    t0 = time.time()

    logger.info("=" * 70)
    logger.info("STAGE B — Stochastic Discount Factor (Pricing Kernel)")
    logger.info("=" * 70)

    # 1. Data Loader
    monthly_merged, daily_merged, z_df = load_and_align_data()

    # 2. Hansen-Jagannathan Bounds
    logger.info("\n--- Step 1: Hansen-Jagannathan Bounds ---")
    returns = monthly_merged[cfg.GMM_TEST_ASSETS]
    rf = monthly_merged[cfg.GMM_RISK_FREE_RATE]
    hj_max_sr, _ = compute_hj_bound(returns, rf)
    logger.info("Maximal Sharpe Ratio (min SDF vol): %.4f", hj_max_sr)

    # 3. Affine SDF (Yield Curve Fit)
    logger.info("\n--- Step 2: Reduced-Form Affine SDF ---")
    yields = daily_merged[list(cfg.YIELD_MATURITIES.keys())]
    z_series = daily_merged["z"]
    affine_model = AffineSDFModel(yields, z_series, cfg.YIELD_MATURITIES)
    affine_res = affine_model.fit()
    logger.info("Affine model overall RMSE: %.2f bp", affine_res.get("rmse_overall_bp", float("nan")))

    # 4. GMM Structural Cross-Check
    logger.info("\n--- Step 3: Structural GMM Cross-Check ---")
    # Consumption growth = C_t / C_{t-1}.  pce_real is a level index.
    # Use the log-difference if available, otherwise compute from levels.
    if "pce_real__dlog" in monthly_merged.columns:
        cg = np.exp(monthly_merged["pce_real__dlog"])
    else:
        cg = 1.0 + monthly_merged[cfg.CONSUMPTION_COL].pct_change()
    cg = cg.dropna()
    cg.name = "cg"
    assert 0.9 < cg.min() and cg.max() < 1.1, (
        f"Consumption growth out of range: [{cg.min():.4f}, {cg.max():.4f}]"
    )
    logger.info("Consumption growth: mean=%.6f, std=%.6f", cg.mean(), cg.std())

    # All GMM_TEST_ASSETS are now genuine gross-return series (FF25 + gov10_ret).
    # Fama-French data is in percent; convert uniformly to gross returns.
    R_gross = 1.0 + returns / 100.0

    logger.info("GMM Inputs: mean(cg)=%.4f, mean(R)=%.4f", cg.mean(), R_gross.values.mean())

    gmm = StructuralGMM(cg, R_gross)
    gmm_res = gmm.fit()
    if "error" not in gmm_res:
        logger.info("GMM fit: beta=%.4f, gamma=%.4f, J p-val=%.4f", 
                    gmm_res["beta"], gmm_res["gamma"], gmm_res["J_pval"])
    else:
        logger.warning("GMM fit error: %s", gmm_res["error"])

    # 5. Projections
    logger.info("\n--- Step 4: Projections ---")
    flips = test_regime_sign_flip(daily_merged)
    w_var = decompose_wealth_variance(monthly_merged)
    proj_res = {"sign_flip": flips, "wealth_var": w_var}

    # 6. Artifacts
    logger.info("\n--- Step 5: Write Artifacts ---")
    out_dir = ensure_output_dir()
    write_model_card(hj_max_sr, affine_res, gmm_res, proj_res, out_dir)
    write_validation_report(hj_max_sr, affine_res, gmm_res, proj_res, out_dir)

    elapsed = time.time() - t0
    logger.info("\n" + "=" * 70)
    logger.info("STAGE B COMPLETE — %.1f seconds", elapsed)
    logger.info("=" * 70)

    return {
        "hj_max_sr": hj_max_sr,
        "affine_res": affine_res,
        "gmm_res": gmm_res,
        "proj_res": proj_res,
        "elapsed": elapsed
    }


def main():
    parser = argparse.ArgumentParser(description="Stage B — Pricing Kernel")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    run_stage_b(verbose=args.verbose)


if __name__ == "__main__":
    main()
