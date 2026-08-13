"""Stage A runner — orchestrates all steps from panel load to frozen artifacts.

Usage:
    python -m stage_a.run [--start 1998-01-02] [--oos-start 2003-01-02] [--refit-every 252]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

logger = logging.getLogger("stage_a")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy libs
    for name in ("statsmodels", "arch", "pykalman", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)


def run_stage_a(
    start: str = cfg.ESTIMATION_START,
    oos_start: str = cfg.OOS_START,
    refit_every: int = cfg.OOS_REFIT_EVERY,
    skip_garch_oos: bool = False,
    verbose: bool = False,
) -> dict:
    """Run the full Stage A pipeline.

    Returns a summary dict with hashes and key metrics.
    """
    setup_logging(verbose)
    t0 = time.time()

    logger.info("=" * 70)
    logger.info("STAGE A — Latent Uncertainty Factor + Volatility-Regime Model")
    logger.info("=" * 70)

    # Override config if arguments differ
    cfg.ESTIMATION_START = start
    cfg.OOS_START = oos_start
    cfg.OOS_REFIT_EVERY = refit_every

    # ------------------------------------------------------------------
    # Step 1: Load panel and preprocess
    # ------------------------------------------------------------------
    logger.info("\n--- Step 1: Load panel and preprocess ---")
    from .preprocessing import load_and_verify_panel, preprocess

    daily = load_and_verify_panel()
    z_inputs, raw_trimmed, preprocess_info = preprocess(daily)

    # Extract return series for GARCH and regime cross-check
    spx_returns = daily[cfg.SPX_RETURN_COL].loc[z_inputs.index[0]:].dropna()
    dgs10_changes = daily[cfg.DGS10_CHANGE_COL].loc[z_inputs.index[0]:].dropna()

    logger.info(
        "S&P returns: %d obs, 10y yield changes: %d obs",
        len(spx_returns), len(dgs10_changes),
    )

    # ------------------------------------------------------------------
    # Step 2: Estimate Dynamic Factor Model
    # ------------------------------------------------------------------
    logger.info("\n--- Step 2: Dynamic Factor Model ---")
    from .factor_model import estimate_dfm, pca_crosscheck, bai_ng_ic

    dfm_result = estimate_dfm(z_inputs)
    z_smoothed = dfm_result["z_smoothed"]

    logger.info(
        "z(t): %d observations, range [%.2f, %.2f], corr with VIX=%.3f",
        z_smoothed.dropna().shape[0],
        z_smoothed.min(), z_smoothed.max(),
        z_smoothed.corr(z_inputs["vix__log"].reindex(z_smoothed.index)),
    )

    # ------------------------------------------------------------------
    # Step 3: PCA cross-check + Bai-Ng IC
    # ------------------------------------------------------------------
    logger.info("\n--- Step 3: PCA cross-check + Bai-Ng IC ---")
    pca_result = pca_crosscheck(z_inputs)
    bai_ng_result = bai_ng_ic(z_inputs)

    # Correlation between z and PC1
    common_idx = z_smoothed.dropna().index.intersection(pca_result["pc1"].index)
    z_pc1_corr = z_smoothed.loc[common_idx].corr(pca_result["pc1"].loc[common_idx])
    logger.info("Correlation z(t) vs PC1: %.4f", z_pc1_corr)

    # ------------------------------------------------------------------
    # Step 4: Markov-switching regimes
    # ------------------------------------------------------------------
    logger.info("\n--- Step 4: Markov-Switching Regime Model ---")
    from .regime_model import fit_all_regimes, build_regime_probs_df

    regime_results = fit_all_regimes(z_smoothed, spx_returns)

    # Build regime_probs DataFrame from primary model
    primary_key = regime_results.get("primary_model_key", "z_3state")
    primary_regime = regime_results.get(primary_key, {})

    if "error" in primary_regime:
        # Fall back to 2-state if 3-state failed
        logger.warning("Primary 3-state model failed, falling back to 2-state")
        primary_key = "z_2state"
        primary_regime = regime_results.get(primary_key, {})
        regime_results["primary_model_key"] = primary_key

    regime_probs_df = build_regime_probs_df(primary_regime)

    # ------------------------------------------------------------------
    # Step 5: GARCH-family models
    # ------------------------------------------------------------------
    logger.info("\n--- Step 5: GARCH-Family Models ---")
    from .garch_models import fit_garch_suite, produce_oos_forecasts

    garch_results = fit_garch_suite(spx_returns, dgs10_changes, z_smoothed)

    # ------------------------------------------------------------------
    # Step 6: OOS volatility forecasts
    # ------------------------------------------------------------------
    logger.info("\n--- Step 6: OOS Volatility Forecasts ---")
    from .validation import (
        evaluate_vol_forecasts, event_overlay, brier_score,
        false_positive_rate, subsample_stability, signal_decay_report,
    )

    validation_results = {}

    if not skip_garch_oos:
        # Produce OOS forecasts for base models (not _X: the OOS refit loop
        # uses arch_model which doesn't support ARX-style mean regressors;
        # _X models are evaluated in-sample via AIC/BIC in Step 5)
        vol_eval = {}
        for model_key in ["SPX_GARCH", "SPX_GJR-GARCH", "SPX_EGARCH"]:
            res = garch_results.get(model_key, {})
            if "error" in res:
                continue

            vol_model = res.get("vol_model", "GARCH")
            x = z_smoothed if "_X" in model_key else None

            oos = produce_oos_forecasts(
                spx_returns, vol_model, x,
                initial_train=cfg.OOS_INITIAL_TRAIN_YEARS * 252,
                refit_every=refit_every,
            )

            if oos:
                eval_result = evaluate_vol_forecasts(oos, spx_returns, model_name=model_key)
                vol_eval[model_key] = eval_result

        validation_results["vol_evaluation"] = vol_eval

        # In-sample vs OOS QLIKE for signal decay
        best_model_key = None
        best_oos_qlike = np.inf
        for mk, ev in vol_eval.items():
            if 1 in ev and ev[1].get("model_QLIKE", np.inf) < best_oos_qlike:
                best_oos_qlike = ev[1]["model_QLIKE"]
                best_model_key = mk

        if best_model_key and np.isfinite(best_oos_qlike):
            # Compute in-sample QLIKE from the full-sample GARCH fit
            full_res = garch_results.get(best_model_key, {})
            if "result" in full_res:
                cond_vol = full_res["conditional_volatility"]
                realized = (spx_returns.reindex(cond_vol.index) * 100) ** 2
                valid = cond_vol.notna() & realized.notna() & (cond_vol > 0)
                if valid.sum() > 100:
                    ratio = realized[valid] / (cond_vol[valid] ** 2)
                    is_qlike = float(np.mean(ratio - np.log(ratio) - 1))
                    validation_results["signal_decay"] = signal_decay_report(
                        is_qlike, best_oos_qlike,
                    )
    else:
        logger.info("Skipping GARCH OOS forecasts (--skip-garch-oos)")
        validation_results["vol_evaluation"] = {}
        validation_results["signal_decay"] = {}

    # ------------------------------------------------------------------
    # Step 7: Regime quality — event overlay, Brier, FPR
    # ------------------------------------------------------------------
    logger.info("\n--- Step 7: Regime Quality ---")

    if "crisis" in regime_probs_df.columns:
        crisis_col = "crisis"
    elif "stressed" in regime_probs_df.columns:
        crisis_col = "stressed"
    else:
        crisis_col = regime_probs_df.columns[0]

    validation_results["event_overlay"] = event_overlay(
        regime_probs_df[[c for c in regime_probs_df.columns if c != "regime_label"]],
        crisis_col=crisis_col,
    )

    validation_results["brier"] = brier_score(
        regime_probs_df[crisis_col],
        spx_returns,
    )

    validation_results["fpr"] = false_positive_rate(
        regime_probs_df["regime_label"],
        spx_returns,
        crisis_label=crisis_col,
    )

    # ------------------------------------------------------------------
    # Step 8: Sub-sample stability
    # ------------------------------------------------------------------
    logger.info("\n--- Step 8: Sub-Sample Stability ---")
    from .factor_model import estimate_dfm as fit_dfm_func
    from .regime_model import fit_markov_switching as fit_ms_func

    validation_results["stability"] = subsample_stability(
        z_inputs, z_smoothed, fit_dfm_func, fit_ms_func,
    )

    # ------------------------------------------------------------------
    # Step 9: Write frozen artifacts
    # ------------------------------------------------------------------
    logger.info("\n--- Step 9: Write Frozen Artifacts ---")
    from .artifacts import (
        ensure_output_dir, write_z_series, write_z_loadings,
        write_regime_probs, write_model_card, write_validation_report,
    )

    out_dir = ensure_output_dir()
    z_hash = write_z_series(z_smoothed, out_dir)
    write_z_loadings(dfm_result, preprocess_info, out_dir)
    regime_hash = write_regime_probs(regime_probs_df, out_dir)

    write_model_card(
        dfm_result, regime_results, garch_results,
        validation_results, z_hash, regime_hash,
        preprocess_info, out_dir,
    )

    write_validation_report(
        dfm_result, pca_result, bai_ng_result,
        regime_results, garch_results, validation_results,
        preprocess_info, z_hash, regime_hash, out_dir,
    )

    elapsed = time.time() - t0

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("STAGE A COMPLETE — %.1f seconds", elapsed)
    logger.info("=" * 70)
    logger.info("z_series   sha256: %s", z_hash)
    logger.info("regime_probs sha256: %s", regime_hash)
    logger.info("Artifacts written to: %s", out_dir.resolve())
    logger.info(
        "Factor model: %d series, AR(1) φ=%.4f, var_explained=%.1f%%",
        preprocess_info["n_series"],
        dfm_result.get("ar_coeff", np.nan),
        dfm_result.get("variance_explained", 0) * 100,
    )
    if not isinstance(primary_regime.get("transition_matrix"), str):
        logger.info(
            "Regime model: %d-state, durations=%s",
            primary_regime.get("k_regimes", "?"),
            primary_regime.get("durations", {}),
        )

    return {
        "z_hash": z_hash,
        "regime_hash": regime_hash,
        "output_dir": str(out_dir.resolve()),
        "elapsed_seconds": elapsed,
        "dfm_result": dfm_result,
        "regime_results": regime_results,
        "garch_results": garch_results,
        "validation_results": validation_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stage A — Latent Uncertainty Factor + Volatility-Regime Model",
    )
    parser.add_argument("--start", default=cfg.ESTIMATION_START,
                        help="Estimation start date (default: %(default)s)")
    parser.add_argument("--oos-start", default=cfg.OOS_START,
                        help="OOS start date (default: %(default)s)")
    parser.add_argument("--refit-every", type=int, default=cfg.OOS_REFIT_EVERY,
                        help="OOS refit frequency in obs (default: %(default)s)")
    parser.add_argument("--skip-garch-oos", action="store_true",
                        help="Skip GARCH OOS forecasts (faster for debugging)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")
    args = parser.parse_args()

    run_stage_a(
        start=args.start,
        oos_start=args.oos_start,
        refit_every=args.refit_every,
        skip_garch_oos=args.skip_garch_oos,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
