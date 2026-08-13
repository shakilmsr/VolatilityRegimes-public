"""Structural GMM Estimation of the SDF.

Estimates the parameters (beta, gamma) of a CRRA consumption-based SDF:
M_{t+1} = beta * (C_{t+1} / C_t)^(-gamma)

using the Euler equation moments E[M_{t+1} R_{i,t+1} - 1] = 0.
"""
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

logger = logging.getLogger(__name__)


class StructuralGMM:
    """GMM estimator for the consumption-based SDF."""
    
    def __init__(self, consumption_growth: pd.Series, returns: pd.DataFrame):
        """
        Parameters
        ----------
        consumption_growth : pd.Series
            Gross consumption growth C_{t+1}/C_t
        returns : pd.DataFrame
            Gross returns of test assets R_{i,t+1}
        """
        # Align data
        self.df = returns.join(consumption_growth, how="inner").dropna()
        self.cg = self.df[consumption_growth.name].values
        self.R = self.df.drop(columns=[consumption_growth.name]).values
        self.T, self.N = self.R.shape
        self.asset_names = returns.columns.tolist()
        
    def _moments(self, theta: np.ndarray) -> np.ndarray:
        """Compute the TxN matrix of moment conditions g_t(theta).
        
        M_t = beta * cg_t^(-gamma)
        g_t = M_t * R_t - 1
        """
        beta, gamma = theta
        # Prevent overflow/complex numbers
        gamma = np.clip(gamma, -500, 500)
        
        M = beta * np.power(self.cg, -gamma)
        g = M[:, None] * self.R - 1.0
        return g
        
    def _objective(self, theta: np.ndarray, W: np.ndarray) -> float:
        """GMM objective function: g_bar' W g_bar"""
        g = self._moments(theta)
        g_bar = g.mean(axis=0)
        return float(g_bar.T @ W @ g_bar)
        
    def _newey_west_cov(self, g: np.ndarray, lags: int = 3) -> np.ndarray:
        """Compute Newey-West HAC covariance of the moments."""
        T, N = g.shape
        # Center moments (for covariance estimation, though population mean is 0)
        g_centered = g - g.mean(axis=0)
        
        S0 = (g_centered.T @ g_centered) / T
        
        S = S0.copy()
        for l in range(1, lags + 1):
            weight = 1 - l / (lags + 1)
            # Gamma_l = sum(g_t * g_{t-l}') / T
            Gamma_l = (g_centered[l:].T @ g_centered[:-l]) / T
            S += weight * (Gamma_l + Gamma_l.T)
            
        return S

    def fit(self, lags: int = 3) -> Dict[str, float]:
        """Run the 2-step GMM estimation.
        
        Returns
        -------
        Dictionary with parameters and test statistics.
        """
        if self.T < self.N + 10:
            return {"error": "Not enough observations for GMM"}
            
        # Step 1: Identity weighting matrix
        W1 = np.eye(self.N)
        theta_init = np.array([0.99, 5.0]) # beta, gamma
        
        # Scipy L-BFGS-B can get stuck if the gradient is tiny. 
        # Nelder-Mead is more robust for simple 2D problems without analytic gradients.
        res1 = minimize(
            self._objective, theta_init, args=(W1,), 
            method="Nelder-Mead", bounds=[(0.5, 1.5), (-50.0, 50.0)]
        )
        if not res1.success:
            logger.warning("GMM Step 1 failed to converge: %s", res1.message)
            
        theta1 = res1.x
        
        # Step 2: Optimal weighting matrix (S^-1)
        g1 = self._moments(theta1)
        S = self._newey_west_cov(g1, lags=lags)
        
        # Add small ridge to S to ensure invertibility
        S += np.eye(self.N) * 1e-6
        
        try:
            W2 = np.linalg.pinv(S)
        except np.linalg.LinAlgError:
            W2 = np.eye(self.N)
            logger.warning("GMM Covariance inversion failed, using identity matrix.")
            
        res2 = minimize(
            self._objective, theta1, args=(W2,), 
            method="Nelder-Mead", bounds=[(0.5, 1.5), (-50.0, 50.0)]
        )
        
        theta2 = res2.x
        
        # Compute standard errors (ignoring the derivative of W w.r.t theta for simplicity, standard approach)
        # D = E[\partial g / \partial \theta] (NxK)
        beta, gamma = theta2
        # dM/dbeta = C^-gamma
        # dM/dgamma = -beta * ln(C) * C^-gamma
        dM_dbeta = np.power(self.cg, -gamma)
        dM_dgamma = -beta * np.log(self.cg) * dM_dbeta
        
        D_beta = (dM_dbeta[:, None] * self.R).mean(axis=0) # (N,)
        D_gamma = (dM_dgamma[:, None] * self.R).mean(axis=0) # (N,)
        D = np.column_stack((D_beta, D_gamma)) # (N, 2)
        
        try:
            V_theta = np.linalg.pinv(D.T @ W2 @ D) / self.T
            se = np.sqrt(np.diag(V_theta))
        except (np.linalg.LinAlgError, ValueError):
            se = np.array([np.nan, np.nan])

        # Hansen's J test for overidentifying restrictions
        J_stat = self.T * self._objective(theta2, W2)
        df = self.N - len(theta2)
        J_pval = chi2.sf(J_stat, df) if df > 0 else np.nan
        
        # Volatility of the SDF
        M = beta * np.power(self.cg, -gamma)
        sdf_mean = np.mean(M)
        sdf_vol = np.std(M)
        hj_ratio = sdf_vol / sdf_mean if sdf_mean != 0 else np.nan
        
        # Mean absolute pricing error (MAPE)
        g_bar2 = self._moments(theta2).mean(axis=0)
        mape = np.mean(np.abs(g_bar2))
        
        return {
            "beta": float(theta2[0]),
            "beta_se": float(se[0]),
            "gamma": float(theta2[1]),
            "gamma_se": float(se[1]),
            "J_stat": float(J_stat),
            "J_pval": float(J_pval),
            "df": int(df),
            "mape": float(mape),
            "sdf_mean": float(sdf_mean),
            "sdf_vol": float(sdf_vol),
            "hj_ratio": float(hj_ratio),
            "n_obs": self.T,
            "n_assets": self.N
        }
