"""Affine Term Structure Model (Reduced-form SDF).

Models the SDF as exponentially affine in the state vector X_t = [r_t, z_t]',
and estimates the market prices of risk lambda_0 and lambda_1 by fitting
the yield curve cross-section.
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class AffineSDFModel:
    """Reduced-form Affine Yield Curve Model driven by z(t) and r(t)."""
    
    def __init__(self, yields: pd.DataFrame, z_series: pd.Series, maturities: Dict[str, float]):
        """
        Parameters
        ----------
        yields : pd.DataFrame
            Daily yield curve (percent). E.g., DGS3MO, DGS1, etc.
        z_series : pd.Series
            Latent uncertainty state z(t).
        maturities : dict
            Mapping from column names to maturity in years.
        """
        # Align data
        self.df = yields.join(z_series.rename("z"), how="inner").dropna()
        self.maturities = maturities
        
        # Sort yield columns by maturity
        self.yield_cols = sorted(list(maturities.keys()), key=lambda x: maturities[x])
        self.tau = np.array([maturities[c] for c in self.yield_cols]) # maturities in years
        
        self.Y = self.df[self.yield_cols].values / 100.0 # convert to decimals
        
        # Short rate is the shortest maturity yield (usually 3M)
        self.r = self.Y[:, 0]
        self.z = self.df["z"].values
        
        # State vector X_t = [r_t, z_t]'
        self.X = np.column_stack((self.r, self.z))
        self.T, self.K = self.X.shape
        self.N = len(self.tau)
        
    def _estimate_var(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate VAR(1) for X_t: X_{t+1} = mu + Phi * X_t + eps_{t+1}"""
        Y_var = self.X[1:]
        X_var = np.column_stack((np.ones(self.T - 1), self.X[:-1]))
        
        # OLS
        B = np.linalg.lstsq(X_var, Y_var, rcond=None)[0]
        mu = B[0, :]
        Phi = B[1:, :].T # shape (K, K)
        
        # Residuals and covariance
        resid = Y_var - X_var @ B
        Sigma2 = (resid.T @ resid) / (self.T - 1)
        
        # Cholesky decomposition for Sigma (eps ~ N(0, I), so resid = Sigma * eps)
        Sigma = np.linalg.cholesky(Sigma2)
        
        return mu, Phi, Sigma
        
    def _yield_recursions(
        self, 
        lambda_0: np.ndarray, 
        lambda_1: np.ndarray, 
        mu: np.ndarray, 
        Phi: np.ndarray, 
        Sigma: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run the Riccati recursions for affine bond pricing.
        
        Returns
        -------
        A_tau : np.ndarray (N,)
        B_tau : np.ndarray (N, K)
        """
        # delta_0 and delta_1 define the short rate r_t = delta_0 + delta_1' X_t
        # X[:,0] is the annualized yield (decimal).  The recursion steps in
        # daily increments, so the per-day short rate is r_annual / 252.
        delta_0 = 0.0
        delta_1 = np.array([1.0 / 252.0, 0.0])  # per-day short rate
        
        # We need to compute A_n, B_n for all n months up to max maturity.
        # Assuming discrete time step is 1 month (or whatever the VAR frequency is).
        # Wait, our data is DAILY. So n is days.
        # tau is in years. Max days = max(tau) * 252.
        max_days = int(np.max(self.tau) * 252)
        
        A = np.zeros(max_days + 1)
        B = np.zeros((max_days + 1, self.K))
        
        mu_star = mu - Sigma @ lambda_0
        Phi_star = Phi - Sigma @ lambda_1
        
        # Prevent explosive roots
        eigvals = np.linalg.eigvals(Phi_star)
        if np.any(np.abs(eigvals) > 0.999):
            # Scale down Phi_star if it's explosive
            max_eig = np.max(np.abs(eigvals))
            Phi_star = Phi_star * (0.999 / max_eig)
            
        for n in range(max_days):
            B[n+1] = B[n] @ Phi_star - delta_1
            A[n+1] = A[n] + B[n] @ mu_star + 0.5 * (B[n] @ Sigma @ Sigma.T @ B[n].T) - delta_0
            
            # safeguard against overflow
            if np.any(np.abs(A[n+1]) > 1e10) or np.any(np.abs(B[n+1]) > 1e10):
                A[n+1:] = 1e10
                B[n+1:] = 1e10
                break
                
        # Extract the specific maturities
        tau_days = np.round(self.tau * 252).astype(int)
        A_tau = A[tau_days]
        B_tau = B[tau_days]
        
        return A_tau, B_tau
        
    def _objective(
        self, 
        params: np.ndarray, 
        mu: np.ndarray, 
        Phi: np.ndarray, 
        Sigma: np.ndarray
    ) -> float:
        """Minimize yield fitting errors."""
        lambda_0 = params[:self.K]
        lambda_1 = params[self.K:].reshape((self.K, self.K))
        
        A_tau, B_tau = self._yield_recursions(lambda_0, lambda_1, mu, Phi, Sigma)
        
        if np.any(np.abs(A_tau) >= 1e10):
            return 1e12 # huge penalty for overflow
            
        # Model-implied yields: y^(n)_t = -A_n / n - B_n' X_t / n
        tau_days = np.round(self.tau * 252).astype(int)
        
        # (N, T) matrix of theoretical yields
        # y_theo = -A_tau / n - B_tau @ X_t / n (where n is tau_days, annualized)
        tau_years = tau_days / 252.0
        
        y_theo = (-A_tau[:, None] - B_tau @ self.X.T) / tau_years[:, None]
        
        # Transpose to (T, N) to match self.Y
        y_theo = y_theo.T
        
        # Mean squared error
        mse = np.mean((self.Y - y_theo) ** 2)
        
        # Add a tiny Ridge penalty on risk prices for stability
        penalty = 1e-4 * np.sum(params**2)
        
        return float(mse + penalty)

    def fit(self) -> Dict[str, float]:
        """Estimate the affine model."""
        mu, Phi, Sigma = self._estimate_var()
        
        # Initial guess for lambda_0, lambda_1 (all zeros = risk neutral)
        init_params = np.zeros(self.K + self.K**2)
        
        logger.info("Optimizing Affine SDF parameters...")
        res = minimize(
            self._objective, 
            init_params, 
            args=(mu, Phi, Sigma),
            method="L-BFGS-B"
        )
        
        if not res.success:
            logger.warning("Affine optimization failed: %s", res.message)
            
        params = res.x
        lambda_0 = params[:self.K]
        lambda_1 = params[self.K:].reshape((self.K, self.K))
        
        # Compute final fit metrics
        A_tau, B_tau = self._yield_recursions(lambda_0, lambda_1, mu, Phi, Sigma)
        tau_years = np.round(self.tau * 252).astype(int) / 252.0
        y_theo = (-A_tau[:, None] - B_tau @ self.X.T) / tau_years[:, None]
        y_theo = y_theo.T
        
        rmse_per_maturity = np.sqrt(np.mean((self.Y - y_theo) ** 2, axis=0))
        
        out = {
            "lambda_0": lambda_0.tolist(),
            "lambda_1": lambda_1.tolist(),
            "rmse_overall_bp": float(np.mean(rmse_per_maturity) * 10000),
            "n_obs": self.T
        }
        
        for m, rmse in zip(self.yield_cols, rmse_per_maturity):
            out[f"rmse_{m}_bp"] = float(rmse * 10000)
            
        return out
