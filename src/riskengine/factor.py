"""Linear factor risk model."""
from __future__ import annotations
import numpy as np
import pandas as pd


class FactorModel:
    """r_i = alpha_i + B_i f + e_i, fitted by OLS per asset.

    Portfolio variance = (b'F b) + sum(x_i^2 s_i^2); systematic vs idiosyncratic split.
    """
    def __init__(self, asset_returns: pd.DataFrame, factor_returns: pd.DataFrame):
        idx = asset_returns.index.intersection(factor_returns.index)
        if len(idx) < 3 * (factor_returns.shape[1] + 1):
            raise ValueError("too few overlapping observations")
        Y = asset_returns.loc[idx].values; F = factor_returns.loc[idx].values
        X = np.column_stack([np.ones(len(idx)), F])
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        self.assets = list(asset_returns.columns); self.factors = list(factor_returns.columns)
        self.alpha = coef[0]; self.B = coef[1:].T          # assets x factors
        resid = Y - X @ coef
        dof = len(idx) - X.shape[1]
        self.idio_var = (resid ** 2).sum(0) / dof
        ss_res = (resid ** 2).sum(0); ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
        self.r2 = 1 - ss_res / ss_tot
        self.F_cov = np.cov(F, rowvar=False).reshape(F.shape[1], F.shape[1])

    def exposures(self) -> pd.DataFrame:
        return pd.DataFrame(self.B, index=self.assets, columns=self.factors)

    def asset_cov(self) -> np.ndarray:
        return self.B @ self.F_cov @ self.B.T + np.diag(self.idio_var)

    def decompose(self, values) -> dict:
        x = np.asarray(values, float)
        b = self.B.T @ x                       # portfolio factor exposure (currency)
        sys_var = float(b @ self.F_cov @ b)
        idio = float((x ** 2 * self.idio_var).sum())
        tot = sys_var + idio
        fc = b * (self.F_cov @ b)              # Euler factor contributions to systematic variance
        return {"total_vol": tot ** 0.5, "systematic_vol": sys_var ** 0.5, "idiosyncratic_vol": idio ** 0.5,
                "systematic_share": sys_var / tot, "factor_exposure": pd.Series(b, index=self.factors),
                "factor_variance_share": pd.Series(fc / tot, index=self.factors),
                "idio_share": idio / tot}

    def factor_shock_pnl(self, values, shocks: dict) -> float:
        f = np.array([shocks.get(k, 0.0) for k in self.factors])
        return float(np.asarray(values) @ (self.B @ f))
