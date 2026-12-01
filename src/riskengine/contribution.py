"""Risk decomposition: marginal, component, incremental contributions."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def risk_contributions(values, cov, confidence=0.99, assets=None) -> pd.DataFrame:
    """Euler decomposition of delta-normal VaR. Component VaRs sum exactly to portfolio VaR."""
    x = np.asarray(values, float); C = np.asarray(cov, float)
    sd = np.sqrt(x @ C @ x)
    z = stats.norm.ppf(confidence)
    marginal = z * (C @ x) / sd          # dVaR/dx_i
    comp = x * marginal
    df = pd.DataFrame({"value": x, "marginal_var": marginal, "component_var": comp,
                       "pct_contribution": comp / comp.sum()},
                      index=assets if assets is not None else range(len(x)))
    return df


def historical_es_contributions(pnl_matrix, values, confidence=0.99, assets=None) -> pd.DataFrame:
    """Component ES from historical scenarios: average asset P&L in the portfolio's tail days."""
    P = np.asarray(pnl_matrix, float) * np.asarray(values, float)
    port = P.sum(1)
    thr = np.quantile(port, 1 - confidence)
    tail = port <= thr
    comp = -P[tail].mean(0)
    return pd.DataFrame({"component_es": comp, "pct_contribution": comp / comp.sum()},
                        index=assets if assets is not None else range(P.shape[1]))


def incremental_var(values, cov, i, confidence=0.99) -> float:
    """VaR change from removing position i entirely."""
    x = np.asarray(values, float); C = np.asarray(cov, float)
    z = stats.norm.ppf(confidence)
    full = z * np.sqrt(x @ C @ x)
    y = x.copy(); y[i] = 0
    return float(full - z * np.sqrt(y @ C @ y))
