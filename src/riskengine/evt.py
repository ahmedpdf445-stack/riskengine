"""Extreme value theory: peaks-over-threshold with a Generalised Pareto tail."""
from __future__ import annotations
import numpy as np
from scipy import stats
from .var import VarResult


def evt_var_es(pnl, confidence=0.99, threshold_q=0.95, horizon=1) -> VarResult:
    """POT-GPD VaR/ES (McNeil-Frey). Needs enough exceedances (>=30) to be meaningful."""
    losses = -np.asarray(pnl, float)
    u = np.quantile(losses, threshold_q)
    exc = losses[losses > u] - u
    if len(exc) < 30:
        raise ValueError(f"only {len(exc)} exceedances; lower threshold_q or add data")
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    n, nu = len(losses), len(exc)
    ratio = (1 - confidence) * n / nu
    if abs(xi) < 1e-6:
        var = u - beta * np.log(ratio)
    else:
        var = u + beta / xi * (ratio ** (-xi) - 1)
    if xi >= 1:
        raise ValueError("fitted tail index xi>=1: ES infinite")
    es = (var + beta - xi * u) / (1 - xi)
    s = np.sqrt(horizon)
    return VarResult(float(max(var, 0)) * s, float(max(es, 0)) * s, confidence, horizon, "evt-gpd")


def tail_index(pnl, threshold_q=0.95):
    losses = -np.asarray(pnl, float)
    u = np.quantile(losses, threshold_q)
    exc = losses[losses > u] - u
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    return {"xi": float(xi), "beta": float(beta), "threshold": float(u), "n_exceedances": int(len(exc))}
