"""Performance and drawdown metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd


def drawdown_series(returns) -> pd.Series:
    r = pd.Series(returns)
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(returns) -> float:
    return float(drawdown_series(returns).min())


def sharpe(returns, rf=0.0, periods=252) -> float:
    r = np.asarray(returns, float) - rf / periods
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def sortino(returns, rf=0.0, periods=252) -> float:
    r = np.asarray(returns, float) - rf / periods
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    return float(r.mean() / dd * np.sqrt(periods)) if dd > 0 else float("nan")


def summary_stats(returns, periods=252) -> dict:
    r = pd.Series(returns).dropna()
    return {"ann_return": float((1 + r).prod() ** (periods / len(r)) - 1), "ann_vol": float(r.std(ddof=1) * np.sqrt(periods)),
            "sharpe": sharpe(r, periods=periods), "sortino": sortino(r, periods=periods),
            "max_drawdown": max_drawdown(r), "skew": float(r.skew()), "excess_kurtosis": float(r.kurt()),
            "worst_day": float(r.min()), "best_day": float(r.max()), "n": int(len(r))}
