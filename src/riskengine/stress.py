"""Stress testing: user scenarios, historical replays, reverse stress tests."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Scenario:
    name: str
    shocks: dict                       # asset -> simple return shock, e.g. {"SPY": -0.2}
    default_shock: float = 0.0         # applied to assets not listed
    description: str = ""


def apply_scenario(portfolio, scenario: Scenario) -> dict:
    s = np.array([scenario.shocks.get(a, scenario.default_shock) for a in portfolio.assets])
    pnl_by = portfolio.values * s
    return {"scenario": scenario.name, "pnl": float(pnl_by.sum()), "pnl_pct_nav": float(pnl_by.sum() / portfolio.nav),
            "by_asset": pd.Series(pnl_by, index=portfolio.assets)}


def run_scenarios(portfolio, scenarios) -> pd.DataFrame:
    rows = [apply_scenario(portfolio, s) for s in scenarios]
    return pd.DataFrame([{k: r[k] for k in ("scenario", "pnl", "pnl_pct_nav")} for r in rows]).set_index("scenario")


def historical_scenario(portfolio, start, end) -> dict:
    """Replay the compounded asset returns over [start, end] on current holdings."""
    w = portfolio.returns.loc[start:end]
    if len(w) == 0: raise ValueError("empty window")
    cum = (1 + w).prod() - 1
    pnl = float((cum.values * portfolio.values).sum())
    return {"start": str(w.index[0].date()), "end": str(w.index[-1].date()), "pnl": pnl, "pnl_pct_nav": pnl / portfolio.nav}


def worst_windows(portfolio, window=10, top=5) -> pd.DataFrame:
    """Worst non-overlapping rolling `window`-day P&L windows in history."""
    pnl = portfolio.pnl_series()
    roll = ((1 + portfolio.return_series()).rolling(window).apply(np.prod, raw=True) - 1) * portfolio.nav
    roll = roll.dropna().sort_values()
    picked, out = [], []
    for d, v in roll.items():
        if all(abs((d - p).days) > window * 1.5 for p in picked):
            picked.append(d); out.append({"end": d.date(), "pnl": float(v), "pnl_pct_nav": float(v / portfolio.nav)})
        if len(out) >= top: break
    return pd.DataFrame(out)


def reverse_stress(values, cov, target_loss, assets=None) -> pd.Series:
    """Most likely shock vector (min Mahalanobis distance) producing `target_loss` P&L loss.

    Solves min s'C^-1 s  s.t. x's = -target_loss  ->  s = -L * C x / (x'Cx).
    """
    x = np.asarray(values, float); C = np.asarray(cov, float)
    s = -target_loss * (C @ x) / (x @ C @ x)
    return pd.Series(s, index=assets if assets is not None else range(len(x)))


STANDARD_SCENARIOS = [
    Scenario("equity_crash_-20", {}, default_shock=-0.20, description="Uniform -20% shock"),
    Scenario("equity_crash_-40", {}, default_shock=-0.40, description="Uniform -40% shock (GFC-scale)"),
    Scenario("rally_+10", {}, default_shock=0.10, description="Uniform +10%"),
]
