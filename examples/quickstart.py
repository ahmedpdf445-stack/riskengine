"""Smallest useful example: three VaR methods, risk contributions and a reverse stress, offline.
Run: python examples/quickstart.py"""
import numpy as np
from riskengine import (Portfolio, historical_var_es, parametric_var_es, cornish_fisher_var,
                        risk_contributions, ledoit_wolf_cov)
from riskengine.data import synthetic_returns

rets = synthetic_returns(1500, 3, seed=42)          # fat-tailed, volatility-clustered
pf = Portfolio(dict(zip(rets.columns, [5e6, 3e6, 2e6])), rets)
pnl = pf.pnl_series().values
cov = ledoit_wolf_cov(rets.values)

for name, res in {"historical": historical_var_es(pnl, 0.99),
                  "delta-normal": parametric_var_es(pf.values, cov, 0.99),
                  "delta-t(5)": parametric_var_es(pf.values, cov, 0.99, dist="t", df=5)}.items():
    print(f"{name:13s} 1-day 99% VaR {res.var:>12,.0f}   ES {res.es:>12,.0f}")
print(f"{'cornish-fisher':13s} 1-day 99% VaR {cornish_fisher_var(pnl, 0.99).var:>12,.0f}")

rc = risk_contributions(pf.values, cov, 0.99, pf.assets)
print("\nComponent VaR (sums to total):")
print(rc if not hasattr(rc, "to_string") else rc.to_string())
