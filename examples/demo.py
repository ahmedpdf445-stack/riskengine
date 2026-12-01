"""Offline demo on synthetic data: python examples/demo.py"""
from riskengine import *
from riskengine.data import synthetic_returns

rets = synthetic_returns(3000, 6, seed=1)
pf = Portfolio({c: 1e6 * (i + 1) for i, c in enumerate(rets.columns)}, rets, "Demo book")
ls = LimitSet([Limit("1d VaR % NAV", "var_pct_nav", 0.03), Limit("Max position", "max_position_pct_gross", 0.3),
               Limit("Model dispersion", "var_ratio_max_min", 2.0)])
print(build_report(pf, ls))
