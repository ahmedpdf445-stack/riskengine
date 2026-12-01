# riskengine

An open-source portfolio **market-risk engine** in Python: Value-at-Risk and Expected Shortfall by seven methods, extreme value theory, covariance estimation, risk decomposition, factor risk, stress and reverse stress testing, limit monitoring, VaR/ES backtesting, and report generation.

It is a research and engineering-quality library. It is **not** a replacement for institutional platforms such as BlackRock Aladdin, which cover many asset classes, pricing models, proprietary data and regulatory workflows. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before relying on any number.

## Features

| Area | What is included |
|---|---|
| VaR / ES | Historical, delta-normal, delta-Student-t, Cornish-Fisher, EWMA (RiskMetrics), filtered historical simulation, Monte Carlo (normal and multivariate-t), EVT peaks-over-threshold (GPD) |
| Covariance | Sample, EWMA, Ledoit-Wolf shrinkage, nearest-PSD repair |
| Decomposition | Euler component/marginal VaR (sums exactly to total), historical component ES, incremental VaR |
| Factor risk | OLS factor model, systematic vs idiosyncratic split, factor contributions, factor shocks |
| Stress | Custom scenarios, historical window replay, worst rolling windows, reverse stress test (closed-form minimum-distance shock) |
| Limits | Soft/hard limits, utilisation, alerts, position and concentration metrics |
| Backtesting | Rolling out-of-sample, Kupiec POF, Christoffersen independence and conditional coverage, Basel traffic light, Acerbi-Szekely ES test |
| Reporting | Markdown report, CLI |
| Data | Yahoo Finance loader with cache, synthetic fat-tailed generator |

## Install and run

From PyPI (the import name and CLI stay `riskengine`): `pip install riskengine-var`

From source:

```bash
pip install -e .[dev]
pytest -q                          # 54 tests
python examples/demo.py            # offline demo
riskengine report --tickers SPY,TLT,GLD --values 500000,300000,200000
python examples/real_data_validation.py   # backtests on real ETF data -> docs/VALIDATION.md
```

```python
from riskengine import *
pf = Portfolio({"SPY": 5e6, "TLT": 3e6}, returns_df)        # returns_df: simple daily returns
historical_var_es(pf.pnl_series().values, 0.99)             # VarResult(var, es, ...)
risk_contributions(pf.values, ledoit_wolf_cov(returns_df.values), 0.99, pf.assets)
```

## Validation

Correctness is tested against closed forms (normal VaR/ES, Euler allocation, reverse-stress optimality, Pareto tail index recovery) and by property tests (ES >= VaR, hedged pair has zero risk, no look-ahead in backtests). Model adequacy is tested on 20 years of real ETF data: see [docs/VALIDATION.md](docs/VALIDATION.md). Most models **fail** the conditional coverage test, and the docs say so.

## Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): formulas and conventions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules and data flow
- [docs/VALIDATION.md](docs/VALIDATION.md): real-data backtest results
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md): what it does not do

Not investment advice. MIT licensed.
