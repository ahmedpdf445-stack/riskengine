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

## Quickstart (offline, about 1 second)

`python examples/quickstart.py` prints this:

```
historical    1-day 99% VaR      175,045   ES      203,873
delta-normal  1-day 99% VaR      155,912   ES      178,622
delta-t(5)    1-day 99% VaR      174,685   ES      231,141
cornish-fisher 1-day 99% VaR      178,741

Component VaR (sums to total):
        value  marginal_var  component_var  pct_contribution
A0  5000000.0      0.013863   69313.460843          0.444569
A1  3000000.0      0.014816   44446.909497          0.285078
A2  2000000.0      0.021076   42151.278718          0.270354
```

The Euler component VaRs sum to the delta-normal VaR (155,912). The delta-normal number is the lowest of the four on fat-tailed data, as it should be.

## How it compares

Side-by-side numbers against quantstats, Riskfolio-Lib and arch on the same data, with what matches and why the rest differs: [docs/COMPARISON.md](docs/COMPARISON.md). Short version: historical VaR matches Riskfolio-Lib exactly, parametric normal matches quantstats exactly, historical ES differs by a tail-average convention. riskengine does not fit GARCH models or optimise portfolios; use arch and Riskfolio-Lib for that.

## Validation

Correctness is tested against closed forms (normal VaR/ES, Euler allocation, reverse-stress optimality, Pareto tail index recovery) and by property tests (ES >= VaR, hedged pair has zero risk, no look-ahead in backtests). Model adequacy is tested on 20 years of real ETF data: see [docs/VALIDATION.md](docs/VALIDATION.md). Most models **fail** the conditional coverage test, and the docs say so.

## Documentation

- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): formulas and conventions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules and data flow
- [docs/VALIDATION.md](docs/VALIDATION.md): real-data backtest results
- [docs/COMPARISON.md](docs/COMPARISON.md): numbers vs other libraries
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md): what it does not do

Not investment advice. MIT licensed.
