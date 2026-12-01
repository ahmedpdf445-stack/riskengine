# Architecture

```
data.py        load prices (Yahoo) / synthetic returns -> DataFrame of simple returns
portfolio.py   Portfolio(holdings in currency, returns) -> values, nav, gross, pnl_series
covariance.py  sample / EWMA / Ledoit-Wolf / nearest_psd
var.py         historical, parametric, Cornish-Fisher, EWMA, FHS, Monte Carlo -> VarResult
evt.py         GPD tail model -> VarResult
contribution.py  Euler component VaR, historical component ES, incremental VaR
factor.py      FactorModel: betas, idio variance, decomposition, factor shocks
stress.py      Scenario, historical replay, worst windows, reverse stress
limits.py      Limit / LimitSet, position metrics, alerts
backtest.py    rolling backtest + Kupiec, Christoffersen, Basel zones, ES Z2
metrics.py     drawdown, Sharpe, Sortino, summary
report.py      build_report() -> Markdown
cli.py         `riskengine report`
```

Design rules: pure functions on numpy arrays where possible; losses are positive numbers; no hidden global state; Monte Carlo takes an explicit seed; inputs are validated and raise `ValueError` rather than returning silent NaN.
