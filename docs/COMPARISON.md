# Comparison with other Python risk libraries

Same input for every library: the last 1000 daily returns of a static {'SPY': 0.5, 'TLT': 0.3, 'GLD': 0.2} portfolio (SPY/TLT/GLD adjusted closes from Yahoo Finance, data to 2026-12-04). 1-day 99% VaR and ES as a % of NAV. Versions: {'quantstats': '0.0.86', 'riskfolio-lib': '7.0.1', 'arch': '9.0.0', 'numpy': '2.2.6', 'pandas': '2.3.3'}.

| Library | Method | 1-day 99% VaR | 1-day 99% ES |
|---|---|---:|---:|
| riskengine | historical | 1.742% | 2.227% |
| riskfolio-lib | VaR_Hist / CVaR_Hist | 1.742% | 2.276% |
| quantstats | value_at_risk / expected_shortfall (default: parametric normal) | 1.553% | 1.786% |
| riskengine | parametric normal | 1.553% | 1.786% |
| riskengine | parametric Student-t(5) | 1.745% | 2.325% |
| riskengine | filtered historical (EWMA 0.94) | 2.769% | 3.507% |
| arch | GARCH(1,1)-t one-step forecast | 1.749% | 2.239% |

## What the numbers say

- Historical VaR is identical in riskengine and Riskfolio-Lib. Historical ES differs by a convention: riskengine averages the losses at or beyond the VaR observation, Riskfolio-Lib averages the worst alpha*T losses (see its `CVaR_Hist` source). Same data, both defensible.
- Parametric normal VaR and ES match quantstats exactly (its default method is parametric normal on the sample mean and standard deviation).
- Normal VaR is below historical VaR and Student-t VaR on this window: the sample has fat tails the normal ignores.
- Static-window methods describe the last 1000 days. The GARCH and filtered-historical rows are volatility-scaled forecasts for tomorrow, so they disagree with the static ones when volatility has recently moved. This table is one date and one portfolio. It is not a ranking of methods; for model adequacy over time see VALIDATION.md.

## Scope

riskengine measures and validates market risk for linear portfolios: VaR/ES by several methods, Euler risk contributions, stress and reverse stress, limits, and VaR/ES backtests (Kupiec, Christoffersen, Basel zones, Acerbi-Szekely). It does not fit GARCH-family models (use `arch`), optimise portfolios (use Riskfolio-Lib), make performance tear sheets (quantstats), or price options and bonds (QuantLib). It is not a substitute for an institutional system.

Regenerate with `python examples/compare_libraries.py`.
