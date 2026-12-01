# Empirical validation on real data

Portfolio: {'SPY': 30, 'QQQ': 15, 'EFA': 15, 'EEM': 5, 'TLT': 20, 'LQD': 10, 'GLD': 5, 'VNQ': 5} (% of NAV, static weights). Data: Yahoo Finance adjusted closes, 2006-12-04 to 2026-11-30 (5028 days). Rolling 500-day window, 1-day 99% VaR, strictly out-of-sample (each forecast uses only prior data).

| Model | Tests | Exceptions | Rate | Expected | Kupiec p | Indep. p | CC p | ES Z2 | Verdict (5%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| historical | 4528 | 51 | 1.13% | 1.00% | 0.4024 | 0.0000 | 0.0001 | +0.32 | REJECT |
| parametric-normal | 4528 | 77 | 1.70% | 1.00% | 0.0000 | 0.0000 | 0.0000 | +1.29 | REJECT |
| parametric-t(5) | 4528 | 58 | 1.28% | 1.00% | 0.0686 | 0.0000 | 0.0000 | +0.47 | REJECT |
| cornish-fisher | 4528 | 30 | 0.66% | 1.00% | 0.0150 | 0.0000 | 0.0000 | -0.08 | REJECT |
| ewma(0.94) | 4528 | 98 | 2.16% | 1.00% | 0.0000 | 0.0063 | 0.0000 | +1.55 | REJECT |
| filtered-historical | 4528 | 53 | 1.17% | 1.00% | 0.2616 | 0.0034 | 0.0072 | +0.23 | REJECT |
| evt-gpd | 906 | 10 | 1.10% | 1.00% | 0.7575 | 0.6364 | 0.8527 | +0.17 | pass |

Verdict = Christoffersen conditional coverage test not rejected at 5%. Z2 > 0 means ES underestimated.

These numbers are produced by the script above; rerun it to reproduce (results change as new data arrives).
Failing tests are reported as failures, not tuned away.

## How to read this

- Plain historical simulation gets the exception *rate* about right (Kupiec passes) but exceptions cluster in crises (2008, 2020), so the independence test rejects. Every model that reacts slowly to volatility shows this.
- Normal-based models (parametric-normal, EWMA with a normal quantile) underestimate tail risk: 1.7% and 2.2% exceptions against a 1% target. Fat tails matter.
- Cornish-Fisher is conservative here (0.66% exceptions), likely because the skew/kurtosis estimates from 500 days are inflated by crisis days.
- Filtered historical simulation is the best of the daily models but is still rejected at 5% on conditional coverage.
- EVT-GPD passes, but it was evaluated every 5th day (906 tests) because the per-day fit is slow, and with 10 exceptions the tests have low power. Do not read this as EVT beating the others.
- No model is declared "best". With 4,500 overlapping, crisis-dominated observations, the tests mainly show which models fail.
