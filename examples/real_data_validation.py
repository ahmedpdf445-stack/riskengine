"""Backtest every VaR model on real public ETF data and write docs/VALIDATION.md.
Run: python examples/real_data_validation.py   (needs internet; caches CSVs in .cache/)"""
import numpy as np
from riskengine import *
from riskengine.data import fetch_yahoo_prices, to_returns
from riskengine.var import historical_var_es

TICKERS = ["SPY", "QQQ", "EFA", "EEM", "TLT", "LQD", "GLD", "VNQ"]
VALUES = [30, 15, 15, 5, 20, 10, 5, 5]
px = fetch_yahoo_prices(TICKERS, "20y", cache_dir=".cache")
rets = to_returns(px)
pf = Portfolio({t: v * 1e6 for t, v in zip(TICKERS, VALUES)}, rets, "60/40-style ETF portfolio")
pnl = pf.pnl_series().values
C = lambda h: ledoit_wolf_cov(h)
W, CONF = 500, 0.99
models = {
 "historical": lambda h, c: historical_var_es(h, c),
 "parametric-normal": lambda h, c: parametric_var_es([1.0], [[h.var(ddof=1)]], c),
 "parametric-t(5)": lambda h, c: parametric_var_es([1.0], [[h.var(ddof=1)]], c, dist="t", df=5),
 "cornish-fisher": lambda h, c: cornish_fisher_var(h, c),
 "ewma(0.94)": lambda h, c: parametric_var_es([1.0], [[ewma_cov(h.reshape(-1, 1), 0.94)[0, 0]]], c),
 "filtered-historical": lambda h, c: filtered_historical_var_es(h / pf.nav, pf.nav, c),
 "evt-gpd": lambda h, c: evt_var_es(h, c, threshold_q=0.90),
}
out = ["# Empirical validation on real data", "",
       f"Portfolio: {dict(zip(TICKERS, VALUES))} (% of NAV, static weights). Data: Yahoo Finance adjusted closes, "
       f"{rets.index[0].date()} to {rets.index[-1].date()} ({len(rets)} days). Rolling {W}-day window, 1-day {CONF:.0%} VaR, "
       "strictly out-of-sample (each forecast uses only prior data).", "",
       "| Model | Tests | Exceptions | Rate | Expected | Kupiec p | Indep. p | CC p | ES Z2 | Verdict (5%) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
for name, m in models.items():
    bt = backtest_var(pnl, m, W, CONF, step=(5 if name == 'evt-gpd' else 1))
    ok = not bt["cc"]["reject_5pct"]
    out.append(f"| {name} | {bt['n']} | {bt['exceptions']} | {bt['rate']:.2%} | 1.00% | {bt['kupiec']['p_value']:.4f} | "
               f"{bt['independence']['p_value']:.4f} | {bt['cc']['p_value']:.4f} | {bt['es_test']['z2']:+.2f} | {'pass' if ok else 'REJECT'} |")
    print(name, bt["exceptions"], round(bt["rate"], 4), round(bt["cc"]["p_value"], 3))
out += ["", "Verdict = Christoffersen conditional coverage test not rejected at 5%. Z2 > 0 means ES underestimated.",
        "", "These numbers are produced by the script above; rerun it to reproduce (results change as new data arrives).",
        "Failing tests are reported as failures, not tuned away."]
open("docs/VALIDATION.md", "w").write("\n".join(out) + "\n")
print(open("docs/VALIDATION.md").read())
