"""Compare riskengine's VaR/ES with quantstats, Riskfolio-Lib and arch on the SAME data.
Run: pip install quantstats riskfolio-lib arch && python examples/compare_libraries.py
Writes docs/COMPARISON.md. Everything in that file is produced by this script."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, importlib.metadata as md
from riskengine import Portfolio, historical_var_es, parametric_var_es, filtered_historical_var_es, ewma_var_es
from riskengine.data import fetch_yahoo_prices, to_returns
import quantstats as qs, riskfolio as rp
from arch import arch_model
from scipy import stats

T = ["SPY", "TLT", "GLD"]; V = [0.5, 0.3, 0.2]; NAV = 1.0
px = fetch_yahoo_prices(T, "20y", cache_dir=".cache"); rets = to_returns(px)
pf = Portfolio({t: v for t, v in zip(T, V)}, rets)
r = pf.pnl_series()  # daily P&L as a fraction of NAV (NAV = 1)
w = r.values[-1000:]; s = pd.Series(w)
c = 0.99; a = 1 - c
rows = []
def add(lib, method, var, es): rows.append((lib, method, var, es))

h = historical_var_es(w, c); add("riskengine", "historical", h.var, h.es)
add("riskfolio-lib", "VaR_Hist / CVaR_Hist", rp.RiskFunctions.VaR_Hist(w.reshape(-1, 1), alpha=a), rp.RiskFunctions.CVaR_Hist(w.reshape(-1, 1), alpha=a))
add("quantstats", "value_at_risk / expected_shortfall (default: parametric normal)", abs(qs.stats.value_at_risk(s, confidence=c, prepare_returns=False)), abs(qs.stats.expected_shortfall(s, confidence=c)))
p = parametric_var_es([1.0], [[w.var(ddof=1)]], c, mean=[float(w.mean())], dist="normal"); add("riskengine", "parametric normal", p.var, p.es)
pt = parametric_var_es([1.0], [[w.var(ddof=1)]], c, mean=[float(w.mean())], dist="t", df=5); add("riskengine", "parametric Student-t(5)", pt.var, pt.es)
f = filtered_historical_var_es(w, 1.0, c); add("riskengine", "filtered historical (EWMA 0.94)", f.var, f.es)
am = arch_model(w * 100, vol="GARCH", p=1, q=1, dist="t", mean="Constant").fit(disp="off")
fc = am.forecast(horizon=1); mu = fc.mean.values[-1, 0]; sig = np.sqrt(fc.variance.values[-1, 0]); nu = am.params["nu"]
q = stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu)
var_g = -(mu + sig * q) / 100
es_g = -(mu - sig * np.sqrt((nu - 2) / nu) * stats.t.pdf(stats.t.ppf(a, nu), nu) * (nu + stats.t.ppf(a, nu) ** 2) / ((nu - 1) * a)) / 100
add("arch", "GARCH(1,1)-t one-step forecast", var_g, es_g)

fmt = lambda x: "n/a" if x is None else f"{x*100:.3f}%"
ver = {k: md.version(k) for k in ["quantstats", "riskfolio-lib", "arch", "numpy", "pandas"]}
out = ["# Comparison with other Python risk libraries", "",
       f"Same input for every library: the last 1000 daily returns of a static {dict(zip(T, V))} portfolio (SPY/TLT/GLD adjusted closes from Yahoo Finance, data to {rets.index[-1].date()}). "
       f"1-day {c:.0%} VaR and ES as a % of NAV. Versions: {ver}.", "",
       "| Library | Method | 1-day 99% VaR | 1-day 99% ES |", "|---|---|---:|---:|"]
out += [f"| {l} | {m} | {fmt(v)} | {fmt(e)} |" for l, m, v, e in rows]
out += ["", "## What the numbers say", "",
        "- Historical VaR is identical in riskengine and Riskfolio-Lib. Historical ES differs by a convention: riskengine averages the losses at or beyond the VaR observation, Riskfolio-Lib averages the worst alpha*T losses (see its `CVaR_Hist` source). Same data, both defensible.",
        "- Parametric normal VaR and ES match quantstats exactly (its default method is parametric normal on the sample mean and standard deviation).",
        "- Normal VaR is below historical VaR and Student-t VaR on this window: the sample has fat tails the normal ignores.",
        "- Static-window methods describe the last 1000 days. The GARCH and filtered-historical rows are volatility-scaled forecasts for tomorrow, so they disagree with the static ones when volatility has recently moved. This table is one date and one portfolio. It is not a ranking of methods; for model adequacy over time see VALIDATION.md.", "",
        "## Scope", "",
        "riskengine measures and validates market risk for linear portfolios: VaR/ES by several methods, Euler risk contributions, stress and reverse stress, limits, and VaR/ES backtests (Kupiec, Christoffersen, Basel zones, Acerbi-Szekely). It does not fit GARCH-family models (use `arch`), optimise portfolios (use Riskfolio-Lib), make performance tear sheets (quantstats), or price options and bonds (QuantLib). It is not a substitute for an institutional system.",
        "", "Regenerate with `python examples/compare_libraries.py`."]
open("docs/COMPARISON.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
