"""Markdown risk report builder."""
from __future__ import annotations
import numpy as np
from .var import historical_var_es, parametric_var_es, monte_carlo_var_es, cornish_fisher_var, filtered_historical_var_es
from .evt import evt_var_es
from .covariance import ledoit_wolf_cov
from .contribution import risk_contributions
from .stress import run_scenarios, STANDARD_SCENARIOS, worst_windows
from .limits import position_metrics, check_limits, format_alerts
from .metrics import summary_stats


def _fmt(x): return f"{x:,.0f}"


def build_report(portfolio, limit_set=None, confidence=0.99, horizon=1, seed=1, scenarios=None, factor_model=None) -> str:
    pnl = portfolio.pnl_series().values
    C = ledoit_wolf_cov(portfolio.returns.values)
    ms = [historical_var_es(pnl, confidence, horizon),
          parametric_var_es(portfolio.values, C, confidence, horizon),
          parametric_var_es(portfolio.values, C, confidence, horizon, dist="t", df=5),
          cornish_fisher_var(pnl, confidence, horizon),
          filtered_historical_var_es(portfolio.return_series().values, portfolio.nav, confidence, horizon),
          monte_carlo_var_es(portfolio.values, C, confidence, horizon, 200_000, "t", 5, seed=seed)]
    try: ms.append(evt_var_es(pnl, confidence, horizon=horizon))
    except ValueError: pass
    L = [f"# Risk report: {portfolio.name}", "",
         f"NAV {_fmt(portfolio.nav)} | gross {_fmt(portfolio.gross)} | {len(portfolio.returns)} observations "
         f"({portfolio.returns.index[0].date()} to {portfolio.returns.index[-1].date()})", "",
         f"## VaR / ES ({confidence:.0%}, {horizon}-day)", "", "| Method | VaR | ES | VaR % NAV |", "|---|---:|---:|---:|"]
    for m in ms: L.append(f"| {m.method} | {_fmt(m.var)} | {_fmt(m.es)} | {m.var / portfolio.nav:.2%} |")
    L += ["", "Methods disagree by design; the spread is itself a model-risk indicator.", "",
          "## Risk contributions (delta-normal VaR)", "", "| Asset | Value | Component VaR | % of risk |", "|---|---:|---:|---:|"]
    rc = risk_contributions(portfolio.values, C, confidence, portfolio.assets)
    for a, r in rc.iterrows(): L.append(f"| {a} | {_fmt(r.value)} | {_fmt(r.component_var)} | {r.pct_contribution:.1%} |")
    L += ["", "## Stress scenarios", "", "| Scenario | P&L | % NAV |", "|---|---:|---:|"]
    for n, r in run_scenarios(portfolio, scenarios or STANDARD_SCENARIOS).iterrows():
        L.append(f"| {n} | {_fmt(r.pnl)} | {r.pnl_pct_nav:.1%} |")
    ww = worst_windows(portfolio, 10, 3)
    L += ["", "Worst historical 10-day windows (current holdings):", ""]
    for _, r in ww.iterrows(): L.append(f"- ending {r['end']}: {_fmt(r.pnl)} ({r.pnl_pct_nav:.1%})")
    if factor_model is not None:
        d = factor_model.decompose(portfolio.values)
        L += ["", "## Factor risk", "", f"Systematic share of variance: {d['systematic_share']:.1%}; idiosyncratic {d['idio_share']:.1%}", ""]
        for f, v in d["factor_variance_share"].items(): L.append(f"- {f}: {v:.1%}")
    s = summary_stats(portfolio.return_series())
    L += ["", "## Realised statistics", "", f"Ann. return {s['ann_return']:.2%}, vol {s['ann_vol']:.2%}, Sharpe {s['sharpe']:.2f}, max drawdown {s['max_drawdown']:.2%}, excess kurtosis {s['excess_kurtosis']:.1f}"]
    if limit_set is not None:
        metrics = {**position_metrics(portfolio), "var_pct_nav": ms[0].var / portfolio.nav, "es_pct_nav": ms[0].es / portfolio.nav,
                   "var_ratio_max_min": max(m.var for m in ms) / min(m.var for m in ms)}
        rep = check_limits(limit_set, metrics)
        L += ["", "## Limits", ""] + [f"- {a}" for a in format_alerts(rep)] + ([] if (rep["breaches"] or rep["warnings"]) else ["- all limits OK"])
    L += ["", "## Caveats", "", "- Static positions; linear (delta-one) instruments only. No options, bonds, FX conversion or liquidity adjustment.",
          "- Multi-day horizons use square-root-of-time scaling, which understates risk under volatility clustering/autocorrelation.",
          "- Results depend on the history window and are not a regulatory capital figure."]
    return "\n".join(L)
