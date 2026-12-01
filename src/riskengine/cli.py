"""Command line: riskengine report --tickers SPY,TLT,GLD --values 500000,300000,200000"""
from __future__ import annotations
import argparse, sys
from .data import fetch_yahoo_prices, to_returns, synthetic_returns
from .portfolio import Portfolio
from .report import build_report
from .limits import Limit, LimitSet


def main(argv=None):
    p = argparse.ArgumentParser(prog="riskengine")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--tickers"); r.add_argument("--values"); r.add_argument("--range", default="10y")
    r.add_argument("--confidence", type=float, default=0.99); r.add_argument("--horizon", type=int, default=1)
    r.add_argument("--synthetic", action="store_true"); r.add_argument("--cache", default=None)
    a = p.parse_args(argv)
    if a.synthetic:
        rets = synthetic_returns(); vals = {c: 1e6 for c in rets.columns}
    else:
        t = a.tickers.split(","); v = [float(x) for x in a.values.split(",")]
        if len(t) != len(v): sys.exit("tickers and values must match in length")
        rets = to_returns(fetch_yahoo_prices(t, a.range, a.cache)); vals = dict(zip(t, v))
    pf = Portfolio(vals, rets)
    ls = LimitSet([Limit("1d VaR % NAV", "var_pct_nav", 0.03), Limit("Max position", "max_position_pct_gross", 0.5),
                   Limit("Model dispersion", "var_ratio_max_min", 2.0)])
    print(build_report(pf, ls, a.confidence, a.horizon))
    return 0


if __name__ == "__main__":
    sys.exit(main())
