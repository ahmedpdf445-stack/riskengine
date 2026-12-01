"""VaR/ES backtesting: Kupiec POF, Christoffersen independence & conditional coverage,
Basel traffic light, Acerbi-Szekely ES test (Z2)."""
from __future__ import annotations
import numpy as np
from scipy import stats


def _xlogy(x, y): return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(exceptions, confidence=0.99) -> dict:
    e = np.asarray(exceptions, bool)
    n, x = len(e), int(e.sum()); p = 1 - confidence
    if n == 0: raise ValueError("empty")
    ph = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - ph) + _xlogy(x, ph)
    lr = -2 * (ll0 - ll1)
    return {"n": n, "exceptions": x, "expected": n * p, "lr": float(lr), "p_value": float(1 - stats.chi2.cdf(lr, 1)),
            "reject_5pct": bool(lr > stats.chi2.ppf(0.95, 1))}


def christoffersen_independence(exceptions) -> dict:
    e = np.asarray(exceptions, int)
    a, b = e[:-1], e[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / max(n00 + n01, 1); pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return {"lr": float(lr), "p_value": float(1 - stats.chi2.cdf(lr, 1)), "reject_5pct": bool(lr > stats.chi2.ppf(0.95, 1))}


def christoffersen_cc(exceptions, confidence=0.99) -> dict:
    k = kupiec_pof(exceptions, confidence); i = christoffersen_independence(exceptions)
    lr = k["lr"] + i["lr"]
    return {"lr": lr, "p_value": float(1 - stats.chi2.cdf(lr, 2)), "reject_5pct": bool(lr > stats.chi2.ppf(0.95, 2))}


def basel_traffic_light(exceptions_250d: int) -> str:
    """Basel II/III zones for 99% VaR over 250 days: green 0-4, yellow 5-9, red 10+."""
    if exceptions_250d <= 4: return "green"
    if exceptions_250d <= 9: return "yellow"
    return "red"


def es_backtest_acerbi_szekely(pnl, var_forecast, es_forecast, confidence=0.99) -> dict:
    """Z2 statistic: E[Z2]=0 under correct model; negative => ES underestimated.
    Z2 = sum(L_t * I_t / (ES_t)) / (T*(1-c)) - 1 using losses L_t."""
    L = -np.asarray(pnl, float); v = np.asarray(var_forecast, float); es = np.asarray(es_forecast, float)
    I = L > v
    T = len(L)
    z2 = float((L * I / es).sum() / (T * (1 - confidence)) - 1)
    return {"z2": z2, "n_exceptions": int(I.sum()), "interpretation": "ES underestimated" if z2 > 0.0 else "ES adequate or conservative"}


def backtest_var(pnl, method, window=500, confidence=0.99, step=1) -> dict:
    """Rolling out-of-sample backtest. method(history_pnl, confidence)->VarResult.
    Uses only data strictly before each test day (no look-ahead)."""
    pnl = np.asarray(pnl, float)
    if len(pnl) <= window: raise ValueError("series shorter than window")
    vs, es, act = [], [], []
    for t in range(window, len(pnl), step):
        r = method(pnl[t - window:t], confidence)
        vs.append(r.var); es.append(r.es); act.append(pnl[t])
    vs, es, act = map(np.array, (vs, es, act))
    exc = (-act) > vs
    out = {"n": len(act), "exceptions": int(exc.sum()), "rate": float(exc.mean()),
           "kupiec": kupiec_pof(exc, confidence), "independence": christoffersen_independence(exc),
           "cc": christoffersen_cc(exc, confidence), "es_test": es_backtest_acerbi_szekely(act, vs, es, confidence),
           "var": vs, "es": es, "pnl": act, "exceptions_flags": exc}
    return out
