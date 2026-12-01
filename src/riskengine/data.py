"""Data loading: Yahoo Finance public chart endpoint (no key) with CSV cache, plus synthetic data."""
from __future__ import annotations
import json, os, urllib.request
import numpy as np
import pandas as pd


def fetch_yahoo_prices(tickers, range_="10y", cache_dir=None, timeout=30) -> pd.DataFrame:
    """Download adjusted daily closes. Raises on failure. Data is for research use only."""
    frames = {}
    for t in tickers:
        path = os.path.join(cache_dir, f"{t}_{range_}.csv") if cache_dir else None
        if path and os.path.exists(path):
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range={range_}&interval=1d"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
            res = j["chart"]["result"][0]
            ts = pd.to_datetime(res["timestamp"], unit="s").normalize()
            adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose") or res["indicators"]["quote"][0]["close"]
            s = pd.Series(adj, index=ts, name=t, dtype=float)
            s = s[~s.index.duplicated(keep="last")]
            if path:
                os.makedirs(cache_dir, exist_ok=True)
                s.to_csv(path)
        frames[t] = s.rename(t)
    return pd.concat(frames.values(), axis=1).dropna(how="all").ffill().dropna()


def to_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    r = np.log(prices / prices.shift(1)) if log else prices.pct_change()
    return r.dropna(how="any")


def synthetic_returns(n_days=2500, n_assets=6, seed=0, df=5, vol_clusters=True) -> pd.DataFrame:
    """Correlated fat-tailed returns with GARCH-like volatility clustering (for tests/demos)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n_assets, n_assets))
    C = A @ A.T + n_assets * np.eye(n_assets)
    d = np.sqrt(np.diag(C)); C = C / np.outer(d, d)
    L = np.linalg.cholesky(C)
    base = np.linspace(0.008, 0.015, n_assets)
    z = rng.standard_t(df, size=(n_days, n_assets)) / np.sqrt(df / (df - 2))
    z = z @ L.T
    out = np.empty_like(z)
    h = np.ones(n_assets)
    for t in range(n_days):
        out[t] = z[t] * base * np.sqrt(h) + 0.0003
        if vol_clusters:
            h = 0.05 + 0.1 * (out[t] / base) ** 2 + 0.85 * h
    idx = pd.bdate_range("2010-01-01", periods=n_days)
    return pd.DataFrame(out, index=idx, columns=[f"A{i}" for i in range(n_assets)])
