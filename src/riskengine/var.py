"""Value-at-Risk and Expected Shortfall. All results are positive loss numbers in currency units
(or return units when computed from a return series via `scale=1`).
Convention: confidence c=0.99 means the loss exceeded with probability 1-c."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import stats
from .covariance import ewma_cov, nearest_psd


@dataclass
class VarResult:
    var: float
    es: float
    confidence: float
    horizon: int
    method: str

    def as_dict(self): return self.__dict__.copy()


def _check(c):
    if not 0.5 < c < 1: raise ValueError("confidence must be in (0.5,1)")


def _hz(h): return np.sqrt(h)


def _var_es_from_losses(losses, c):
    losses = np.sort(np.asarray(losses, float))
    n = len(losses)
    k = int(np.ceil(c * n)) - 1
    var = losses[min(k, n - 1)]
    tail = losses[losses >= var]
    es = tail.mean() if len(tail) else var
    return float(max(var, 0.0)), float(max(es, 0.0))


def historical_var_es(pnl, confidence=0.99, horizon=1) -> VarResult:
    """Empirical VaR/ES from a P&L series. Horizon via square-root-of-time (an approximation)."""
    _check(confidence)
    v, e = _var_es_from_losses(-np.asarray(pnl, float), confidence)
    return VarResult(v * _hz(horizon), e * _hz(horizon), confidence, horizon, "historical")


def parametric_var_es(values, cov, confidence=0.99, horizon=1, mean=None, dist="normal", df=6) -> VarResult:
    """Delta-normal (or Student-t scaled) VaR. values: position values, cov: return covariance."""
    _check(confidence)
    x = np.asarray(values, float); C = np.asarray(cov, float)
    sd = float(np.sqrt(x @ C @ x)) * _hz(horizon)
    mu = 0.0 if mean is None else float(np.asarray(mean) @ x) * horizon
    if dist == "normal":
        z = stats.norm.ppf(confidence)
        var = z * sd - mu
        es = sd * stats.norm.pdf(z) / (1 - confidence) - mu
    elif dist == "t":
        if df <= 2: raise ValueError("df must be >2")
        sc = np.sqrt((df - 2) / df)
        q = stats.t.ppf(confidence, df)
        var = sc * q * sd - mu
        es = sc * sd * (stats.t.pdf(q, df) / (1 - confidence)) * (df + q * q) / (df - 1) - mu
    else:
        raise ValueError("dist must be normal|t")
    return VarResult(float(max(var, 0)), float(max(es, 0)), confidence, horizon, f"parametric-{dist}")


def cornish_fisher_var(pnl, confidence=0.99, horizon=1) -> VarResult:
    """Cornish-Fisher VaR adjusting the normal quantile for sample skew/kurtosis."""
    _check(confidence)
    r = np.asarray(pnl, float)
    mu, sd = r.mean(), r.std(ddof=1)
    s, k = stats.skew(r), stats.kurtosis(r)
    z = stats.norm.ppf(1 - confidence)
    zc = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    var = -(mu + zc * sd)
    h, e = _var_es_from_losses(-r, confidence)
    return VarResult(float(max(var, 0)) * _hz(horizon), e * _hz(horizon), confidence, horizon, "cornish-fisher")


def ewma_var_es(values, returns, confidence=0.99, horizon=1, lam=0.94) -> VarResult:
    r = parametric_var_es(values, ewma_cov(returns, lam), confidence, horizon)
    r.method = f"ewma-{lam}"
    return r


def filtered_historical_var_es(pnl_returns, nav, confidence=0.99, horizon=1, lam=0.94) -> VarResult:
    """Volatility-filtered historical simulation (Hull-White): rescale returns to current EWMA vol."""
    r = np.asarray(pnl_returns, float)
    var_t = np.empty_like(r); var_t[0] = r[:20].var() if len(r) > 20 else r.var()
    for t in range(1, len(r)):
        var_t[t] = lam * var_t[t - 1] + (1 - lam) * r[t - 1] ** 2
    sig = np.sqrt(var_t)
    nxt = np.sqrt(lam * var_t[-1] + (1 - lam) * r[-1] ** 2)
    scaled = r / sig * nxt
    v, e = _var_es_from_losses(-scaled * nav, confidence)
    return VarResult(v * _hz(horizon), e * _hz(horizon), confidence, horizon, "filtered-historical")


def monte_carlo_var_es(values, cov, confidence=0.99, horizon=1, n_sims=100_000, dist="normal",
                       df=5, mean=None, seed=None) -> VarResult:
    """Monte Carlo with multivariate normal or multivariate-t (scaled to the same covariance)."""
    _check(confidence)
    pnl = simulate_pnl(values, cov, horizon, n_sims, dist, df, mean, seed)
    v, e = _var_es_from_losses(-pnl, confidence)
    return VarResult(v, e, confidence, horizon, f"monte-carlo-{dist}")


def simulate_pnl(values, cov, horizon=1, n_sims=100_000, dist="normal", df=5, mean=None, seed=None):
    rng = np.random.default_rng(seed)
    x = np.asarray(values, float)
    C = nearest_psd(np.asarray(cov, float)) * horizon
    L = np.linalg.cholesky(C + 1e-14 * np.eye(len(x)))
    z = rng.standard_normal((n_sims, len(x)))
    if dist == "t":
        w = rng.chisquare(df, n_sims) / df
        z = z / np.sqrt(w)[:, None] * np.sqrt((df - 2) / df)
    elif dist != "normal":
        raise ValueError("dist must be normal|t")
    rets = z @ L.T
    if mean is not None: rets = rets + np.asarray(mean) * horizon
    return rets @ x
