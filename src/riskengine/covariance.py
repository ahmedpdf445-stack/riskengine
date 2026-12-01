"""Covariance estimators."""
from __future__ import annotations
import numpy as np


def sample_cov(R) -> np.ndarray:
    return np.cov(np.asarray(R, float), rowvar=False)


def ewma_cov(R, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics exponentially weighted covariance (zero-mean)."""
    X = np.asarray(R, float)
    n = X.shape[0]
    w = lam ** np.arange(n - 1, -1, -1)
    w = w / w.sum()
    return (X * w[:, None]).T @ X


def ledoit_wolf_cov(R) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage toward scaled identity."""
    X = np.asarray(R, float)
    n, p = X.shape
    X = X - X.mean(0)
    S = X.T @ X / n
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / (n * n) / p
    b2 = min(b2, d2)
    delta = b2 / d2 if d2 > 0 else 0.0
    return delta * mu * np.eye(p) + (1 - delta) * S


def nearest_psd(C, eps: float = 1e-10) -> np.ndarray:
    """Clip negative eigenvalues to make a symmetric matrix positive semi-definite."""
    C = (C + C.T) / 2
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, eps, None)) @ V.T


def corr_from_cov(C):
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)
