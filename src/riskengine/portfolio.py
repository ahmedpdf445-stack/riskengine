"""Portfolio container."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Portfolio:
    """Holdings as market values (currency units). Weights derive from them.

    returns: DataFrame of simple periodic asset returns (columns match holdings keys).
    """
    holdings: dict
    returns: pd.DataFrame
    name: str = "portfolio"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        missing = [k for k in self.holdings if k not in self.returns.columns]
        if missing:
            raise ValueError(f"no returns for: {missing}")
        if not np.isfinite(list(self.holdings.values())).all():
            raise ValueError("non-finite holding")
        if self.returns.isna().any().any():
            raise ValueError("returns contain NaN")
        self.returns = self.returns[list(self.holdings)]

    @property
    def assets(self): return list(self.holdings)

    @property
    def values(self) -> np.ndarray: return np.array([self.holdings[a] for a in self.assets], float)

    @property
    def nav(self) -> float: return float(self.values.sum())

    @property
    def gross(self) -> float: return float(np.abs(self.values).sum())

    @property
    def weights(self) -> np.ndarray: return self.values / self.nav

    def pnl_series(self) -> pd.Series:
        """Historical P&L of today's holdings (static positions)."""
        return pd.Series(self.returns.values @ self.values, index=self.returns.index, name="pnl")

    def return_series(self) -> pd.Series:
        return self.pnl_series() / self.nav
