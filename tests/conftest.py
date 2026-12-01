import pytest
from riskengine.data import synthetic_returns
from riskengine.portfolio import Portfolio

@pytest.fixture(scope="session")
def rets(): return synthetic_returns(3000, 5, seed=42)

@pytest.fixture
def pf(rets): return Portfolio({c: 1e6 * (i + 1) for i, c in enumerate(rets.columns)}, rets, "test")
