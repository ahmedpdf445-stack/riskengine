import numpy as np, pytest
from riskengine import *
from riskengine.var import historical_var_es

def test_kupiec_accepts_correct_rate():
    e = np.zeros(1000, bool); e[:10] = True
    assert not kupiec_pof(e, 0.99)["reject_5pct"]

def test_kupiec_rejects_too_many():
    e = np.zeros(1000, bool); e[:40] = True
    r = kupiec_pof(e, 0.99); assert r["reject_5pct"] and r["p_value"] < 0.001

def test_kupiec_zero_exceptions_no_nan():
    assert np.isfinite(kupiec_pof(np.zeros(250, bool))["lr"])

def test_independence_detects_clustering():
    e = np.zeros(1000, bool); e[100:110] = True
    assert christoffersen_independence(e)["reject_5pct"]
    spread = np.zeros(1000, bool); spread[::100] = True
    assert not christoffersen_independence(spread)["reject_5pct"]

def test_cc_combines():
    e = np.zeros(1000, bool); e[100:130] = True
    assert christoffersen_cc(e)["reject_5pct"]

def test_traffic_light():
    assert [basel_traffic_light(i) for i in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]

def test_backtest_iid_normal_well_calibrated():
    pnl = np.random.default_rng(7).normal(0, 1, 6000)
    bt = backtest_var(pnl, historical_var_es, window=1000, confidence=0.95)
    assert bt["rate"] == pytest.approx(0.05, abs=0.012)
    assert not bt["kupiec"]["reject_5pct"]

def test_backtest_no_lookahead():
    pnl = np.random.default_rng(0).normal(0, 1, 800); seen = []
    def m(h, c): seen.append(len(h)); return historical_var_es(h, c)
    backtest_var(pnl, m, window=500)
    assert all(s == 500 for s in seen) and len(seen) == 300

def test_backtest_detects_underestimating_model():
    rng = np.random.default_rng(3)
    pnl = np.concatenate([rng.normal(0, 1, 1500), rng.normal(0, 3, 500)])   # vol regime shift
    bt = backtest_var(pnl, historical_var_es, window=500, confidence=0.99)
    assert bt["kupiec"]["reject_5pct"] and bt["es_test"]["z2"] > 0

def test_fhs_beats_static_hs_under_vol_clustering():
    from riskengine.data import synthetic_returns
    r = synthetic_returns(4000, 1, seed=11).iloc[:, 0].values * 1e6
    hs = backtest_var(r, historical_var_es, 500, 0.99)
    fh = backtest_var(r, lambda h, c: filtered_historical_var_es(h / 1e6, 1e6, c), 500, 0.99)
    assert fh["independence"]["lr"] < hs["independence"]["lr"]

def test_es_test_perfect_model_near_zero():
    rng = np.random.default_rng(1); x = rng.normal(0, 1, 200_000)
    from scipy import stats
    z = stats.norm.ppf(0.99); v = np.full_like(x, z); es = np.full_like(x, stats.norm.pdf(z) / 0.01)
    assert abs(es_backtest_acerbi_szekely(x, v, es, 0.99)["z2"]) < 0.05

def test_metrics():
    r = np.array([0.1, -0.5, 0.2])
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert drawdown_series(r).iloc[0] == 0
    assert np.isnan(sharpe(np.zeros(10)))
    assert summary_stats(np.random.default_rng(0).normal(0.0005, 0.01, 500))["n"] == 500
