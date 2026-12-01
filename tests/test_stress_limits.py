import numpy as np, pandas as pd, pytest
from riskengine import *
from riskengine.stress import run_scenarios, worst_windows, STANDARD_SCENARIOS
from riskengine.limits import position_metrics, format_alerts

def test_scenario_pnl(pf):
    r = apply_scenario(pf, Scenario("x", {"A0": -0.5}, default_shock=0.1))
    exp = -0.5 * pf.holdings["A0"] + 0.1 * (pf.nav - pf.holdings["A0"])
    assert r["pnl"] == pytest.approx(exp)
    assert r["by_asset"].sum() == pytest.approx(r["pnl"])

def test_run_scenarios_table(pf):
    t = run_scenarios(pf, STANDARD_SCENARIOS)
    assert t.loc["equity_crash_-20", "pnl_pct_nav"] == pytest.approx(-0.2)

def test_historical_scenario_compounding(pf):
    w = pf.returns.index[10], pf.returns.index[20]
    r = historical_scenario(pf, *w)
    cum = (1 + pf.returns.loc[w[0]:w[1]]).prod() - 1
    assert r["pnl"] == pytest.approx((cum.values * pf.values).sum())

def test_historical_scenario_empty(pf):
    with pytest.raises(ValueError): historical_scenario(pf, "1900-01-01", "1900-02-01")

def test_worst_windows_sorted_nonoverlap(pf):
    w = worst_windows(pf, 10, 4)
    assert list(w.pnl) == sorted(w.pnl) and (w.pnl < 0).all()

def test_reverse_stress_hits_target(pf):
    C = sample_cov(pf.returns.values); s = reverse_stress(pf.values, C, 5e6)
    assert (pf.values @ s.values) == pytest.approx(-5e6)

def test_reverse_stress_is_min_distance(pf):
    C = sample_cov(pf.returns.values); Ci = np.linalg.inv(C); s = reverse_stress(pf.values, C, 1e6).values
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.normal(size=len(s)); d -= pf.values * (d @ pf.values) / (pf.values @ pf.values)  # keep x's fixed
        t = s + 1e-3 * d
        assert t @ Ci @ t >= s @ Ci @ s - 1e-9

def test_limit_status_levels():
    l = Limit("v", "m", hard=10, soft=8)
    assert l.evaluate(7)["status"] == "OK" and l.evaluate(9)["status"] == "WARNING" and l.evaluate(11)["status"] == "BREACH"

def test_default_soft_80pct():
    assert Limit("v", "m", 10).evaluate(8.5)["status"] == "WARNING"

def test_check_limits_and_alerts(pf):
    ls = LimitSet([Limit("pos", "max_position_pct_gross", 0.2), Limit("n", "n_positions", 100)])
    rep = check_limits(ls, position_metrics(pf))
    assert not rep["ok"] and len(rep["breaches"]) == 1
    assert format_alerts(rep)[0].startswith("[BREACH]")

def test_missing_metric_raises():
    with pytest.raises(KeyError): LimitSet([Limit("a", "zzz", 1)]).check({})

def test_position_metrics_hhi_equal_weights():
    from riskengine.portfolio import Portfolio
    r = pd.DataFrame(np.zeros((5, 4)), columns=list("abcd"))
    m = position_metrics(Portfolio({c: 100 for c in "abcd"}, r))
    assert m["hhi"] == pytest.approx(0.25)

def test_portfolio_validation(rets):
    with pytest.raises(ValueError): Portfolio({"nope": 1}, rets)
    bad = rets.copy(); bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError): Portfolio({"A0": 1}, bad)
