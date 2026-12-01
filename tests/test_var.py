import numpy as np, pytest
from scipy import stats
from riskengine import *
from riskengine.var import simulate_pnl

def test_historical_known_quantile():
    pnl = -np.arange(1, 101, dtype=float)   # losses 1..100
    r = historical_var_es(pnl, 0.95)
    assert r.var == 95 and r.es == pytest.approx(np.mean(range(95, 101)))

def test_parametric_normal_closed_form():
    C = np.array([[0.0004]]); r = parametric_var_es([1e6], C, 0.99)
    assert r.var == pytest.approx(1e6 * 0.02 * stats.norm.ppf(0.99))
    z = stats.norm.ppf(0.99)
    assert r.es == pytest.approx(1e6 * 0.02 * stats.norm.pdf(z) / 0.01)

def test_es_geq_var_all_methods(pf):
    pnl = pf.pnl_series().values; C = sample_cov(pf.returns.values)
    for r in [historical_var_es(pnl), parametric_var_es(pf.values, C), parametric_var_es(pf.values, C, dist="t"),
              cornish_fisher_var(pnl), filtered_historical_var_es(pf.return_series().values, pf.nav),
              monte_carlo_var_es(pf.values, C, seed=1), evt_var_es(pnl)]:
        assert r.es >= r.var > 0

def test_horizon_sqrt_scaling():
    pnl = np.random.default_rng(0).normal(0, 1, 2000)
    assert historical_var_es(pnl, 0.99, 10).var == pytest.approx(historical_var_es(pnl, 0.99, 1).var * np.sqrt(10))

def test_monte_carlo_matches_parametric_normal(pf):
    C = sample_cov(pf.returns.values)
    mc = monte_carlo_var_es(pf.values, C, 0.99, n_sims=400_000, seed=3)
    pa = parametric_var_es(pf.values, C, 0.99)
    assert mc.var == pytest.approx(pa.var, rel=0.02)
    assert mc.es == pytest.approx(pa.es, rel=0.03)

def test_mc_t_has_same_variance_fatter_tail():
    C = np.array([[1e-4]]); sims = simulate_pnl([1.0], C, 1, 400_000, "t", 4, seed=1)
    assert sims.std() == pytest.approx(0.01, rel=0.05)
    assert monte_carlo_var_es([1.0], C, 0.999, n_sims=400_000, dist="t", df=4, seed=1).var > \
           monte_carlo_var_es([1.0], C, 0.999, n_sims=400_000, seed=1).var

def test_parametric_t_es_exceeds_normal_deep_tail():
    C = np.array([[1e-4]])
    assert parametric_var_es([1], C, 0.999, dist="t", df=4).es > parametric_var_es([1], C, 0.999).es

def test_cornish_fisher_reduces_to_normal_for_gaussian():
    x = np.random.default_rng(1).normal(0, 0.01, 200_000)
    assert cornish_fisher_var(x, 0.99).var == pytest.approx(stats.norm.ppf(0.99) * 0.01, rel=0.03)

def test_fhs_scales_with_current_vol():
    rng = np.random.default_rng(0)
    calm = rng.normal(0, 0.005, 1000); hot = np.concatenate([calm, rng.normal(0, 0.03, 30)])
    assert filtered_historical_var_es(hot, 1.0).var > 2 * filtered_historical_var_es(calm, 1.0).var

def test_evt_recovers_pareto_tail():
    rng = np.random.default_rng(5)
    x = -(rng.pareto(3.0, 20000) + 1) * 0.01           # alpha=3 -> xi=1/3
    from riskengine.evt import tail_index
    assert tail_index(x)["xi"] == pytest.approx(1 / 3, abs=0.08)
    true_var = 0.01 * (0.01) ** (-1 / 3)
    assert evt_var_es(x, 0.99).var == pytest.approx(true_var, rel=0.1)

def test_evt_too_few_data():
    with pytest.raises(ValueError): evt_var_es(np.random.default_rng(0).normal(size=100))

def test_invalid_confidence():
    with pytest.raises(ValueError): historical_var_es([1, 2, 3], 1.2)

def test_ewma_responds_to_recent_vol(rets):
    v = np.ones(rets.shape[1]) * 1e6
    base = ewma_var_es(v, rets.values).var
    shocked = rets.values.copy(); shocked[-20:] *= 4
    assert ewma_var_es(v, shocked).var > base
