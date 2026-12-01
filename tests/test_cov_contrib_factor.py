import numpy as np, pandas as pd, pytest
from riskengine import *
from riskengine.contribution import incremental_var, historical_es_contributions
from riskengine.covariance import corr_from_cov

def test_cov_psd_and_symmetric(rets):
    for C in (sample_cov(rets.values), ewma_cov(rets.values), ledoit_wolf_cov(rets.values)):
        assert np.allclose(C, C.T); assert np.linalg.eigvalsh(C).min() > 0

def test_ledoit_wolf_improves_conditioning_small_sample(rets):
    X = rets.values[:40]
    assert np.linalg.cond(ledoit_wolf_cov(X)) < np.linalg.cond(sample_cov(X))

def test_ewma_lambda_one_equals_second_moment():
    X = np.random.default_rng(0).normal(size=(500, 3))
    assert np.allclose(ewma_cov(X, 1.0), X.T @ X / 500)

def test_nearest_psd_fixes_bad_matrix():
    C = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    assert np.linalg.eigvalsh(C).min() < 0
    assert np.linalg.eigvalsh(nearest_psd(C)).min() >= 0

def test_euler_contributions_sum_to_var(pf):
    C = sample_cov(pf.returns.values)
    rc = risk_contributions(pf.values, C, 0.99, pf.assets)
    assert rc.component_var.sum() == pytest.approx(parametric_var_es(pf.values, C, 0.99).var)
    assert rc.pct_contribution.sum() == pytest.approx(1)

def test_marginal_var_matches_finite_difference(pf):
    C = sample_cov(pf.returns.values); x = pf.values; h = 1.0
    base = parametric_var_es(x, C).var; y = x.copy(); y[2] += h
    fd = (parametric_var_es(y, C).var - base) / h
    assert fd == pytest.approx(risk_contributions(x, C).marginal_var.iloc[2], rel=1e-4)

def test_incremental_var_positive_for_long_only(pf):
    C = sample_cov(pf.returns.values)
    assert incremental_var(pf.values, C, 0) > 0

def test_hist_es_contrib_sums(pf):
    out = historical_es_contributions(pf.returns.values, pf.values, 0.95, pf.assets)
    assert out.pct_contribution.sum() == pytest.approx(1)

def test_hedged_pair_has_zero_risk():
    C = np.array([[1e-4, 1e-4], [1e-4, 1e-4]])
    assert parametric_var_es([1e6, -1e6], C).var == pytest.approx(0, abs=1e-6)

def test_factor_model_recovers_betas():
    rng = np.random.default_rng(0); n = 4000
    f = pd.DataFrame(rng.normal(0, 0.01, (n, 2)), columns=["mkt", "val"])
    B = np.array([[1.0, 0.5], [0.8, -0.3], [1.2, 0.0]])
    a = pd.DataFrame(f.values @ B.T + rng.normal(0, 0.003, (n, 3)), columns=list("XYZ"))
    fm = FactorModel(a, f)
    assert np.allclose(fm.B, B, atol=0.05)
    d = fm.decompose([1e6, 1e6, 1e6])
    assert d["systematic_share"] + d["idio_share"] == pytest.approx(1)
    assert d["factor_variance_share"].sum() == pytest.approx(d["systematic_share"])
    assert np.allclose(np.diag(fm.asset_cov()), a.var().values, rtol=0.1)

def test_factor_shock_pnl_linear():
    rng = np.random.default_rng(1); n = 1000
    f = pd.DataFrame(rng.normal(0, 0.01, (n, 1)), columns=["mkt"])
    a = pd.DataFrame({"X": 1.5 * f["mkt"] + rng.normal(0, 0.001, n)})
    assert FactorModel(a, f).factor_shock_pnl([1000], {"mkt": -0.1}) == pytest.approx(-150, rel=0.05)

def test_factor_model_too_few_obs():
    f = pd.DataFrame(np.zeros((5, 2)), columns=["a", "b"]); 
    with pytest.raises(ValueError): FactorModel(f.copy(), f)
