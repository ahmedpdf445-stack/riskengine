# Methodology

Conventions: P&L is in currency, VaR and ES are positive losses, confidence c=0.99 means a 1% tail. Positions are static, linear (delta-one) exposures; returns are simple returns.

**Historical.** VaR = the ceil(c·n)-th smallest loss; ES = mean of losses >= VaR.

**Delta-normal.** VaR = z_c·sqrt(x'Σx) − μ, ES = σ·φ(z_c)/(1−c) − μ.

**Delta-Student-t.** Returns scaled to variance σ². VaR = sqrt((ν−2)/ν)·t_ν⁻¹(c)·σ; ES uses the closed form (φ_t(q)/(1−c))·(ν+q²)/(ν−1).

**Cornish-Fisher.** Adjusts the normal quantile with sample skew S and excess kurtosis K: z_cf = z + (z²−1)S/6 + (z³−3z)K/24 − (2z³−5z)S²/36. Only reliable for moderate skew/kurtosis; the expansion can be non-monotone.

**EWMA.** RiskMetrics covariance with λ=0.94 (zero mean), then delta-normal.

**Filtered historical simulation.** Returns are standardised by EWMA volatility and rescaled to the next-day volatility forecast (Hull-White), then historical VaR/ES.

**Monte Carlo.** Multivariate normal, or multivariate-t with ν degrees of freedom scaled to the same covariance. Covariance repaired with eigenvalue clipping if needed.

**EVT.** Peaks-over-threshold: fit a Generalised Pareto to exceedances over the q-quantile of losses. VaR = u + (β/ξ)((n(1−c)/N_u)^−ξ − 1); ES = (VaR + β − ξu)/(1−ξ). Requires ξ<1 and at least 30 exceedances.

**Covariance.** Ledoit-Wolf shrinks the sample covariance toward μI with the analytic intensity from Ledoit and Wolf (2004).

**Risk contribution.** For delta-normal VaR (homogeneous of degree 1), component_i = x_i·∂VaR/∂x_i = x_i·z·(Σx)_i/σ_p, and components sum to VaR exactly (Euler).

**Factor model.** Per-asset OLS: r = α + Bf + e. Σ = BΣ_fB' + diag(σ_e²). Factor contribution to systematic variance: b_k(Σ_f b)_k with b = B'x.

**Reverse stress.** Minimise the Mahalanobis distance s'Σ⁻¹s subject to x's = −L; solution s = −L·Σx/(x'Σx).

**Backtesting.** Exceptions I_t = 1{loss_t > VaR_t}. Kupiec: LR_pof ~ χ²(1). Christoffersen independence on the first-order Markov chain of exceptions, LR ~ χ²(1); conditional coverage = sum, χ²(2). Basel zones for 250 days at 99%: green 0-4, yellow 5-9, red 10+. Acerbi-Szekely Z2 = Σ L_t·I_t/ES_t /(T(1−c)) − 1, positive means ES underestimated.

**Multi-day horizons.** Scaled by sqrt(h). This is an approximation.
