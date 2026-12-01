# Limitations (read before use)

- **Scope.** Linear, delta-one exposures only. No options/Greeks, bonds/duration/convexity, derivatives pricing, credit, FX translation, or liquidity-adjusted VaR.
- **Static positions.** No rebalancing, no intraday risk, no trade-level data.
- **Horizon scaling.** Multi-day VaR uses sqrt-of-time; it is wrong under volatility clustering and serial correlation. Prefer simulation of multi-day paths for real use (not implemented).
- **Data.** The Yahoo loader uses an unofficial public endpoint and may break or be rate-limited. Adjusted closes, no survivorship or corporate-action checks. Use a licensed data source in production.
- **Model risk.** On real data most models fail conditional coverage (see VALIDATION.md). The report shows several methods side by side for this reason.
- **Estimation error.** 500 days of data gives a small number of 99% tail observations; EVT and Cornish-Fisher are noisy.
- **Not regulatory.** Not an FRTB/Basel/SEC Rule 18f-4 implementation, not audited, no governance or entitlements, no audit trail, no scale testing (single process, in-memory).
- **Not comparable to institutional platforms.** Aladdin-class systems are different products built by large teams with proprietary data. This project is an open, tested, documented foundation.
- **Not advice.** No warranty (see LICENSE).
