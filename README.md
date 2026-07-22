# Quant Research Platform

*Finding alpha under real-world constraints.*

A self-contained systematic research platform covering factor research, Bayesian
statistics, regime detection, risk modeling, and portfolio construction. The core
statistical engines — MCMC, the Hidden Markov Model, the Kalman filter, Hierarchical
Risk Parity, Extreme Value Theory, copulas — are implemented from first principles
rather than imported from a black-box library, to demonstrate the mechanics behind
each method rather than just calling an API.

> **Note:** all market and fundamentals data is **synthetic**, generated via known
> statistical processes (regime-switching returns, realistic volume, macro series).
> In production, `QRP_DataPipeline` would be swapped for real feeds (Yahoo Finance /
> IBKR, the FRED API, SEC EDGAR) without changing anything downstream — that's the
> point of building the system in layers.

## What it does

The platform runs end to end on a simulated universe of 12 assets over ~6 years of
daily data, moving through four market regimes (bull / bear / sideways / crash):

| Stage | Component | What it covers |
|---|---|---|
| 1 | **Data Pipeline** | Regime-switching price/volume simulation, macro series (rates, VIX), fundamentals |
| 2 | **Factor Library** | Momentum, realized volatility, Shannon-entropy momentum, Hurst exponent, order-flow imbalance, PEAD drift, volatility clustering, value, size |
| 3 | **Bayesian Statistics** | Custom Metropolis-Hastings MCMC regression; Gibbs-sampled hierarchical shrinkage of expected returns |
| 4 | **Regime Detection** | Gaussian Hidden Markov Model (self-written Baum-Welch/EM) — identifies bull/bear/sideways/crash without ever seeing true labels |
| 5 | **Kalman Filter** | Time-varying hedge ratio and spread z-score for pairs trading |
| 6 | **Copulas** | Gaussian vs. Student-t copula — quantifies how much a linear correlation matrix underestimates joint tail risk |
| 7 | **Extreme Value Theory** | Peaks-over-Threshold / GPD fit for VaR and Expected Shortfall, compared to a normal-distribution baseline |
| 8 | **Stochastic Processes** | GBM, Merton jump-diffusion, Heston stochastic volatility, Ornstein-Uhlenbeck |
| 9 | **Portfolio Optimization** | Markowitz mean-variance, Risk Parity, Hierarchical Risk Parity (López de Prado), Black-Litterman, Kelly criterion |
| 10 | **Backtesting Engine** | Vectorized, transaction costs + slippage + borrow cost, walk-forward splits, bootstrap Sharpe confidence interval |
| 11 | **Factor Attribution** | Fama-French/Carhart-style regression (MKT, SMB, HML, MOM) |

The demo run wires all eleven stages together into one pipeline — data →
signals → Bayesian inference → regime-aware risk-managed portfolio → backtest →
attribution — and prints a dashboard summary plus saves a 4-panel chart.

## Background

This project grew out of my bachelor's thesis, *Commodity Time Series Momentum and
the Impact of Market Stress* (Stockholm University, grade A), which studied momentum
anomalies and volatility-adjusted trading strategies in commodity futures.

## Tech stack

Python · NumPy · pandas · SciPy (stats, optimize, hierarchical clustering) ·
Matplotlib

## Project structure

```
quant-research-platform/
├── quant_research_platform.py   # full platform: 11 components + demo runner
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt
python quant_research_platform.py
```

This prints a full research log to the console and saves `qrp_dashboard.png`
(equity curve, drawdown, regime timeline, loss distribution with EVT VaR) to the
working directory.

## Disclaimer

All data is synthetic and generated for demonstration purposes. Nothing here is
investment advice or a recommendation to trade any security.

## License

MIT — see [LICENSE](LICENSE).
