# Methodology — Factor & Regime-Aware Portfolio Optimizer

## Objective
Detect market volatility regimes, estimate expected returns and shrunk covariance, construct constrained portfolio weights (mean-variance or risk parity), and evaluate performance via walk-forward backtesting net of transaction costs.

## Data
- Multi-asset ETF price/volume series (e.g., SPY, TLT, GLD, BIL) via yfinance.
- Ingestion downloads data with bounded retries and backoff, writes an atomic Parquet cache keyed by source digest + transform version.
- No raw data is stored in Git; caches live in `data/cache/` (excluded).

## Features & Model
- Daily returns computed from adjusted close prices.
- Volatility regime classification: rolling 60-day volatility compared to its median (>1.5× = high_vol, <0.5× = low_vol, else normal).
- Ledoit-Wolf shrunk covariance estimation for stable portfolio weights.
- Mean-variance optimization: w = (1/risk_aversion) × Σ⁻¹μ, clipped to [min_weight, max_weight], no shorting, renormalized to sum=1.
- Risk parity: inverse-volatility weights.

## Metrics
- Expected return, volatility, Sharpe ratio, annualized return/vol
- Max drawdown, VaR 95%, CVaR 95%
- Walk-forward backtest with periodic rebalancing and transaction cost drag (basis points)
- Portfolio turnover across rebalances

## Financial Math Policy
All portfolio math uses exact `Decimal` and integer basis points where applicable (e.g., weighted return in bps). Optimization and backtest use float64 for linear algebra but report metrics as Decimal-rounded values for display.

## Guardrails & Disclaimers
- No shorting; weights bounded by user controls.
- Backtest assumes daily rebalancing with slippage/fee drag in bps.
- All outputs are analytical demonstrations, not investment advice.
- Past performance does not predict future results.
