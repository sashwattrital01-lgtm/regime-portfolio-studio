# Architecture — regime-portfolio-studio

```mermaid
flowchart LR
    Raw[ETF price data via yfinance] --> Ingest[Ingestion: download with retry/backoff, atomic Parquet cache]
    Ingest --> EDA[Statistical EDA: returns, volatility, max drawdown, correlation matrices, regime periods]
    EDA --> Optimize[Quant Engine: Ledoit-Wolf shrunk covariance, mean-variance / risk parity weights]
    Optimize --> Backtest[Walk-forward backtest: rebalancing, transaction cost drag, Sharpe, MDD, VaR/CVaR]
    Backtest --> API[FastAPI Decimal API: /v1/catalog, /v1/ingest, /v1/optimize, /v1/backtest, /v1/return-bps, /v1/runs/{id}, /v1/report.csv, /v1/report.pdf]
    API --> UI[Interactive dashboard: regime detection, weight sliders, backtest results, CSV/PDF export]
    API --> BPS[Weighted return in exact basis points: Decimal arithmetic]
```

**Financial math policy:** `Decimal` and integer basis points end-to-end for weighted returns and fees; float64 linear algebra for optimization with Decimal-rounded reporting.
