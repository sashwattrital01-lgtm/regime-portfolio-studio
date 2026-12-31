# Factor & Regime-Aware Multi-Asset Portfolio Optimizer

Production-oriented quantitative finance application for regime detection, portfolio optimization, and walk-forward backtesting.

## Architecture

```mermaid
flowchart LR
    Raw[ETF price data via yfinance] --> Ingest[Ingestion: download, retry/backoff, atomic Parquet cache]
    Ingest --> EDA[Statistical EDA: returns, volatility, max drawdown, correlation, regimes]
    EDA --> Optimize[Quant Engine: Ledoit-Wolf covariance, mean-variance / risk parity weights]
    Optimize --> Backtest[Walk-forward backtest: rebalancing, transaction costs, Sharpe, MDD, VaR/CVaR]
    Backtest --> API[FastAPI Decimal API]
    API --> Weights[POST /v1/optimize: portfolio weights]
    API --> BacktestAPI[POST /v1/backtest: walk-forward results]
    API --> ReturnBPS[POST /v1/return-bps: weighted return in exact bps]
    API --> Report[GET /v1/report.csv | /v1/report.pdf]
    API --> UI[Interactive dashboard: regime detection, weight controls, backtest results]
```

## UI / Dashboard Preview

![Regime-Aware Portfolio Optimizer Dashboard](docs/assets/dashboard-preview.svg)

The interactive dashboard (`web/index.html`) connects to the FastAPI service at `http://localhost:8000` and provides:

- **KPI cards** with tabular-nums monospace formatting for expected return, volatility, Sharpe ratio
- **Method, risk aversion, min/max weight controls** with live optimization
- **Walk-forward backtest results** with total return, annualized return, max drawdown, VaR 95%
- **Optimal weights table** with asset-level allocations
- **CSV and PDF export** tied to the active run ID
- **Dark/light mode support** with high-contrast institutional styling

## Financial Math Policy
Weighted returns and fees use exact `Decimal` and integer basis points end-to-end. Portfolio optimization and backtesting use float64 linear algebra with Decimal-rounded reporting. No unrounded float currency math for displayed values.

## Quick Start

```powershell
# 1. Install Python dependencies
pip install fastapi uvicorn pandas scikit-learn joblib pyarrow reportlab yfinance

# 2. Start the API
uvicorn regime_portfolio_studio.service.api:app --reload

# 3. Ingest market data
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"tickers":["SPY","TLT","GLD","BIL"],"start":"2020-01-01","end":"2024-12-31","transform_version":"v1"}'

# 4. Optimize portfolio
curl -X POST http://localhost:8000/v1/optimize \
  -H "Content-Type: application/json" \
  -d '{"tickers":["SPY","TLT","GLD","BIL"],"method":"mean_variance","risk_aversion":1.0,"min_weight":0.0,"max_weight":0.5}'

# 5. Run walk-forward backtest
curl -X POST http://localhost:8000/v1/backtest \
  -H "Content-Type: application/json" \
  -d '{"tickers":["SPY","TLT","GLD","BIL"],"method":"mean_variance","lookback":252,"rebalance_days":21,"transaction_cost_bps":5}'

# 6. Weighted return in basis points
curl -X POST http://localhost:8000/v1/return-bps \
  -H "Content-Type: application/json" \
  -d '{"weights":["0.45","0.25","0.15","0.15"],"expected_returns":["0.095","0.048","0.060","0.052"],"fee_bps":10}'

# 7. Open the dashboard
#    web/index.html (connects to http://localhost:8000)
```

## Run Tests

```powershell
pip install pytest
python -m pytest tests/ -v
```

## Repository Contents

| Path | Purpose |
|------|---------|
| `src/regime_portfolio_studio/ingestion.py` | Market data download, retry/backoff, Parquet cache |
| `src/regime_portfolio_studio/eda.py` | Returns, volatility, max drawdown, correlation, regime periods |
| `src/regime_portfolio_studio/engine.py` | Shrunk covariance, optimization, backtest, VaR/CVaR, MDD |
| `src/regime_portfolio_studio/service/api.py` | FastAPI catalog, ingest, optimize, backtest, return-bps, reports |
| `src/regime_portfolio_studio/service/engine.py` | Decimal bps conversion helpers |
| `tests/test_full.py` | Unit + API tests for ingestion, EDA, engine, and service |
| `web/index.html` | Interactive dashboard: regime detection, weight controls, backtest, CSV/PDF export |
| `docs/methodology.md` | Methodology, optimization formulation, guardrails, disclaimers |

## Repository Structure

```
regime-portfolio-studio/
  CONTEXT.md                 responsibilities, contracts, published URL
  ARCHITECTURE.md            Mermaid data-flow diagram
  README.md                  setup, quick start, tests, structure
  .gitignore                 excludes caches, env, node_modules, pycache
  src/regime_portfolio_studio/
    ingestion.py
    eda.py
    engine.py
    service/api.py
    service/engine.py
  tests/test_full.py
  web/index.html
  docs/methodology.md
  artifacts/                 serialized model artifacts (excluded from Git)
  data/cache/                versioned Parquet cache (excluded from Git)
  .github/workflows/ci.yml   CI test workflow
```

## Disclaimer
Model outputs, backtest metrics, portfolio weights, and risk figures are analytical demonstrations only and do not constitute investment advice. Use at your own risk.

## Repository
https://github.com/sashwattrital01-lgtm/regime-portfolio-studio
