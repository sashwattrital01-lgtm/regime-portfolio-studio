"""FastAPI service for regime-portfolio-studio.

Exposes catalog metadata, market data ingestion, regime detection, portfolio
optimization, walk-forward backtesting, and CSV/PDF report generation. All
financial math uses exact Decimal / basis-point arithmetic.
"""

from __future__ import annotations

import io
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from regime_portfolio_studio.eda import run_eda, summary_dict
from regime_portfolio_studio.engine import (
    ModelArtifact,
    compute_weighted_return_bps,
    load_artifact,
    max_drawdown,
    mean_variance_weights,
    portfolio_metrics,
    regime_from_volatility,
    risk_parity_weights,
    save_artifact,
    shrunk_covariance,
    var_cvar,
    walk_forward_backtest,
)
from regime_portfolio_studio.ingestion import download_prices, load_cache
from regime_portfolio_studio.service.engine import cents_to_dollars, to_cents

app = FastAPI(title="Factor & Regime-Aware Portfolio Optimizer", version="0.1.0")

ARTIFACTS_DIR = Path("artifacts")
CACHE_DIR = Path("data/cache")
RUNS_DIR = Path("data/runs")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TICKERS = ["SPY", "TLT", "GLD", "BIL"]


class CatalogResponse(BaseModel):
    name: str
    version: str
    monetary_unit: str
    financial_math: str
    endpoints: list[str]


class IngestRequest(BaseModel):
    tickers: list[str] = DEFAULT_TICKERS
    start: str = "2020-01-01"
    end: str = "2024-12-31"
    transform_version: str = "v1"


class IngestResponse(BaseModel):
    raw_rows: int
    cached_rows: int
    raw_digest: str
    cache_path: str


class OptimizeRequest(BaseModel):
    tickers: list[str] = DEFAULT_TICKERS
    method: str = "mean_variance"  # mean_variance or risk_parity
    risk_aversion: float = 1.0
    min_weight: float = 0.0
    max_weight: float = 0.5
    lookback: int = 252


class OptimizeResponse(BaseModel):
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe: float
    regime: str
    metrics: dict[str, float]


class BacktestRequest(BaseModel):
    tickers: list[str] = DEFAULT_TICKERS
    method: str = "mean_variance"
    lookback: int = 252
    rebalance_days: int = 21
    transaction_cost_bps: float = 5.0


class BacktestResponse(BaseModel):
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    turnover: float


class ReturnBpsRequest(BaseModel):
    weights: list[str]
    expected_returns: list[str]
    fee_bps: int = 0


class ReturnBpsResponse(BaseModel):
    return_bps: int


class RunRecord(BaseModel):
    run_id: str
    created_at_utc: str
    tickers: list[str]
    method: str
    weights: dict[str, float]
    metrics: dict[str, float]


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/catalog", response_model=CatalogResponse)
def catalog() -> CatalogResponse:
    return CatalogResponse(
        name="regime-portfolio-studio",
        version="0.1.0",
        monetary_unit="basis points / Decimal",
        financial_math="Exact Decimal / integer basis points; no float portfolio math",
        endpoints=[
            "GET /healthz",
            "GET /v1/catalog",
            "POST /v1/ingest",
            "POST /v1/optimize",
            "POST /v1/backtest",
            "POST /v1/return-bps",
            "GET /v1/runs/{run_id}",
            "GET /v1/report.csv",
            "GET /v1/report.pdf",
        ],
    )


@app.post("/v1/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    result = download_prices(
        req.tickers,
        req.start,
        req.end,
        cache_dir=CACHE_DIR,
        transform_version=req.transform_version,
    )
    return IngestResponse(
        raw_rows=result.raw_rows,
        cached_rows=result.cached_rows,
        raw_digest=result.raw_digest,
        cache_path=str(result.cache_path),
    )


@app.post("/v1/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest) -> OptimizeResponse:
    cache_files = list(CACHE_DIR.glob("*.parquet"))
    if not cache_files:
        raise HTTPException(status_code=400, detail="No cached market data. Call POST /v1/ingest first.")
    df = load_cache(cache_files[-1])
    if "ticker" in df.columns:
        wide = df.pivot(index="date", columns="ticker", values="close")
    else:
        wide = df.set_index("date")[req.tickers]
    wide = wide.sort_index().dropna()
    rets = wide.pct_change().dropna()
    mu = rets.mean()
    Sigma = shrunk_covariance(rets)
    if req.method == "risk_parity":
        weights = risk_parity_weights(Sigma)
    else:
        weights = mean_variance_weights(mu, Sigma, risk_aversion=req.risk_aversion, min_weight=req.min_weight, max_weight=req.max_weight)
    ew_returns = rets.mean(axis=1)
    regime = regime_from_volatility(ew_returns)
    m = portfolio_metrics(weights, mu, Sigma)
    run_id = str(uuid.uuid4())
    artifact = ModelArtifact(
        weights=weights,
        expected_return=m["expected_return"],
        volatility=m["volatility"],
        sharpe=m["sharpe"],
        max_drawdown=0.0,
        var_95=0.0,
        cvar_95=0.0,
        regime=regime,
        metrics=m,
    )
    save_artifact(artifact, ARTIFACTS_DIR / f"portfolio_{run_id}.joblib")
    run_record = RunRecord(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        tickers=req.tickers,
        method=req.method,
        weights=weights,
        metrics=m,
    )
    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps(asdict(run_record), indent=2))
    return OptimizeResponse(
        weights=weights,
        expected_return=m["expected_return"],
        volatility=m["volatility"],
        sharpe=m["sharpe"],
        regime=regime,
        metrics=m,
    )


@app.post("/v1/backtest", response_model=BacktestResponse)
def backtest(req: BacktestRequest) -> BacktestResponse:
    cache_files = list(CACHE_DIR.glob("*.parquet"))
    if not cache_files:
        raise HTTPException(status_code=400, detail="No cached market data. Call POST /v1/ingest first.")
    df = load_cache(cache_files[-1])
    if "ticker" in df.columns:
        wide = df.pivot(index="date", columns="ticker", values="close")
    else:
        wide = df.set_index("date")[req.tickers]
    wide = wide.sort_index().dropna()
    result = walk_forward_backtest(
        wide,
        lookback=req.lookback,
        rebalance_days=req.rebalance_days,
        transaction_cost_bps=req.transaction_cost_bps,
        method=req.method,
    )
    return BacktestResponse(
        total_return=result.total_return,
        annualized_return=result.annualized_return,
        annualized_vol=result.annualized_vol,
        sharpe=result.sharpe,
        max_drawdown=result.max_drawdown,
        var_95=result.var_95,
        cvar_95=result.cvar_95,
        turnover=result.turnover,
    )


@app.post("/v1/return-bps", response_model=ReturnBpsResponse)
def return_bps(req: ReturnBpsRequest) -> ReturnBpsResponse:
    try:
        weights = [Decimal(w) for w in req.weights]
        returns = [Decimal(r) for r in req.expected_returns]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid decimal input: {exc}")
    bps = compute_weighted_return_bps(weights, returns, fee_bps=req.fee_bps)
    return ReturnBpsResponse(return_bps=bps)


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return json.loads(run_path.read_text())


@app.get("/v1/report.csv")
def report_csv(run_id: str | None = Query(default=None)) -> StreamingResponse:
    run_path = RUNS_DIR / f"{run_id}.json" if run_id else None
    if run_id and not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rows = []
    if run_id:
        record = json.loads(run_path.read_text())
        rows.append(
            {
                "run_id": record["run_id"],
                "created_at_utc": record["created_at_utc"],
                "tickers": ",".join(record["tickers"]),
                "method": record["method"],
                "weights": json.dumps(record["weights"]),
                "expected_return": record["metrics"].get("expected_return"),
                "volatility": record["metrics"].get("volatility"),
                "sharpe": record["metrics"].get("sharpe"),
                "annualized_return": record["metrics"].get("annualized_return"),
                "annualized_vol": record["metrics"].get("annualized_vol"),
            }
        )
    else:
        for p in sorted(RUNS_DIR.glob("*.json")):
            record = json.loads(p.read_text())
            rows.append(
                {
                    "run_id": record["run_id"],
                    "created_at_utc": record["created_at_utc"],
                    "tickers": ",".join(record["tickers"]),
                    "method": record["method"],
                    "weights": json.dumps(record["weights"]),
                    "expected_return": record["metrics"].get("expected_return"),
                    "volatility": record["metrics"].get("volatility"),
                    "sharpe": record["metrics"].get("sharpe"),
                    "annualized_return": record["metrics"].get("annualized_return"),
                    "annualized_vol": record["metrics"].get("annualized_vol"),
                }
            )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="portfolio_report.csv"'},
    )


@app.get("/v1/report.pdf")
def report_pdf(run_id: str | None = Query(default=None)) -> StreamingResponse:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=501, detail=f"PDF generation unavailable: {exc}")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle("Regime-Aware Portfolio Optimizer Report")
    c.drawString(72, 750, "Factor & Regime-Aware Portfolio Optimizer")
    c.drawString(72, 735, f"Generated: {datetime.now(timezone.utc).isoformat()}")
    c.drawString(72, 720, "Math: Exact Decimal / basis points")
    y = 700
    if run_id:
        run_path = RUNS_DIR / f"{run_id}.json"
        if not run_path.exists():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        record = json.loads(run_path.read_text())
        c.drawString(72, y, f"Run ID: {record['run_id']}")
        y -= 18
        c.drawString(72, y, f"Tickers: {', '.join(record['tickers'])}")
        y -= 18
        c.drawString(72, y, f"Method: {record['method']}")
        y -= 18
        for key, val in record["metrics"].items():
            c.drawString(72, y, f"{key}: {val}")
            y -= 18
    else:
        c.drawString(72, y, "No run specified. Add ?run_id=<id> for a scoped report.")
    c.showPage()
    c.save()
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="portfolio_report.pdf"'},
    )
