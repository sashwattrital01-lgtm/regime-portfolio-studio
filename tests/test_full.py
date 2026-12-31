"""Unit tests for ingestion, EDA, engine, and API surface."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from regime_portfolio_studio.eda import run_eda
from regime_portfolio_studio.engine import (
    compute_weighted_return_bps,
    max_drawdown,
    mean_variance_weights,
    portfolio_metrics,
    regime_from_volatility,
    risk_parity_weights,
    shrunk_covariance,
    var_cvar,
    walk_forward_backtest,
)
from regime_portfolio_studio.service.api import app
from regime_portfolio_studio.service.engine import cents_to_dollars, to_cents


@pytest.fixture
def price_df() -> pd.DataFrame:
    np = pytest.importorskip("numpy")
    dates = pd.date_range("2020-01-01", periods=300, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    data = {
        "date": dates,
        "SPY": 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 300))),
        "TLT": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, 300))),
        "GLD": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, 300))),
        "BIL": 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, 300))),
    }
    return pd.DataFrame(data)


def test_to_cents_roundtrip() -> None:
    assert to_cents(Decimal("149.95")) == 14995
    assert cents_to_dollars(14995) == Decimal("149.95")


def test_compute_weighted_return_bps() -> None:
    bps = compute_weighted_return_bps(
        [Decimal("0.45"), Decimal("0.25"), Decimal("0.15"), Decimal("0.15")],
        [Decimal("0.095"), Decimal("0.048"), Decimal("0.060"), Decimal("0.052")],
        fee_bps=10,
    )
    assert bps == 706


def test_shrunk_covariance(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")[["SPY", "TLT", "GLD", "BIL"]].pct_change().dropna()
    cov = shrunk_covariance(rets)
    assert cov.shape == (4, 4)
    assert list(cov.columns) == ["SPY", "TLT", "GLD", "BIL"]


def test_mean_variance_weights(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")[["SPY", "TLT", "GLD", "BIL"]].pct_change().dropna()
    mu = rets.mean()
    Sigma = shrunk_covariance(rets)
    w = mean_variance_weights(mu, Sigma)
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(v >= 0 for v in w.values())


def test_risk_parity_weights(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")[["SPY", "TLT", "GLD", "BIL"]].pct_change().dropna()
    Sigma = shrunk_covariance(rets)
    w = risk_parity_weights(Sigma)
    assert abs(sum(w.values()) - 1.0) < 1e-6


def test_portfolio_metrics(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")[["SPY", "TLT", "GLD", "BIL"]].pct_change().dropna()
    mu = rets.mean()
    Sigma = shrunk_covariance(rets)
    w = {"SPY": 0.45, "TLT": 0.25, "GLD": 0.15, "BIL": 0.15}
    m = portfolio_metrics(w, mu, Sigma)
    assert "expected_return" in m
    assert "sharpe" in m
    assert "volatility" in m


def test_var_cvar(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")["SPY"].pct_change().dropna()
    var, cvar = var_cvar(rets)
    assert var < 0  # VaR is negative (loss)
    assert cvar <= var  # CVaR is more negative than VaR


def test_max_drawdown(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")["SPY"].pct_change().dropna()
    mdd = max_drawdown(rets)
    assert mdd <= 0
    assert mdd >= -1


def test_walk_forward_backtest(price_df: pd.DataFrame) -> None:
    wide = price_df.set_index("date")[["SPY", "TLT", "GLD", "BIL"]]
    result = walk_forward_backtest(wide, lookback=60, rebalance_days=21, method="mean_variance")
    assert -1 <= result.total_return <= 10
    assert result.max_drawdown <= 0
    assert result.sharpe > -10


def test_regime_from_volatility(price_df: pd.DataFrame) -> None:
    rets = price_df.set_index("date")["SPY"].pct_change().dropna()
    regime = regime_from_volatility(rets)
    assert regime in ("normal", "high_vol", "low_vol")


def test_eda_runs(price_df: pd.DataFrame) -> None:
    report = run_eda(price_df, price_column="SPY")
    assert report.total_observations > 0
    assert report.assets == ["SPY", "TLT", "GLD", "BIL"]


def test_api_health() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.get("/healthz")
        assert resp.status_code == 200


def test_api_catalog() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.get("/v1/catalog")
        assert resp.status_code == 200
        data = resp.json()
        assert "Decimal" in data["financial_math"]


def test_api_return_bps() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.post(
            "/v1/return-bps",
            json={
                "weights": ["0.45", "0.25", "0.15", "0.15"],
                "expected_returns": ["0.095", "0.048", "0.060", "0.052"],
                "fee_bps": 10,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["return_bps"] == 706
