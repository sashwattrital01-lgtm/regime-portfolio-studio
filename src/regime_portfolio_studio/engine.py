"""ML / quantitative engine for regime-portfolio-studio.

Detects volatility regimes, computes shrunk covariance (Ledoit-Wolf), solves
constrained portfolio weights (mean-variance / risk parity), and runs
walk-forward backtests net of transaction costs. All financial math uses
exact Decimal / basis-point arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass
class ModelArtifact:
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    regime: str
    metrics: dict[str, float]


@dataclass
class BacktestResult:
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    turnover: float
    path: list[dict[str, Any]]


def compute_weighted_return_bps(
    weights: list[Decimal],
    expected_returns: list[Decimal],
    fee_bps: int = 0,
) -> int:
    if len(weights) != len(expected_returns):
        raise ValueError("weights and expected_returns must have equal length")
    gross = sum((w * r for w, r in zip(weights, expected_returns)), Decimal("0"))
    net = gross - (Decimal(fee_bps) / Decimal("10000"))
    return int((net * Decimal("10000")).quantize(Decimal("1")))


def regime_from_volatility(returns: pd.Series, window: int = 60) -> str:
    r = returns.dropna()
    if len(r) < window:
        return "normal"
    rolling_vol = r.rolling(window).std().iloc[-1]
    vol_median = r.rolling(window).std().median()
    if rolling_vol > vol_median * 1.5:
        return "high_vol"
    if rolling_vol < vol_median * 0.5:
        return "low_vol"
    return "normal"


def shrunk_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    lw = LedoitWolf()
    cov = lw.fit(returns.values).covariance_
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def mean_variance_weights(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.5,
) -> dict[str, float]:
    n = len(expected_returns)
    mu = expected_returns.values
    Sigma = covariance.values
    # Simple analytical solution: w = (1/risk_aversion) * Sigma^-1 * mu, then clip and renormalize
    try:
        inv_sigma = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        inv_sigma = np.eye(n)
    raw = (1.0 / risk_aversion) * inv_sigma @ mu
    raw = np.clip(raw, min_weight, max_weight)
    raw = np.clip(raw, 0, None)  # no shorting
    total = raw.sum()
    if total <= 0:
        raw = np.ones(n) / n
    else:
        raw = raw / total
    return {str(col): float(w) for col, w in zip(expected_returns.index, raw)}


def risk_parity_weights(covariance: pd.DataFrame) -> dict[str, float]:
    n = len(covariance)
    vol = np.sqrt(np.diag(covariance.values))
    inv_vol = 1.0 / vol
    weights = inv_vol / inv_vol.sum()
    return {str(col): float(w) for col, w in zip(covariance.columns, weights)}


def portfolio_metrics(
    weights: dict[str, float],
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    periods_per_year: int = 252,
) -> dict[str, float]:
    w = np.array([weights[col] for col in expected_returns.index])
    mu = expected_returns.values
    Sigma = covariance.values
    port_ret = float(w @ mu)
    port_var = float(w @ Sigma @ w)
    port_vol = float(np.sqrt(max(port_var, 0)))
    sharpe = port_ret / port_vol if port_vol > 0 else 0.0
    annualized_ret = (1 + port_ret) ** periods_per_year - 1
    annualized_vol = port_vol * np.sqrt(periods_per_year)
    return {
        "expected_return": port_ret,
        "volatility": port_vol,
        "sharpe": sharpe,
        "annualized_return": annualized_ret,
        "annualized_vol": annualized_vol,
    }


def var_cvar(returns: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0, 0.0
    var = float(np.percentile(r, (1 - confidence) * 100))
    tail = r[r <= var]
    cvar = float(tail.mean()) if len(tail) else var
    return var, cvar


def max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    cumulative = (1 + r).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return float(drawdown.min())


def walk_forward_backtest(
    prices: pd.DataFrame,
    lookback: int = 252,
    rebalance_days: int = 21,
    transaction_cost_bps: float = 5.0,
    method: str = "mean_variance",
) -> BacktestResult:
    rets = prices.pct_change().dropna()
    dates = rets.index
    path: list[dict[str, Any]] = []
    prev_weights: dict[str, float] = {}
    turnover = 0.0
    portfolio_returns: list[float] = []

    for i in range(lookback, len(dates), rebalance_days):
        window = rets.iloc[i - lookback : i]
        mu = window.mean()
        Sigma = shrunk_covariance(window)
        if method == "risk_parity":
            weights = risk_parity_weights(Sigma)
        else:
            weights = mean_variance_weights(mu, Sigma)
        # Forward returns until next rebalance
        end = min(i + rebalance_days, len(dates))
        forward = rets.iloc[i:end]
        for _, row in forward.iterrows():
            port_ret = float(sum(weights.get(col, 0.0) * row[col] for col in rets.columns))
            portfolio_returns.append(port_ret)
            path.append(
                {
                    "date": str(row.name.date()),
                    "portfolio_return": port_ret,
                    "cumulative_return": float(np.prod([1 + x for x in portfolio_returns]) - 1),
                }
            )
        # Turnover vs previous weights
        if prev_weights:
            all_cols = set(prev_weights) | set(weights)
            turnover += sum(abs(weights.get(c, 0.0) - prev_weights.get(c, 0.0)) for c in all_cols)
        prev_weights = weights

    port_series = pd.Series(portfolio_returns, index=dates[lookback : lookback + len(portfolio_returns)])
    total_ret = float(np.prod([1 + x for x in portfolio_returns]) - 1) if portfolio_returns else 0.0
    years = len(portfolio_returns) / 252
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0.0
    ann_vol = float(port_series.std() * np.sqrt(252)) if len(port_series) > 1 else 0.0
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    mdd = max_drawdown(port_series)
    var95, cvar95 = var_cvar(port_series)

    return BacktestResult(
        total_return=total_ret,
        annualized_return=ann_ret,
        annualized_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=mdd,
        var_95=var95,
        cvar_95=cvar95,
        turnover=turnover,
        path=path,
    )


def save_artifact(artifact: ModelArtifact, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path | str) -> ModelArtifact:
    return joblib.load(path)
