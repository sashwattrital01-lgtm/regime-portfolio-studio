"""Exploratory data analysis for regime-portfolio-studio.

Computes returns, volatility, rolling statistics, regime classification, and
correlation matrices for multi-asset price data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class EDAReport:
    total_observations: int
    date_start: str
    date_end: str
    assets: list[str]
    annualized_return: dict[str, float]
    annualized_vol: dict[str, float]
    max_drawdown: dict[str, float]
    correlation_matrix: dict[str, dict[str, float]]
    regime_periods: list[dict[str, Any]]


def load_cache(cache_path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(cache_path)


def compute_returns(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("date")
    ret = df[price_column].pct_change()
    df["returns"] = ret
    return df


def annualized_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    r = returns.dropna()
    if len(r) < 2:
        return {"annualized_return": 0.0, "annualized_vol": 0.0, "max_drawdown": 0.0}
    total_return = (1 + r).prod() - 1
    years = len(r) / periods_per_year
    annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
    annualized_vol = r.std() * np.sqrt(periods_per_year)
    cumulative = (1 + r).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = float(drawdown.min())
    return {
        "annualized_return": float(annualized_return),
        "annualized_vol": float(annualized_vol),
        "max_drawdown": max_drawdown,
    }


def classify_regime(returns: pd.Series, window: int = 60) -> pd.Series:
    r = returns.dropna()
    if len(r) < window:
        return pd.Series(["normal"] * len(r), index=r.index)
    rolling_vol = r.rolling(window).std()
    vol_median = rolling_vol.median()
    regime = pd.Series("normal", index=r.index)
    regime[rolling_vol > vol_median * 1.5] = "high_vol"
    regime[rolling_vol < vol_median * 0.5] = "low_vol"
    return regime


def run_eda(df: pd.DataFrame, price_column: str = "close") -> EDAReport:
    df = compute_returns(df, price_column)
    assets = [c for c in df.columns if c not in ("date", "returns", "ingested_at_utc")]
    # Pivot to wide format if long
    if "ticker" in df.columns:
        wide = df.pivot(index="date", columns="ticker", values=price_column)
    else:
        wide = df.set_index("date")[assets]
    wide = wide.sort_index()
    rets = wide.pct_change().dropna()

    ann_return = {}
    ann_vol = {}
    max_dd = {}
    for col in wide.columns:
        m = annualized_metrics(rets[col])
        ann_return[col] = m["annualized_return"]
        ann_vol[col] = m["annualized_vol"]
        max_dd[col] = m["max_drawdown"]

    corr = rets.corr()
    corr_matrix = {str(i): {str(j): float(val) for j, val in row.items()} for i, row in corr.iterrows()}

    # Regime periods from equal-weighted portfolio returns
    ew_returns = rets.mean(axis=1)
    regime_series = classify_regime(ew_returns)
    regime_df = pd.DataFrame({"returns": ew_returns, "regime": regime_series})
    regime_changes = regime_df["regime"] != regime_df["regime"].shift()
    periods = []
    current_regime = None
    start_date = None
    for date, row in regime_df.iterrows():
        if row["regime"] != current_regime:
            if current_regime is not None and start_date is not None:
                periods.append(
                    {
                        "regime": current_regime,
                        "start": str(start_date.date()),
                        "end": str(date.date()),
                        "days": (date - start_date).days,
                    }
                )
            current_regime = row["regime"]
            start_date = date
    if current_regime is not None and start_date is not None:
        periods.append(
            {
                "regime": current_regime,
                "start": str(start_date.date()),
                "end": str(regime_df.index[-1].date()),
                "days": (regime_df.index[-1] - start_date).days,
            }
        )

    return EDAReport(
        total_observations=len(wide),
        date_start=str(wide.index[0].date()),
        date_end=str(wide.index[-1].date()),
        assets=list(wide.columns),
        annualized_return={k: round(v, 4) for k, v in ann_return.items()},
        annualized_vol={k: round(v, 4) for k, v in ann_vol.items()},
        max_drawdown={k: round(v, 4) for k, v in max_dd.items()},
        correlation_matrix=corr_matrix,
        regime_periods=periods,
    )


def summary_dict(report: EDAReport) -> dict[str, Any]:
    return {
        "total_observations": report.total_observations,
        "date_start": report.date_start,
        "date_end": report.date_end,
        "assets": report.assets,
        "annualized_return": report.annualized_return,
        "annualized_vol": report.annualized_vol,
        "max_drawdown": report.max_drawdown,
        "correlation_matrix": report.correlation_matrix,
        "regime_periods": report.regime_periods,
    }
