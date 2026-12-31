"""Market data ingestion for regime-portfolio-studio.

Downloads ETF price/volume series and FRED rate series with bounded retries,
backoff, and atomic Parquet caching keyed by source digest + transform version.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf


@dataclass
class IngestionResult:
    raw_rows: int
    cached_rows: int
    raw_digest: str
    cache_path: Path
    ingested_at_utc: str


def compute_digest(obj: Any) -> str:
    h = hashlib.sha256()
    h.update(repr(obj).encode())
    return h.hexdigest()


def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: Path | str = "data/cache",
    transform_version: str = "v1",
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> IngestionResult:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_input = {"tickers": tickers, "start": start, "end": end, "version": transform_version}
    digest = compute_digest(key_input)
    cpath = cache_dir / f"{digest[:16]}.parquet"
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            data = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
            if data.empty:
                raise ValueError("No price data returned")
            # Flatten multi-index columns if needed
            if isinstance(data.columns, pd.MultiIndex):
                data = data["Close"]
            df = data.reset_index()
            df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
            df["date"] = pd.to_datetime(df["date"], utc=True)
            df["ingested_at_utc"] = datetime.now(timezone.utc).isoformat()
            tmp = cpath.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False)
            os.replace(tmp, cpath)
            return IngestionResult(
                raw_rows=len(df),
                cached_rows=len(df),
                raw_digest=digest,
                cache_path=cpath,
                ingested_at_utc=df["ingested_at_utc"].iloc[0] if len(df) else "",
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < max_retries:
                print(f"[ingestion] attempt {attempt} failed: {exc}; retrying in {backoff_seconds}s")
                time.sleep(backoff_seconds * attempt)
            else:
                print(f"[ingestion] all {max_retries} attempts failed: {exc}")
    raise RuntimeError(f"Ingestion failed after {max_retries} attempts: {last_error}")


def load_cache(cache_path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(cache_path)
