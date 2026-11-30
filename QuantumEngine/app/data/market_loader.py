"""Stage 1: Live market data retrieval, parquet caching, sanitization & log returns."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import hashlib
import logging

import numpy as np
import pandas as pd
import yfinance as yf

from app.core.config import settings
from app.data.presets import infer_benchmark, normalize_tickers

logger = logging.getLogger(__name__)


@dataclass
class MarketBundle:
    """Clean, aligned market dataset ready for Stage 2 feature engineering."""

    close_prices: pd.DataFrame          # shape (T, N), columns = tickers
    volumes: pd.DataFrame               # shape (T, N), columns = tickers
    log_returns: pd.DataFrame           # shape (T-1, N), daily stationary log returns
    benchmark_prices: pd.Series         # shape (T,)
    benchmark_returns: pd.Series        # shape (T-1,)
    tickers: List[str]
    benchmark_ticker: str
    period: str
    source: str                         # "yfinance" | "parquet_cache" | "parquet_stale"


def _cache_paths(tickers: List[str], benchmark: str, period: str) -> Tuple[Path, Path]:
    """Generate deterministic parquet paths for prices & volumes."""
    cache_dir = Path(settings.CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_raw = f"{','.join(sorted(tickers))}|{benchmark}|{period}"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    return (
        cache_dir / f"market_close_{digest}.parquet",
        cache_dir / f"market_volume_{digest}.parquet",
    )


def _is_cache_fresh(path: Path, ttl_hours: int) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return (datetime.now() - mtime) < timedelta(hours=ttl_hours)


def _extract_ohlcv(
    raw: pd.DataFrame,
    symbols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract aligned Close prices and Volumes from yfinance download output."""
    if raw.empty:
        raise ValueError("yfinance returned an empty DataFrame.")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if "Close" in level0:
            closes = raw["Close"].copy()
            vols = raw["Volume"].copy() if "Volume" in level0 else pd.DataFrame(
                1.0, index=closes.index, columns=closes.columns
            )
        else:
            # group_by='ticker' fallback
            closes = pd.DataFrame({s: raw[s]["Close"] for s in symbols if s in level0})
            vols = pd.DataFrame({
                s: raw[s]["Volume"] if "Volume" in raw[s] else 1.0
                for s in symbols if s in level0
            })
    else:
        # Single symbol fallback
        sym = symbols[0]
        closes = raw[["Close"]].rename(columns={"Close": sym})
        vols = (
            raw[["Volume"]].rename(columns={"Volume": sym})
            if "Volume" in raw.columns
            else pd.DataFrame(1.0, index=closes.index, columns=[sym])
        )

    # Keep only requested symbols that actually have non-null data
    available = [s for s in symbols if s in closes.columns and closes[s].notna().sum() >= 60]
    closes = closes[available]
    vols = vols[available]
    return closes, vols


def sanitize_market_frames(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    tickers: List[str],
    benchmark: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean holiday gaps via ffill -> bfill -> dropna and isolate benchmark."""
    # Ensure timezone-naive DatetimeIndex sorted chronologically
    closes = closes.copy()
    volumes = volumes.copy()
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    volumes.index = pd.to_datetime(volumes.index).tz_localize(None)
    closes = closes.sort_index()
    volumes = volumes.sort_index()

    # Forward-fill holidays, backfill leading NaNs, then drop residual NaNs
    closes = closes.ffill().bfill().dropna(how="any")
    volumes = volumes.reindex(closes.index).ffill().bfill().fillna(0.0)
    # Replace zero volumes with small positive floor so anomaly ratios don't divide by zero
    volumes = volumes.replace(0.0, np.nan).ffill().bfill().fillna(1.0)

    valid_tickers = [t for t in tickers if t in closes.columns]
    if len(valid_tickers) < 2:
        raise ValueError(
            f"At least 2 valid tickers with sufficient history are required; got {valid_tickers}"
        )

    stock_closes = closes[valid_tickers].astype(float)
    stock_volumes = volumes[valid_tickers].astype(float)

    if benchmark in closes.columns:
        bench_prices = closes[benchmark].astype(float)
    else:
        # Equal-weighted synthetic market index fallback if benchmark ticker unavailable
        logger.warning("Benchmark %s missing from feed; synthesizing equal-weight index.", benchmark)
        normed = stock_closes / stock_closes.iloc[0]
        bench_prices = normed.mean(axis=1) * 1000.0

    # Stationary daily log returns: r_t = ln(P_t / P_{t-1})
    log_returns = np.log(stock_closes / stock_closes.shift(1)).dropna(how="any")
    bench_returns = np.log(bench_prices / bench_prices.shift(1)).reindex(log_returns.index).fillna(0.0)

    return stock_closes, stock_volumes, bench_prices, bench_returns, log_returns


def load_market_data(
    tickers: List[str],
    benchmark: Optional[str] = None,
    period: str = settings.YAHOO_PERIOD,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> MarketBundle:
    """Load 3-5y daily adjusted market data with local .parquet fallback resilience."""
    norm_tickers, _ = normalize_tickers(tickers)
    bench_ticker = infer_benchmark(norm_tickers, benchmark)
    all_symbols = list(dict.fromkeys(norm_tickers + [bench_ticker]))

    close_cache, vol_cache = _cache_paths(norm_tickers, bench_ticker, period)
    source = "yfinance"
    closes: Optional[pd.DataFrame] = None
    volumes: Optional[pd.DataFrame] = None

    # 1. Check fresh local .parquet cache
    if use_cache and not force_refresh and _is_cache_fresh(close_cache, settings.CACHE_TTL_HOURS):
        try:
            closes = pd.read_parquet(close_cache)
            volumes = pd.read_parquet(vol_cache) if vol_cache.exists() else pd.DataFrame(
                1.0, index=closes.index, columns=closes.columns
            )
            source = "parquet_cache"
            logger.info("Loaded market data from fresh parquet cache (%s).", close_cache.name)
        except Exception as exc:
            logger.warning("Failed to read parquet cache: %s", exc)
            closes = None

    # 2. Fetch live adjusted OHLCV from Yahoo Finance
    if closes is None:
        try:
            raw = yf.download(
                tickers=all_symbols,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            closes, volumes = _extract_ohlcv(raw, all_symbols)
            source = "yfinance"
            # Save parquet snapshot for offline / rate-limit resilience
            if use_cache:
                try:
                    closes.to_parquet(close_cache)
                    volumes.to_parquet(vol_cache)
                except Exception as cache_exc:
                    logger.warning("Could not write parquet snapshot: %s", cache_exc)
        except Exception as yf_exc:
            logger.warning("yfinance fetch failed (%s); attempting stale parquet fallback.", yf_exc)
            if close_cache.exists():
                closes = pd.read_parquet(close_cache)
                volumes = pd.read_parquet(vol_cache) if vol_cache.exists() else pd.DataFrame(
                    1.0, index=closes.index, columns=closes.columns
                )
                source = "parquet_stale"
            else:
                raise RuntimeError(
                    f"Failed to download market data from yfinance and no local parquet cache found: {yf_exc}"
                ) from yf_exc

    stock_closes, stock_volumes, bench_prices, bench_returns, log_returns = sanitize_market_frames(
        closes=closes,
        volumes=volumes,
        tickers=norm_tickers,
        benchmark=bench_ticker,
    )

    return MarketBundle(
        close_prices=stock_closes,
        volumes=stock_volumes,
        log_returns=log_returns,
        benchmark_prices=bench_prices,
        benchmark_returns=bench_returns,
        tickers=list(stock_closes.columns),
        benchmark_ticker=bench_ticker,
        period=period,
        source=source,
    )


def build_bundle_from_frames(
    closes: pd.DataFrame,
    volumes: Optional[pd.DataFrame] = None,
    benchmark_col: Optional[str] = None,
    period: str = "3y",
    source: str = "dataframe",
) -> MarketBundle:
    """Build a sanitized MarketBundle directly from in-memory DataFrames (ideal for tests/offline)."""
    tickers = [c for c in closes.columns if c != benchmark_col]
    if volumes is None:
        volumes = pd.DataFrame(1_000_000.0, index=closes.index, columns=closes.columns)
    bench_name = benchmark_col or "^BENCH"
    stock_closes, stock_volumes, bench_prices, bench_returns, log_returns = sanitize_market_frames(
        closes=closes,
        volumes=volumes,
        tickers=tickers,
        benchmark=bench_name,
    )
    return MarketBundle(
        close_prices=stock_closes,
        volumes=stock_volumes,
        log_returns=log_returns,
        benchmark_prices=bench_prices,
        benchmark_returns=bench_returns,
        tickers=list(stock_closes.columns),
        benchmark_ticker=bench_name,
        period=period,
        source=source,
    )
