"""FinQuopt Quantum Engine — Core Settings."""

from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Global engine configuration loaded from env vars / .env."""

    # ── Server ──────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # ── Market Data ─────────────────────────────────────────────────
    YAHOO_PERIOD: str = "3y"           # 3y / 5y lookback
    CACHE_DIR: str = "cache"           # parquet fallback dir
    CACHE_TTL_HOURS: int = 24          # hours before re-fetch
    DEFAULT_BENCHMARK_IN: str = "^NSEI"   # NIFTY 50
    DEFAULT_BENCHMARK_US: str = "^GSPC"   # S&P 500

    # ── ML Pipeline ─────────────────────────────────────────────────
    MAX_UNIVERSE: int = 20             # max qubits for QAOA
    EMBARGO_DAYS: int = 21             # purged CV gap
    FORECAST_HORIZON: int = 21         # 21-day forward returns
    SHRINKAGE_ALPHA: float = 0.50      # Bayesian shrinkage factor
    CLIP_RETURN_LO: float = -0.15      # annualized clip floor
    CLIP_RETURN_HI: float = 0.25       # annualized clip ceiling

    # ── QAOA Defaults ───────────────────────────────────────────────
    QAOA_REPS: int = 2                 # circuit depth p
    QAOA_SHOTS: int = 4096
    QAOA_CVAR_ALPHA: float = 0.20      # CVaR tail fraction
    QAOA_MIXER: str = "x"              # "x" or "xy"
    QAOA_SIMULATOR: str = "aer"        # "aer" or "statevector" or "mps"
    QAOA_OPT_LEVEL: int = 3            # transpilation level
    IBM_QUANTUM_TOKEN: Optional[str] = None

    # ── Allocator ───────────────────────────────────────────────────
    MIN_WEIGHT: float = 0.05           # 5% min per asset
    MAX_WEIGHT: float = 0.30           # 30% max per asset
    RISK_FREE_RATE: float = 0.068      # RBI 10Y G-Sec yield

    # ── Backtest ────────────────────────────────────────────────────
    REBALANCE_DAYS: int = 21           # monthly rebalance
    TX_COST_BPS: float = 15.0          # 0.15% round-trip

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


settings = Settings()
