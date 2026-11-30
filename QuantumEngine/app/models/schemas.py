"""FinQuopt Quantum Engine — Pydantic request / response schemas."""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


# ── Enums ───────────────────────────────────────────────────────────

class MixerType(str, Enum):
    X = "x"
    XY = "xy"


class SimulatorMode(str, Enum):
    AER = "aer"
    STATEVECTOR = "statevector"
    MPS = "mps"                       # matrix-product-state for N>20


class SolverName(str, Enum):
    QAOA = "qaoa"
    EXHAUSTIVE = "exhaustive"
    ORTOOLS = "ortools"
    GREEDY = "greedy"


# ── Requests ────────────────────────────────────────────────────────

class MarketDataRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=2, max_length=50,
                                description="Stock symbols, e.g. ['RELIANCE.NS','TCS.NS']")
    benchmark: Optional[str] = Field(None, description="Benchmark index ticker")
    period: str = Field("3y", description="yfinance period string")


class OptimizationRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=2, max_length=50)
    benchmark: Optional[str] = None
    period: str = "3y"
    budget: int = Field(6, ge=2, le=20, description="Number of assets to select (B)")
    risk_aversion: float = Field(0.5, ge=0.0, le=1.0, description="Risk aversion q")
    qaoa_reps: int = Field(2, ge=1, le=4, description="QAOA circuit depth p")
    qaoa_shots: int = Field(4096, ge=256, le=16384)
    cvar_alpha: float = Field(0.20, gt=0.0, le=1.0)
    mixer: MixerType = MixerType.X
    simulator: SimulatorMode = SimulatorMode.AER
    run_solvers: List[SolverName] = Field(
        default=[SolverName.QAOA, SolverName.EXHAUSTIVE,
                 SolverName.ORTOOLS, SolverName.GREEDY]
    )
    use_ml_forecast: bool = Field(True, description="Use ML-forecasted returns vs. historical")


class BacktestRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=2)
    selected_assets: List[str] = Field(..., min_length=2)
    weights: List[float] = Field(..., min_length=2)
    benchmark: Optional[str] = None
    period: str = "3y"
    tx_cost_bps: float = Field(15.0, ge=0.0)


# ── Responses ───────────────────────────────────────────────────────

class AssetAllocation(BaseModel):
    symbol: str
    company: Optional[str] = None
    sector: Optional[str] = None
    weight: float                      # capital weight [0,1]
    weight_pct: float                  # weight × 100
    expected_return: float             # annualized %
    volatility: float                  # annualized %


class SolverResult(BaseModel):
    solver: str
    selected_assets: List[str]
    allocations: List[AssetAllocation]
    expected_return: float             # portfolio annualized %
    volatility: float                  # portfolio annualized %
    sharpe_ratio: float
    execution_time_ms: float
    optimality_gap_pct: Optional[float] = None
    success_probability: Optional[float] = None
    circuit_depth: Optional[int] = None
    num_qubits: Optional[int] = None
    qaoa_layers: Optional[int] = None
    shots: Optional[int] = None
    top_bitstrings: Optional[List[Dict[str, Any]]] = None
    objective_value: Optional[float] = None


class FinancialDataResponse(BaseModel):
    tickers: List[str]
    num_tickers: int
    period: str
    num_trading_days: int
    expected_returns: Dict[str, float]
    covariance_snippet: Dict[str, Dict[str, float]]
    universe_reduced: bool = False
    selected_universe: Optional[List[str]] = None


class OptimizationResponse(BaseModel):
    results: List[SolverResult]
    financial_summary: FinancialDataResponse
    best_solver: str
    timestamp: str


class BacktestResult(BaseModel):
    cagr: float
    max_drawdown: float
    sharpe: float
    sortino: float
    total_return_pct: float
    benchmark_return_pct: Optional[float] = None
    equity_curve: List[Dict[str, Any]]
    monthly_returns: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "FinQuopt Quantum Engine"
    version: str = "2.0.0"
    qiskit_version: Optional[str] = None
