"""Optimization API endpoints (QAOA, Exhaustive, OR-Tools, Greedy & Efficient Frontier)."""

from __future__ import annotations
from typing import Any, Dict

import numpy as np
from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.data.market_loader import load_market_data
from app.models.schemas import OptimizationRequest, OptimizationResponse, SimulatorMode, SolverName
from app.optimizers.allocator import compute_efficient_frontier
from app.utils.metrics import execute_optimization_pipeline, prepare_pipeline_inputs

router = APIRouter()


@router.post("/run", response_model=OptimizationResponse)
def run_full_optimization(request: OptimizationRequest) -> OptimizationResponse:
    """Execute Stages 1-4 across all requested quantum and classical solvers."""
    try:
        return execute_optimization_pipeline(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc


@router.post("/compare", response_model=OptimizationResponse)
def compare_all_methods(request: OptimizationRequest) -> OptimizationResponse:
    """Alias running all 4 solvers (QAOA, Exhaustive, OR-Tools, Greedy) for side-by-side comparison."""
    req_all = request.model_copy(
        update={
            "run_solvers": [
                SolverName.QAOA,
                SolverName.EXHAUSTIVE,
                SolverName.ORTOOLS,
                SolverName.GREEDY,
            ]
        }
    )
    try:
        return execute_optimization_pipeline(req_all)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {exc}") from exc


@router.post("/frontier")
def get_efficient_frontier(request: OptimizationRequest) -> Dict[str, Any]:
    """Compute Markowitz Efficient Frontier, individual asset coordinates & correlation matrix."""
    try:
        bundle = load_market_data(
            tickers=request.tickers,
            benchmark=request.benchmark,
            period=request.period,
        )
        max_u = settings.MAX_MPS_UNIVERSE if request.simulator == SimulatorMode.MPS else settings.MAX_UNIVERSE
        sub_bundle, _panel, ret_res, risk_res, was_reduced = prepare_pipeline_inputs(
            bundle, use_ml_forecast=request.use_ml_forecast, max_universe=max_u
        )
        tickers = sub_bundle.tickers
        mu_vec = ret_res.expected_returns.reindex(tickers).values
        sigma_mat = risk_res.covariance_matrix.loc[tickers, tickers].values

        frontier_pts = compute_efficient_frontier(
            tickers=tickers,
            mu=mu_vec,
            sigma=sigma_mat,
            risk_free_rate=settings.RISK_FREE_RATE,
        )
        asset_pts = [
            {
                "symbol": t,
                "expected_return_pct": round(float(mu_vec[i]) * 100.0, 2),
                "volatility_pct": round(float(np.sqrt(max(sigma_mat[i, i], 1e-12))) * 100.0, 2),
            }
            for i, t in enumerate(tickers)
        ]
        corr_matrix = {
            t: {c: round(float(risk_res.correlation_matrix.loc[t, c]), 4) for c in tickers}
            for t in tickers
        }
        return {
            "tickers": tickers,
            "universe_reduced": was_reduced,
            "efficient_frontier": frontier_pts,
            "assets": asset_pts,
            "correlation_matrix": corr_matrix,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Frontier computation failed: {exc}") from exc


@router.post("/{method}", response_model=OptimizationResponse)
def run_single_solver(method: SolverName, request: OptimizationRequest) -> OptimizationResponse:
    """Run a single optimization solver ('qaoa', 'exhaustive', 'ortools', or 'greedy')."""
    req_single = request.model_copy(update={"run_solvers": [method]})
    try:
        return execute_optimization_pipeline(req_single)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Solver '{method.value}' failed: {exc}") from exc
