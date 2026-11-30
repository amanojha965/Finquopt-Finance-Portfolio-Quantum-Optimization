"""Market data, preset universes, and ML feature/risk diagnostics endpoints."""

from __future__ import annotations
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from app.data.market_loader import load_market_data
from app.data.presets import NSE_PRESET_METADATA, US_PRESET_METADATA
from app.ml.risk_model import estimate_denoised_covariance
from app.models.schemas import FinancialDataResponse, MarketDataRequest
from app.utils.metrics import prepare_pipeline_inputs

router = APIRouter()


@router.get("/presets")
def get_stock_presets() -> Dict[str, Any]:
    """Return pre-loaded NIFTY 50 (.NS) and S&P 500 ticker presets with metadata."""
    return {
        "nifty50": list(NSE_PRESET_METADATA.values()),
        "sp500": list(US_PRESET_METADATA.values()),
    }


@router.post("/data", response_model=FinancialDataResponse)
def fetch_market_data(request: MarketDataRequest) -> FinancialDataResponse:
    """Stage 1: Fetch & sanitize 3-5y daily OHLCV via yfinance (with .parquet fallback)."""
    try:
        bundle = load_market_data(
            tickers=request.tickers,
            benchmark=request.benchmark,
            period=request.period,
        )
        risk_res = estimate_denoised_covariance(bundle.log_returns)
        hist_ret = (bundle.log_returns.mean() * 252.0).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Market data error: {exc}") from exc

    cov_dict = {
        t: {c: round(float(risk_res.covariance_matrix.loc[t, c]), 6) for c in bundle.tickers}
        for t in bundle.tickers
    }
    return FinancialDataResponse(
        tickers=bundle.tickers,
        num_tickers=len(bundle.tickers),
        period=bundle.period,
        num_trading_days=len(bundle.log_returns),
        expected_returns={t: round(float(hist_ret[t]) * 100.0, 2) for t in bundle.tickers},
        covariance_snippet=cov_dict,
        universe_reduced=False,
        selected_universe=None,
    )


@router.post("/features")
def compute_features_and_risk(request: MarketDataRequest) -> Dict[str, Any]:
    """Stages 1-3: Compute stationary Z-scored features, clustering, ML forecast, and RMT risk."""
    try:
        bundle = load_market_data(
            tickers=request.tickers,
            benchmark=request.benchmark,
            period=request.period,
        )
        sub_bundle, panel, ret_res, risk_res, was_reduced = prepare_pipeline_inputs(
            bundle, use_ml_forecast=True
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    tickers = sub_bundle.tickers
    corr_matrix = {
        t: {c: round(float(risk_res.correlation_matrix.loc[t, c]), 4) for c in tickers}
        for t in tickers
    }

    return {
        "tickers": tickers,
        "data_source": sub_bundle.source,
        "benchmark": sub_bundle.benchmark_ticker,
        "universe_reduced": was_reduced,
        "num_trading_days": len(sub_bundle.log_returns),
        "ml_forecast_returns_pct": {
            t: round(float(ret_res.expected_returns[t]) * 100.0, 2) for t in tickers
        },
        "historical_returns_pct": {
            t: round(float(ret_res.historical_returns[t]) * 100.0, 2) for t in tickers
        },
        "annual_volatility_pct": {
            t: round(float(risk_res.annual_volatility[t]) * 100.0, 2) for t in tickers
        },
        "ml_diagnostics": {
            "oof_rmse": round(ret_res.oof_rmse, 5),
            "oof_spearman_ic": round(ret_res.oof_ic, 4),
        },
        "rmt_diagnostics": {
            "lambda_max": round(risk_res.rmt_lambda_max, 4),
            "num_signal_eigenvalues": risk_res.num_signal_eigenvalues,
        },
        "correlation_matrix": corr_matrix,
        "latest_z_features": panel.latest_X.round(3).to_dict(orient="index"),
    }
