"""Stage 5: Walk-Forward Out-of-Sample Backtester."""

from __future__ import annotations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import settings
from app.data.market_loader import MarketBundle
from app.ml.risk_model import estimate_denoised_covariance
from app.models.schemas import BacktestResult
from app.optimizers.allocator import allocate_continuous_weights


def run_walk_forward_backtest(
    bundle: MarketBundle,
    selected_assets: List[str],
    initial_weights: Optional[List[float]] = None,
    rebalance_days: int = settings.REBALANCE_DAYS,
    tx_cost_bps: float = settings.TX_COST_BPS,
    train_window_days: int = 252,
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    """Simulate monthly (21-day) walk-forward rebalancing on unseen historical windows."""
    # Convert log returns to simple daily returns for exact portfolio arithmetic aggregation
    asset_log_ret = bundle.log_returns[selected_assets].dropna(how="any")
    asset_simple_ret = np.exp(asset_log_ret) - 1.0
    bench_simple_ret = (np.exp(bundle.benchmark_returns.reindex(asset_simple_ret.index).fillna(0.0)) - 1.0)

    n_days, n_assets = asset_simple_ret.shape
    if n_days < 42:
        raise ValueError(f"Need at least 42 trading days for walk-forward backtest; got {n_days}.")

    # Start OOS evaluation after initial warm-up window (capped so at least 6 months OOS remain)
    start_idx = min(train_window_days, max(42, n_days // 3))
    oos_dates = asset_simple_ret.index[start_idx:]
    oos_asset_ret = asset_simple_ret.iloc[start_idx:].values
    oos_bench_ret = bench_simple_ret.iloc[start_idx:].values

    if initial_weights is not None and len(initial_weights) == n_assets:
        base_w = np.asarray(initial_weights, dtype=float)
        base_w = base_w / np.sum(base_w)
    else:
        base_w = np.full(n_assets, 1.0 / float(n_assets), dtype=float)

    current_w = base_w.copy()
    port_value = float(initial_capital)
    bench_value = float(initial_capital)

    # Round-trip tx cost in decimal (0.15% = 0.0015 -> half on each side of turnover)
    tx_rate = float(tx_cost_bps) / 10_000.0

    daily_port_returns: List[float] = []
    daily_bench_returns: List[float] = []
    equity_curve: List[Dict[str, Any]] = []

    peak_value = port_value
    rebalance_counter = 0

    for day_i in range(len(oos_dates)):
        date_str = oos_dates[day_i].strftime("%Y-%m-%d")

        # Monthly (21-day) rolling out-of-sample re-optimization using strictly past data
        if day_i == 0 or rebalance_counter >= rebalance_days:
            hist_end = start_idx + day_i
            hist_start = max(0, hist_end - train_window_days)
            hist_log = asset_log_ret.iloc[hist_start:hist_end]

            if len(hist_log) >= 42:
                try:
                    mu_hist = hist_log.mean().values * 252.0
                    # Gentle Bayesian shrinkage toward cross-sectional mean to stabilize OOS weights
                    mu_shrunk = 0.5 * mu_hist + 0.5 * float(np.mean(mu_hist))
                    mu_shrunk = np.clip(mu_shrunk, settings.CLIP_RETURN_LO, settings.CLIP_RETURN_HI)
                    risk_res = estimate_denoised_covariance(hist_log)
                    alloc = allocate_continuous_weights(
                        selected_assets=selected_assets,
                        mu_sub=mu_shrunk,
                        sigma_sub=risk_res.covariance_matrix.values,
                    )
                    target_w = alloc.weights
                except Exception:
                    target_w = base_w.copy()
            else:
                target_w = base_w.copy()

            # Compute round-trip turnover cost: 0.5 * sum(|w_new - w_old|) * tx_rate
            if day_i == 0:
                # Initial entry trade (one-way half of round-trip cost)
                turnover = 0.5
            else:
                turnover = 0.5 * float(np.sum(np.abs(target_w - current_w)))

            cost_drag = turnover * tx_rate
            port_value *= max(0.0, 1.0 - cost_drag)
            current_w = target_w.copy()
            rebalance_counter = 0
        else:
            cost_drag = 0.0

        r_assets = oos_asset_ret[day_i]
        r_bench = float(oos_bench_ret[day_i])
        r_port_gross = float(current_w @ r_assets)
        r_port_net = (1.0 - cost_drag) * (1.0 + r_port_gross) - 1.0

        # Drift weights naturally between monthly rebalances
        drifted = current_w * (1.0 + r_assets)
        total_drifted = float(np.sum(drifted))
        if total_drifted > 1e-12:
            current_w = drifted / total_drifted

        port_value *= (1.0 + r_port_gross)
        bench_value *= (1.0 + r_bench)

        peak_value = max(peak_value, port_value)
        drawdown_pct = ((port_value - peak_value) / peak_value) * 100.0

        daily_port_returns.append(r_port_net)
        daily_bench_returns.append(r_bench)

        equity_curve.append(
            {
                "date": date_str,
                "portfolio": round(port_value, 2),
                "benchmark": round(bench_value, 2),
                "drawdown": round(drawdown_pct, 2),
            }
        )
        rebalance_counter += 1

    # Performance Statistics
    ret_arr = np.asarray(daily_port_returns, dtype=float)
    bench_arr = np.asarray(daily_bench_returns, dtype=float)
    n_oos = len(ret_arr)
    years = max(float(n_oos) / 252.0, 1.0 / 252.0)

    total_ret = (port_value / initial_capital) - 1.0
    bench_total_ret = (bench_value / initial_capital) - 1.0
    cagr = ((port_value / initial_capital) ** (1.0 / years)) - 1.0

    ann_vol = float(np.std(ret_arr, ddof=1) * np.sqrt(252.0)) if n_oos > 1 else 0.0
    daily_rf = settings.RISK_FREE_RATE / 252.0
    excess_daily = ret_arr - daily_rf
    sharpe = float((np.mean(excess_daily) * 252.0) / max(ann_vol, 1e-8))

    downside = np.minimum(excess_daily, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = float((np.mean(excess_daily) * 252.0) / max(downside_dev, 1e-8))

    max_dd = float(min((pt["drawdown"] for pt in equity_curve), default=0.0))

    # Aggregate monthly returns for calendar chart
    df_eq = pd.DataFrame(
        {
            "date": oos_dates,
            "port_ret": ret_arr,
            "bench_ret": bench_arr,
        }
    ).set_index("date")
    monthly_port = df_eq["port_ret"].resample("ME").apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    monthly_bench = df_eq["bench_ret"].resample("ME").apply(lambda s: float(np.prod(1.0 + s) - 1.0))

    monthly_returns: List[Dict[str, Any]] = []
    for dt in monthly_port.index:
        monthly_returns.append(
            {
                "month": dt.strftime("%Y-%m"),
                "portfolio_pct": round(float(monthly_port.loc[dt]) * 100.0, 2),
                "benchmark_pct": round(float(monthly_bench.loc[dt]) * 100.0, 2),
            }
        )

    # Downsample equity curve gracefully if > 300 points while keeping endpoints
    if len(equity_curve) > 300:
        step = max(1, len(equity_curve) // 250)
        sampled = equity_curve[::step]
        if sampled[-1]["date"] != equity_curve[-1]["date"]:
            sampled.append(equity_curve[-1])
        equity_curve_out = sampled
    else:
        equity_curve_out = equity_curve

    return BacktestResult(
        cagr=round(float(cagr) * 100.0, 2),
        max_drawdown=round(max_dd, 2),
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        total_return_pct=round(float(total_ret) * 100.0, 2),
        benchmark_return_pct=round(float(bench_total_ret) * 100.0, 2),
        equity_curve=equity_curve_out,
        monthly_returns=monthly_returns,
    )
