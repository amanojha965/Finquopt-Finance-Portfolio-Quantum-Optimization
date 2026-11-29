"""Stage 2: Feature engineering (cross-sectional Z-scored) & hierarchical universe scaling."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from app.core.config import settings
from app.data.market_loader import MarketBundle


FEATURE_COLUMNS = [
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "vol_21d",
    "rsi_14d",
    "beta_63d",
    "vol_anomaly",
]


@dataclass
class FeaturePanel:
    """Long-format cross-sectional panel (index: MultiIndex[date, ticker])."""

    X: pd.DataFrame                # Z-scored stationary features at time t
    y: pd.Series                   # Forward 21d excess return (NaN for tail 21 days)
    latest_X: pd.DataFrame         # Latest date features (index: ticker) for inference
    raw_stats: Dict[str, Dict[str, float]]


def _compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style 14-day RSI scaled to [0, 100]."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_stationary_features(
    bundle: MarketBundle,
    horizon_days: int = settings.FORECAST_HORIZON,
) -> FeaturePanel:
    """Compute cross-sectional Z-scored stationary features without look-ahead bias."""
    returns = bundle.log_returns
    prices = bundle.close_prices.reindex(returns.index)
    volumes = bundle.volumes.reindex(returns.index)
    bench_ret = bundle.benchmark_returns.reindex(returns.index).fillna(0.0)
    bench_var_63 = bench_ret.rolling(63, min_periods=30).var() + 1e-12

    records: List[pd.DataFrame] = []
    raw_stats: Dict[str, Dict[str, float]] = {}

    for ticker in bundle.tickers:
        r = returns[ticker]
        p = prices[ticker]
        v = volumes[ticker]

        # Momentum (cumulative trailing log return over 5d, 21d, 63d)
        mom_5 = r.rolling(5, min_periods=5).sum()
        mom_21 = r.rolling(21, min_periods=21).sum()
        mom_63 = r.rolling(63, min_periods=45).sum()

        # 21d rolling annualized volatility
        vol_21 = r.rolling(21, min_periods=21).std() * np.sqrt(252.0)

        # 14d RSI
        rsi_14 = _compute_rsi(p, window=14)

        # 63d rolling Beta vs benchmark
        cov_63 = r.rolling(63, min_periods=30).cov(bench_ret)
        beta_63 = (cov_63 / bench_var_63).clip(-3.0, 5.0)

        # Volume anomaly ratio: current volume / 21d rolling mean volume
        vol_mean_21 = v.rolling(21, min_periods=10).mean() + 1e-12
        vol_anom = np.log1p((v / vol_mean_21).clip(0.0, 20.0))

        # Forward 21-day excess log return target (strictly future: t+1..t+horizon)
        fwd_asset = r.rolling(horizon_days).sum().shift(-horizon_days)
        fwd_bench = bench_ret.rolling(horizon_days).sum().shift(-horizon_days)
        fwd_excess = fwd_asset - fwd_bench

        df_t = pd.DataFrame(
            {
                "date": returns.index,
                "ticker": ticker,
                "mom_5d": mom_5.values,
                "mom_21d": mom_21.values,
                "mom_63d": mom_63.values,
                "vol_21d": vol_21.values,
                "rsi_14d": rsi_14.values,
                "beta_63d": beta_63.values,
                "vol_anomaly": vol_anom.values,
                "target": fwd_excess.values,
            }
        )
        records.append(df_t)

        # Summary stats for reporting
        raw_stats[ticker] = {
            "hist_annual_return": float(r.mean() * 252.0),
            "hist_annual_vol": float(r.std() * np.sqrt(252.0)),
            "latest_rsi": float(rsi_14.dropna().iloc[-1]) if rsi_14.notna().any() else 50.0,
            "latest_beta": float(beta_63.dropna().iloc[-1]) if beta_63.notna().any() else 1.0,
        }

    panel = pd.concat(records, ignore_index=True)
    panel = panel.dropna(subset=FEATURE_COLUMNS).copy()

    # Cross-sectional Z-scoring per date across tickers (winsorized at [-3, +3])
    def _cs_zscore(group: pd.DataFrame) -> pd.DataFrame:
        out = group.copy()
        for col in FEATURE_COLUMNS:
            vals = group[col]
            std = vals.std(ddof=0)
            if std > 1e-12:
                out[col] = ((vals - vals.mean()) / std).clip(-3.0, 3.0)
            else:
                out[col] = 0.0
        return out

    panel = panel.groupby("date", group_keys=False).apply(_cs_zscore)
    panel = panel.sort_values(["date", "ticker"]).set_index(["date", "ticker"])

    X = panel[FEATURE_COLUMNS].astype(float)
    y = panel["target"].astype(float)

    latest_date = X.index.get_level_values("date").max()
    latest_X = X.loc[latest_date].copy()

    return FeaturePanel(X=X, y=y, latest_X=latest_X, raw_stats=raw_stats)


def reduce_universe_by_clustering(
    returns: pd.DataFrame,
    max_assets: int = settings.MAX_UNIVERSE,
) -> Tuple[List[str], bool]:
    """Reduce N > max_assets tickers via AgglomerativeClustering on d_ij = sqrt(2*(1-rho_ij))."""
    tickers = list(returns.columns)
    if len(tickers) <= max_assets:
        return tickers, False

    corr = returns.corr().fillna(0.0).clip(-1.0, 1.0)
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr.values)))
    np.fill_diagonal(dist, 0.0)

    clustering = AgglomerativeClustering(
        n_clusters=max_assets,
        metric="precomputed",
        linkage="average",
    )
    labels = clustering.fit_predict(dist)

    # Pick the highest historical Sharpe / medoid representative per cluster
    ann_ret = returns.mean() * 252.0
    ann_vol = returns.std() * np.sqrt(252.0) + 1e-8
    sharpe = (ann_ret - settings.RISK_FREE_RATE) / ann_vol

    selected: List[str] = []
    for cluster_id in range(max_assets):
        member_idx = np.where(labels == cluster_id)[0]
        members = [tickers[idx] for idx in member_idx]
        if len(members) == 1:
            selected.append(members[0])
        else:
            # Score balances cluster centrality (low intra-cluster distance) and Sharpe
            sub_dist = dist[np.ix_(member_idx, member_idx)].mean(axis=1)
            best_pos = int(
                np.argmax([float(sharpe[m]) - 0.25 * float(sub_dist[k]) for k, m in enumerate(members)])
            )
            selected.append(members[best_pos])

    # Preserve original ticker order for deterministic UX
    selected_set = set(selected)
    ordered = [t for t in tickers if t in selected_set]
    return ordered, True
