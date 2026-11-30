"""Stage 3A: Realistic ML return forecasting (Ridge + LightGBM, purged walk-forward, Bayesian shrinkage)."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple
import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.data.market_loader import MarketBundle
from app.ml.features import FeaturePanel, FEATURE_COLUMNS

logger = logging.getLogger(__name__)


@dataclass
class ReturnForecastResult:
    expected_returns: pd.Series       # annualized expected returns (index: ticker)
    ml_raw_returns: pd.Series         # raw annualized ML ensemble before shrinkage
    historical_returns: pd.Series     # long-term historical annualized returns
    oof_rmse: float                   # purged walk-forward validation RMSE
    oof_ic: float                     # rank information coefficient out-of-sample


def purged_walk_forward_splits(
    dates: pd.DatetimeIndex,
    n_splits: int = 4,
    embargo_days: int = settings.EMBARGO_DAYS,
    horizon_days: int = settings.FORECAST_HORIZON,
) -> Iterator[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield expanding-window (train_dates, val_dates) with strict purge + embargo gap."""
    unique_dates = pd.DatetimeIndex(sorted(dates.unique()))
    total_days = len(unique_dates)
    purge_gap = embargo_days + horizon_days

    min_train = max(126, total_days // (n_splits + 2))
    remaining = total_days - min_train - purge_gap
    if remaining < n_splits * 10:
        # Compact split for shorter histories
        split_pt = int(total_days * 0.65)
        if split_pt - purge_gap > 40 and total_days - split_pt > 10:
            yield unique_dates[: split_pt - purge_gap], unique_dates[split_pt:]
        return

    val_size = remaining // n_splits
    for fold in range(n_splits):
        val_start = min_train + purge_gap + fold * val_size
        val_end = val_start + val_size if fold < n_splits - 1 else total_days
        train_end = val_start - purge_gap
        if train_end <= 30 or val_end <= val_start:
            continue
        yield unique_dates[:train_end], unique_dates[val_start:val_end]


def _make_models() -> Tuple[Pipeline, LGBMRegressor]:
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=25.0, random_state=42)),
        ]
    )
    lgbm = LGBMRegressor(
        max_depth=3,
        num_leaves=7,
        n_estimators=80,
        learning_rate=0.04,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    return ridge, lgbm


def forecast_expected_returns(
    bundle: MarketBundle,
    panel: FeaturePanel,
    use_ml: bool = True,
) -> ReturnForecastResult:
    """Predict 21-day forward excess returns via purged Ridge+LGBM + Bayesian shrinkage."""
    ann_factor = 252.0 / float(settings.FORECAST_HORIZON)
    # Long-term historical annualized returns (shrunk gently toward cross-sectional mean)
    hist_raw = bundle.log_returns[bundle.tickers].mean() * 252.0
    grand_mean = float(hist_raw.mean())
    long_term_prior = (0.7 * hist_raw + 0.3 * grand_mean).clip(
        settings.CLIP_RETURN_LO, settings.CLIP_RETURN_HI
    )

    if not use_ml:
        return ReturnForecastResult(
            expected_returns=long_term_prior,
            ml_raw_returns=long_term_prior,
            historical_returns=hist_raw,
            oof_rmse=0.0,
            oof_ic=0.0,
        )

    # Filter rows with known forward labels (excludes last 21 trading days -> no look-ahead bias)
    labeled_mask = panel.y.notna()
    X_labeled = panel.X.loc[labeled_mask, FEATURE_COLUMNS]
    y_labeled = panel.y.loc[labeled_mask]
    dates_index = X_labeled.index.get_level_values("date")

    oof_preds: List[np.ndarray] = []
    oof_trues: List[np.ndarray] = []

    for train_dates, val_dates in purged_walk_forward_splits(
        dates_index,
        n_splits=4,
        embargo_days=settings.EMBARGO_DAYS,
        horizon_days=settings.FORECAST_HORIZON,
    ):
        tr_mask = dates_index.isin(train_dates)
        va_mask = dates_index.isin(val_dates)
        if tr_mask.sum() < 60 or va_mask.sum() < 10:
            continue

        ridge, lgbm = _make_models()
        X_tr, y_tr = X_labeled.loc[tr_mask], y_labeled.loc[tr_mask]
        X_va, y_va = X_labeled.loc[va_mask], y_labeled.loc[va_mask]

        ridge.fit(X_tr, y_tr)
        lgbm.fit(X_tr, y_tr)

        pred_va = 0.5 * ridge.predict(X_va) + 0.5 * lgbm.predict(X_va)
        oof_preds.append(pred_va)
        oof_trues.append(y_va.values)

    if oof_preds:
        all_pred = np.concatenate(oof_preds)
        all_true = np.concatenate(oof_trues)
        oof_rmse = float(np.sqrt(np.mean((all_pred - all_true) ** 2)))
        if np.std(all_pred) > 1e-12 and np.std(all_true) > 1e-12:
            oof_ic = float(pd.Series(all_pred).corr(pd.Series(all_true), method="spearman"))
        else:
            oof_ic = 0.0
    else:
        oof_rmse = 0.0
        oof_ic = 0.0

    # Final ensemble trained strictly on labeled history (up to T - horizon)
    if len(X_labeled) < 60:
        logger.warning("Insufficient labeled history (%d rows); using historical prior.", len(X_labeled))
        return ReturnForecastResult(
            expected_returns=long_term_prior,
            ml_raw_returns=long_term_prior,
            historical_returns=hist_raw,
            oof_rmse=oof_rmse,
            oof_ic=oof_ic,
        )

    ridge_final, lgbm_final = _make_models()
    ridge_final.fit(X_labeled, y_labeled)
    lgbm_final.fit(X_labeled, y_labeled)

    X_inf = panel.latest_X.reindex(bundle.tickers)[FEATURE_COLUMNS].fillna(0.0)
    pred_21d_excess = 0.5 * ridge_final.predict(X_inf) + 0.5 * lgbm_final.predict(X_inf)

    # Benchmark annualized drift as baseline anchor for excess return conversion
    bench_ann = float(bundle.benchmark_returns.mean() * 252.0)
    bench_ann = float(np.clip(bench_ann, 0.04, 0.16))

    ml_annual = pd.Series(
        pred_21d_excess * ann_factor + bench_ann,
        index=bundle.tickers,
        dtype=float,
    )

    # Bayesian shrinkage: alpha * mu_ML + (1 - alpha) * mu_long_term
    alpha = settings.SHRINKAGE_ALPHA
    shrunk = (alpha * ml_annual + (1.0 - alpha) * long_term_prior).clip(
        settings.CLIP_RETURN_LO, settings.CLIP_RETURN_HI
    )

    return ReturnForecastResult(
        expected_returns=shrunk,
        ml_raw_returns=ml_annual.clip(settings.CLIP_RETURN_LO, settings.CLIP_RETURN_HI),
        historical_returns=hist_raw,
        oof_rmse=oof_rmse,
        oof_ic=0.0 if np.isnan(oof_ic) else oof_ic,
    )
