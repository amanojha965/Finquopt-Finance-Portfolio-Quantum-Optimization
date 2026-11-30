"""Stage 3B: Covariance estimation via Ledoit-Wolf shrinkage + Marchenko-Pastur RMT denoising."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass
class RiskModelResult:
    covariance_matrix: pd.DataFrame   # annualized denoised PSD covariance (N x N)
    correlation_matrix: pd.DataFrame  # denoised correlation matrix (N x N)
    annual_volatility: pd.Series      # annualized std dev per asset
    rmt_lambda_max: float             # Marchenko-Pastur upper noise edge
    num_signal_eigenvalues: int       # eigenvalues above MP noise bulk


def _cov_to_corr(cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    inv_std = np.diag(1.0 / std)
    corr = inv_std @ cov @ inv_std
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr, std


def _corr_to_cov(corr: np.ndarray, std: np.ndarray) -> np.ndarray:
    diag = np.diag(std)
    cov = diag @ corr @ diag
    return 0.5 * (cov + cov.T)


def _denoise_correlation_rmt(
    corr: np.ndarray,
    n_obs: int,
    n_assets: int,
) -> Tuple[np.ndarray, float, int]:
    """Filter Marchenko-Pastur bulk noise eigenvalues while preserving matrix trace."""
    eigvals, eigvecs = np.linalg.eigh(corr)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Marchenko-Pastur upper bound for standardized correlation matrix
    q_ratio = float(n_assets) / float(max(n_obs, n_assets + 1))
    lambda_plus = (1.0 + np.sqrt(q_ratio)) ** 2

    noise_mask = eigvals <= lambda_plus
    num_signal = int(np.sum(~noise_mask))

    if np.any(noise_mask) and num_signal < n_assets:
        # Constant residual eigenvalue method (López de Prado): replace noise eigenvalues by their mean
        denoised_vals = eigvals.copy()
        noise_mean = float(np.mean(eigvals[noise_mask]))
        denoised_vals[noise_mask] = max(noise_mean, 1e-8)
    else:
        denoised_vals = np.maximum(eigvals, 1e-8)

    # Reconstruct correlation matrix and restore exact unit diagonal
    corr_denoised = (eigvecs * denoised_vals) @ eigvecs.T
    corr_denoised = 0.5 * (corr_denoised + corr_denoised.T)
    diag_sqrt = np.sqrt(np.maximum(np.diag(corr_denoised), 1e-12))
    corr_denoised = corr_denoised / np.outer(diag_sqrt, diag_sqrt)
    np.fill_diagonal(corr_denoised, 1.0)
    return corr_denoised, float(lambda_plus), num_signal


def estimate_denoised_covariance(
    log_returns: pd.DataFrame,
    jitter: float = 1e-8,
) -> RiskModelResult:
    """Estimate annualized covariance via Ledoit-Wolf + Marchenko-Pastur RMT + PSD enforcement."""
    tickers = list(log_returns.columns)
    clean_ret = log_returns.dropna(how="any").values
    n_obs, n_assets = clean_ret.shape

    # 1. Ledoit-Wolf shrinkage covariance on daily returns, annualized by 252
    lw = LedoitWolf(assume_centered=False)
    lw.fit(clean_ret)
    cov_lw_ann = lw.covariance_ * 252.0

    # 2. Extract correlation matrix & apply Marchenko-Pastur eigenvalue filtering
    corr_lw, std_ann = _cov_to_corr(cov_lw_ann)
    corr_rmt, lambda_plus, num_signal = _denoise_correlation_rmt(corr_lw, n_obs, n_assets)

    # 3. Map back to annualized covariance and enforce PSD stability (Sigma + 1e-8 * I)
    cov_rmt = _corr_to_cov(corr_rmt, std_ann)
    eigvals, eigvecs = np.linalg.eigh(cov_rmt)
    eigvals_psd = np.maximum(eigvals, 0.0) + jitter
    cov_psd = (eigvecs * eigvals_psd) @ eigvecs.T
    cov_psd = 0.5 * (cov_psd + cov_psd.T)

    # Recompute final correlation after PSD clamping
    corr_final, std_final = _cov_to_corr(cov_psd)

    return RiskModelResult(
        covariance_matrix=pd.DataFrame(cov_psd, index=tickers, columns=tickers),
        correlation_matrix=pd.DataFrame(corr_final, index=tickers, columns=tickers),
        annual_volatility=pd.Series(std_final, index=tickers),
        rmt_lambda_max=lambda_plus,
        num_signal_eigenvalues=num_signal,
    )
