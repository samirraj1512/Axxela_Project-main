"""
Curve-level features computed once per timestamp from the liquid outright
panel and then joined onto every structure's feature row (they describe the
shape of the whole curve, not any single structure).

- curve_slope / curve_curvature: per-bar OLS fit of price vs. contract index
  across the liquid outrights (degree-1 slope, degree-2 curvature term).
- PCA factors: causal rolling PCA on outright returns. Refit only on
  trailing data (no look-ahead); refit cadence is configurable so we are not
  re-fitting on every single bar.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import FeatureConfig

logger = logging.getLogger(__name__)


def compute_curve_slope_curvature(close_panel: pd.DataFrame) -> pd.DataFrame:
    """Row-wise polynomial fit of price vs. contract position (0..n-1).

    Returns columns: curve_slope, curve_curvature, curve_fit_r2, n_curve_points.
    Rows with fewer than 3 available contracts get NaN curvature (and NaN
    slope if fewer than 2).
    """
    contracts = list(close_panel.columns)
    x_full = np.arange(len(contracts), dtype=float)

    records = []
    for ts, row in close_panel.iterrows():
        mask = row.notna().to_numpy()
        n = int(mask.sum())
        x, y = x_full[mask], row.to_numpy()[mask]
        if n < 2:
            records.append((np.nan, np.nan, np.nan, n))
            continue
        if n < 3:
            slope, intercept = np.polyfit(x, y, 1)
            records.append((slope, np.nan, np.nan, n))
            continue
        coeffs2, residuals, *_ = np.polyfit(x, y, 2, full=True)
        curvature, slope = coeffs2[0], coeffs2[1]
        y_hat = np.polyval(coeffs2, x)
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        records.append((slope, curvature, r2, n))

    out = pd.DataFrame(
        records,
        index=close_panel.index,
        columns=["curve_slope", "curve_curvature", "curve_fit_r2", "n_curve_points"],
    )
    return out


def compute_rolling_pca_factors(
    close_panel: pd.DataFrame, cfg: FeatureConfig
) -> pd.DataFrame:
    """Causal rolling PCA on outright returns.

    PCA is refit every `curve_pca_refit_every` bars using only the trailing
    `curve_pca_window` bars of returns *strictly before* the refit point, then
    applied forward (unchanged) until the next refit. This guarantees no bar's
    factor score uses information from its own or any future bar's return in
    fitting the components -- only in the (already-realized, past) transform.

    Returns columns pca_factor_1..pca_factor_k.
    """
    k = cfg.n_curve_factors
    returns = close_panel.diff()
    n_bars = len(returns)
    cols = [f"pca_factor_{i + 1}" for i in range(k)]
    out = pd.DataFrame(np.nan, index=close_panel.index, columns=cols)

    if returns.shape[1] < k:
        logger.warning(
            "Only %d contracts available, fewer than n_curve_factors=%d; skipping PCA features",
            returns.shape[1], k,
        )
        return out

    pca = None
    window = cfg.curve_pca_window
    refit_every = cfg.curve_pca_refit_every

    for t in range(window, n_bars):
        if pca is None or (t - window) % refit_every == 0:
            train = returns.iloc[t - window:t]
            train = train.dropna(axis=0, how="any")
            if len(train) >= window // 2:
                pca = PCA(n_components=min(k, train.shape[1]))
                pca.fit(train.to_numpy())
            else:
                pca = None
        if pca is None:
            continue
        row = returns.iloc[t]
        if row.isna().any():
            continue
        scores = pca.transform(row.to_numpy().reshape(1, -1))[0]
        out.iloc[t, : len(scores)] = scores

    return out


def compute_curve_features(close_panel: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Combine slope/curvature and PCA factor features into one frame."""
    slope_curv = compute_curve_slope_curvature(close_panel)
    pca_factors = compute_rolling_pca_factors(close_panel, cfg)
    return slope_curv.join(pca_factors)
