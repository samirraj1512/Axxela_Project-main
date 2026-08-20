"""
Rule-based technical/statistical strategies. Each operates on one
structure's feature frame (src/features.py output) and returns a signal
Series in {-1, 0, 1}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TechnicalConfig
from src.strategies.base import entry_exit_band_signal


def zscore_mean_reversion(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series:
    """Long when zscore < -entry, short when zscore > entry, exit near 0."""
    return entry_exit_band_signal(feat["zscore"], cfg.zscore_entry, cfg.zscore_exit)


def bollinger_mean_reversion(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series:
    """Long below the lower band, short above the upper band, exit at the moving average.

    bollinger_position is 0 at the lower band, 1 at the upper band, 0.5 at
    the mean; rescaling to (-1 at lower band, +1 at upper band) lets us reuse
    the same entry/exit-band helper as the z-score strategy.
    """
    rescaled = (feat["bollinger_position"] - 0.5) * 2.0
    return entry_exit_band_signal(rescaled, entry=1.0, exit=cfg.zscore_exit)


def momentum_breakout(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series:
    """Donchian-style breakout: long on a new N-bar high, short on a new N-bar
    low (using the PRIOR window, excluding the current bar, so it is a true
    breakout rather than a tautological "price is within its own rolling
    range" check), volatility-scaled by inverse rolling volatility.
    """
    price = feat["price"]
    window = cfg.momentum_breakout_window
    prior_high = price.shift(1).rolling(window, min_periods=window).max()
    prior_low = price.shift(1).rolling(window, min_periods=window).min()

    position = 0.0
    out = []
    for ts in price.index:
        p, hi, lo = price[ts], prior_high[ts], prior_low[ts]
        if np.isnan(hi) or np.isnan(lo) or np.isnan(p):
            out.append(np.nan)
            continue
        if p > hi:
            position = 1.0
        elif p < lo:
            position = -1.0
        out.append(position)
    direction = pd.Series(out, index=price.index)

    vol = feat["volatility"]
    median_vol = vol.median(skipna=True)
    vol_scale = (median_vol / vol.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    return direction * vol_scale


def vwap_distance_mean_reversion(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series:
    """Mean-reversion toward VWAP: long when far below VWAP, short when far above."""
    return entry_exit_band_signal(
        feat["vwap_distance"], cfg.vwap_entry_atr_mult, cfg.zscore_exit
    )


def atr_normalized_mean_reversion(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series:
    """Mean reversion using distance-from-mean normalized by the ATR proxy
    (rather than by rolling std, as in zscore_mean_reversion) -- a
    volatility-regime-aware variant of the same idea.
    """
    atr_norm_dist = feat["dist_from_mean"] / feat["atr_proxy"].replace(0.0, np.nan)
    return entry_exit_band_signal(atr_norm_dist, cfg.atr_mr_entry, cfg.zscore_exit)


TECHNICAL_STRATEGIES = {
    "zscore_mean_reversion": zscore_mean_reversion,
    "bollinger_mean_reversion": bollinger_mean_reversion,
    "momentum_breakout": momentum_breakout,
    "vwap_distance_mean_reversion": vwap_distance_mean_reversion,
    "atr_normalized_mean_reversion": atr_normalized_mean_reversion,
}
