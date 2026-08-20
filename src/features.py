"""
Per-structure technical feature computation.

Every feature here is computed using only information available up to and
including bar t (rolling windows, no negative/forward shifts). The only
forward-looking quantity in the whole pipeline is the label in
src/labels.py, which is never joined back into this feature frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FeatureConfig
from src.synthetic import StructureSpec


def _atr_proxy(price: pd.Series, window: int) -> pd.Series:
    """TR-less ATR proxy: rolling mean absolute bar-to-bar move.

    Synthetic structures have no meaningful high/low range (max/min of a
    weighted leg sum is not the weighted sum of the legs' max/min), so we
    proxy volatility with the rolling mean absolute close-to-close move
    instead of a true Wilder ATR.
    """
    return price.diff().abs().rolling(window, min_periods=window).mean()


def compute_structure_features(
    spec: StructureSpec,
    price: pd.Series,
    volume_proxy: pd.Series,
    curve_features: pd.DataFrame,
    cfg: FeatureConfig,
    contract_index: dict[str, int],
) -> pd.DataFrame:
    """Build the full feature frame for one structure.

    Parameters
    ----------
    price : synthetic close price series for this structure.
    volume_proxy : synthetic volume proxy series (may be all-NaN).
    curve_features : shared curve-level features (joined as-is, same index).
    contract_index : contract -> position on the sorted liquid curve (0 = nearest).
    """
    feat = pd.DataFrame(index=price.index)
    feat["price"] = price

    for w in cfg.return_windows:
        feat[f"return_{w}h"] = price.diff(w)

    roll_mean = price.rolling(cfg.zscore_window, min_periods=cfg.zscore_window).mean()
    roll_std = price.rolling(cfg.zscore_window, min_periods=cfg.zscore_window).std()
    feat["dist_from_mean"] = price - roll_mean
    feat["zscore"] = (price - roll_mean) / roll_std.replace(0.0, np.nan)

    feat["volatility"] = (
        price.diff().rolling(cfg.vol_window, min_periods=cfg.vol_window).std()
    )
    feat["skew"] = (
        price.diff().rolling(cfg.skew_window, min_periods=cfg.skew_window).skew()
    )

    boll_mean = price.rolling(cfg.bollinger_window, min_periods=cfg.bollinger_window).mean()
    boll_std = price.rolling(cfg.bollinger_window, min_periods=cfg.bollinger_window).std()
    boll_upper = boll_mean + cfg.bollinger_std * boll_std
    boll_lower = boll_mean - cfg.bollinger_std * boll_std
    boll_range = (boll_upper - boll_lower).replace(0.0, np.nan)
    feat["bollinger_position"] = (price - boll_lower) / boll_range

    atr = _atr_proxy(price, cfg.atr_window)
    feat["atr_proxy"] = atr
    feat["atr_normalized_move"] = price.diff() / atr.replace(0.0, np.nan)

    roll_high = price.rolling(cfg.breakout_window, min_periods=cfg.breakout_window).max()
    roll_low = price.rolling(cfg.breakout_window, min_periods=cfg.breakout_window).min()
    breakout_range = (roll_high - roll_low).replace(0.0, np.nan)
    feat["breakout_position"] = (price - roll_low) / breakout_range

    if volume_proxy.notna().any():
        vwap_num = (price * volume_proxy).rolling(cfg.vwap_window, min_periods=1).sum()
        vwap_den = volume_proxy.rolling(cfg.vwap_window, min_periods=1).sum().replace(0.0, np.nan)
        vwap_proxy = vwap_num / vwap_den
        feat["vwap_proxy_is_volume_weighted"] = 1.0
    else:
        # Degrade gracefully to a simple moving average "VWAP proxy" when no
        # leg in this structure carries real volume data.
        vwap_proxy = price.rolling(cfg.vwap_window, min_periods=cfg.vwap_window).mean()
        feat["vwap_proxy_is_volume_weighted"] = 0.0
    feat["vwap_proxy"] = vwap_proxy
    feat["vwap_distance"] = (price - vwap_proxy) / atr.replace(0.0, np.nan)

    feat["volume_proxy"] = volume_proxy

    feat["gross_leg_exposure"] = spec.gross_leg_exposure
    feat["num_legs"] = float(spec.num_legs)
    feat["is_adjacent"] = float(spec.is_adjacent)
    feat["front_leg_index"] = float(contract_index[spec.legs[0]])
    feat["back_leg_index"] = float(contract_index[spec.legs[-1]])
    month_gap = max(spec.back_leg_month_gap, 1)
    feat["carry_proxy"] = price / month_gap
    feat["structure_type"] = spec.structure_type

    feat = feat.join(curve_features, how="left")
    return feat
