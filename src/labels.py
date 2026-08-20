"""
Forward-return label construction.

These are the ONLY place in the pipeline where a forward (negative) shift is
applied. Label columns must never be joined back into a feature frame used
as ML input -- only as the training/evaluation target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CostConfig, LabelConfig
from src.synthetic import StructureSpec


def round_trip_cost_estimate(spec: StructureSpec, cost_cfg: CostConfig) -> float:
    """Approximate round-turn (entry+exit) transaction cost in price units
    for this structure, used to set a cost-aware classification threshold.
    """
    per_leg = cost_cfg.cost_per_leg + cost_cfg.slippage_per_leg
    one_way = spec.gross_leg_exposure * per_leg
    return 2.0 * one_way


def compute_labels(
    spec: StructureSpec,
    price: pd.Series,
    atr_proxy: pd.Series,
    label_cfg: LabelConfig,
    cost_cfg: CostConfig,
) -> pd.DataFrame:
    """Compute forward-return labels for one structure.

    Returns columns: forward_return, forward_return_vol_norm, label_binary,
    label_ternary. All are NaN for the last `horizon` bars (no future data
    available there).
    """
    horizon = label_cfg.horizon
    forward_return = price.shift(-horizon) - price
    forward_return_vol_norm = forward_return / atr_proxy.replace(0.0, np.nan)

    cost = round_trip_cost_estimate(spec, cost_cfg)
    threshold = label_cfg.cost_adjusted_threshold_mult * cost
    band = label_cfg.ternary_band_mult * threshold

    label_binary = (forward_return > threshold).astype(float)
    label_binary[forward_return.isna()] = np.nan

    label_ternary = pd.Series(0.0, index=price.index)
    label_ternary[forward_return > band] = 1.0
    label_ternary[forward_return < -band] = -1.0
    label_ternary[forward_return.isna()] = np.nan

    return pd.DataFrame(
        {
            "forward_return": forward_return,
            "forward_return_vol_norm": forward_return_vol_norm,
            "label_binary": label_binary,
            "label_ternary": label_ternary,
            "cost_adjusted_threshold": threshold,
        },
        index=price.index,
    )
