"""
Leg-exposure transaction cost model.

cost_per_unit_position = gross_leg_exposure * (cost_per_leg + slippage_per_leg)

Trading one full unit of a structure means trading `gross_leg_exposure`
contracts in total across its legs (e.g. a fly with weights {1,-2,1} trades
4 contracts of exposure per unit). Costs are charged on POSITION CHANGES
only -- holding a position incurs no cost.
"""

from __future__ import annotations

import pandas as pd

from src.config import CostConfig


def per_unit_cost(gross_leg_exposure: float, cfg: CostConfig) -> float:
    return gross_leg_exposure * (cfg.cost_per_leg + cfg.slippage_per_leg)


def compute_cost_series(
    position: pd.Series, gross_leg_exposure: float, cfg: CostConfig
) -> pd.Series:
    """Per-bar transaction cost for a single structure's position series."""
    delta = position.diff().fillna(position).abs()
    return delta * per_unit_cost(gross_leg_exposure, cfg)


def compute_cost_frame(
    positions: pd.DataFrame, gross_leg_exposure: pd.Series, cfg: CostConfig
) -> pd.DataFrame:
    """Per-bar transaction cost for a multi-structure position frame.

    Parameters
    ----------
    positions : DataFrame, columns = structure_id.
    gross_leg_exposure : Series indexed by structure_id.
    """
    delta = positions.diff().fillna(positions).abs()
    per_unit = gross_leg_exposure.reindex(positions.columns) * (
        cfg.cost_per_leg + cfg.slippage_per_leg
    )
    return delta.mul(per_unit, axis=1)
