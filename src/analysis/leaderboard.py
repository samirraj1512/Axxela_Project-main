"""
Ranked result tables: per-strategy leaderboard and per-structure breakdown
within a single strategy's backtest result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult
from src.synthetic import StructureSpec


def strategy_leaderboard(metrics_by_strategy: dict[str, dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(metrics_by_strategy).T
    df.index.name = "strategy"
    return df.sort_values("annualized_sharpe", ascending=False)


def structure_breakdown(
    result: BacktestResult,
    structures_by_id: dict[str, StructureSpec],
    periods_per_year: float,
) -> pd.DataFrame:
    """Per-structure PnL/Sharpe breakdown within one strategy's multi-structure result."""
    rows = []
    for col in result.pnl.columns:
        pnl = result.pnl[col].dropna()
        spec = structures_by_id.get(col)
        mean_pnl = pnl.mean() if len(pnl) else np.nan
        std_pnl = pnl.std() if len(pnl) else np.nan
        sharpe = (
            mean_pnl / std_pnl * np.sqrt(periods_per_year)
            if std_pnl and not np.isnan(std_pnl) and std_pnl != 0
            else np.nan
        )
        rows.append(
            {
                "structure_id": col,
                "structure_type": spec.structure_type if spec else "unknown",
                "display_name": spec.display_name if spec else col,
                "total_pnl": float(pnl.sum()),
                "annualized_sharpe": float(sharpe) if not np.isnan(sharpe) else np.nan,
                "n_active_bars": int((result.positions[col] != 0).sum()),
            }
        )
    df = pd.DataFrame(rows).sort_values("total_pnl", ascending=False)
    return df.reset_index(drop=True)


def type_breakdown(structure_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a structure_breakdown table by structure_type."""
    return (
        structure_df.groupby("structure_type")
        .agg(
            n_structures=("structure_id", "count"),
            total_pnl=("total_pnl", "sum"),
            mean_sharpe=("annualized_sharpe", "mean"),
        )
        .sort_values("total_pnl", ascending=False)
    )
