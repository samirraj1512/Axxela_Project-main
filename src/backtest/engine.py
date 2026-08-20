"""
Vectorized, dollar-PnL-native backtest engine for synthetic curve instruments.

Anti-lookahead gate: signal.shift(1) is the ONLY place a forward shift is
applied to trading decisions (see src/strategies for signal generation).
A signal computed using information available through the close of bar t-1
becomes the position held during bar t:

    pnl_t = position_t * (price_t - price_{t-1}) - cost_t
          = signal_{t-1} * (price_t - price_{t-1}) - cost_t

which is exactly the user-specified convention `pnl_t = position_{t-1} *
(price_t - price_{t-1})` (their "position_{t-1}" is our post-shift
`position_t`: the position decided at t-1 and held into bar t).

Risk controls (RiskConfig) are applied AFTER the shift and BEFORE PnL
computation, so they cannot leak information either: max gross exposure
(scaled down proportionally per-bar) and max simultaneous active structures
(keep the largest-magnitude positions, zero the rest) bound leverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.costs import compute_cost_frame
from src.config import CostConfig, RiskConfig


@dataclass
class BacktestResult:
    positions: pd.DataFrame        # post-shift, post-risk-control positions held per bar
    pnl: pd.DataFrame              # per-structure, per-bar net PnL (after costs)
    costs: pd.DataFrame            # per-structure, per-bar transaction costs
    portfolio_pnl: pd.Series       # sum of pnl across structures, per bar
    equity_curve: pd.Series        # cumulative sum of portfolio_pnl
    gross_leg_exposure: pd.Series  # structure_id -> gross_leg_exposure, for reference


def _apply_max_active_structures(positions: pd.DataFrame, max_active: int | None) -> pd.DataFrame:
    if not max_active:
        return positions
    ranks = positions.abs().rank(axis=1, ascending=False, method="first")
    return positions.where(ranks <= max_active, 0.0)


def _apply_max_gross_exposure(
    positions: pd.DataFrame, gross_leg_exposure: pd.Series, max_gross: float | None
) -> pd.DataFrame:
    if not max_gross:
        return positions
    exposure_per_col = gross_leg_exposure.reindex(positions.columns).fillna(0.0)
    bar_exposure = positions.abs().mul(exposure_per_col, axis=1).sum(axis=1)
    scale = (max_gross / bar_exposure.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    return positions.mul(scale, axis=0)


def signals_to_positions(
    signals: pd.DataFrame,
    gross_leg_exposure: pd.Series,
    risk_cfg: RiskConfig,
) -> pd.DataFrame:
    """Apply the anti-lookahead shift and risk controls to raw strategy signals."""
    positions = signals.shift(1).fillna(0.0)
    if not risk_cfg.allow_short:
        positions = positions.clip(lower=0.0)
    positions = positions.clip(-1.0, 1.0)
    positions = _apply_max_active_structures(positions, risk_cfg.max_active_structures)
    positions = _apply_max_gross_exposure(positions, gross_leg_exposure, risk_cfg.max_gross_exposure)
    return positions


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    gross_leg_exposure: pd.Series,
    cost_cfg: CostConfig,
    risk_cfg: RiskConfig,
) -> BacktestResult:
    """Run the vectorized backtest for one or more structures.

    prices, signals : DataFrame, DatetimeIndex x structure_id, same columns.
    gross_leg_exposure : Series indexed by structure_id.
    """
    cols = prices.columns
    signals = signals.reindex(columns=cols)

    positions = signals_to_positions(signals, gross_leg_exposure, risk_cfg)
    price_diff = prices.diff()

    raw_pnl = positions * price_diff
    costs = compute_cost_frame(positions, gross_leg_exposure, cost_cfg)
    net_pnl = raw_pnl - costs

    portfolio_pnl = net_pnl.sum(axis=1, skipna=True)
    equity_curve = portfolio_pnl.cumsum()

    return BacktestResult(
        positions=positions,
        pnl=net_pnl,
        costs=costs,
        portfolio_pnl=portfolio_pnl,
        equity_curve=equity_curve,
        gross_leg_exposure=gross_leg_exposure.reindex(cols),
    )


def combine_results(results: list[BacktestResult]) -> BacktestResult:
    """Merge several single/multi-structure BacktestResults (disjoint columns)
    into one combined portfolio-level result, e.g. to aggregate many
    individually-backtested beta-neutral pairs into one strategy entry.
    """
    positions = pd.concat([r.positions for r in results], axis=1)
    pnl = pd.concat([r.pnl for r in results], axis=1)
    costs = pd.concat([r.costs for r in results], axis=1)
    portfolio_pnl = pnl.sum(axis=1, skipna=True)
    equity_curve = portfolio_pnl.cumsum()
    gross_leg_exposure = pd.concat([r.gross_leg_exposure for r in results])
    return BacktestResult(
        positions=positions,
        pnl=pnl,
        costs=costs,
        portfolio_pnl=portfolio_pnl,
        equity_curve=equity_curve,
        gross_leg_exposure=gross_leg_exposure,
    )


def run_single_structure_backtest(
    price: pd.Series,
    signal: pd.Series,
    gross_leg_exposure: float,
    cost_cfg: CostConfig,
    risk_cfg: RiskConfig,
    structure_id: str = "structure",
) -> BacktestResult:
    """Convenience wrapper for a single structure (used by technical/beta-neutral strategies)."""
    prices_df = price.to_frame(structure_id)
    signals_df = signal.to_frame(structure_id)
    exposure = pd.Series({structure_id: gross_leg_exposure})
    return run_backtest(prices_df, signals_df, exposure, cost_cfg, risk_cfg)
