"""
Beta-neutral residual mean reversion.

For a candidate pair (X, Y) of comparable synthetic structures (see
src/synthetic.py BetaPairSpec), estimate a rolling OLS hedge ratio and trade
the residual's z-score:

    X_t = alpha + beta_t * Y_t + residual_t
    residual_t = X_t - beta_t * Y_t

beta_t uses a trailing window ending at bar t (never a future bar), which is
the "no future data" requirement; trading on residual_t is itself safe
because the backtest engine's anti-lookahead shift means the signal computed
from residual_t cannot be acted on until bar t+1 regardless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, run_single_structure_backtest
from src.config import CostConfig, RiskConfig, TechnicalConfig
from src.strategies.base import entry_exit_band_signal
from src.synthetic import BetaPairSpec, StructureSpec


def compute_rolling_beta(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    """Rolling OLS slope of X on Y, trailing window only (no future data)."""
    cov = x.rolling(window, min_periods=window).cov(y)
    var = y.rolling(window, min_periods=window).var()
    return cov / var.replace(0.0, np.nan)


def compute_residual(x: pd.Series, y: pd.Series, beta: pd.Series) -> pd.Series:
    return x - beta * y


def generate_residual_signal(
    residual: pd.Series, window: int, entry: float, exit: float
) -> pd.Series:
    mean = residual.rolling(window, min_periods=window).mean()
    std = residual.rolling(window, min_periods=window).std()
    z = (residual - mean) / std.replace(0.0, np.nan)
    return entry_exit_band_signal(z, entry, exit)


def run_beta_neutral_strategy(
    pair: BetaPairSpec,
    x_spec: StructureSpec,
    y_spec: StructureSpec,
    x_price: pd.Series,
    y_price: pd.Series,
    tech_cfg: TechnicalConfig,
    cost_cfg: CostConfig,
    risk_cfg: RiskConfig,
) -> tuple[BacktestResult, pd.Series, pd.Series]:
    """Backtest one beta-neutral pair. Returns (result, beta_series, residual_series).

    Cost exposure is approximated as x_spec.gross_leg_exposure +
    median(|beta|) * y_spec.gross_leg_exposure -- a static per-trade exposure
    proxy, since the engine's cost model assumes one fixed gross exposure per
    structure while the true hedge ratio drifts bar to bar. This is a
    disclosed simplification, not hidden in the report.
    """
    beta = compute_rolling_beta(x_price, y_price, tech_cfg.beta_window)
    residual = compute_residual(x_price, y_price, beta)
    signal = generate_residual_signal(
        residual, tech_cfg.beta_window, tech_cfg.beta_zscore_entry, tech_cfg.beta_zscore_exit
    )
    median_abs_beta = float(beta.abs().median(skipna=True)) if beta.notna().any() else 0.0
    exposure_proxy = x_spec.gross_leg_exposure + median_abs_beta * y_spec.gross_leg_exposure

    result = run_single_structure_backtest(
        residual, signal, exposure_proxy, cost_cfg, risk_cfg, structure_id=pair.pair_id
    )
    return result, beta, residual
