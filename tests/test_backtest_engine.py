"""PnL alignment, anti-lookahead, and transaction cost correctness tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest.costs import compute_cost_series
from src.backtest.engine import run_single_structure_backtest
from src.config import CostConfig, RiskConfig


def _toy_price_and_signal():
    idx = pd.date_range("2026-05-01", periods=6, freq="h")
    price = pd.Series([100.0, 101.0, 99.0, 99.0, 103.0, 103.0], index=idx)
    # Signal flips to long at bar 1 (using info through bar 1's close), flat after bar 3.
    signal = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0, 0.0], index=idx)
    return price, signal


def test_pnl_uses_prior_bar_position_not_current_bar_signal():
    """pnl_t must use position decided at t-1 (signal.shift(1)), times (price_t - price_{t-1})."""
    price, signal = _toy_price_and_signal()
    cost_cfg = CostConfig(cost_per_leg=0.0, slippage_per_leg=0.0)
    risk_cfg = RiskConfig(max_gross_exposure=100.0, max_active_structures=10, allow_short=True)

    result = run_single_structure_backtest(price, signal, gross_leg_exposure=1.0,
                                            cost_cfg=cost_cfg, risk_cfg=risk_cfg, structure_id="X")

    positions = result.positions["X"]
    # signal=[0,1,1,1,0,0] -> shifted position=[0,0,1,1,1,0]  (NaN at t0 filled with 0)
    assert positions.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    price_diff = price.diff()
    expected_pnl = (positions * price_diff).fillna(0.0)
    pd.testing.assert_series_equal(
        result.pnl["X"].fillna(0.0), expected_pnl, check_names=False
    )
    # Sanity: bar index 4 (price 99->103, +4 move) should contribute +4 since position=1 there.
    assert result.pnl["X"].iloc[4] == pytest.approx(4.0)


def test_signal_known_only_at_close_cannot_affect_same_bar_pnl():
    """If the signal turns on only at the LAST bar, it must earn zero PnL in-sample
    (no future bar exists to capture the move it would have caught)."""
    idx = pd.date_range("2026-05-01", periods=4, freq="h")
    price = pd.Series([100.0, 100.0, 100.0, 200.0], index=idx)  # big jump on the last bar
    signal = pd.Series([0.0, 0.0, 0.0, 1.0], index=idx)  # only "sees" the jump at the close of bar 3
    cost_cfg = CostConfig(cost_per_leg=0.0, slippage_per_leg=0.0)
    risk_cfg = RiskConfig(max_gross_exposure=100.0, max_active_structures=10, allow_short=True)

    result = run_single_structure_backtest(price, signal, gross_leg_exposure=1.0,
                                            cost_cfg=cost_cfg, risk_cfg=risk_cfg, structure_id="X")
    # position at bar 3 = signal at bar 2 = 0, so the +100 jump is NOT captured.
    assert result.positions["X"].iloc[-1] == 0.0
    assert result.pnl["X"].iloc[-1] == 0.0


def test_cost_charged_only_on_position_change():
    idx = pd.date_range("2026-05-01", periods=4, freq="h")
    position = pd.Series([1.0, 1.0, 1.0, 0.0], index=idx)  # opens at t0, holds, closes at t3
    cfg = CostConfig(cost_per_leg=0.02, slippage_per_leg=0.01)
    cost = compute_cost_series(position, gross_leg_exposure=2.0, cfg=cfg)
    # per-unit cost = 2.0 * (0.02+0.01) = 0.06; delta = [1,0,0,1] (open at t0 counts, hold=0, close=1)
    assert cost.tolist() == pytest.approx([0.06, 0.0, 0.0, 0.06])


def test_max_gross_exposure_scales_down_not_blows_up():
    idx = pd.date_range("2026-05-01", periods=3, freq="h")
    price = pd.Series([10.0, 11.0, 12.0], index=idx)
    signal = pd.Series([1.0, 1.0, 1.0], index=idx)
    cost_cfg = CostConfig(cost_per_leg=0.0, slippage_per_leg=0.0)
    # gross_leg_exposure=10 for this structure but cap max_gross_exposure at 2 -> position must scale to 0.2
    risk_cfg = RiskConfig(max_gross_exposure=2.0, max_active_structures=10, allow_short=True)
    result = run_single_structure_backtest(price, signal, gross_leg_exposure=10.0,
                                            cost_cfg=cost_cfg, risk_cfg=risk_cfg, structure_id="X")
    nonzero_positions = result.positions["X"][result.positions["X"] != 0.0]
    assert (nonzero_positions <= 0.2 + 1e-9).all()
