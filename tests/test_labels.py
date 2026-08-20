"""No-lookahead correctness tests for label construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CostConfig, LabelConfig
from src.labels import compute_labels, round_trip_cost_estimate
from src.synthetic import StructureSpec

MONTHS = (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01"))

SPEC = StructureSpec(
    structure_id="SPREAD_Oct26_Nov26",
    structure_type="spread",
    display_name="Oct26 - Nov26",
    legs=("Oct26", "Nov26"),
    weights={"Oct26": 1.0, "Nov26": -1.0},
    expiry_sequence=MONTHS,
    is_adjacent=True,
)


def test_forward_return_shifts_into_the_future_not_the_past():
    idx = pd.date_range("2026-05-01", periods=6, freq="h")
    price = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx)
    atr = pd.Series(1.0, index=idx)
    cfg = LabelConfig(horizon=2, cost_adjusted_threshold_mult=0.0, ternary_band_mult=0.5)
    cost_cfg = CostConfig(cost_per_leg=0.0, slippage_per_leg=0.0)

    labels = compute_labels(SPEC, price, atr, cfg, cost_cfg)

    # forward_return[t] = price[t+horizon] - price[t]; last `horizon` rows are NaN.
    expected = pd.Series([2.0, 2.0, 2.0, 2.0, np.nan, np.nan], index=idx)
    pd.testing.assert_series_equal(labels["forward_return"], expected, check_names=False)
    assert labels["forward_return"].iloc[-2:].isna().all()


def test_zero_cost_threshold_binary_label_matches_sign_of_forward_return():
    idx = pd.date_range("2026-05-01", periods=4, freq="h")
    price = pd.Series([10.0, 9.0, 11.0, 11.0], index=idx)
    atr = pd.Series(1.0, index=idx)
    cfg = LabelConfig(horizon=1, cost_adjusted_threshold_mult=0.0, ternary_band_mult=0.5)
    cost_cfg = CostConfig(cost_per_leg=0.0, slippage_per_leg=0.0)

    labels = compute_labels(SPEC, price, atr, cfg, cost_cfg)
    # forward_return = [-1, 2, 0, NaN]; threshold=0 -> binary = [0, 1, 0, NaN]
    assert labels["label_binary"].tolist()[:3] == [0.0, 1.0, 0.0]
    assert np.isnan(labels["label_binary"].iloc[-1])


def test_round_trip_cost_estimate_scales_with_gross_exposure_and_cost_params():
    cost_cfg = CostConfig(cost_per_leg=0.01, slippage_per_leg=0.005)
    cost = round_trip_cost_estimate(SPEC, cost_cfg)
    # gross_leg_exposure = 2 legs * weight 1 each = 2; one-way = 2*(0.01+0.005)=0.03; round-trip = 0.06
    assert cost == pytest.approx(0.06)
