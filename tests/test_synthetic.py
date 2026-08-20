"""Toy-data correctness tests for structure generation and synthetic pricing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import StructureConfig
from src.synthetic import (
    StructureSpec,
    build_structure_universe,
    generate_double_flies,
    generate_flies,
    generate_hedges,
    generate_spreads,
    synthetic_price,
    synthetic_volume_proxy,
)

CONTRACTS = ["Aug26", "Sep26", "Oct26", "Nov26", "Dec26", "Jan27", "Feb27"]
MONTHS = {
    "Aug26": pd.Timestamp("2026-08-01"),
    "Sep26": pd.Timestamp("2026-09-01"),
    "Oct26": pd.Timestamp("2026-10-01"),
    "Nov26": pd.Timestamp("2026-11-01"),
    "Dec26": pd.Timestamp("2026-12-01"),
    "Jan27": pd.Timestamp("2027-01-01"),
    "Feb27": pd.Timestamp("2027-02-01"),
}


def _spec_by_id(specs: list[StructureSpec], structure_id: str) -> StructureSpec:
    matches = [s for s in specs if s.structure_id == structure_id]
    assert matches, f"{structure_id} not found among {[s.structure_id for s in specs]}"
    return matches[0]


def test_spread_weights_and_labels():
    cfg = StructureConfig(max_spread_gap=1, include_non_adjacent=False)
    specs = generate_spreads(CONTRACTS, MONTHS, cfg)
    spec = _spec_by_id(specs, "SPREAD_Oct26_Nov26")
    assert spec.weights == {"Oct26": 1.0, "Nov26": -1.0}
    assert spec.display_name == "Oct26 - Nov26"
    assert spec.is_adjacent is True
    assert spec.gross_leg_exposure == 2.0
    assert spec.num_legs == 2


def test_fly_weights_and_labels():
    cfg = StructureConfig(max_fly_gap=1, include_non_adjacent=False)
    specs = generate_flies(CONTRACTS, MONTHS, cfg)
    spec = _spec_by_id(specs, "FLY_Oct26_Nov26_Dec26")
    assert spec.weights == {"Oct26": 1.0, "Nov26": -2.0, "Dec26": 1.0}
    assert spec.display_name == "Oct26 - 2*Nov26 + Dec26"
    assert spec.is_adjacent is True
    assert spec.gross_leg_exposure == 4.0


def test_double_fly_weights_and_labels():
    cfg = StructureConfig(max_dfly_gap=0, include_non_adjacent=False)
    specs = generate_double_flies(CONTRACTS, MONTHS, cfg)
    spec = _spec_by_id(specs, "DFLY_Oct26_Nov26_Dec26_Jan27")
    assert spec.weights == {"Oct26": 1.0, "Nov26": -3.0, "Dec26": 3.0, "Jan27": -1.0}
    assert spec.display_name == "Oct26 - 3*Nov26 + 3*Dec26 - Jan27"
    assert spec.gross_leg_exposure == 8.0


def test_double_fly_equals_difference_of_two_flies():
    """dfly(A,B,C,D) == fly(A,B,C) - fly(B,C,D), per the user's stated identity."""
    cfg_fly = StructureConfig(max_fly_gap=1, include_non_adjacent=False)
    cfg_dfly = StructureConfig(max_dfly_gap=0, include_non_adjacent=False)
    flies = generate_flies(CONTRACTS, MONTHS, cfg_fly)
    dflies = generate_double_flies(CONTRACTS, MONTHS, cfg_dfly)

    fly1 = _spec_by_id(flies, "FLY_Oct26_Nov26_Dec26")
    fly2 = _spec_by_id(flies, "FLY_Nov26_Dec26_Jan27")
    dfly = _spec_by_id(dflies, "DFLY_Oct26_Nov26_Dec26_Jan27")

    legs = ["Oct26", "Nov26", "Dec26", "Jan27"]
    diff_weights = {leg: fly1.weights.get(leg, 0.0) - fly2.weights.get(leg, 0.0) for leg in legs}
    assert diff_weights == dfly.weights


def test_non_adjacent_spread_is_labeled_correctly():
    cfg = StructureConfig(max_spread_gap=3, include_non_adjacent=True)
    specs = generate_spreads(CONTRACTS, MONTHS, cfg)
    spec = _spec_by_id(specs, "SPREAD_Aug26_Nov26")
    assert spec.is_adjacent is False
    assert spec.weights == {"Aug26": 1.0, "Nov26": -1.0}


def test_hedge_combines_weights_correctly():
    cfg = StructureConfig(max_spread_gap=1, include_non_adjacent=False)
    spreads = generate_spreads(CONTRACTS, MONTHS, cfg)
    hedges = generate_hedges(spreads)
    # Aug26-Sep26 spread hedged 1:2 against the Sep26-Oct26 spread.
    spec = _spec_by_id(hedges, "HEDGE_SPREAD_Aug26_Sep26_2x_SPREAD_Sep26_Oct26")
    # (Aug26 - Sep26) - 2*(Sep26 - Oct26) = Aug26 - 3*Sep26 + 2*Oct26
    assert spec.weights == {"Aug26": 1.0, "Sep26": -3.0, "Oct26": 2.0}


def test_synthetic_price_matches_manual_calc():
    idx = pd.date_range("2026-05-01", periods=3, freq="h")
    close_panel = pd.DataFrame(
        {
            "Oct26": [80.0, 81.0, 82.0],
            "Nov26": [79.0, 79.5, 80.0],
            "Dec26": [78.0, 78.2, 78.5],
        },
        index=idx,
    )
    spec = StructureSpec(
        structure_id="FLY_Oct26_Nov26_Dec26",
        structure_type="fly",
        display_name="Oct26 - 2*Nov26 + Dec26",
        legs=("Oct26", "Nov26", "Dec26"),
        weights={"Oct26": 1.0, "Nov26": -2.0, "Dec26": 1.0},
        expiry_sequence=(MONTHS["Oct26"], MONTHS["Nov26"], MONTHS["Dec26"]),
        is_adjacent=True,
    )
    price = synthetic_price(spec, close_panel)
    expected = close_panel["Oct26"] - 2 * close_panel["Nov26"] + close_panel["Dec26"]
    pd.testing.assert_series_equal(price, expected, check_names=False)


def test_synthetic_price_is_nan_when_any_leg_missing():
    """A missing leg must propagate to NaN, never be silently treated as zero."""
    idx = pd.date_range("2026-05-01", periods=3, freq="h")
    close_panel = pd.DataFrame(
        {
            "Oct26": [80.0, 81.0, 82.0],
            "Nov26": [79.0, None, 80.0],
            "Dec26": [78.0, 78.2, 78.5],
        },
        index=idx,
    )
    spec = StructureSpec(
        structure_id="FLY_Oct26_Nov26_Dec26",
        structure_type="fly",
        display_name="Oct26 - 2*Nov26 + Dec26",
        legs=("Oct26", "Nov26", "Dec26"),
        weights={"Oct26": 1.0, "Nov26": -2.0, "Dec26": 1.0},
        expiry_sequence=(MONTHS["Oct26"], MONTHS["Nov26"], MONTHS["Dec26"]),
        is_adjacent=True,
    )
    price = synthetic_price(spec, close_panel)
    assert price.isna().tolist() == [False, True, False]


def test_synthetic_volume_proxy_is_min_of_legs():
    idx = pd.date_range("2026-05-01", periods=2, freq="h")
    vol_panel = pd.DataFrame({"Oct26": [100.0, 50.0], "Nov26": [80.0, 60.0]}, index=idx)
    spec = StructureSpec(
        structure_id="SPREAD_Oct26_Nov26",
        structure_type="spread",
        display_name="Oct26 - Nov26",
        legs=("Oct26", "Nov26"),
        weights={"Oct26": 1.0, "Nov26": -1.0},
        expiry_sequence=(MONTHS["Oct26"], MONTHS["Nov26"]),
        is_adjacent=True,
    )
    vol = synthetic_volume_proxy(spec, vol_panel)
    assert vol.tolist() == [80.0, 50.0]


def test_synthetic_volume_proxy_nan_when_leg_has_no_volume_column():
    idx = pd.date_range("2026-05-01", periods=2, freq="h")
    vol_panel = pd.DataFrame({"Oct26": [100.0, 50.0]}, index=idx)  # Nov26 missing entirely
    spec = StructureSpec(
        structure_id="SPREAD_Oct26_Nov26",
        structure_type="spread",
        display_name="Oct26 - Nov26",
        legs=("Oct26", "Nov26"),
        weights={"Oct26": 1.0, "Nov26": -1.0},
        expiry_sequence=(MONTHS["Oct26"], MONTHS["Nov26"]),
        is_adjacent=True,
    )
    vol = synthetic_volume_proxy(spec, vol_panel)
    assert vol.isna().all()


def test_build_structure_universe_respects_allowed_types():
    cfg = StructureConfig(
        allowed_types=("spread",),
        max_spread_gap=1,
        include_non_adjacent=False,
    )
    structures = build_structure_universe(CONTRACTS, MONTHS, cfg)
    assert all(s.structure_type == "spread" for s in structures)
    assert len(structures) == len(CONTRACTS) - 1
