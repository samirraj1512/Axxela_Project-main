"""Contract filename parsing, expiry sorting, and liquidity filtering tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import DataConfig
from src.contracts import (
    filter_liquid_universe,
    parse_contract_filename,
    sort_contracts_by_month,
)


def test_parse_contract_filename_standard_case():
    code, month = parse_contract_filename("BRN Aug26_60min.csv")
    assert code == "Aug26"
    assert month == pd.Timestamp("2026-08-01")


def test_parse_contract_filename_year_rollover():
    code, month = parse_contract_filename("BRN Jan27_60min.csv")
    assert code == "Jan27"
    assert month == pd.Timestamp("2027-01-01")


def test_parse_contract_filename_rejects_unrecognized_pattern():
    with pytest.raises(ValueError):
        parse_contract_filename("WTI Aug26_60min.csv")


def test_sort_contracts_by_month_handles_year_rollover():
    months = {
        "Jan27": pd.Timestamp("2027-01-01"),
        "Nov26": pd.Timestamp("2026-11-01"),
        "Dec26": pd.Timestamp("2026-12-01"),
        "Aug26": pd.Timestamp("2026-08-01"),
    }
    assert sort_contracts_by_month(months) == ["Aug26", "Nov26", "Dec26", "Jan27"]


def test_filter_liquid_universe_drops_short_and_keeps_full_history():
    audit = pd.DataFrame(
        [
            {"contract": "Aug26", "contract_month": pd.Timestamp("2026-08-01"), "rows": 950, "non_null_ratio": 1.0},
            {"contract": "Sep26", "contract_month": pd.Timestamp("2026-09-01"), "rows": 50, "non_null_ratio": 1.0},
            {"contract": "Oct26", "contract_month": pd.Timestamp("2026-10-01"), "rows": 900, "non_null_ratio": 0.5},
        ]
    )
    cfg = DataConfig(min_bars=700, min_non_null_ratio=0.98)
    kept, dropped = filter_liquid_universe(audit, cfg)
    assert kept == ["Aug26"]
    assert "Sep26" in dropped and "only 50 bars" in dropped["Sep26"]
    assert "Oct26" in dropped and "non-null ratio" in dropped["Oct26"]
