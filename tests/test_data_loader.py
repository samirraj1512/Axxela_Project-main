"""Schema/header-detection tests using tiny inline fixture CSVs (not the real data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_loader import load_contract_csv

OHLC_HEADER = "Timestamp (UTC),Open,High,Low,Close\n"
OHLC_ROW = "2026-05-01 01:00:00,80.0,80.5,79.5,80.2\n"

FULL_HEADER = (
    "Timestamp (UTC),Open,High,Low,Close,BRN Aug26: Volume,"
    "BRN Aug26: Bollinger Bands Top,BRN Aug26: Bollinger Bands Median,"
    "BRN Aug26: Bollinger Bands Bottom,BRN Aug26: Buys Color,BRN Aug26: Sells Color,"
    "BRN Aug26: Label Color,BRN Aug26: ATR,BRN Aug26: VWAP,"
    "BRN Aug26: 1 Standard Deviation,BRN Aug26: 2 Standard Deviation,BRN Aug26: 3 Standard Deviation\n"
)
FULL_ROW = "2026-05-01 01:00:00,80.0,80.5,79.5,80.2,100,81.0,80.0,79.0,,,,1.1,80.1,,,\n"


def test_loads_5_column_file_with_header(tmp_path: Path):
    p = tmp_path / "BRN Dec26_60min.csv"
    p.write_text(OHLC_HEADER + OHLC_ROW)
    df = load_contract_csv(p)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert len(df) == 1
    assert df["close"].iloc[0] == 80.2


def test_loads_5_column_file_missing_header(tmp_path: Path):
    """Reproduces the real Apr27/Nov26/Sep26 export bug: no header row at all."""
    p = tmp_path / "BRN Apr27_60min.csv"
    p.write_text(OHLC_ROW + "2026-05-01 02:00:00,80.2,80.6,80.0,80.4\n")
    df = load_contract_csv(p)
    assert len(df) == 2  # both rows are data; none consumed as a header
    assert df["close"].tolist() == [80.2, 80.4]


def test_loads_17_column_file_with_header_and_drops_junk_columns(tmp_path: Path):
    p = tmp_path / "BRN Aug26_60min.csv"
    p.write_text(FULL_HEADER + FULL_ROW)
    df = load_contract_csv(p)
    assert "buys_color" not in df.columns
    assert "sells_color" not in df.columns
    assert "label_color" not in df.columns
    assert df["volume"].iloc[0] == 100.0
    assert df["atr"].iloc[0] == 1.1


def test_loads_17_column_file_missing_header(tmp_path: Path):
    p = tmp_path / "BRN Nov26_60min.csv"
    p.write_text(FULL_ROW)
    df = load_contract_csv(p)
    assert len(df) == 1
    assert df["close"].iloc[0] == 80.2
    assert df["volume"].iloc[0] == 100.0


def test_drops_duplicate_timestamps_keeping_first(tmp_path: Path):
    p = tmp_path / "BRN Jun27_60min.csv"
    p.write_text(
        OHLC_HEADER
        + "2026-05-01 01:00:00,1.0,1.0,1.0,1.0\n"
        + "2026-05-01 01:00:00,2.0,2.0,2.0,2.0\n"
    )
    df = load_contract_csv(p)
    assert len(df) == 1
    assert df["close"].iloc[0] == 1.0


def test_index_is_sorted_datetime(tmp_path: Path):
    p = tmp_path / "BRN Feb27_60min.csv"
    p.write_text(
        OHLC_HEADER
        + "2026-05-01 02:00:00,2.0,2.0,2.0,2.0\n"
        + "2026-05-01 01:00:00,1.0,1.0,1.0,1.0\n"
    )
    df = load_contract_csv(p)
    assert df.index.is_monotonic_increasing
    assert df["close"].tolist() == [1.0, 2.0]
