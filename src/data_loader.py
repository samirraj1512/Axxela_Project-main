"""
Schema-detecting CSV loader for TT Brent outright exports.

The raw exports come in two flavors (discovered by auditing the actual files,
not assumed):

  - 5-column "ohlc" schema:  Timestamp, Open, High, Low, Close
  - 17-column "full" schema: adds Volume, Bollinger Top/Mid/Bottom (20,2),
    three always-junk "Buys/Sells/Label Color" columns, ATR(14), VWAP, and
    1/2/3-sigma VWAP bands (sparse).

Three of the sixteen files (Apr27, Nov26, Sep26 as of the original audit) are
missing their header row entirely -- TT dropped it on export, so a naive
``pd.read_csv`` would silently promote the first data row to a header. This
loader detects that case (second token of line 1 is numeric => no header)
and assigns canonical column names positionally instead of trusting any
header text (header text also contains messy embedded commas/unicode in the
indicator columns, which is another reason to map by position).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import pandas as pd

from src.config import DataConfig
from src.contracts import parse_contract_filename

logger = logging.getLogger(__name__)

_OHLC_COLS = ["timestamp", "open", "high", "low", "close"]
_FULL_COLS = [
    "timestamp", "open", "high", "low", "close", "volume",
    "bb_top", "bb_mid", "bb_bottom",
    "buys_color", "sells_color", "label_color",
    "atr", "vwap", "vwap_1std", "vwap_2std", "vwap_3std",
]
_JUNK_COLS = ["buys_color", "sells_color", "label_color"]
_NUMERIC_COLS_OHLC = ["open", "high", "low", "close"]
_NUMERIC_COLS_FULL = [
    c for c in _FULL_COLS if c not in ("timestamp", *_JUNK_COLS)
]


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _detect_schema_and_header(path: Path) -> tuple[list[str], bool]:
    """Inspect the first line to detect (schema_columns, has_header)."""
    with open(path, newline="") as f:
        first_row = next(csv.reader(f))
    ncols = len(first_row)
    has_header = not _is_float(first_row[1]) if len(first_row) > 1 else False

    if ncols == len(_OHLC_COLS):
        return _OHLC_COLS, has_header
    if ncols == len(_FULL_COLS):
        return _FULL_COLS, has_header
    raise ValueError(
        f"{path.name}: unrecognized column count {ncols} "
        f"(expected {len(_OHLC_COLS)} or {len(_FULL_COLS)})"
    )


def load_contract_csv(path: Path) -> pd.DataFrame:
    """Load one TT export CSV into a canonical-column DataFrame indexed by timestamp."""
    columns, has_header = _detect_schema_and_header(path)
    df = pd.read_csv(
        path,
        header=None,
        names=columns,
        skiprows=1 if has_header else 0,
    )

    numeric_cols = _NUMERIC_COLS_FULL if len(columns) == len(_FULL_COLS) else _NUMERIC_COLS_OHLC
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Verify the "junk" color columns really are always empty; warn (don't
    # silently drop) if real data is ever found there, since that would mean
    # our schema assumption from the audit no longer holds.
    for col in _JUNK_COLS:
        if col in df.columns:
            non_null = pd.to_numeric(df[col], errors="coerce").notna().sum()
            if non_null > 0:
                logger.warning(
                    "%s: column %r expected to be always-empty but has %d non-null values; dropping anyway",
                    path.name, col, non_null,
                )
            df = df.drop(columns=[col])

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_bad_ts = df["timestamp"].isna().sum()
    if n_bad_ts:
        logger.warning("%s: dropping %d rows with unparseable timestamps", path.name, n_bad_ts)
        df = df.dropna(subset=["timestamp"])

    df = df.set_index("timestamp").sort_index()

    n_dup = df.index.duplicated().sum()
    if n_dup:
        logger.warning("%s: dropping %d duplicate-timestamp rows (keeping first)", path.name, n_dup)
        df = df[~df.index.duplicated(keep="first")]

    n_bad_ohlc = df[["open", "high", "low", "close"]].isna().any(axis=1).sum()
    if n_bad_ohlc:
        logger.warning("%s: %d rows have a missing OHLC value", path.name, n_bad_ohlc)

    return df


def load_data_dir(
    cfg: DataConfig, project_root: str | Path = "."
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Timestamp]]:
    """Load every BRN *.csv in cfg.data_dir.

    Returns (contract_code -> DataFrame, contract_code -> contract_month).
    """
    data_dir = Path(project_root) / cfg.data_dir
    paths = sorted(data_dir.glob("BRN *_60min.csv"))
    if not paths:
        raise FileNotFoundError(f"No 'BRN *_60min.csv' files found under {data_dir}")

    loaded: dict[str, pd.DataFrame] = {}
    contract_months: dict[str, pd.Timestamp] = {}
    for path in paths:
        contract_code, contract_month = parse_contract_filename(path.name)
        df = load_contract_csv(path)
        loaded[contract_code] = df
        contract_months[contract_code] = contract_month
        logger.info(
            "Loaded %s: %d rows, %s -> %s, %d cols",
            contract_code, len(df), df.index.min(), df.index.max(), df.shape[1],
        )

    logger.info("Loaded %d contracts from %s", len(loaded), data_dir)
    return loaded, contract_months
