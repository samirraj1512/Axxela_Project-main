"""
Contract name parsing, expiry-month sorting, and liquidity/coverage filtering.

Filenames look like ``BRN Aug26_60min.csv`` -> contract code ``Aug26``.
We sort by *contract month* (the first calendar day of the named month),
which is a reliable ordering proxy for the futures curve even though it is
not the exact ICE Brent expiry date (expiry/last-trade rules are more
complex and not needed here -- we only need correct curve ordering).
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from src.config import DataConfig

logger = logging.getLogger(__name__)

FILENAME_RE = re.compile(r"BRN\s+([A-Za-z]{3})(\d{2})_60min\.csv$", re.IGNORECASE)

_MONTH_ABBR_TO_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def parse_contract_filename(filename: str) -> tuple[str, pd.Timestamp]:
    """Parse a TT export filename into (contract_code, contract_month).

    Example: ``BRN Aug26_60min.csv`` -> ``("Aug26", Timestamp("2026-08-01"))``.
    """
    match = FILENAME_RE.search(filename)
    if not match:
        raise ValueError(f"Filename does not match expected BRN pattern: {filename!r}")
    month_abbr, yy = match.group(1), match.group(2)
    month_num = _MONTH_ABBR_TO_NUM.get(month_abbr.lower())
    if month_num is None:
        raise ValueError(f"Unrecognized month abbreviation {month_abbr!r} in {filename!r}")
    year = 2000 + int(yy)
    contract_code = f"{month_abbr.capitalize()}{yy}"
    contract_month = pd.Timestamp(year=year, month=month_num, day=1)
    return contract_code, contract_month


def sort_contracts_by_month(
    contract_months: dict[str, pd.Timestamp],
) -> list[str]:
    """Return contract codes sorted from nearest to furthest contract month."""
    return sorted(contract_months, key=lambda c: contract_months[c])


def build_contract_audit(
    loaded: dict[str, pd.DataFrame],
    contract_months: dict[str, pd.Timestamp],
) -> pd.DataFrame:
    """Build a per-contract coverage/quality audit table.

    Columns: rows, start, end, non_null_ratio (core OHLC), has_volume,
    has_indicators, contract_month.
    """
    rows = []
    for code, df in loaded.items():
        core = df[["open", "high", "low", "close"]]
        non_null_ratio = float(core.notna().mean().mean()) if len(df) else 0.0
        has_volume = "volume" in df.columns and df["volume"].notna().any()
        has_indicators = "atr" in df.columns and df["atr"].notna().any()
        rows.append(
            {
                "contract": code,
                "contract_month": contract_months[code],
                "rows": len(df),
                "start": df.index.min() if len(df) else pd.NaT,
                "end": df.index.max() if len(df) else pd.NaT,
                "non_null_ratio": non_null_ratio,
                "has_volume": bool(has_volume),
                "has_indicators": bool(has_indicators),
            }
        )
    audit = pd.DataFrame(rows).sort_values("contract_month").reset_index(drop=True)
    return audit


def filter_liquid_universe(
    audit: pd.DataFrame, cfg: DataConfig
) -> tuple[list[str], dict[str, str]]:
    """Apply the min_bars / min_non_null_ratio liquidity filter.

    Returns (kept_contracts_sorted_by_month, {dropped_contract: reason}).
    """
    kept = []
    dropped: dict[str, str] = {}
    for _, row in audit.iterrows():
        reasons = []
        if row["rows"] < cfg.min_bars:
            reasons.append(f"only {row['rows']} bars (< min_bars={cfg.min_bars})")
        if row["non_null_ratio"] < cfg.min_non_null_ratio:
            reasons.append(
                f"non-null ratio {row['non_null_ratio']:.3f} < {cfg.min_non_null_ratio}"
            )
        if reasons:
            dropped[row["contract"]] = "; ".join(reasons)
        else:
            kept.append(row["contract"])

    kept_sorted = (
        audit[audit["contract"].isin(kept)]
        .sort_values("contract_month")["contract"]
        .tolist()
    )
    logger.info(
        "Liquid universe: %d/%d contracts kept (%s). Dropped: %s",
        len(kept_sorted), len(audit), kept_sorted, dropped,
    )
    return kept_sorted, dropped
