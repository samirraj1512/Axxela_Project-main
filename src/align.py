"""
Aligns per-contract OHLCV frames onto a single wide panel (timestamp index,
contract columns) per field, with a small bounded forward-fill to bridge
tiny gaps without bridging real missing-session gaps.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

ALIGN_FIELDS = ("open", "high", "low", "close", "volume")


def build_wide_panel(
    loaded: dict[str, pd.DataFrame],
    contracts: list[str],
    field: str,
    max_ffill_bars: int,
) -> pd.DataFrame:
    """Build one (timestamp x contract) panel for a single field.

    Columns with no such field (e.g. volume on a contract without a Volume
    column) are entirely NaN. The index is the union of all included
    contracts' timestamps, sorted.
    """
    series = {}
    for c in contracts:
        df = loaded[c]
        series[c] = df[field] if field in df.columns else pd.Series(dtype=float, name=field)

    panel = pd.concat(series, axis=1)
    panel = panel.sort_index()
    if max_ffill_bars > 0:
        panel = panel.ffill(limit=max_ffill_bars)
    return panel


def build_aligned_panels(
    loaded: dict[str, pd.DataFrame],
    contracts: list[str],
    max_ffill_bars: int,
    fields: tuple[str, ...] = ALIGN_FIELDS,
) -> dict[str, pd.DataFrame]:
    """Build aligned wide panels for every requested field."""
    panels = {f: build_wide_panel(loaded, contracts, f, max_ffill_bars) for f in fields}
    n_bars = len(panels["close"])
    logger.info(
        "Aligned panel: %d contracts x %d timestamps (max_ffill_bars=%d)",
        len(contracts), n_bars, max_ffill_bars,
    )
    return panels
