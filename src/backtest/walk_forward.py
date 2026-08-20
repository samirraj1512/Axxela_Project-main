"""
Generic expanding-window walk-forward splitter.

Used by both technical and ML strategies so their out-of-sample evaluation
is directly comparable. Expanding (not rolling) train windows are used
because the total sample is short (~2 months hourly) -- a rolling window
would throw away scarce history.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import WalkForwardConfig


@dataclass
class WalkForwardSplit:
    split_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp     # exclusive
    test_start: pd.Timestamp
    test_end: pd.Timestamp      # exclusive


def generate_walk_forward_splits(
    index: pd.DatetimeIndex, cfg: WalkForwardConfig
) -> list[WalkForwardSplit]:
    """Expanding-window splits: train = [0, train_end), test = [train_end, train_end+test_bars).

    Each subsequent split extends train_end by step_bars (folding the prior
    test window into training) and advances the test window accordingly.
    Stops once a full test window no longer fits.
    """
    n = len(index)
    splits = []
    train_end = max(cfg.train_bars, cfg.min_train_bars)
    split_id = 0
    while train_end + cfg.test_bars <= n:
        test_end = train_end + cfg.test_bars
        splits.append(
            WalkForwardSplit(
                split_id=split_id,
                train_start=index[0],
                train_end=index[train_end],
                test_start=index[train_end],
                test_end=index[test_end - 1] + (index[1] - index[0]),
            )
        )
        train_end += cfg.step_bars
        split_id += 1
    return splits


def split_bounds_to_masks(
    index: pd.DatetimeIndex, split: WalkForwardSplit
) -> tuple[pd.Series, pd.Series]:
    """Convert a WalkForwardSplit's timestamps into boolean masks over `index`."""
    train_mask = (index >= split.train_start) & (index < split.train_end)
    test_mask = (index >= split.test_start) & (index < split.test_end)
    return train_mask, test_mask
