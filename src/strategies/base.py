"""
Shared helpers for rule-based strategies.

Every technical strategy in this package is a plain function
``generate_signal(feat: pd.DataFrame, cfg: TechnicalConfig) -> pd.Series``
operating on ONE structure's feature frame and returning a signal in
{-1, 0, 1} (NaN during warm-up). ``apply_to_universe`` runs such a function
across every structure and assembles the wide (timestamp x structure_id)
signal DataFrame the backtest engine expects.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

SignalFn = Callable[[pd.DataFrame], pd.Series]


def entry_exit_band_signal(metric: pd.Series, entry: float, exit: float) -> pd.Series:
    """Stateful long/flat/short signal with entry/exit hysteresis bands.

    Enters long when metric < -entry, short when metric > entry. Once in a
    position, exits to flat when |metric| < exit. NaN passes through
    (warm-up bars stay NaN, never silently treated as flat) so downstream
    shift/fillna(0) logic in the backtest engine handles them consistently.
    """
    position = 0.0
    out = []
    for v in metric.to_numpy():
        if np.isnan(v):
            out.append(np.nan)
            continue
        if position == 0.0:
            if v < -entry:
                position = 1.0
            elif v > entry:
                position = -1.0
        elif abs(v) < exit:
            position = 0.0
        out.append(position)
    return pd.Series(out, index=metric.index)


def apply_to_universe(
    features_by_structure: dict[str, pd.DataFrame], signal_fn: SignalFn
) -> pd.DataFrame:
    """Run a single-structure signal function across every structure."""
    signals = {sid: signal_fn(feat) for sid, feat in features_by_structure.items()}
    return pd.DataFrame(signals)
