"""
Synthetic curve instrument generator.

Builds the universe of calendar spreads, flies, double-flies, and 1:2 hedge
structures from a sorted list of liquid contracts, plus the candidate pairs
considered for beta-neutral residual trading (src/strategies/beta_neutral.py
estimates the actual rolling beta and residual price -- that is not a static
weight combination so it is not produced here).

Sign convention: weights are applied as ``sum(weight_i * close_i)``. Legs are
always listed front-to-back (nearest contract month first).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import reduce
from operator import add

import pandas as pd

from src.config import StructureConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StructureSpec:
    structure_id: str
    structure_type: str          # "spread" | "fly" | "dfly" | "hedge"
    display_name: str
    legs: tuple[str, ...]
    weights: dict[str, float]
    expiry_sequence: tuple[pd.Timestamp, ...]
    is_adjacent: bool

    @property
    def gross_leg_exposure(self) -> float:
        return sum(abs(w) for w in self.weights.values())

    @property
    def num_legs(self) -> int:
        return len(self.legs)

    @property
    def back_leg_month_gap(self) -> int:
        """Number of calendar months between the front and back leg's contract month."""
        front, back = self.expiry_sequence[0], self.expiry_sequence[-1]
        return (back.year - front.year) * 12 + (back.month - front.month)


@dataclass(frozen=True)
class BetaPairSpec:
    pair_id: str
    structure_type: str           # the comparable type shared by x and y, e.g. "spread"
    x_structure_id: str
    y_structure_id: str
    display_name: str


def generate_spreads(
    contracts_sorted: list[str],
    months: dict[str, pd.Timestamp],
    cfg: StructureConfig,
) -> list[StructureSpec]:
    """All A-B calendar spreads with 1 <= (j-i) <= max_spread_gap, A long / B short."""
    specs = []
    n = len(contracts_sorted)
    for i in range(n):
        for j in range(i + 1, n):
            gap = j - i
            if gap > cfg.max_spread_gap:
                continue
            is_adjacent = gap == 1
            if not is_adjacent and not cfg.include_non_adjacent:
                continue
            a, b = contracts_sorted[i], contracts_sorted[j]
            specs.append(
                StructureSpec(
                    structure_id=f"SPREAD_{a}_{b}",
                    structure_type="spread",
                    display_name=f"{a} - {b}",
                    legs=(a, b),
                    weights={a: 1.0, b: -1.0},
                    expiry_sequence=(months[a], months[b]),
                    is_adjacent=is_adjacent,
                )
            )
    logger.info("Generated %d spreads", len(specs))
    return specs


def generate_flies(
    contracts_sorted: list[str],
    months: dict[str, pd.Timestamp],
    cfg: StructureConfig,
) -> list[StructureSpec]:
    """Symmetric-spacing flies A - 2B + C, spacing k=1 (consecutive) .. max_fly_gap."""
    specs = []
    n = len(contracts_sorted)
    for k in range(1, cfg.max_fly_gap + 1):
        is_adjacent = k == 1
        if not is_adjacent and not cfg.include_non_adjacent:
            continue
        for i in range(n - 2 * k):
            a = contracts_sorted[i]
            b = contracts_sorted[i + k]
            c = contracts_sorted[i + 2 * k]
            specs.append(
                StructureSpec(
                    structure_id=f"FLY_{a}_{b}_{c}",
                    structure_type="fly",
                    display_name=f"{a} - 2*{b} + {c}",
                    legs=(a, b, c),
                    weights={a: 1.0, b: -2.0, c: 1.0},
                    expiry_sequence=(months[a], months[b], months[c]),
                    is_adjacent=is_adjacent,
                )
            )
    logger.info("Generated %d flies", len(specs))
    return specs


def generate_double_flies(
    contracts_sorted: list[str],
    months: dict[str, pd.Timestamp],
    cfg: StructureConfig,
) -> list[StructureSpec]:
    """Symmetric-spacing double flies A - 3B + 3C - D, spacing k=1 (consecutive) .. max_dfly_gap+1."""
    specs = []
    n = len(contracts_sorted)
    for k in range(1, cfg.max_dfly_gap + 2):
        is_adjacent = k == 1
        if not is_adjacent and not cfg.include_non_adjacent:
            continue
        for i in range(n - 3 * k):
            a = contracts_sorted[i]
            b = contracts_sorted[i + k]
            c = contracts_sorted[i + 2 * k]
            d = contracts_sorted[i + 3 * k]
            specs.append(
                StructureSpec(
                    structure_id=f"DFLY_{a}_{b}_{c}_{d}",
                    structure_type="dfly",
                    display_name=f"{a} - 3*{b} + 3*{c} - {d}",
                    legs=(a, b, c, d),
                    weights={a: 1.0, b: -3.0, c: 3.0, d: -1.0},
                    expiry_sequence=(months[a], months[b], months[c], months[d]),
                    is_adjacent=is_adjacent,
                )
            )
    logger.info("Generated %d double flies", len(specs))
    return specs


def generate_hedges(structures: list[StructureSpec]) -> list[StructureSpec]:
    """1:2 hedge structures: structure_A - 2*structure_B for comparable, geometrically
    adjacent same-type structures (B's legs are A's legs shifted forward by one
    contract on the curve). Combines per-leg weights, summing where legs overlap.
    """
    by_type: dict[str, list[StructureSpec]] = {}
    for s in structures:
        by_type.setdefault(s.structure_type, []).append(s)

    specs = []
    for stype, group in by_type.items():
        # contract -> contract month, and contracts ranked by month, for this type's universe
        leg_month = {leg: month for s in group for leg, month in zip(s.legs, s.expiry_sequence)}
        curve_order = sorted(leg_month, key=lambda c: leg_month[c])
        next_contract = dict(zip(curve_order, curve_order[1:]))

        by_legs = {s.legs: s for s in group}
        for s_a in group:
            if not s_a.is_adjacent:
                continue  # restrict hedges to adjacent (consecutive-spacing) base structures
            # shift every leg forward by one contract on the curve to find the
            # geometrically "next" comparable structure of the same type/spacing
            shifted_legs = tuple(next_contract.get(leg) for leg in s_a.legs)
            if any(leg is None for leg in shifted_legs):
                continue
            s_b = by_legs.get(shifted_legs)
            if s_b is None or not s_b.is_adjacent:
                continue
            combined_weights: dict[str, float] = {}
            for leg, w in s_a.weights.items():
                combined_weights[leg] = combined_weights.get(leg, 0.0) + w
            for leg, w in s_b.weights.items():
                combined_weights[leg] = combined_weights.get(leg, 0.0) - 2.0 * w
            combined_weights = {k: v for k, v in combined_weights.items() if v != 0.0}
            legs = tuple(combined_weights.keys())
            specs.append(
                StructureSpec(
                    structure_id=f"HEDGE_{s_a.structure_id}_2x_{s_b.structure_id}",
                    structure_type="hedge",
                    display_name=f"({s_a.display_name}) - 2*({s_b.display_name})",
                    legs=legs,
                    weights=combined_weights,
                    expiry_sequence=s_a.expiry_sequence + s_b.expiry_sequence,
                    is_adjacent=True,
                )
            )
    logger.info("Generated %d hedge structures", len(specs))
    return specs


def generate_beta_neutral_pairs(structures: list[StructureSpec]) -> list[BetaPairSpec]:
    """Candidate (X, Y) pairs for rolling-beta residual trading: same structure
    type, non-identical, sharing no legs (so the pair is not trivially
    collinear), restricted to keep the universe small and the pairing
    economically sensible (similar leg geometry, not e.g. a spread vs a dfly).
    """
    pairs = []
    by_type: dict[str, list[StructureSpec]] = {}
    for s in structures:
        by_type.setdefault(s.structure_type, []).append(s)

    for stype, group in by_type.items():
        sorted_group = sorted(group, key=lambda s: s.expiry_sequence[0])
        for i, x in enumerate(sorted_group):
            for y in sorted_group[i + 1:]:
                if set(x.legs) & set(y.legs):
                    continue
                pairs.append(
                    BetaPairSpec(
                        pair_id=f"BETA_{x.structure_id}__{y.structure_id}",
                        structure_type=stype,
                        x_structure_id=x.structure_id,
                        y_structure_id=y.structure_id,
                        display_name=f"{x.display_name}  vs  {y.display_name}",
                    )
                )
    logger.info("Generated %d beta-neutral candidate pairs", len(pairs))
    return pairs


def build_structure_universe(
    contracts_sorted: list[str],
    months: dict[str, pd.Timestamp],
    cfg: StructureConfig,
) -> list[StructureSpec]:
    """Generate the full static-weight structure universe per cfg.allowed_types."""
    structures: list[StructureSpec] = []
    if "spread" in cfg.allowed_types:
        structures += generate_spreads(contracts_sorted, months, cfg)
    if "fly" in cfg.allowed_types:
        structures += generate_flies(contracts_sorted, months, cfg)
    if "dfly" in cfg.allowed_types:
        structures += generate_double_flies(contracts_sorted, months, cfg)
    if "hedge" in cfg.allowed_types:
        structures += generate_hedges([s for s in structures if s.structure_type in ("spread", "fly")])
    if cfg.max_contracts and len(contracts_sorted) > cfg.max_contracts:
        logger.warning(
            "contracts_sorted has %d entries but max_contracts=%d; "
            "caller should slice the liquid universe before calling this function",
            len(contracts_sorted), cfg.max_contracts,
        )
    return structures


def synthetic_price(spec: StructureSpec, price_panel: pd.DataFrame) -> pd.Series:
    """Weighted sum of leg prices. Uses explicit Series addition (not
    DataFrame.sum, which defaults to skipna=True) so that a bar where ANY
    leg is missing correctly produces NaN for the structure rather than
    silently treating the missing leg as zero.
    """
    terms = [price_panel[leg] * w for leg, w in spec.weights.items()]
    price = reduce(add, terms)
    price.name = spec.structure_id
    return price


def synthetic_volume_proxy(spec: StructureSpec, volume_panel: pd.DataFrame) -> pd.Series:
    """Conservative liquidity proxy: minimum of the legs' volumes. NaN if any
    leg's volume series is missing entirely (most contracts have no volume
    column in this dataset -- see data audit).
    """
    available = [leg for leg in spec.legs if leg in volume_panel.columns]
    if len(available) != len(spec.legs):
        return pd.Series(index=volume_panel.index, dtype=float, name=spec.structure_id)
    vol = volume_panel[list(spec.legs)].min(axis=1, skipna=False)
    vol.name = spec.structure_id
    return vol
