"""
Central configuration for the Brent curve research pipeline.

All tunable parameters live here as dataclasses, loaded from a YAML file
(configs/default.yaml). No magic numbers should appear in src/ outside this
module's defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    data_dir: str = "data"
    timestamp_col: str = "Timestamp (UTC)"
    price_cols: tuple[str, ...] = ("Open", "High", "Low", "Close")
    min_bars: int = 700
    min_non_null_ratio: float = 0.98
    max_ffill_bars: int = 1


@dataclass
class StructureConfig:
    allowed_types: tuple[str, ...] = (
        "spread",
        "fly",
        "dfly",
        "hedge",
        "beta_neutral",
    )
    max_contracts: int = 11
    include_non_adjacent: bool = True
    max_spread_gap: int = 3
    max_fly_gap: int = 2
    max_dfly_gap: int = 1
    min_structure_bars: int = 500
    max_beta_pairs_per_type: int = 8


@dataclass
class FeatureConfig:
    return_windows: tuple[int, ...] = (1, 3, 6, 12, 24)
    zscore_window: int = 48
    vol_window: int = 24
    skew_window: int = 96
    bollinger_window: int = 20
    bollinger_std: float = 2.0
    atr_window: int = 14
    breakout_window: int = 24
    vwap_window: int = 24
    curve_pca_window: int = 240
    curve_pca_refit_every: int = 24
    n_curve_factors: int = 3


@dataclass
class LabelConfig:
    horizon: int = 6
    cost_adjusted_threshold_mult: float = 1.0
    ternary_band_mult: float = 0.5


@dataclass
class WalkForwardConfig:
    train_bars: int = 480
    test_bars: int = 120
    step_bars: int = 120
    min_train_bars: int = 240


@dataclass
class CostConfig:
    cost_per_leg: float = 0.01
    slippage_per_leg: float = 0.005
    tick_value: float = 1.0


@dataclass
class RiskConfig:
    max_gross_exposure: float = 6.0
    max_active_structures: int = 10
    allow_short: bool = True
    max_type_share: float = 0.5


@dataclass
class TechnicalConfig:
    zscore_entry: float = 1.5
    zscore_exit: float = 0.3
    bollinger_entry_std: float = 2.0
    momentum_breakout_window: int = 24
    vol_scale_window: int = 24
    vwap_entry_atr_mult: float = 1.0
    atr_mr_entry: float = 1.5
    beta_window: int = 96
    beta_zscore_entry: float = 1.5
    beta_zscore_exit: float = 0.3


@dataclass
class MLConfig:
    top_k: int = 5
    bottom_k: int = 5
    label_type: str = "binary"
    models: tuple[str, ...] = (
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    )
    random_state: int = 42
    neutralize_by_type: bool = False


@dataclass
class OutputConfig:
    figures_dir: str = "reports/figures"
    results_dir: str = "reports/results"
    report_path: str = "reports/final_report.md"


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    structures: StructureConfig = field(default_factory=StructureConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    technical: TechnicalConfig = field(default_factory=TechnicalConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    # ICE Brent trades ~23h/day, ~261 trading days/year -> ~6000 hourly bars/year.
    periods_per_year: float = 6000.0
    project_root: str = "."

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "PipelineConfig":
        cfg = cls()
        for section_name, section_dict in raw.items():
            if not hasattr(cfg, section_name):
                raise ValueError(f"Unknown config section: {section_name!r}")
            current = getattr(cfg, section_name)
            if not isinstance(section_dict, dict):
                setattr(cfg, section_name, section_dict)
                continue
            for key, value in section_dict.items():
                if not hasattr(current, key):
                    raise ValueError(
                        f"Unknown config key '{key}' in section '{section_name}'"
                    )
                if isinstance(value, list):
                    value = tuple(value)
                setattr(current, key, value)
        return cfg

    def resolve_path(self, relative: str) -> Path:
        return Path(self.project_root) / relative
