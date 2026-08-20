"""
Cross-sectional ML ranking/classification strategy.

Why cross-sectional instead of a per-structure time-series forecaster: the
sample is short (~2 months hourly, see reports/final_report.md). Pooling
every synthetic structure into one row-per-(timestamp, structure) dataset
turns ~900 timestamps into tens of thousands of training examples, and the
"prediction" the model has to make -- rank structures by relative attractiveness
right now -- is a more defensible, less overfit-prone task than forecasting an
absolute future price from a few hundred bars of one noisy series.

Walk-forward (src/backtest/walk_forward.py) trains only on past timestamps
and scores only future ones; at each test timestamp the model's predicted
scores across all live structures are ranked and the top/bottom K become
+1/-1 signals, the rest 0. This is fed through the SAME backtest engine used
by the technical strategies for an apples-to-apples comparison.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression

from src.backtest.walk_forward import WalkForwardSplit, generate_walk_forward_splits
from src.config import MLConfig, WalkForwardConfig

logger = logging.getLogger(__name__)

STRUCTURE_TYPES = ("spread", "fly", "dfly", "hedge")

NUMERIC_FEATURE_COLS = [
    "return_1h", "return_3h", "return_6h", "return_12h", "return_24h",
    "dist_from_mean", "zscore", "volatility", "skew", "bollinger_position",
    "atr_proxy", "atr_normalized_move", "breakout_position",
    "vwap_proxy_is_volume_weighted", "vwap_distance",
    "gross_leg_exposure", "num_legs", "is_adjacent",
    "front_leg_index", "back_leg_index", "carry_proxy",
    "curve_slope", "curve_curvature", "curve_fit_r2", "n_curve_points",
    "pca_factor_1", "pca_factor_2", "pca_factor_3",
]
# `volume_proxy`/`vwap_proxy` (absolute level) are intentionally excluded:
# real Volume data only exists for a minority of the liquid contracts (see
# the data audit / reports/final_report.md Section 3), so volume_proxy is
# NaN for most structures and would gut the training set.

TYPE_DUMMY_COLS = [f"type_{t}" for t in STRUCTURE_TYPES]

MIN_TRAIN_ROWS = 200

CLASSIFIER_MODELS = {
    "logistic_regression": lambda rs: LogisticRegression(max_iter=1000, random_state=rs),
    "random_forest": lambda rs: RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=rs, n_jobs=-1
    ),
    "hist_gradient_boosting": lambda rs: HistGradientBoostingClassifier(
        max_depth=4, random_state=rs
    ),
}
REGRESSOR_MODELS = {
    "gradient_boosting_regressor": lambda rs: GradientBoostingRegressor(
        max_depth=3, random_state=rs
    ),
    "random_forest_regressor": lambda rs: RandomForestRegressor(
        n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=rs, n_jobs=-1
    ),
}

LABEL_COL_BY_TYPE = {
    "binary": "label_binary",
    "ternary": "label_ternary",
    "regression": "forward_return",
}


def build_cross_sectional_dataset(
    features_by_structure: dict[str, pd.DataFrame],
    labels_by_structure: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Stack every structure's (feature, label) frame into one long table
    with `timestamp` and `structure_id` columns, one-hot encoding
    structure_type with a fixed category set so dummy columns are identical
    across every walk-forward fold regardless of which types appear in it.
    """
    frames = []
    for sid, feat in features_by_structure.items():
        lbl = labels_by_structure[sid]
        type_dummies = pd.get_dummies(
            pd.Categorical(feat["structure_type"], categories=STRUCTURE_TYPES),
            prefix="type",
        ).astype(float)
        type_dummies.index = feat.index
        combined = feat.drop(columns=["structure_type"]).join(type_dummies).join(lbl)
        combined["structure_id"] = sid
        combined["timestamp"] = combined.index
        frames.append(combined.reset_index(drop=True))
    dataset = pd.concat(frames, ignore_index=True)
    return dataset


def build_model(model_name: str, label_type: str, random_state: int):
    if label_type == "regression":
        registry = REGRESSOR_MODELS
    else:
        registry = CLASSIFIER_MODELS
    if model_name not in registry:
        raise ValueError(
            f"Model {model_name!r} not available for label_type={label_type!r}; "
            f"choose from {list(registry)}"
        )
    return registry[model_name](random_state)


def predict_score(model, X: pd.DataFrame, label_type: str) -> np.ndarray:
    if label_type == "regression":
        return model.predict(X)
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    if label_type == "binary":
        return proba[:, classes.index(1.0)]
    # ternary: score = P(long) - P(short)
    pos = proba[:, classes.index(1.0)] if 1.0 in classes else 0.0
    neg = proba[:, classes.index(-1.0)] if -1.0 in classes else 0.0
    return pos - neg


def get_feature_importance(model, feature_cols: list[str]) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_cols)
    if hasattr(model, "coef_"):
        coef = np.atleast_2d(model.coef_)
        return pd.Series(np.abs(coef).mean(axis=0), index=feature_cols)
    return pd.Series(np.nan, index=feature_cols)


def run_walk_forward_ml(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    splits: list[WalkForwardSplit],
    model_name: str,
    ml_cfg: MLConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    """Train/predict across every walk-forward split.

    Returns (predicted_score indexed like `dataset`, feature_importance_df
    with one row per split that actually trained a model).
    """
    label_col = LABEL_COL_BY_TYPE[ml_cfg.label_type]
    scores = pd.Series(np.nan, index=dataset.index)
    importance_rows = []

    for split in splits:
        train_mask = (dataset["timestamp"] >= split.train_start) & (dataset["timestamp"] < split.train_end)
        test_mask = (dataset["timestamp"] >= split.test_start) & (dataset["timestamp"] < split.test_end)

        train = dataset.loc[train_mask].dropna(subset=feature_cols + [label_col])
        test = dataset.loc[test_mask].dropna(subset=feature_cols)

        if len(train) < MIN_TRAIN_ROWS or len(test) == 0:
            logger.info(
                "split %d (%s): skipped (train=%d rows, test=%d rows)",
                split.split_id, model_name, len(train), len(test),
            )
            continue
        if ml_cfg.label_type != "regression" and train[label_col].nunique() < 2:
            logger.info("split %d (%s): skipped (single-class training labels)", split.split_id, model_name)
            continue

        model = build_model(model_name, ml_cfg.label_type, ml_cfg.random_state)
        model.fit(train[feature_cols], train[label_col])

        scores.loc[test.index] = predict_score(model, test[feature_cols], ml_cfg.label_type)
        importance_rows.append(get_feature_importance(model, feature_cols).rename(split.split_id))

        logger.info(
            "split %d (%s): trained on %d rows, scored %d rows (train %s..%s, test %s..%s)",
            split.split_id, model_name, len(train), len(test),
            split.train_start, split.train_end, split.test_start, split.test_end,
        )

    importance_df = pd.DataFrame(importance_rows) if importance_rows else pd.DataFrame(columns=feature_cols)
    return scores, importance_df


def scores_to_signal_row(scores: pd.Series, top_k: int, bottom_k: int) -> pd.Series:
    """Top-K long / bottom-K short cross-sectional ranking for one timestamp."""
    ranked = scores.dropna().sort_values(ascending=False)
    n = len(ranked)
    k_long = min(top_k, n)
    k_short = min(bottom_k, max(n - k_long, 0))

    out = pd.Series(0.0, index=scores.index)
    out[ranked.index[:k_long]] = 1.0
    if k_short > 0:
        out[ranked.index[n - k_short:]] = -1.0
    return out


def assemble_signals_from_scores(
    dataset: pd.DataFrame,
    score_col: str,
    top_k: int,
    bottom_k: int,
    columns: list[str],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Convert a per-(timestamp, structure_id) score column into a wide
    (timestamp x structure_id) signal DataFrame via per-bar top/bottom-K ranking.
    """
    signals = pd.DataFrame(0.0, index=index, columns=columns)
    scored = dataset.dropna(subset=[score_col])
    for ts, group in scored.groupby("timestamp"):
        row_scores = group.set_index("structure_id")[score_col]
        row_scores = row_scores.reindex(columns)
        sig_row = scores_to_signal_row(row_scores, top_k, bottom_k)
        signals.loc[ts] = sig_row.values
    return signals


def build_baseline_score_columns(dataset: pd.DataFrame) -> pd.DataFrame:
    """Add baseline ranking scores to the dataset: random, momentum, and
    z-score mean-reversion, for comparison against the ML ranker.
    """
    rng = np.random.default_rng(seed=0)
    dataset = dataset.copy()
    dataset["score_random"] = rng.normal(size=len(dataset))
    dataset["score_momentum"] = dataset["return_6h"]
    dataset["score_zscore_mr"] = -dataset["zscore"]  # mean reversion: rank LOW zscore highest
    return dataset
