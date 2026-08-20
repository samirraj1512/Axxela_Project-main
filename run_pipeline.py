#!/usr/bin/env python3
"""
Brent curve relative-value research pipeline -- single entry point.

Usage:
    python run_pipeline.py --config configs/default.yaml

Runs all stages end to end: load data -> audit -> liquid universe -> synthetic
structures -> features/labels -> technical strategies -> beta-neutral pairs ->
ML walk-forward ranking -> leaderboards/factor exposure -> charts -> report.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.align import build_aligned_panels
from src.analysis.factor_exposure import compute_factor_exposure
from src.analysis.leaderboard import strategy_leaderboard, structure_breakdown, type_breakdown
from src.analysis.plots import (
    plot_curve_snapshot,
    plot_data_coverage,
    plot_drawdowns,
    plot_equity_curves,
    plot_factor_exposure,
    plot_feature_importance,
    plot_prediction_diagnostic,
    plot_strategy_leaderboard,
    plot_structure_series,
    plot_zscore_signal,
)
from src.analysis.report import generate_report
from src.backtest.engine import combine_results, run_backtest
from src.backtest.metrics import compute_metrics, extract_all_trades, extract_trades
from src.backtest.walk_forward import generate_walk_forward_splits
from src.config import PipelineConfig
from src.contracts import build_contract_audit, filter_liquid_universe
from src.curve_features import compute_curve_features
from src.data_loader import load_data_dir
from src.features import compute_structure_features
from src.labels import compute_labels
from src.strategies.base import apply_to_universe
from src.strategies.beta_neutral import run_beta_neutral_strategy
from src.strategies.ml_ranker import (
    NUMERIC_FEATURE_COLS,
    TYPE_DUMMY_COLS,
    assemble_signals_from_scores,
    build_baseline_score_columns,
    build_cross_sectional_dataset,
    run_walk_forward_ml,
)
from src.strategies.technical import TECHNICAL_STRATEGIES
from src.synthetic import build_structure_universe, generate_beta_neutral_pairs, synthetic_price, synthetic_volume_proxy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("run_pipeline")


def cap_pairs_per_type(pairs, max_per_type: int):
    by_type: dict[str, list] = {}
    for p in pairs:
        by_type.setdefault(p.structure_type, []).append(p)
    capped = []
    for stype, group in by_type.items():
        capped.extend(group[:max_per_type])
    return capped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config)
    results_dir = cfg.resolve_path(cfg.output.results_dir)
    figures_dir = cfg.resolve_path(cfg.output.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1-2
    logger.info("Stage 1/10: loading data")
    loaded, months = load_data_dir(cfg.data, cfg.project_root)

    logger.info("Stage 2/10: auditing data coverage")
    audit = build_contract_audit(loaded, months)
    audit.to_csv(results_dir / "data_audit.csv", index=False)

    # ---------------------------------------------------------------- 3
    logger.info("Stage 3/10: building liquid contract universe")
    kept, dropped = filter_liquid_universe(audit, cfg.data)
    pd.Series(dropped, name="reason").to_csv(results_dir / "dropped_contracts.csv")
    panels = build_aligned_panels(loaded, kept, cfg.data.max_ffill_bars)
    contract_index = {c: i for i, c in enumerate(kept)}

    # ---------------------------------------------------------------- 4
    logger.info("Stage 4/10: generating synthetic structures")
    structures = build_structure_universe(kept, months, cfg.structures)
    structures_by_id = {s.structure_id: s for s in structures}
    structure_catalogue = pd.DataFrame(
        [
            {
                "structure_id": s.structure_id,
                "structure_type": s.structure_type,
                "display_name": s.display_name,
                "legs": "|".join(s.legs),
                "weights": str(s.weights),
                "num_legs": s.num_legs,
                "is_adjacent": s.is_adjacent,
                "gross_leg_exposure": s.gross_leg_exposure,
            }
            for s in structures
        ]
    )
    structure_catalogue.to_csv(results_dir / "structure_catalogue.csv", index=False)

    curve_feat = compute_curve_features(panels["close"], cfg.features)
    curve_feat.to_csv(results_dir / "curve_features.csv")

    # ---------------------------------------------------------------- 5
    logger.info("Stage 5/10: computing per-structure features and labels (%d structures)", len(structures))
    prices, features_by_structure, labels_by_structure, gross_exposure = {}, {}, {}, {}
    for spec in structures:
        price = synthetic_price(spec, panels["close"])
        vol = synthetic_volume_proxy(spec, panels["volume"])
        feat = compute_structure_features(spec, price, vol, curve_feat, cfg.features, contract_index)
        lbl = compute_labels(spec, price, feat["atr_proxy"], cfg.labels, cfg.cost)
        prices[spec.structure_id] = price
        features_by_structure[spec.structure_id] = feat
        labels_by_structure[spec.structure_id] = lbl
        gross_exposure[spec.structure_id] = spec.gross_leg_exposure
    price_panel = pd.DataFrame(prices)
    gross_exposure = pd.Series(gross_exposure)

    # ---------------------------------------------------------------- 6
    logger.info("Stage 6/10: running rule-based technical strategies")
    technical_metrics, technical_results, technical_signals, equity_curves = {}, {}, {}, {}
    for name, fn in TECHNICAL_STRATEGIES.items():
        signals = apply_to_universe(features_by_structure, lambda f, fn=fn: fn(f, cfg.technical))
        result = run_backtest(price_panel, signals, gross_exposure, cfg.cost, cfg.risk)
        technical_results[name] = result
        technical_signals[name] = signals
        technical_metrics[name] = compute_metrics(result, cfg.periods_per_year)
        equity_curves[name] = result.equity_curve
        extract_all_trades(result).to_csv(results_dir / f"trades_{name}.csv", index=False)
        logger.info("  %s: Sharpe=%.3f total_pnl=%.3f", name, technical_metrics[name]["annualized_sharpe"], technical_metrics[name]["total_pnl"])

    logger.info("Stage 6b/10: running beta-neutral residual strategy")
    beta_pairs = generate_beta_neutral_pairs(structures)
    capped_pairs = cap_pairs_per_type(beta_pairs, cfg.structures.max_beta_pairs_per_type)
    pairs_by_id = {p.pair_id: p for p in capped_pairs}
    beta_partial_results, beta_series_by_pair = [], {}
    for pair in capped_pairs:
        x_spec, y_spec = structures_by_id[pair.x_structure_id], structures_by_id[pair.y_structure_id]
        result, beta, _residual = run_beta_neutral_strategy(
            pair, x_spec, y_spec, prices[pair.x_structure_id], prices[pair.y_structure_id],
            cfg.technical, cfg.cost, cfg.risk,
        )
        beta_partial_results.append(result)
        beta_series_by_pair[pair.pair_id] = beta
    beta_neutral_result = combine_results(beta_partial_results)
    technical_results["beta_neutral"] = beta_neutral_result
    technical_metrics["beta_neutral"] = compute_metrics(beta_neutral_result, cfg.periods_per_year)
    equity_curves["beta_neutral"] = beta_neutral_result.equity_curve
    extract_all_trades(beta_neutral_result).to_csv(results_dir / "trades_beta_neutral.csv", index=False)
    logger.info(
        "  beta_neutral (%d pairs): Sharpe=%.3f total_pnl=%.3f",
        len(capped_pairs), technical_metrics["beta_neutral"]["annualized_sharpe"], technical_metrics["beta_neutral"]["total_pnl"],
    )

    # ---------------------------------------------------------------- 7-8 ML
    logger.info("Stage 7/10: building cross-sectional ML dataset")
    dataset = build_cross_sectional_dataset(features_by_structure, labels_by_structure)
    feature_cols = NUMERIC_FEATURE_COLS + TYPE_DUMMY_COLS
    splits = generate_walk_forward_splits(price_panel.index, cfg.walk_forward)
    logger.info("  dataset shape=%s, %d walk-forward splits", dataset.shape, len(splits))

    logger.info("Stage 8/10: training/backtesting walk-forward ML models")
    ml_metrics, ml_results, importances = {}, {}, {}
    for model_name in cfg.ml.models:
        scores, importance_df = run_walk_forward_ml(dataset, feature_cols, splits, model_name, cfg.ml)
        score_col = f"score_{model_name}"
        dataset[score_col] = scores
        signals = assemble_signals_from_scores(
            dataset, score_col, cfg.ml.top_k, cfg.ml.bottom_k, price_panel.columns.tolist(), price_panel.index
        )
        result = run_backtest(price_panel, signals, gross_exposure, cfg.cost, cfg.risk)
        key = f"ml_{model_name}"
        ml_results[key] = result
        ml_metrics[key] = compute_metrics(result, cfg.periods_per_year)
        equity_curves[key] = result.equity_curve
        importances[model_name] = importance_df.mean(axis=0) if len(importance_df) else pd.Series(0.0, index=feature_cols)
        extract_all_trades(result).to_csv(results_dir / f"trades_{key}.csv", index=False)
        logger.info("  %s: Sharpe=%.3f total_pnl=%.3f", key, ml_metrics[key]["annualized_sharpe"], ml_metrics[key]["total_pnl"])

    best_ml_model = max(
        cfg.ml.models,
        key=lambda m: ml_metrics[f"ml_{m}"]["annualized_sharpe"] if not np.isnan(ml_metrics[f"ml_{m}"]["annualized_sharpe"]) else -1e9,
    )
    best_score_col = f"score_{best_ml_model}"

    dataset = build_baseline_score_columns(dataset)
    oos_timestamps = dataset.loc[dataset[best_score_col].notna(), "timestamp"].unique()
    bdata = dataset[dataset["timestamp"].isin(oos_timestamps)]
    baseline_metrics, baseline_results = {}, {}
    for bname, bcol in [("baseline_random", "score_random"), ("baseline_momentum", "score_momentum"), ("baseline_zscore_mr", "score_zscore_mr")]:
        bsig = assemble_signals_from_scores(bdata, bcol, cfg.ml.top_k, cfg.ml.bottom_k, price_panel.columns.tolist(), price_panel.index)
        bres = run_backtest(price_panel, bsig, gross_exposure, cfg.cost, cfg.risk)
        baseline_results[bname] = bres
        baseline_metrics[bname] = compute_metrics(bres, cfg.periods_per_year)
        equity_curves[bname] = bres.equity_curve
        extract_all_trades(bres).to_csv(results_dir / f"trades_{bname}.csv", index=False)
        logger.info("  %s: Sharpe=%.3f total_pnl=%.3f", bname, baseline_metrics[bname]["annualized_sharpe"], baseline_metrics[bname]["total_pnl"])

    # ---------------------------------------------------------------- 9 leaderboards
    logger.info("Stage 9/10: building leaderboards and factor exposure")
    all_metrics = {**technical_metrics, **ml_metrics, **baseline_metrics}
    all_results = {**technical_results, **ml_results, **baseline_results}
    leaderboard_df = strategy_leaderboard(all_metrics)
    leaderboard_df.to_csv(results_dir / "strategy_leaderboard.csv")
    best_strategy_name = leaderboard_df["annualized_sharpe"].idxmax()
    technical_only_names = [n for n in technical_metrics if n != "beta_neutral"]
    best_technical_name = leaderboard_df.loc[technical_only_names, "annualized_sharpe"].idxmax()
    oos_names = list(ml_metrics.keys()) + list(baseline_metrics.keys())
    best_oos_strategy_name = leaderboard_df.loc[oos_names, "annualized_sharpe"].idxmax()
    logger.info(
        "  best strategy overall (in-sample): %s, best rule-based technical: %s, best out-of-sample: %s",
        best_strategy_name, best_technical_name, best_oos_strategy_name,
    )

    combined_lookup = {**structures_by_id, **pairs_by_id}
    structure_df = structure_breakdown(all_results[best_strategy_name], combined_lookup, cfg.periods_per_year)
    structure_df.to_csv(results_dir / f"structure_breakdown_{best_strategy_name}.csv", index=False)
    type_df = type_breakdown(structure_df)
    type_df.to_csv(results_dir / f"type_breakdown_{best_strategy_name}.csv")

    factor_cols = [c for c in curve_feat.columns if c.startswith("pca_factor_")]
    factor_returns = curve_feat[factor_cols]
    factor_results = {}
    for name in dict.fromkeys([best_strategy_name, "beta_neutral", best_technical_name]):
        factor_results[name] = compute_factor_exposure(all_results[name].portfolio_pnl, factor_returns)
    factor_table = pd.DataFrame(
        {
            name: {**fer.betas.to_dict(), "alpha": fer.alpha, "r_squared": fer.r_squared, "n_obs": fer.n_obs}
            for name, fer in factor_results.items()
        }
    ).T
    factor_table.to_csv(results_dir / "factor_exposure.csv")

    # ---------------------------------------------------------------- charts
    logger.info("  generating charts")
    plot_data_coverage(audit, kept, figures_dir / "data_coverage.png")
    plot_curve_snapshot(panels["close"], kept, panels["close"].index[-1], figures_dir / "curve_snapshot.png")

    example_id = "FLY_Oct26_Nov26_Dec26" if "FLY_Oct26_Nov26_Dec26" in structures_by_id else next(
        s.structure_id for s in structures if s.structure_type == "fly"
    )
    example_spec = structures_by_id[example_id]
    plot_structure_series(prices[example_id], f"{example_spec.display_name}  ({example_id})", figures_dir / "example_structure.png")
    example_signal = technical_signals[best_technical_name][example_id]
    plot_zscore_signal(
        prices[example_id], features_by_structure[example_id]["zscore"], example_signal,
        f"{best_technical_name} signal on {example_spec.display_name}", figures_dir / "example_signal.png",
    )

    plot_equity_curves(equity_curves, figures_dir / "equity_curves.png")
    plot_drawdowns(equity_curves, figures_dir / "drawdowns.png")
    plot_strategy_leaderboard(leaderboard_df, figures_dir / "strategy_leaderboard.png")
    plot_feature_importance(importances[best_ml_model], figures_dir / "feature_importance.png")
    plot_prediction_diagnostic(dataset[best_score_col], dataset["forward_return"], figures_dir / "prediction_diagnostic.png")
    plot_factor_exposure(factor_results[best_strategy_name].betas, factor_results[best_strategy_name].t_stats, figures_dir / "factor_exposure.png")
    if capped_pairs:
        rep_pair = capped_pairs[0]
        plot_structure_series(
            beta_series_by_pair[rep_pair.pair_id].dropna(), f"Rolling beta: {rep_pair.display_name}",
            figures_dir / "beta_series.png", ylabel="Estimated beta",
        )

    # ---------------------------------------------------------------- 10 report
    logger.info("Stage 10/10: generating final report")
    example_trades = extract_trades(
        all_results[best_technical_name].positions[example_id], all_results[best_technical_name].pnl[example_id]
    )
    example_trades = example_trades.assign(direction=example_trades["direction"].map({1.0: "long", -1.0: "short"}))
    all_betas = pd.concat([s.dropna() for s in beta_series_by_pair.values()]) if beta_series_by_pair else pd.Series(dtype=float)

    ctx = {
        "kept_contracts": kept,
        "dropped_contracts": dropped,
        "data_audit": audit,
        "date_range": (panels["close"].index.min(), panels["close"].index.max()),
        "n_bars_total": len(panels["close"]),
        "n_files": len(loaded),
        "n_contracts_with_volume": int(audit["has_volume"].sum()),
        "n_liquid_contracts_with_volume": int(audit[audit["contract"].isin(kept)]["has_volume"].sum()),
        "min_bars": cfg.data.min_bars,
        "structure_type_counts": structure_catalogue.groupby("structure_type").size().rename("count").reset_index(),
        "n_structures": len(structures),
        "max_beta_pairs_per_type": cfg.structures.max_beta_pairs_per_type,
        "n_beta_pairs": len(capped_pairs),
        "technical_leaderboard": leaderboard_df.loc[list(technical_metrics.keys())].sort_values("annualized_sharpe", ascending=False),
        "ml_leaderboard": leaderboard_df.loc[list(ml_metrics.keys()) + list(baseline_metrics.keys())].sort_values("annualized_sharpe", ascending=False),
        "ml_models": list(cfg.ml.models),
        "feature_cols": feature_cols,
        "label_horizon": cfg.labels.horizon,
        "label_type": cfg.ml.label_type,
        "walk_forward_splits_df": pd.DataFrame(
            [{"split": s.split_id, "train_start": s.train_start, "train_end": s.train_end, "test_start": s.test_start, "test_end": s.test_end} for s in splits]
        ),
        "best_ml_model": best_ml_model,
        "feature_importance_top": importances[best_ml_model].sort_values(ascending=False).head(15),
        "factor_exposure_table": factor_table,
        "beta_neutral_median_abs_beta": float(all_betas.abs().median()) if len(all_betas) else float("nan"),
        "strategy_leaderboard": leaderboard_df,
        "best_strategy_name": best_strategy_name,
        "best_oos_strategy_name": best_oos_strategy_name,
        "best_oos_sharpe": float(leaderboard_df.loc[best_oos_strategy_name, "annualized_sharpe"]),
        "example_structure_id": example_id,
        "example_display_name": example_spec.display_name,
        "example_strategy_name": best_technical_name,
        "example_trades": example_trades,
        "figures": {
            "feature_importance": "figures/feature_importance.png",
            "factor_exposure": "figures/factor_exposure.png",
            "beta_series": "figures/beta_series.png",
            "example_structure": "figures/example_structure.png",
            "example_signal": "figures/example_signal.png",
        },
    }
    generate_report(ctx, cfg.resolve_path(cfg.output.report_path))
    logger.info("Done. Report written to %s", cfg.resolve_path(cfg.output.report_path))


if __name__ == "__main__":
    main()
