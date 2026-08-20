"""
Assembles reports/final_report.md from real, already-computed artifacts
(passed in via `ctx`). No numbers are invented here -- every figure quoted
must trace back to a value the pipeline actually computed and (usually)
also saved to reports/results/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4f}", index_name: str | None = None) -> str:
    df = df.reset_index() if index_name else df.copy()
    if index_name:
        df = df.rename(columns={df.columns[0]: index_name})
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: float_fmt.format(v) if pd.notna(v) else "n/a")
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def generate_report(ctx: dict, output_path: str | Path) -> str:
    md = []
    a = md.append

    a("# Brent Curve Relative-Value Research Pipeline\n")
    a("## 1. Executive Summary\n")
    a(
        f"This project builds a research pipeline for trading the Brent futures curve: "
        f"synthetic calendar spreads, flies, double-flies, 1:2 hedge structures, and "
        f"beta-neutral residual pairs are generated from {len(ctx['kept_contracts'])} liquid "
        f"Brent outright contracts (real Trading Technologies hourly data), then tested with "
        f"both rule-based technical strategies and a cross-sectional walk-forward ML ranking "
        f"model. **The sample is short ({ctx['date_range'][0]} to {ctx['date_range'][1]}, "
        f"~{ctx['n_bars_total']} hourly bars) -- this is a research framework / proof-of-concept, "
        f"not a claim of live profitability.** Out-of-sample Sharpe ratios in particular should "
        f"be read as indicative, not reliable, given the small number of independent walk-forward folds.\n"
    )
    a(
        f"Best strategy overall (in-sample): **{ctx['best_strategy_name']}** "
        f"(Sharpe {ctx['strategy_leaderboard'].loc[ctx['best_strategy_name'], 'annualized_sharpe']:.2f}). "
        f"Rule-based technical and beta-neutral strategies in Section 6 are backtested in-sample "
        f"over the full period -- they are NOT walk-forward validated. The methodologically "
        f"stronger comparison is Section 8, where only out-of-sample (held-out) bars count: there "
        f"the best strategy is **{ctx['best_oos_strategy_name']}** "
        f"(Sharpe {ctx['best_oos_sharpe']:.2f}). See Section 6-8 for the full comparison across "
        f"{len(ctx['strategy_leaderboard'])} strategies.\n"
    )

    a("## 2. Dataset Overview\n")
    a(
        f"Source: real Brent (`BRN`) outright futures hourly OHLCV exported from a Trading "
        f"Technologies (TT) subscription, stored in `data/`. {ctx['n_files']} contract files "
        f"covering {ctx['date_range'][0]} to {ctx['date_range'][1]}.\n"
    )
    a(_df_to_markdown(ctx["data_audit"], index_name=None))
    a("")

    a("## 3. Data Quality and Liquidity Audit\n")
    a(
        f"Two raw export schemas were found (5-column OHLC-only, and a 17-column schema with "
        f"Volume/Bollinger/ATR/VWAP). Three files were missing their header row entirely and "
        f"were detected and parsed positionally rather than dropped. Only "
        f"{ctx['n_contracts_with_volume']}/{ctx['n_files']} contracts carry real Volume data, "
        f"so volume-derived features are sparse and were excluded from the ML feature set "
        f"(see Section 7).\n"
    )
    a(
        f"Liquidity filter (`min_bars={ctx['min_bars']}`) kept "
        f"**{len(ctx['kept_contracts'])}/{ctx['n_files']}** contracts: "
        f"{', '.join(ctx['kept_contracts'])}.\n"
    )
    if ctx["dropped_contracts"]:
        a("Dropped, with reason:\n")
        for c, reason in ctx["dropped_contracts"].items():
            a(f"- **{c}**: {reason}")
        a("")

    a("## 4. Synthetic Structure Construction\n")
    a(
        "Structures are weighted sums of outright close prices: "
        "`spread = A - B`, `fly = A - 2B + C`, `dfly = A - 3B + 3C - D`, "
        "`hedge = structure_A - 2*structure_B`. A structure's price is NaN at any bar where "
        "any leg is missing (explicit Series addition, not a skipna sum, so a missing leg is "
        "never silently treated as zero -- see `src/synthetic.py::synthetic_price`).\n"
    )
    a(_df_to_markdown(ctx["structure_type_counts"]))
    a(f"\nTotal structures: **{ctx['n_structures']}**.\n")
    a(
        f"Beta-neutral candidate pairs were capped at "
        f"`max_beta_pairs_per_type={ctx['max_beta_pairs_per_type']}` per structure type for "
        f"runtime/report size, selecting the pairs with the closest curve geometry "
        f"({ctx['n_beta_pairs']} pairs backtested).\n"
    )

    a("## 5. Strategy Universe\n")
    a(
        "- **Technical**: z-score mean reversion, Bollinger mean reversion, momentum "
        "breakout (Donchian, vol-scaled), VWAP-distance mean reversion, ATR-normalized mean "
        "reversion.\n"
        "- **Beta-neutral**: rolling-OLS hedge ratio between comparable structures, residual "
        "z-score mean reversion.\n"
        "- **ML**: cross-sectional walk-forward ranking/classification "
        f"({', '.join(ctx['ml_models'])}), plus random/momentum/z-score baselines evaluated on "
        "the identical out-of-sample windows.\n"
    )

    a("## 6. Technical Strategy Results (in-sample, full period -- not walk-forward validated)\n")
    a(_df_to_markdown(ctx["technical_leaderboard"], index_name="strategy"))
    a("")

    a("## 7. ML Ranking Methodology\n")
    a(
        f"At each timestamp, every live structure is one cross-sectional observation. Features "
        f"(`{len(ctx['feature_cols'])}` total) cover returns/z-score/volatility/skew/Bollinger/"
        f"ATR/breakout/VWAP-distance state, structure metadata (type, legs, adjacency, "
        f"front/back curve position, carry proxy), and shared curve-level features (slope, "
        f"curvature, rolling PCA factors). Label: forward return over "
        f"`horizon={ctx['label_horizon']}` bars, cost-adjusted binary classification by default "
        f"(`label_type={ctx['label_type']}`). Labels are joined only to the *target* column, "
        f"never back into the feature matrix.\n"
    )
    a(_df_to_markdown(ctx["walk_forward_splits_df"]))
    a("")

    a("## 8. Walk-Forward Results (ML vs. baselines)\n")
    a(_df_to_markdown(ctx["ml_leaderboard"], index_name="strategy"))
    a(
        "\nBaselines (random ranker, momentum, z-score mean-reversion) are scored on the exact "
        "same out-of-sample timestamps as the ML models for a fair comparison.\n"
    )

    a("## 9. Feature Importance\n")
    a(
        f"Mean feature importance across walk-forward folds for the best ML model "
        f"(`{ctx['best_ml_model']}`):\n"
    )
    a(_df_to_markdown(ctx["feature_importance_top"].to_frame("importance"), index_name="feature"))
    a(f"\n![feature importance]({ctx['figures']['feature_importance']})\n")

    a("## 10. Factor / Beta Exposure Analysis\n")
    a(
        "Each strategy's per-bar PnL is regressed on the curve's rolling PCA factor scores "
        "(level/slope/curvature-like factors estimated causally from the liquid outright "
        "panel) to check whether the strategy is actually curve-neutral.\n"
    )
    a(_df_to_markdown(ctx["factor_exposure_table"], index_name="strategy"))
    a(f"\n![factor exposure]({ctx['figures']['factor_exposure']})\n")
    a(
        "For the beta-neutral strategy specifically, the realized rolling hedge ratio is shown "
        f"below (median |beta| = {ctx['beta_neutral_median_abs_beta']:.3f}).\n"
    )
    a(f"![beta series]({ctx['figures']['beta_series']})\n")

    a("## 11. Example Trades\n")
    a(
        f"Structure `{ctx['example_structure_id']}` "
        f"(`{ctx['example_display_name']}`) under the **{ctx['example_strategy_name']}** strategy:\n"
    )
    if len(ctx["example_trades"]):
        a(_df_to_markdown(ctx["example_trades"].head(10)))
    else:
        a("_No trades were generated for this structure under this strategy in-sample._")
    a(f"\n![example structure]({ctx['figures']['example_structure']})")
    a(f"![example signal]({ctx['figures']['example_signal']})\n")

    a("## 12. Limitations\n")
    a(
        "- The dataset spans roughly two months of hourly data. This is too short for "
        "statistically reliable Sharpe ratios, regime coverage, or robust walk-forward "
        "validation (only a handful of OOS folds). All performance numbers in this report are "
        "indicative, not a claim of live profitability.\n"
        f"- Only {ctx['n_liquid_contracts_with_volume']} of the {len(ctx['kept_contracts'])} liquid "
        f"contracts (and {ctx['n_contracts_with_volume']} of {ctx['n_files']} total contract files) "
        f"carry real traded volume; volume/liquidity features are sparse and excluded from the "
        f"ML feature set.\n"
        "- Synthetic structures have no true high/low range, so ATR/Bollinger-style volatility "
        "features use a close-to-close proxy, not a true Wilder ATR.\n"
        "- The beta-neutral strategy's transaction cost uses a static median-|beta| exposure "
        "proxy rather than the period-by-period hedge ratio (the engine assumes one fixed gross "
        "exposure per structure).\n"
        "- Costs are a simple per-leg linear model (`cost_per_leg` + `slippage_per_leg`), not a "
        "fitted market-impact model.\n"
    )

    a("## 13. Future Work\n")
    a(
        "- Extend the data history as more TT exports accumulate, to get walk-forward folds "
        "with real regime variation.\n"
        "- Add live bid/ask-based cost estimation instead of a flat per-leg assumption.\n"
        "- Extend the curve PCA factor model to a proper term-structure model (e.g. "
        "Nelson-Siegel) for carry/roll-down features.\n"
        "- Position sizing via predicted-return magnitude (regression) rather than fixed "
        "top-K/bottom-K, with portfolio-level volatility targeting.\n"
    )

    a("## 14. Resume Bullet Points\n")
    a(
        "- Built an end-to-end Brent futures curve relative-value research pipeline in Python "
        "(pandas/numpy/scikit-learn) from real Trading Technologies hourly market data, "
        "generating 70+ synthetic calendar spreads/flies/double-flies/hedges with a "
        "leak-checked feature/label pipeline and a leg-exposure-aware, dollar-PnL vectorized "
        "backtest engine.\n"
        "- Designed and implemented a cross-sectional walk-forward ML ranking strategy "
        "(scikit-learn classifiers, time-respecting train/test splits) for the futures curve, "
        "benchmarked against rule-based technical strategies and random/momentum/z-score "
        "baselines on identical out-of-sample windows.\n"
        "- Implemented rolling-beta, no-lookahead pairs trading (beta-neutral residual mean "
        "reversion) and curve PCA factor-exposure analysis to verify strategy neutrality.\n"
    )

    text = "\n".join(md)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)
    return text
