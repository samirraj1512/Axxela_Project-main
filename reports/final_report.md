# Brent Curve Relative-Value Research Pipeline

## 1. Executive Summary

This project builds a research pipeline for trading the Brent futures curve: synthetic calendar spreads, flies, double-flies, 1:2 hedge structures, and beta-neutral residual pairs are generated from 11 liquid Brent outright contracts (real Trading Technologies hourly data), then tested with both rule-based technical strategies and a cross-sectional walk-forward ML ranking model. **The sample is short (2026-05-01 00:00:00 to 2026-06-30 14:00:00, ~949 hourly bars) -- this is a research framework / proof-of-concept, not a claim of live profitability.** Out-of-sample Sharpe ratios in particular should be read as indicative, not reliable, given the small number of independent walk-forward folds.

Best strategy overall (in-sample): **bollinger_mean_reversion** (Sharpe 0.47). Rule-based technical and beta-neutral strategies in Section 6 are backtested in-sample over the full period -- they are NOT walk-forward validated. The methodologically stronger comparison is Section 8, where only out-of-sample (held-out) bars count: there the best strategy is **baseline_zscore_mr** (Sharpe -4.06). See Section 6-8 for the full comparison across 12 strategies.

## 2. Dataset Overview

Source: real Brent (`BRN`) outright futures hourly OHLCV exported from a Trading Technologies (TT) subscription, stored in `data/`. 16 contract files covering 2026-05-01 00:00:00 to 2026-06-30 14:00:00.

| contract | contract_month | rows | start | end | non_null_ratio | has_volume | has_indicators |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jul26 | 2026-07-01 00:00:00 | 460 | 2026-05-01 03:00:00 | 2026-05-29 18:00:00 | 1.0000 | True | True |
| Aug26 | 2026-08-01 00:00:00 | 947 | 2026-05-01 01:00:00 | 2026-06-30 13:00:00 | 1.0000 | True | True |
| Sep26 | 2026-09-01 00:00:00 | 948 | 2026-05-01 01:00:00 | 2026-06-30 14:00:00 | 1.0000 | True | True |
| Oct26 | 2026-10-01 00:00:00 | 947 | 2026-05-01 01:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Nov26 | 2026-11-01 00:00:00 | 945 | 2026-05-01 00:00:00 | 2026-06-30 14:00:00 | 1.0000 | True | True |
| Dec26 | 2026-12-01 00:00:00 | 929 | 2026-05-01 17:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Jan27 | 2027-01-01 00:00:00 | 909 | 2026-05-01 17:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Feb27 | 2027-02-01 00:00:00 | 908 | 2026-05-01 00:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Mar27 | 2027-03-01 00:00:00 | 924 | 2026-05-01 00:00:00 | 2026-06-30 14:00:00 | 1.0000 | True | True |
| Apr27 | 2027-04-01 00:00:00 | 823 | 2026-05-01 17:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| May27 | 2027-05-01 00:00:00 | 808 | 2026-05-01 01:00:00 | 2026-06-30 14:00:00 | 1.0000 | True | True |
| Jun27 | 2027-06-01 00:00:00 | 905 | 2026-05-01 17:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Jul27 | 2027-07-01 00:00:00 | 337 | 2026-05-07 12:00:00 | 2026-06-30 14:00:00 | 1.0000 | False | False |
| Sep27 | 2027-09-01 00:00:00 | 59 | 2026-05-01 18:00:00 | 2026-06-25 13:00:00 | 1.0000 | False | False |
| Oct27 | 2027-10-01 00:00:00 | 17 | 2026-05-01 18:00:00 | 2026-06-23 18:00:00 | 1.0000 | False | False |
| Nov27 | 2027-11-01 00:00:00 | 14 | 2026-05-01 18:00:00 | 2026-06-25 18:00:00 | 1.0000 | False | False |

## 3. Data Quality and Liquidity Audit

Two raw export schemas were found (5-column OHLC-only, and a 17-column schema with Volume/Bollinger/ATR/VWAP). Three files were missing their header row entirely and were detected and parsed positionally rather than dropped. Only 6/16 contracts carry real Volume data, so volume-derived features are sparse and were excluded from the ML feature set (see Section 7).

Liquidity filter (`min_bars=700`) kept **11/16** contracts: Aug26, Sep26, Oct26, Nov26, Dec26, Jan27, Feb27, Mar27, Apr27, May27, Jun27.

Dropped, with reason:

- **Jul26**: only 460 bars (< min_bars=700)
- **Jul27**: only 337 bars (< min_bars=700)
- **Sep27**: only 59 bars (< min_bars=700)
- **Oct27**: only 17 bars (< min_bars=700)
- **Nov27**: only 14 bars (< min_bars=700)

## 4. Synthetic Structure Construction

Structures are weighted sums of outright close prices: `spread = A - B`, `fly = A - 2B + C`, `dfly = A - 3B + 3C - D`, `hedge = structure_A - 2*structure_B`. A structure's price is NaN at any bar where any leg is missing (explicit Series addition, not a skipna sum, so a missing leg is never silently treated as zero -- see `src/synthetic.py::synthetic_price`).

| structure_type | count |
| --- | --- |
| dfly | 13 |
| fly | 16 |
| hedge | 17 |
| spread | 27 |

Total structures: **73**.

Beta-neutral candidate pairs were capped at `max_beta_pairs_per_type=8` per structure type for runtime/report size, selecting the pairs with the closest curve geometry (32 pairs backtested).

## 5. Strategy Universe

- **Technical**: z-score mean reversion, Bollinger mean reversion, momentum breakout (Donchian, vol-scaled), VWAP-distance mean reversion, ATR-normalized mean reversion.
- **Beta-neutral**: rolling-OLS hedge ratio between comparable structures, residual z-score mean reversion.
- **ML**: cross-sectional walk-forward ranking/classification (logistic_regression, random_forest, hist_gradient_boosting), plus random/momentum/z-score baselines evaluated on the identical out-of-sample windows.

## 6. Technical Strategy Results (in-sample, full period -- not walk-forward validated)

| strategy | total_pnl | mean_pnl_per_bar | annualized_sharpe | annualized_sortino | max_drawdown | turnover | total_costs | cost_impact | n_bars | num_trades | hit_rate | avg_win | avg_loss | profit_factor | avg_holding_bars |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bollinger_mean_reversion | 1.6304 | 0.0017 | 0.4738 | 0.6967 | -7.4718 | 1045.4881 | 52.2444 | 0.9697 | 949.0000 | 5916.0000 | 0.5223 | 0.0370 | -0.0339 | 1.2519 | 1.0000 |
| beta_neutral | -13.0735 | -0.0138 | -2.4706 | -3.0080 | -18.3365 | 190.0981 | 14.1814 | 12.7994 | 949.0000 | 3809.0000 | 0.4852 | 0.0847 | -0.0839 | 0.9564 | 1.0000 |
| zscore_mean_reversion | -11.0220 | -0.0116 | -3.2066 | -4.3121 | -11.8430 | 509.9648 | 26.9046 | 1.6940 | 949.0000 | 8222.0000 | 0.4764 | 0.0274 | -0.0261 | 0.9986 | 1.0000 |
| vwap_distance_mean_reversion | -12.2277 | -0.0129 | -4.5039 | -6.1526 | -13.6083 | 648.3204 | 21.6103 | 2.3032 | 949.0000 | 9219.0000 | 0.4759 | 0.0294 | -0.0286 | 0.9829 | 1.0000 |
| atr_normalized_mean_reversion | -14.7493 | -0.0155 | -5.3758 | -6.4584 | -15.3763 | 382.2502 | 13.9064 | 16.4984 | 949.0000 | 8899.0000 | 0.4726 | 0.0282 | -0.0285 | 0.9330 | 1.0000 |
| momentum_breakout | -31.3963 | -0.0331 | -12.8379 | -16.8907 | -33.9876 | 521.0155 | 24.6173 | 3.6314 | 949.0000 | 9175.0000 | 0.4500 | 0.0207 | -0.0225 | 0.7862 | 1.0000 |

## 7. ML Ranking Methodology

At each timestamp, every live structure is one cross-sectional observation. Features (`32` total) cover returns/z-score/volatility/skew/Bollinger/ATR/breakout/VWAP-distance state, structure metadata (type, legs, adjacency, front/back curve position, carry proxy), and shared curve-level features (slope, curvature, rolling PCA factors). Label: forward return over `horizon=6` bars, cost-adjusted binary classification by default (`label_type=binary`). Labels are joined only to the *target* column, never back into the feature matrix.

| split | train_start | train_end | test_start | test_end |
| --- | --- | --- | --- | --- |
| 0 | 2026-05-01 00:00:00 | 2026-06-01 12:00:00 | 2026-06-01 12:00:00 | 2026-06-08 20:00:00 |
| 1 | 2026-05-01 00:00:00 | 2026-06-08 20:00:00 | 2026-06-08 20:00:00 | 2026-06-16 06:00:00 |
| 2 | 2026-05-01 00:00:00 | 2026-06-16 06:00:00 | 2026-06-16 06:00:00 | 2026-06-23 18:00:00 |

## 8. Walk-Forward Results (ML vs. baselines)

| strategy | total_pnl | mean_pnl_per_bar | annualized_sharpe | annualized_sortino | max_drawdown | turnover | total_costs | cost_impact | n_bars | num_trades | hit_rate | avg_win | avg_loss | profit_factor | avg_holding_bars |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_zscore_mr | -4.4192 | -0.0047 | -4.0602 | -5.7594 | -6.1831 | 484.0580 | 36.9177 | 1.1360 | 949.0000 | 3290.0000 | 0.5271 | 0.0165 | -0.0108 | 1.7406 | 1.0000 |
| ml_logistic_regression | -15.5333 | -0.0164 | -13.7229 | -17.7162 | -16.5273 | 449.7911 | 38.6661 | 1.6715 | 949.0000 | 3290.0000 | 0.4687 | 0.0154 | -0.0123 | 1.1117 | 1.0000 |
| ml_random_forest | -14.9805 | -0.0158 | -13.7412 | -16.5579 | -16.0701 | 412.8392 | 36.6286 | 1.6920 | 949.0000 | 3290.0000 | 0.4733 | 0.0143 | -0.0124 | 1.0439 | 1.0000 |
| ml_hist_gradient_boosting | -17.1169 | -0.0180 | -16.1758 | -19.7192 | -18.1435 | 427.5690 | 37.1407 | 1.8548 | 949.0000 | 3290.0000 | 0.4459 | 0.0147 | -0.0124 | 0.9607 | 1.0000 |
| baseline_momentum | -85.6067 | -0.0902 | -42.1939 | -38.7640 | -85.6067 | 441.2987 | 47.7064 | 1.2587 | 949.0000 | 3290.0000 | 0.1736 | 0.0129 | -0.0276 | 0.1002 | 1.0000 |
| baseline_random | -52.2108 | -0.0550 | -47.4849 | -59.8623 | -52.2762 | 756.8365 | 55.9401 | 15.0003 | 949.0000 | 3290.0000 | 0.3036 | 0.0161 | -0.0191 | 0.3726 | 1.0000 |

Baselines (random ranker, momentum, z-score mean-reversion) are scored on the exact same out-of-sample timestamps as the ML models for a fair comparison.

## 9. Feature Importance

Mean feature importance across walk-forward folds for the best ML model (`logistic_regression`):

| feature | importance |
| --- | --- |
| bollinger_position | 1.8976 |
| return_1h | 1.0908 |
| breakout_position | 1.0034 |
| volatility | 0.8958 |
| return_3h | 0.7686 |
| atr_proxy | 0.6704 |
| dist_from_mean | 0.6570 |
| return_12h | 0.5751 |
| type_spread | 0.3335 |
| type_hedge | 0.3107 |
| skew | 0.3027 |
| pca_factor_2 | 0.3023 |
| num_legs | 0.2984 |
| type_fly | 0.2694 |
| pca_factor_3 | 0.1794 |

![feature importance](figures/feature_importance.png)

## 10. Factor / Beta Exposure Analysis

Each strategy's per-bar PnL is regressed on the curve's rolling PCA factor scores (level/slope/curvature-like factors estimated causally from the liquid outright panel) to check whether the strategy is actually curve-neutral.

| strategy | pca_factor_1 | pca_factor_2 | pca_factor_3 | alpha | r_squared | n_obs |
| --- | --- | --- | --- | --- | --- | --- |
| bollinger_mean_reversion | 0.0394 | 0.1704 | -0.0026 | -0.0133 | 0.0800 | 632.0000 |
| beta_neutral | -0.0366 | -0.0660 | -0.0287 | -0.0218 | 0.0140 | 632.0000 |

![factor exposure](figures/factor_exposure.png)

For the beta-neutral strategy specifically, the realized rolling hedge ratio is shown below (median |beta| = 0.556).

![beta series](figures/beta_series.png)

## 11. Example Trades

Structure `FLY_Oct26_Nov26_Dec26` (`Oct26 - 2*Nov26 + Dec26`) under the **bollinger_mean_reversion** strategy:

| structure_id | entry_time | exit_time | holding_bars | direction | trade_pnl |
| --- | --- | --- | --- | --- | --- |
| FLY_Oct26_Nov26_Dec26 | 2026-05-07 02:00:00 | 2026-05-07 02:00:00 | 1 | long | 0.0175 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-08 00:00:00 | 2026-05-08 00:00:00 | 1 | long | 0.0150 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-08 01:00:00 | 2026-05-08 01:00:00 | 1 | long | 0.0030 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-08 04:00:00 | 2026-05-08 04:00:00 | 1 | long | -0.0071 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-08 05:00:00 | 2026-05-08 05:00:00 | 1 | long | 0.0121 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-08 13:00:00 | 2026-05-08 13:00:00 | 1 | long | 0.0563 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-11 11:00:00 | 2026-05-11 11:00:00 | 1 | short | 0.0221 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-12 00:00:00 | 2026-05-12 00:00:00 | 1 | long | 0.0600 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-12 01:00:00 | 2026-05-12 01:00:00 | 1 | long | -0.0167 |
| FLY_Oct26_Nov26_Dec26 | 2026-05-13 01:00:00 | 2026-05-13 01:00:00 | 1 | long | 0.0462 |

![example structure](figures/example_structure.png)
![example signal](figures/example_signal.png)

## 12. Limitations

- The dataset spans roughly two months of hourly data. This is too short for statistically reliable Sharpe ratios, regime coverage, or robust walk-forward validation (only a handful of OOS folds). All performance numbers in this report are indicative, not a claim of live profitability.
- Only 5 of the 11 liquid contracts (and 6 of 16 total contract files) carry real traded volume; volume/liquidity features are sparse and excluded from the ML feature set.
- Synthetic structures have no true high/low range, so ATR/Bollinger-style volatility features use a close-to-close proxy, not a true Wilder ATR.
- The beta-neutral strategy's transaction cost uses a static median-|beta| exposure proxy rather than the period-by-period hedge ratio (the engine assumes one fixed gross exposure per structure).
- Costs are a simple per-leg linear model (`cost_per_leg` + `slippage_per_leg`), not a fitted market-impact model.

## 13. Future Work

- Extend the data history as more TT exports accumulate, to get walk-forward folds with real regime variation.
- Add live bid/ask-based cost estimation instead of a flat per-leg assumption.
- Extend the curve PCA factor model to a proper term-structure model (e.g. Nelson-Siegel) for carry/roll-down features.
- Position sizing via predicted-return magnitude (regression) rather than fixed top-K/bottom-K, with portfolio-level volatility targeting.

## 14. Resume Bullet Points

- Built an end-to-end Brent futures curve relative-value research pipeline in Python (pandas/numpy/scikit-learn) from real Trading Technologies hourly market data, generating 70+ synthetic calendar spreads/flies/double-flies/hedges with a leak-checked feature/label pipeline and a leg-exposure-aware, dollar-PnL vectorized backtest engine.
- Designed and implemented a cross-sectional walk-forward ML ranking strategy (scikit-learn classifiers, time-respecting train/test splits) for the futures curve, benchmarked against rule-based technical strategies and random/momentum/z-score baselines on identical out-of-sample windows.
- Implemented rolling-beta, no-lookahead pairs trading (beta-neutral residual mean reversion) and curve PCA factor-exposure analysis to verify strategy neutrality.
