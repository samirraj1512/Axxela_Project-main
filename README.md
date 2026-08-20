# Brent Curve Relative-Value Research Pipeline

A modular research pipeline that turns real Brent (`BRN`) outright futures market
data into synthetic curve trading instruments -- calendar spreads, flies,
double-flies, 1:2 hedge structures, and rolling-beta-neutral pairs -- and
backtests both rule-based technical strategies and a cross-sectional,
walk-forward-validated ML ranking strategy against them.

## Motivation: why curve relative value, not outright price prediction

The dataset is ~2 months of real hourly Brent outright data from a Trading
Technologies (TT) subscription -- far too short to forecast an absolute future
price with any statistical confidence (the classic "LSTM predicts the next
close" pitch overfits badly on a few hundred bars of one noisy series). Instead
this project treats each of the ~70 synthetic spreads/flies/double-flies/hedges
generated from the outright curve as one tradable instrument and asks a
*relative*, *cross-sectional* question at every timestamp: which of these curve
structures looks most attractive right now? Pooling ~70 structures across ~900
hourly bars turns a short time series into tens of thousands of cross-sectional
training examples, and the resulting strategies are checked for genuine
curve-neutrality via rolling-beta and PCA factor-exposure analysis rather than
taken on faith.

## Data source

Real Brent outright futures hourly OHLCV exported from a Trading Technologies
(TT) terminal, stored in `data/BRN <Month><YY>_60min.csv`. No synthetic or
downloaded market data is used anywhere outside unit tests (which use tiny,
clearly-labeled toy fixtures).

## Installation

```bash
cd Project
python3 -m venv ../.venv  # or reuse an existing venv
source ../.venv/bin/activate
pip install -r requirements.txt
```

## How to run

```bash
python run_pipeline.py --config configs/default.yaml
```

This runs all 10 stages end to end (~30-60s) and writes:
- `reports/results/*.csv` -- data audit, structure catalogue, per-strategy trade
  logs, leaderboards, factor exposure table.
- `reports/figures/*.png` -- every chart referenced in the report.
- `reports/final_report.md` -- the full write-up, generated from the actual
  run's numbers (re-running regenerates it from scratch; nothing is hand-edited).

Run the test suite (toy-data correctness checks, no real data required):

```bash
pytest tests/ -q
```

## Folder structure

```
Project/
  data/                       real TT CSV exports (16 Brent monthly outrights)
  src/
    config.py                 dataclass config, loaded from configs/default.yaml
    data_loader.py             schema-detecting CSV loader (handles 2 raw schemas
                                 and 3 files with a missing header row)
    contracts.py                contract name parsing, expiry sort, liquidity filter
    align.py                    aligned (timestamp x contract) panels, bounded ffill
    synthetic.py                  spread/fly/dfly/hedge/beta-pair generator + synthetic pricing
    curve_features.py             curve slope/curvature + rolling PCA factors
    features.py                    per-structure technical feature set
    labels.py                       forward-return labels (binary/ternary/regression)
    strategies/
      base.py                       entry/exit hysteresis-band signal helper
      technical.py                   5 rule-based strategies
      beta_neutral.py                 rolling-beta residual mean reversion
      ml_ranker.py                     cross-sectional walk-forward ML ranking
    backtest/
      engine.py                       dollar-PnL vectorized backtest engine
      costs.py                         leg-exposure transaction cost model
      metrics.py                        Sharpe/Sortino/drawdown/trade stats
      walk_forward.py                   expanding-window train/test splitter
    analysis/
      factor_exposure.py                OLS PnL-vs-curve-factor regression
      leaderboard.py                     ranked strategy/structure tables
      plots.py                            every chart in the report
      report.py                           assembles reports/final_report.md
  configs/default.yaml         every tunable parameter
  notebooks/                   data audit / structure universe / results walkthroughs
  reports/                     figures/, results/, final_report.md
  tests/                       unit tests (toy data only)
  run_pipeline.py              single entry point
```

`Backtesting/` and `backtest_workflow.ipynb` at the repo root are an earlier,
separate single/multi-asset percentage-return backtester and are left
untouched -- this project is intentionally a clean, independent pipeline built
around a dollar-PnL engine better suited to spread/fly instruments (whose
price can be ~0 or negative, where a percentage return is meaningless).

## Methodology summary

- **Structures**: `spread = A - B`, `fly = A - 2B + C`, `dfly = A - 3B + 3C - D`,
  `hedge = structure_A - 2*structure_B`, built from an 11-contract liquid
  universe (contracts with at least `min_bars` hourly observations -- 5 of the
  16 raw contracts are dropped as too sparse, with reasons logged and reported).
- **Anti-lookahead**: every strategy's signal is shifted one bar forward before
  it can affect a position (`src/backtest/engine.py`); ML labels are forward
  returns computed via `shift(-horizon)` and are never joined back into the
  feature matrix; rolling beta/PCA use only trailing windows.
- **Costs**: `cost = sum(|leg weights|) * (cost_per_leg + slippage_per_leg)`,
  charged only on position changes -- configurable in `configs/default.yaml`.
- **ML**: cross-sectional top-K/bottom-K ranking by a walk-forward-trained
  sklearn classifier (logistic regression, random forest, hist gradient
  boosting), evaluated against random/momentum/z-score baselines on identical
  out-of-sample windows -- not a single-series price forecaster.

## Example output (from the latest run -- see `reports/final_report.md` for the full report)

| strategy | annualized_sharpe | total_pnl | hit_rate |
|---|---|---|---|
| bollinger_mean_reversion (in-sample) | 0.47 | 1.63 | 0.52 |
| baseline_zscore_mr (out-of-sample) | -4.06 | -4.42 | 0.53 |
| ml_random_forest (out-of-sample) | -13.74 | -14.98 | 0.47 |

These numbers are intentionally shown as-is, including the negative
out-of-sample results: with ~2 months of data and only 3 walk-forward folds,
this is a methodology demonstration, not a profitable live strategy.

## Limitations

- ~2 months of hourly data is too short for statistically reliable Sharpe
  ratios or robust walk-forward validation -- read every performance number as
  indicative, not a claim of live profitability.
- Only 5 of 11 liquid contracts carry real traded volume; volume-derived
  features are sparse and excluded from the ML feature set.
- Synthetic structures have no true high/low range, so ATR/Bollinger-style
  features use a close-to-close volatility proxy, not a true Wilder ATR.
- Beta-neutral transaction costs use a static median-|beta| exposure proxy
  rather than the period-by-period hedge ratio.

Full discussion, all charts, the complete strategy/structure leaderboards, and
the feature-importance / factor-exposure analysis are in
`reports/final_report.md`.

## Resume bullet points

- Built an end-to-end Brent futures curve relative-value research pipeline in
  Python (pandas/numpy/scikit-learn) from real Trading Technologies hourly
  market data, generating 70+ synthetic calendar spreads/flies/double-flies/
  hedges with a leak-checked feature/label pipeline and a leg-exposure-aware,
  dollar-PnL vectorized backtest engine.
- Designed and implemented a cross-sectional walk-forward ML ranking strategy
  (scikit-learn classifiers, time-respecting train/test splits) for the
  futures curve, benchmarked against rule-based technical strategies and
  random/momentum/z-score baselines on identical out-of-sample windows.
- Implemented rolling-beta, no-lookahead pairs trading (beta-neutral residual
  mean reversion) and curve PCA factor-exposure analysis to verify strategy
  neutrality.
