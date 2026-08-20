"""
Performance metrics computed on the dollar-PnL backtest engine's output.

Trade extraction groups contiguous same-direction, non-flat bars into a
single trade and sums the realized (post-cost) PnL across that run -- this
is robust to position size changing mid-trade (e.g. ML top-K weights), unlike
reconstructing PnL purely from entry/exit prices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult


def extract_trades(position: pd.Series, bar_pnl: pd.Series) -> pd.DataFrame:
    """Group contiguous non-flat, same-sign position runs into trades.

    Returns a DataFrame with columns: entry_time, exit_time, holding_bars,
    direction, trade_pnl. Empty DataFrame (with correct columns) if no trades.
    """
    sign = np.sign(position).reindex(bar_pnl.index).fillna(0.0)
    is_open = sign != 0.0
    new_block = is_open & ((sign != sign.shift(1)) | ~is_open.shift(1).fillna(False))
    block_id = new_block.cumsum().where(is_open)

    if block_id.dropna().empty:
        return pd.DataFrame(
            columns=["structure_id", "entry_time", "exit_time", "holding_bars", "direction", "trade_pnl"]
        )

    df = pd.DataFrame({"block_id": block_id, "sign": sign, "pnl": bar_pnl})
    df = df.dropna(subset=["block_id"])
    trades = df.groupby("block_id").agg(
        entry_time=("pnl", lambda s: s.index[0]),
        exit_time=("pnl", lambda s: s.index[-1]),
        holding_bars=("pnl", "size"),
        direction=("sign", "first"),
        trade_pnl=("pnl", "sum"),
    )
    trades.insert(0, "structure_id", bar_pnl.name)
    return trades.reset_index(drop=True)


def extract_all_trades(result: BacktestResult) -> pd.DataFrame:
    """Extract and pool trades across every structure in a backtest result."""
    frames = []
    for col in result.positions.columns:
        frames.append(extract_trades(result.positions[col], result.pnl[col].rename(col)))
    if not frames:
        return pd.DataFrame(
            columns=["structure_id", "entry_time", "exit_time", "holding_bars", "direction", "trade_pnl"]
        )
    return pd.concat(frames, ignore_index=True)


def compute_summary_metrics(
    portfolio_pnl: pd.Series,
    positions: pd.DataFrame,
    costs: pd.DataFrame,
    periods_per_year: float,
) -> dict[str, float]:
    """Bar-level metrics: Sharpe/Sortino/drawdown/turnover/cost impact."""
    pnl = portfolio_pnl.dropna()
    n_bars = len(pnl)

    equity_curve = pnl.cumsum()
    total_pnl = float(pnl.sum())
    mean_pnl = float(pnl.mean()) if n_bars else float("nan")
    std_pnl = float(pnl.std()) if n_bars else float("nan")
    sharpe = (
        mean_pnl / std_pnl * np.sqrt(periods_per_year)
        if std_pnl and not np.isnan(std_pnl) and std_pnl != 0
        else float("nan")
    )

    downside = pnl[pnl < 0]
    downside_std = float(downside.std()) if len(downside) > 1 else float("nan")
    sortino = (
        mean_pnl / downside_std * np.sqrt(periods_per_year)
        if downside_std and not np.isnan(downside_std) and downside_std != 0
        else float("nan")
    )

    running_max = equity_curve.cummax()
    drawdown = equity_curve - running_max
    max_drawdown = float(drawdown.min()) if n_bars else float("nan")

    turnover = float(positions.diff().abs().sum().sum())
    total_costs = float(costs.sum().sum())
    gross_pnl = total_pnl + total_costs
    cost_impact = (total_costs / abs(gross_pnl)) if gross_pnl != 0 else float("nan")

    return {
        "total_pnl": total_pnl,
        "mean_pnl_per_bar": mean_pnl,
        "annualized_sharpe": sharpe,
        "annualized_sortino": sortino,
        "max_drawdown": max_drawdown,
        "turnover": turnover,
        "total_costs": total_costs,
        "cost_impact": cost_impact,
        "n_bars": n_bars,
    }


def compute_trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    """Hit rate, avg win/loss, profit factor, num trades, avg holding period."""
    if trades.empty:
        return {
            "num_trades": 0,
            "hit_rate": float("nan"),
            "avg_win": float("nan"),
            "avg_loss": float("nan"),
            "profit_factor": float("nan"),
            "avg_holding_bars": float("nan"),
        }
    wins = trades.loc[trades["trade_pnl"] > 0, "trade_pnl"]
    losses = trades.loc[trades["trade_pnl"] < 0, "trade_pnl"]
    profit_factor = (
        float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else float("nan")
    )
    return {
        "num_trades": int(len(trades)),
        "hit_rate": float((trades["trade_pnl"] > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else float("nan"),
        "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
        "profit_factor": profit_factor,
        "avg_holding_bars": float(trades["holding_bars"].mean()),
    }


def compute_metrics(result: BacktestResult, periods_per_year: float) -> dict[str, float]:
    """Full metrics dict (summary + trade-level) for one backtest result."""
    summary = compute_summary_metrics(
        result.portfolio_pnl, result.positions, result.costs, periods_per_year
    )
    trades = extract_all_trades(result)
    trade_metrics = compute_trade_metrics(trades)
    return {**summary, **trade_metrics}


def drawdown_series(portfolio_pnl: pd.Series) -> pd.Series:
    equity_curve = portfolio_pnl.cumsum()
    return equity_curve - equity_curve.cummax()
