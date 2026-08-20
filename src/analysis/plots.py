"""
Matplotlib chart generation. Every function saves a PNG to `save_path` and
closes the figure (so a long pipeline run doesn't accumulate open figures).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, save_path: str | Path) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_data_coverage(audit: pd.DataFrame, kept: list[str], save_path: str | Path) -> None:
    audit = audit.sort_values("contract_month")
    colors = ["#2a9d8f" if c in kept else "#e76f51" for c in audit["contract"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(audit["contract"], audit["rows"], color=colors)
    ax.set_ylabel("Hourly bars")
    ax.set_title("Data coverage by contract (green = kept in liquid universe, red = dropped)")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, save_path)


def plot_curve_snapshot(
    close_panel: pd.DataFrame, kept: list[str], timestamp: pd.Timestamp, save_path: str | Path
) -> None:
    row = close_panel.loc[timestamp, kept]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(kept, row.values, marker="o")
    ax.set_ylabel("Close price ($/bbl)")
    ax.set_title(f"Brent outright curve snapshot @ {timestamp}")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, save_path)


def plot_structure_series(
    price: pd.Series, title: str, save_path: str | Path, ylabel: str = "Synthetic price ($/bbl)"
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(price.index, price.values, linewidth=1.0)
    ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, save_path)


def plot_zscore_signal(
    price: pd.Series, zscore: pd.Series, signal: pd.Series, title: str, save_path: str | Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(price.index, price.values, linewidth=1.0, color="black")
    long_mask = signal == 1.0
    short_mask = signal == -1.0
    ax1.scatter(price.index[long_mask], price[long_mask], color="green", s=10, label="long")
    ax1.scatter(price.index[short_mask], price[short_mask], color="red", s=10, label="short")
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_title(title)

    ax2.plot(zscore.index, zscore.values, linewidth=0.8, color="steelblue")
    ax2.axhline(0.0, color="gray", linewidth=0.6)
    ax2.set_ylabel("z-score")
    _save(fig, save_path)


def plot_equity_curves(equity_curves: dict[str, pd.Series], save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, curve in equity_curves.items():
        ax.plot(curve.index, curve.values, label=name, linewidth=1.2)
    ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_ylabel("Cumulative PnL ($/bbl-equivalent)")
    ax.set_title("Equity curves by strategy")
    ax.legend(loc="best", fontsize=8)
    _save(fig, save_path)


def plot_drawdowns(equity_curves: dict[str, pd.Series], save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, curve in equity_curves.items():
        dd = curve - curve.cummax()
        ax.plot(dd.index, dd.values, label=name, linewidth=1.2)
    ax.set_ylabel("Drawdown ($/bbl-equivalent)")
    ax.set_title("Drawdown curves by strategy")
    ax.legend(loc="best", fontsize=8)
    _save(fig, save_path)


def plot_strategy_leaderboard(leaderboard: pd.DataFrame, save_path: str | Path, metric: str = "annualized_sharpe") -> None:
    ordered = leaderboard.sort_values(metric)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(ordered))))
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in ordered[metric]]
    ax.barh(ordered.index, ordered[metric], color=colors)
    ax.set_xlabel(metric)
    ax.set_title("Strategy leaderboard")
    _save(fig, save_path)


def plot_feature_importance(importance: pd.Series, save_path: str | Path, top_n: int = 15) -> None:
    top = importance.sort_values(ascending=False).head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(top))))
    ax.barh(top.index, top.values, color="#264653")
    ax.set_xlabel("Mean importance across walk-forward folds")
    ax.set_title("ML feature importance (top features)")
    _save(fig, save_path)


def plot_prediction_diagnostic(
    scores: pd.Series, forward_returns: pd.Series, save_path: str | Path, n_buckets: int = 10
) -> None:
    """Bucket predictions into deciles and plot mean realized forward return per bucket."""
    df = pd.DataFrame({"score": scores, "forward_return": forward_returns}).dropna()
    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No scored/labeled rows available", ha="center")
        _save(fig, save_path)
        return
    df["bucket"] = pd.qcut(df["score"], q=min(n_buckets, df["score"].nunique()), duplicates="drop")
    grouped = df.groupby("bucket", observed=True)["forward_return"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(grouped)), grouped.values, color="#457b9d")
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([str(i + 1) for i in range(len(grouped))])
    ax.set_xlabel("Predicted-score bucket (1=lowest, N=highest)")
    ax.set_ylabel("Mean realized forward return")
    ax.set_title("ML predicted rank vs. realized forward return")
    _save(fig, save_path)


def plot_factor_exposure(betas: pd.Series, t_stats: pd.Series, save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2a9d8f" if abs(t) >= 2 else "#a8a8a8" for t in t_stats]
    ax.bar(betas.index, betas.values, color=colors)
    ax.axhline(0.0, color="gray", linewidth=0.7)
    ax.set_ylabel("Beta")
    ax.set_title("Strategy PnL exposure to curve PCA factors (dark = |t| >= 2)")
    _save(fig, save_path)
