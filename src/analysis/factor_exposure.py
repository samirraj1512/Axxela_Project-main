"""
OLS regression of a strategy's per-bar PnL against the curve's PCA factor
returns (src/curve_features.py), to check whether a "curve relative-value"
strategy is actually curve-neutral or secretly carrying directional/curve
beta. Self-contained (no dependency on the separate Backtesting/ package);
plain numpy OLS, matching the formula style of that package's
analysis/factor_exposure.py but reimplemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class FactorExposureResult:
    betas: pd.Series
    t_stats: pd.Series
    p_values: pd.Series
    alpha: float
    r_squared: float
    n_obs: int


def compute_factor_exposure(
    strategy_pnl: pd.Series, factor_returns: pd.DataFrame
) -> FactorExposureResult:
    """Regress strategy_pnl on factor_returns (+ intercept)."""
    combined = pd.concat([strategy_pnl.rename("_strategy"), factor_returns], axis=1).dropna()
    factor_names = list(factor_returns.columns)
    n = len(combined)
    k = len(factor_names)

    if n < k + 2:
        return FactorExposureResult(
            betas=pd.Series(np.nan, index=factor_names),
            t_stats=pd.Series(np.nan, index=factor_names),
            p_values=pd.Series(np.nan, index=factor_names),
            alpha=float("nan"),
            r_squared=float("nan"),
            n_obs=n,
        )

    y = combined["_strategy"].to_numpy()
    X_raw = combined[factor_names].to_numpy()
    X = np.column_stack([np.ones(n), X_raw])

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_hat = XtX_inv @ X.T @ y
    y_hat = X @ beta_hat
    residuals = y - y_hat
    ss_res = float((residuals**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    dof = max(n - X.shape[1], 1)
    s2 = ss_res / dof
    se = np.sqrt(np.clip(np.diag(XtX_inv) * s2, 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_vals = beta_hat / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=dof)

    names = ["alpha"] + factor_names
    betas = pd.Series(beta_hat, index=names)
    t_series = pd.Series(t_vals, index=names)
    p_series = pd.Series(p_vals, index=names)

    return FactorExposureResult(
        betas=betas.drop("alpha"),
        t_stats=t_series.drop("alpha"),
        p_values=p_series.drop("alpha"),
        alpha=float(betas["alpha"]),
        r_squared=float(r2),
        n_obs=n,
    )
