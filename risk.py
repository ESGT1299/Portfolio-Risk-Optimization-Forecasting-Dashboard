import numpy as np
import pandas as pd
from numbers import Integral, Real

def _validated_returns(series: pd.Series) -> np.ndarray:
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("returns must be a nonempty one-dimensional series")
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError("returns must be finite decimal simple returns >= -1")
    return values


def max_drawdown(series: pd.Series) -> float:
    values = _validated_returns(series)
    # Include initial capital: a loss in the first observation is a drawdown.
    # Log wealth avoids overflowing the cumulative product; -100% stays zero.
    with np.errstate(divide='ignore'):
        log_wealth = np.concatenate(([0.0], np.cumsum(np.log1p(values))))
    peaks = np.maximum.accumulate(log_wealth)
    return float(np.min(np.expm1(log_wealth - peaks)))


def _annualization(rf, periods):
    if isinstance(periods, bool) or not isinstance(periods, Integral) or periods <= 0:
        raise ValueError('periods must be a positive integer')
    if isinstance(rf, bool) or not isinstance(rf, Real) or not np.isfinite(rf):
        raise ValueError('rf must be a finite annual simple-rate input')
    return rf / periods

def sharpe_ratio(series: pd.Series, rf: float = 0.0, periods: int = 252) -> float:
    values = _validated_returns(series)
    excess = values - _annualization(rf, periods)
    if np.all(values == values[0]):
        return np.nan
    denom = excess.std(ddof=0)
    return float(np.sqrt(periods) * excess.mean() / denom) if denom > 0 else np.nan

def sortino_ratio(series: pd.Series, rf: float = 0.0, periods: int = 252) -> float:
    values = _validated_returns(series)
    excess = values - _annualization(rf, periods)
    # Target downside deviation over ALL observations, not the standard
    # deviation of the negative subset (which hides constant losses).
    denom = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if denom == 0:
        return np.nan
    return float(np.sqrt(periods) * excess.mean() / denom)

def var_cvar(series: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Signed return quantile and lower-tail ES; not positive loss amounts.

    Equal-probability empirical observations. Use exactly 1-level tail mass,
    including only the needed fraction of an observation at the boundary.
    """
    values = np.sort(_validated_returns(series))
    if isinstance(level, bool) or not isinstance(level, Real) or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError('confidence level must be finite and strictly between 0 and 1')
    mass = (1 - level) * len(values)
    nearest = round(mass)
    if nearest >= 1 and np.isclose(mass, nearest, rtol=1e-12, atol=1e-12):
        mass = float(nearest)
    boundary = int(np.ceil(mass)) - 1
    q = float(values[boundary])  # inverse empirical CDF at lower-tail probability
    whole = int(np.floor(mass))
    fraction = mass - whole
    tail_sum = values[:whole].sum()
    if fraction:
        tail_sum += fraction * values[whole]
    return q, float(tail_sum / mass)

def portfolio_series(returns_df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Constant-weight, long-only, fully invested portfolio; daily rebalancing."""
    if not isinstance(returns_df, pd.DataFrame) or returns_df.empty or returns_df.columns.has_duplicates:
        raise ValueError('a nonempty DataFrame with unique asset columns is required')
    values = returns_df.to_numpy(dtype=float)
    _validated_returns(values.ravel())
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != values.shape[1] or not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1, rtol=1e-9, atol=1e-12):
        raise ValueError('weights must be finite, nonnegative, match assets and sum to one')
    return pd.Series(values @ w, index=returns_df.index, name='portfolio_return')

def summarize(series: pd.Series, var_level: float = 0.95, rf: float = 0.0, periods: int = 252) -> dict:
    values = _validated_returns(series)
    var95, cvar95 = var_cvar(values, var_level)
    return {
        "mean_daily": float(values.mean()),
        "vol_daily": float(values.std(ddof=0)),
        "sharpe": sharpe_ratio(values, rf=rf, periods=periods),
        "sortino": sortino_ratio(values, rf=rf, periods=periods),
        "max_drawdown": max_drawdown(series),
        "VaR": var95,
        "CVaR": cvar95
    }

# --- CSV EXPORTS FOR TABLEAU (append at end of file) ---
if __name__ == "__main__":
    import pandas as pd
    from config import DATA_DIR

    # Load daily % returns produced in preprocessing.py
    R = pd.read_csv(DATA_DIR / "pct_returns.csv", index_col=0, parse_dates=True)

    # Per-asset KPIs
    rows = []
    for col in R.columns:
        s = R[col].dropna()
        rows.append({
            "asset": col,
            **summarize(s, var_level=0.95, rf=0.0)  # daily stats
        })
    risk_df = pd.DataFrame(rows).set_index("asset")
    risk_df.to_csv(DATA_DIR / "risk_metrics.csv")

    # Correlation matrix
    R.corr().to_csv(DATA_DIR / "correlation_matrix.csv")
    print("[OK] Saved: risk_metrics.csv, correlation_matrix.csv")
