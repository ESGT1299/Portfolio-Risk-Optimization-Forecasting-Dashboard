# monte_carlo.py  (fixed for Python < 3.10)
import numpy as np
import pandas as pd
from typing import Optional  # <-- add this

def simulate_correlated_paths(
    last_prices: pd.Series,
    returns_df: pd.DataFrame,
    steps: int = 60,
    n_sims: int = 1000,
    seed: Optional[int] = 42  # <-- use Optional[int]
) -> dict:
    """
    Historical mean/cov Monte Carlo for multiple assets with Cholesky correlation.
    Returns dict with 'paths' (dict of ticker->array[horizon, sims]).
    """
    rng = np.random.default_rng(seed)

    assets = list(last_prices.index)
    sample = returns_df[assets].to_numpy(dtype=float)
    if len(sample) < 2 or not np.isfinite(sample).all() or (sample <= -1).any():
        raise ValueError("Simulation requires at least two finite returns above -100%.")
    log_returns = np.log1p(sample)
    mu = log_returns.mean(axis=0)
    cov = np.atleast_2d(np.cov(log_returns, rowvar=False))

    # Numerical stabilizer on diagonal in case cov is near-singular
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(assets)))

    shocks = rng.standard_normal((steps, len(assets), n_sims))
    increments = mu[None, :, None] + L @ shocks
    growth = np.exp(np.cumsum(increments, axis=0))
    return {"paths": {asset: last_prices[asset] * growth[:, i, :]
                      for i, asset in enumerate(assets)}}

# --- CSV EXPORT FOR TABLEAU (append at end of file) ---
if __name__ == "__main__":
    import pandas as pd
    from config import DATA_DIR

    # Inputs: last prices & daily returns (already created by preprocessing.py)
    prices = pd.read_csv(DATA_DIR / "prices_clean.csv", index_col=0, parse_dates=True)
    returns = pd.read_csv(DATA_DIR / "pct_returns.csv", index_col=0, parse_dates=True)
    last_prices = prices.iloc[-1]

    sim = simulate_correlated_paths(last_prices, returns, steps=60, n_sims=5000, seed=42)
    # Build equal-weight portfolio paths
    assets = list(last_prices.index)
    import numpy as np
    w = np.ones(len(assets)) / len(assets)
    asset_paths = []
    for i, a in enumerate(assets):
        p = sim["paths"][a]         # shape (steps, sims)
        p_norm = p / last_prices[a]
        asset_paths.append(w[i] * p_norm)
    portfolio_paths = np.sum(asset_paths, axis=0)  # (steps, sims)

    pctls = [5, 25, 50, 75, 95]
    bands = np.percentile(portfolio_paths, pctls, axis=1)  # (len(pctls), steps)

    out = pd.DataFrame({
        "day": np.arange(1, portfolio_paths.shape[0] + 1),
        **{f"p{p:02d}": bands[i] for i, p in enumerate(pctls)}
    })
    out.to_csv(DATA_DIR / "mc_percentiles.csv", index=False)
    print("[OK] Saved: mc_percentiles.csv")
