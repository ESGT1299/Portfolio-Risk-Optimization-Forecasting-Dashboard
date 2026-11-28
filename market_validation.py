"""Prepare market data and generate local evidence for the dashboard."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, TICKERS
from risk import portfolio_series, summarize
from optimization import efficient_frontier, min_variance, max_sharpe
from walk_forward import backtest


def common_prices(prices):
    prices = prices.loc[:, TICKERS].astype(float)
    if prices.index.has_duplicates or prices.index.hasnans:
        raise ValueError("Market data contains duplicate or missing dates.")
    observed = prices.to_numpy()
    if np.isinf(observed).any() or (observed <= 0).any():
        raise ValueError("Observed market prices must be finite and positive.")
    return prices.sort_index().dropna()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", required=True, help="Exclusive end date")
    parser.add_argument("--prices-csv", type=Path, help="Local adjusted-close file with Date index")
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if not start < end:
        parser.error("start must precede end")

    if args.prices_csv:
        raw = pd.read_csv(args.prices_csv, index_col=0, parse_dates=True)
        source = "User-supplied market prices CSV"
    else:
        import yfinance as yf
        raw = yf.download(TICKERS, start=args.start, end=args.end, auto_adjust=True,
                          progress=False, threads=False, timeout=15)["Close"]
        source = "Yahoo Finance adjusted closes via yfinance"
    raw = raw.loc[(raw.index >= start) & (raw.index < end)]
    prices = common_prices(raw)
    if len(prices) < 253:
        raise ValueError("At least 253 common market closes are required.")
    returns = prices.pct_change(fill_method=None).iloc[1:]
    portfolio = portfolio_series(returns, np.full(len(TICKERS), 1 / len(TICKERS)))
    series = {ticker: returns[ticker] for ticker in TICKERS}
    series["Equal-weight portfolio"] = portfolio
    metrics = pd.DataFrame.from_dict({k: summarize(v) for k, v in series.items()}, orient="index")
    metrics.index.name = "asset"
    for name, values in series.items():
        ordered = np.sort(values.to_numpy())
        # Integrate the empirical quantile by measuring overlap with each bin.
        n = len(ordered)
        mass = .05
        overlap = np.clip(mass - np.arange(n) / n, 0, 1 / n)
        np.testing.assert_allclose(metrics.loc[name, "CVaR"], ordered @ overlap / mass, atol=1e-12)
        wealth = np.r_[1, np.cumprod(1 + values)]
        np.testing.assert_allclose(metrics.loc[name, "max_drawdown"],
                                   (wealth / np.maximum.accumulate(wealth) - 1).min(), atol=1e-12)
    mean, cov = returns.mean().to_numpy(), returns.cov().to_numpy()
    frontier = efficient_frontier(mean, cov, n_points=40)
    if not np.isfinite(frontier[["ret", "vol"]]).all().all():
        raise ValueError("The efficient-frontier solver missed a target.")
    weights = pd.DataFrame([min_variance(mean, cov), max_sharpe(mean, cov)],
                           index=pd.Index(["min_variance", "max_sharpe"], name="portfolio"),
                           columns=TICKERS)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
    details = {"source": source, "assets": TICKERS, "start": str(prices.index[0].date()),
               "end": str(prices.index[-1].date()), "common_returns": len(returns),
               "rows_without_common_close": len(raw) - len(prices),
               "method": "Common closes without fill; BTC spans the same intervals as ETFs.",
               "annualization_periods": 252, "confidence": .95}
    args.output.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.output / "prices_clean.csv")
    returns.to_csv(args.output / "pct_returns.csv")
    metrics.to_csv(args.output / "risk_metrics.csv")
    correlations = returns.corr()
    correlations.to_csv(args.output / "correlation_matrix.csv")
    correlations.rename_axis(index="Row Asset", columns="Column Asset").stack().rename(
        "Correlation"
    ).to_csv(args.output / "correlations_tableau.csv")
    frontier.drop(columns="weights").to_csv(args.output / "efficient_frontier.csv", index=False)
    weights.to_csv(args.output / "optimal_weights.csv")
    weights.rename_axis(index="Portfolio", columns="Asset").stack().rename(
        "Weight"
    ).to_csv(args.output / "allocations_tableau.csv")
    for strategy in ("inverse_vol", "equal_weight", "buy_hold"):
        backtest(returns, strategy=strategy).to_csv(args.output / f"historical_{strategy}.csv")
    (args.output / "provenance.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(details))
    print(metrics.to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
